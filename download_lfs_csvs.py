#!/usr/bin/env python3
"""Download and verify Git LFS pointer CSVs from GitHub media endpoint."""

import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"
BASE_URL = "https://media.githubusercontent.com/media/chenzhaolab2023/AML-Spatial/main"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


def parse_pointer(path: Path):
    """Return (sha256_hex, size_int) if path is an LFS pointer, else None."""
    with open(path, "rb") as fh:
        head = fh.read(512)
    if not head.startswith(LFS_PREFIX):
        return None
    text = head.decode("utf-8", errors="replace")
    oid = None
    size = None
    for line in text.splitlines():
        if line.startswith("oid sha256:"):
            oid = line.split(":", 1)[1].strip()
        elif line.startswith("size "):
            size = int(line.split(" ", 1)[1].strip())
    if oid is None or size is None:
        raise ValueError(f"Malformed LFS pointer in {path}")
    return oid, size


def download_one(
    csv_path: Path,
    repo_root: Path,
    stop_event: threading.Event,
    lock: threading.Lock,
    state: dict,
    total_to_download: int,
    start_time: float,
):
    """Download, hash-verify, and atomically replace a single LFS pointer CSV."""
    if stop_event.is_set():
        return ("aborted", csv_path.name, 0, "stopped after consecutive errors")

    parsed = parse_pointer(csv_path)
    if parsed is None:
        return ("skipped", csv_path.name, 0, "already downloaded")

    expected_sha256, expected_size = parsed
    relpath = csv_path.relative_to(repo_root).as_posix()
    url = f"{BASE_URL}/{relpath}"
    tmp_path = csv_path.with_name(csv_path.name + ".tmp")

    # Clean up any leftover tmp file before starting
    if tmp_path.exists():
        tmp_path.unlink()

    cmd = [
        "curl",
        "-fSL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "--connect-timeout",
        "30",
        url,
    ]

    hasher = hashlib.sha256()
    bytes_written = 0
    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        with open(tmp_path, "wb") as out_fh:
            while True:
                if stop_event.is_set():
                    proc.kill()
                    raise RuntimeError("aborted due to consecutive failures")
                chunk = proc.stdout.read(CHUNK_SIZE)
                if not chunk:
                    break
                out_fh.write(chunk)
                hasher.update(chunk)
                bytes_written += len(chunk)

        _, stderr_bytes = proc.communicate()
        if proc.returncode != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"curl exit {proc.returncode}: {err_msg}")

        if bytes_written != expected_size:
            raise RuntimeError(
                f"size mismatch: got {bytes_written}, expected {expected_size}"
            )

        actual_sha256 = hasher.hexdigest()
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"sha256 mismatch: got {actual_sha256}, expected {expected_sha256}"
            )

        os.replace(tmp_path, csv_path)

        with lock:
            state["downloaded"] += 1
            state["bytes"] += bytes_written
            state["consecutive_failures"] = 0
            done = state["downloaded"]
            elapsed = time.time() - start_time
            mb = bytes_written / (1024 * 1024)
            print(
                f"[{done}/{total_to_download}] OK {relpath} ({mb:.1f} MB) elapsed={elapsed:.1f}s",
                flush=True,
            )
        return ("downloaded", relpath, bytes_written, None)

    except Exception as exc:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        with lock:
            state["failed"] += 1
            state["consecutive_failures"] += 1
            consec = state["consecutive_failures"]
            print(
                f"[FAIL] {relpath}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if consec >= 5:
                stop_event.set()
                print(
                    "Reached 5 consecutive failures; stopping remaining downloads.",
                    file=sys.stderr,
                    flush=True,
                )
        return ("failed", relpath, 0, str(exc))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        default="/Users/almas/Desktop/tower_schwartz_lab/AML-Spatial",
    )
    parser.add_argument(
        "--target-dir",
        default="/Users/almas/Desktop/tower_schwartz_lab/AML-Spatial/3_GenerateCounts",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    repo_root = Path(args.repo_root)
    target_dir = Path(args.target_dir)

    all_csvs = sorted(target_dir.rglob("*.csv"))
    pointers = []
    skipped = 0
    for p in all_csvs:
        if parse_pointer(p) is not None:
            pointers.append(p)
        else:
            skipped += 1

    if args.limit > 0:
        pointers = pointers[: args.limit]

    total = len(pointers)
    print(
        f"Found {len(all_csvs)} CSVs ({skipped} already downloaded, {total} queued).",
        flush=True,
    )
    if total == 0:
        return 0

    stop_event = threading.Event()
    lock = threading.Lock()
    state = {"downloaded": 0, "failed": 0, "bytes": 0, "consecutive_failures": 0}
    start_time = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                download_one,
                p,
                repo_root,
                stop_event,
                lock,
                state,
                total,
                start_time,
            )
            for p in pointers
        ]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    elapsed = time.time() - start_time
    gb = state["bytes"] / (1024 ** 3)
    print(
        f"Summary: downloaded={state['downloaded']}, skipped={skipped}, "
        f"failed={state['failed']}, total_gb={gb:.3f} GB, elapsed={elapsed:.1f}s",
        flush=True,
    )
    return 1 if state["failed"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
