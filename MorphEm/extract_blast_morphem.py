#!/usr/bin/env python3
"""
Extract 80x80 pure 2-channel (B2M membrane + DAPI nucleus) single-cell crops
and MorphEm (Bag-of-Channels) embeddings for ALL size-QC'd cells from
Gui et al. (Sci Adv 2025) CosMx FOVs.

Downstream transcriptomic blast & DTP calling can subset embeddings cleanly
by joining on `cell_uid` (`{patient}_FOV{fov}_cell_{cell_ID}`).

Outputs:
  - morphem_all_cells_metadata.csv: one row per cell with cell_uid, coordinates,
    timepoint, clinical outcome, protein intensities, and QC columns.
  - morphem_all_cells_embeddings.npz: embeddings (N, 768), cell_uid,
    channel_order = ["B2M", "DAPI"], and crop_size = [80].

Usage:
  1) Preview 5 cells on CPU (verify 80x80 crop is appropriate):
     python3 extract_blast_morphem.py --patients P52 --preview-only --n-preview 5

  2) Full MorphEm extraction on Killarney GPU (offline HF cache):
     python3 extract_blast_morphem.py --patients P51 P52 P53 P56 P57 P58
"""

import argparse
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.transforms import v2

ENDOTHELIAL_GENES = {"PECAM1", "VWF", "CDH5", "KDR", "ENG", "CLDN5"}
RBC_GENES = {"HBB", "HBA1"}
COUNT_COLS = [
    "cell_ID",
    "x_local_px",
    "y_local_px",
    "target",
    "Size (pixels)",
    "CD34_median",
    "CD34_mean",
    "DAPI_median",
    "CD298_median",
]


def find_patient_2ch_dir(img_root: Path, patient: str) -> Path:
    """Find pure 2-channel (B2M + DAPI) folder ending strictly with _Normalized."""
    matches = sorted(img_root.glob(f"{patient}_*_Normalized"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected 1 pure 2-channel dir '{patient}_*_Normalized' in {img_root}, found {matches}"
        )
    return matches[0]


def find_fov_image(patient_img_dir: Path, fov_str: str) -> Path:
    matches = sorted(patient_img_dir.glob(f"*_F0{fov_str}_normalized.png"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected 1 FOV {fov_str} PNG in {patient_img_dir}, found {matches}"
        )
    return matches[0]


def aggregate_fov_cells(counts_csv: Path, img_height: int) -> pd.DataFrame:
    """Aggregate transcript-level *_counts_xy.csv into 1 row per cell_ID."""
    df = pd.read_csv(counts_csv, comment="#", usecols=COUNT_COLS, low_memory=False)
    df = df[df["cell_ID"] > 0]
    if df.empty:
        return pd.DataFrame()

    agg = df.groupby("cell_ID", as_index=False).agg(
        x_local_px=("x_local_px", "mean"),
        y_local_px=("y_local_px", "mean"),
        total_tx=("cell_ID", "size"),
        size_px=("Size (pixels)", "first"),
        CD34_median=("CD34_median", "first"),
        CD34_mean=("CD34_mean", "first"),
        DAPI_median=("DAPI_median", "first"),
        CD298_median=("CD298_median", "first"),
    )

    rbc_counts = df[df["target"].isin(RBC_GENES)].groupby("cell_ID").size()
    endo_counts = df[df["target"].isin(ENDOTHELIAL_GENES)].groupby("cell_ID").size()
    agg["rbc_frac"] = agg["cell_ID"].map(rbc_counts).fillna(0) / agg["total_tx"]
    agg["endo_tx"] = agg["cell_ID"].map(endo_counts).fillna(0).astype(int)

    # Convert CosMx bottom-left y_local_px -> top-left image row y_img
    agg["x_img"] = agg["x_local_px"]
    agg["y_img"] = (img_height - 1) - agg["y_local_px"]
    return agg


def crop_fixed_box(
    img_rgb: np.ndarray, x_img: float, y_img: float, crop_size: int
) -> np.ndarray:
    """Zero-padded fixed square crop centered at (x_img, y_img)."""
    h, w, c = img_rgb.shape
    half = crop_size // 2
    cx, cy = int(round(x_img)), int(round(y_img))

    x0, y0 = cx - half, cy - half
    x1, y1 = x0 + crop_size, y0 + crop_size

    out = np.zeros((crop_size, crop_size, c), dtype=img_rgb.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    dx0, dy0 = sx0 - x0, sy0 - y0
    out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = img_rgb[sy0:sy1, sx0:sx1]
    return out


def save_preview(
    img_rgb: np.ndarray,
    cells_fov: pd.DataFrame,
    patient: str,
    fov_str: str,
    crop_size: int,
    n_preview: int,
    out_dir: Path,
) -> None:
    prev_dir = out_dir / "preview"
    prev_dir.mkdir(parents=True, exist_ok=True)

    sample = cells_fov.sample(
        n=min(n_preview, len(cells_fov)), random_state=42
    ).reset_index(drop=True)

    fig, axes = plt.subplots(len(sample), 3, figsize=(8, 2.5 * len(sample)))
    if len(sample) == 1:
        axes = axes[None, :]
    titles = [
        "Composite (G=B2M, B=DAPI)",
        "G: B2M (Membrane)",
        "B: DAPI (Pure Nucleus)",
    ]

    for i, row in sample.iterrows():
        crop = crop_fixed_box(img_rgb, row["x_img"], row["y_img"], crop_size)
        cid = int(row["cell_ID"])
        cv2.imwrite(
            str(
                prev_dir
                / f"{patient}_FOV{fov_str}_cell_{cid}_{crop_size}x{crop_size}_2ch.png"
            ),
            cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
        )
        axes[i, 0].imshow(crop)
        axes[i, 0].set_ylabel(f"cell_{cid}\nsize={int(row['size_px'])}px", fontsize=9)
        axes[i, 1].imshow(crop[:, :, 1], cmap="gray")  # G: B2M
        axes[i, 2].imshow(crop[:, :, 2], cmap="gray")  # B: DAPI
        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(titles[j], fontsize=10)

    plt.tight_layout()
    grid_path = (
        prev_dir / f"{patient}_FOV{fov_str}_preview_{crop_size}x{crop_size}_2ch.png"
    )
    plt.savefig(grid_path, dpi=150)
    plt.close(fig)
    print(f"[Preview] Saved {len(sample)} pure 2-ch crops & grid -> {grid_path}")


class BatchSaturationNoiseInjector(nn.Module):
    """Vectorized batch-safe version of MorphEm's SaturationNoiseInjector."""

    def __init__(self, low: float = 200.0, high: float = 255.0):
        super().__init__()
        self.low = low
        self.high = high

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = x == 255.0
        if mask.any():
            noise = torch.empty_like(x).uniform_(self.low, self.high)
            x = torch.where(mask, noise, x)
        return x


class MorphEmExtractor:
    """Offline Bag-of-Channels MorphEm extractor on pure [B2M, DAPI] -> final 768 dims."""

    def __init__(self, hf_home: str, device: str = "cuda"):
        os.environ["HF_HOME"] = hf_home
        from transformers import AutoModel

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = (
            AutoModel.from_pretrained(
                "CaicedoLab/MorphEm",
                trust_remote_code=True,
                cache_dir=os.path.join(hf_home, "hub"),
                local_files_only=True,
            )
            .to(self.device)
            .eval()
        )

        self.noise = BatchSaturationNoiseInjector().to(self.device)
        self.norm = nn.InstanceNorm2d(
            1, affine=False, track_running_stats=False, eps=1e-7
        ).to(self.device)
        self.resize = v2.Resize((224, 224), antialias=True)

    @torch.no_grad()
    def extract_batch(self, crops_rgb: np.ndarray) -> np.ndarray:
        """crops_rgb: (N, H, W, 3) uint8 -> uses G(1)=B2M and B(2)=DAPI -> (N, 768) float32."""
        # Slice only G (B2M) and B (DAPI); skip empty R channel
        x = (
            torch.from_numpy(crops_rgb[:, :, :, 1:3])
            .permute(0, 3, 1, 2)
            .float()
            .to(self.device)
        )
        feats = []
        for c in range(2):
            ch = x[:, c : c + 1, :, :]  # (N, 1, H, W)
            ch = self.noise(ch)
            ch = self.norm(ch)
            ch = self.resize(ch)
            out = self.model.forward_features(ch)["x_norm_clstoken"]
            feats.append(out.cpu().numpy())
        return np.concatenate(feats, axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--img-root",
        type=Path,
        default=Path(
            "/datasets/schwartz-lab/shared/AML_dtp_morpho/Gui2025_CosMx/AML_images/0_NormalizedImg"
        ),
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path("/project/aip-gregorys/shared/AML_dtp_morpho/AML-Spatial"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/project/aip-gregorys/shared/AML_dtp_morpho/outs/MorphEm_outs"),
    )
    ap.add_argument(
        "--hf-home",
        type=str,
        default="/home/yyx01056/projects/aip-gregorys/yyx01056/hf_cache",
    )
    ap.add_argument(
        "--patients", nargs="+", default=["P51", "P52", "P53", "P56", "P57", "P58"]
    )
    ap.add_argument("--crop-size", type=int, default=80)
    ap.add_argument("--min-size-px", type=int, default=400)
    ap.add_argument("--max-size-px", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--preview-only", action="store_true")
    ap.add_argument("--n-preview", type=int, default=5)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    fov_meta = pd.read_csv(args.repo_root / "FOV_metadata.csv", index_col=0)
    if "P57_FOV17" not in fov_meta.index:
        fov_meta.loc["P57_FOV17"] = ["C", "CR"]

    extractor = None if args.preview_only else MorphEmExtractor(args.hf_home)

    all_meta, all_embs = [], []

    for patient in args.patients:
        img_dir = find_patient_2ch_dir(args.img_root, patient)
        counts_dir = args.repo_root / "3_GenerateCounts" / f"{patient}_hybrid_counts"
        counts_files = sorted(counts_dir.glob(f"{patient}_hybrid_FOV*_counts_xy.csv"))
        if not counts_files:
            raise FileNotFoundError(f"No *_counts_xy.csv found in {counts_dir}")

        pt_fov_dfs = []
        fov_img_paths = {}
        for cf in counts_files:
            fov_str = cf.name.split("FOV")[1].split("_")[0]
            img_path = find_fov_image(img_dir, fov_str)
            fov_img_paths[fov_str] = img_path
            h = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED).shape[0]
            df_fov = aggregate_fov_cells(cf, img_height=h)
            if not df_fov.empty:
                df_fov["patient"] = patient
                df_fov["fov"] = fov_str
                pt_fov_dfs.append(df_fov)

        pt_df = pd.concat(pt_fov_dfs, ignore_index=True)

        # Keep ALL size-QC'd cells (filter blasts downstream via transcriptomics)
        cells = pt_df[
            (pt_df["size_px"] >= args.min_size_px)
            & (pt_df["size_px"] <= args.max_size_px)
        ].copy()

        cells["cell_uid"] = (
            cells["patient"]
            + "_FOV"
            + cells["fov"]
            + "_cell_"
            + cells["cell_ID"].astype(str)
        )
        sample_key = cells["patient"] + "_FOV" + cells["fov"]
        cells["timepoint"] = sample_key.map(fov_meta["Timepoint"])
        if "Clinical outcome" in fov_meta.columns:
            cells["clinical_outcome"] = sample_key.map(fov_meta["Clinical outcome"])

        print(
            f"[{patient}] Total segmented cells={len(pt_df):,} -> Size-QC kept={len(cells):,}",
            flush=True,
        )

        if args.preview_only:
            first_fov = sorted(cells["fov"].unique())[0]
            img_rgb = cv2.cvtColor(
                cv2.imread(str(fov_img_paths[first_fov])), cv2.COLOR_BGR2RGB
            )
            save_preview(
                img_rgb,
                cells[cells["fov"] == first_fov],
                patient,
                first_fov,
                args.crop_size,
                args.n_preview,
                args.out_dir,
            )
            continue

        for fov_str, sub in cells.groupby("fov", sort=True):
            img_rgb = cv2.cvtColor(
                cv2.imread(str(fov_img_paths[fov_str])), cv2.COLOR_BGR2RGB
            )
            crops = np.stack(
                [
                    crop_fixed_box(img_rgb, r.x_img, r.y_img, args.crop_size)
                    for r in sub.itertuples()
                ],
                axis=0,
            )
            fov_embs = [
                extractor.extract_batch(crops[i : i + args.batch_size])
                for i in range(0, len(crops), args.batch_size)
            ]
            all_embs.append(np.concatenate(fov_embs, axis=0))
            all_meta.append(sub)

    if not args.preview_only:
        meta_df = pd.concat(all_meta, ignore_index=True)
        embs = np.concatenate(all_embs, axis=0)
        assert len(meta_df) == embs.shape[0]
        meta_df.to_csv(args.out_dir / "morphem_all_cells_metadata.csv", index=False)
        np.savez(
            args.out_dir / "morphem_all_cells_embeddings.npz",
            embeddings=embs,
            cell_uid=meta_df["cell_uid"].values,
            channel_order=np.array(["B2M", "DAPI"]),
            crop_size=np.array([args.crop_size]),
        )
        print(
            f"Done! Saved {embs.shape} pure 2-ch embeddings & metadata to {args.out_dir}",
            flush=True,
        )


if __name__ == "__main__":
    main()
