#!/usr/bin/env bash
#
# Merge per-FOV CosMx transcript CSVs and generate cell-by-gene AnnData outputs
# (.h5ad and .zarr) for every *_hybrid_counts patient folder.
#
# Usage examples on Tower:
#   # 1. Dry-run to inspect which steps will run or skip:
#   bash run_create_counts.sh --dry-run
#
#   # 2. Run all patients in the background:
#   nohup bash /mnt/data0/almas/AML-Spatial/3_GenerateCounts/run_create_counts.sh \
#       &> /mnt/data0/almas/AML-Spatial/3_GenerateCounts/create_counts.out &
#
#   # 3. Run specific patients or force recomputation:
#   bash run_create_counts.sh --patients "P51 P52" --force

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-${SCRIPT_DIR}}"
PATIENTS="${PATIENTS:-}"
FORCE_MERGE="false"
FORCE="false"
DRY_RUN="false"

usage() {
    echo "Usage: bash $0 [--base-dir DIR] [--patients \"P51 P52\"] [--force-merge] [--force] [--dry-run]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --base-dir|-d)  BASE_DIR="$2"; shift 2 ;;
        --patients|-p)  PATIENTS="$2"; shift 2 ;;
        --force-merge)  FORCE_MERGE="true"; shift 1 ;;
        --force|-f)     FORCE="true"; shift 1 ;;
        --dry-run|-n)   DRY_RUN="true"; shift 1 ;;
        --help|-h)      usage; exit 0 ;;
        *)
            echo "Unknown argument: $1"
            usage
            exit 1
            ;;
    esac
done

# Use the squidpy conda environment on Tower if no conda env is currently active
if [[ -z "${CONDA_PREFIX:-}" && -d "/mnt/data0/almas/.conda/envs/squidpy_env/bin" ]]; then
    export PATH="/mnt/data0/almas/.conda/envs/squidpy_env/bin:$PATH"
fi

export PYTHONUNBUFFERED=1

# Collect target patient folders
FOLDERS=()
if [[ -n "${PATIENTS}" ]]; then
    for PT in ${PATIENTS}; do
        CAND="${BASE_DIR}/${PT}_hybrid_counts"
        if [[ -d "${CAND}" ]]; then
            FOLDERS+=("${CAND}")
        else
            echo "WARNING: Patient folder not found, skipping: ${CAND}" >&2
        fi
    done
else
    shopt -s nullglob
    for CAND in "${BASE_DIR}"/*_hybrid_counts; do
        if [[ -d "${CAND}" ]]; then
            FOLDERS+=("${CAND}")
        fi
    done
    shopt -u nullglob
fi

if [[ ${#FOLDERS[@]} -eq 0 ]]; then
    echo "No *_hybrid_counts folders found in ${BASE_DIR}" >&2
    exit 1
fi

run_cmd() {
    if [[ "${DRY_RUN}" == "true" ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

echo "[Create CosMx Counts]"
echo "  Base dir    : ${BASE_DIR}"
echo "  Folders     : ${#FOLDERS[@]}"
echo "  Force merge : ${FORCE_MERGE}"
echo "  Force prep  : ${FORCE}"
echo "  Dry run     : ${DRY_RUN}"

for FOLDER in "${FOLDERS[@]}"; do
    FOLDER_NAME="$(basename "${FOLDER}")"
    DATASET="${FOLDER_NAME%%_*}"
    MERGED_CSV_NAME="${FOLDER_NAME}_merged.csv"
    MERGED_CSV="${FOLDER}/${MERGED_CSV_NAME}"
    ADATA_NAME="${DATASET}_preprocessed.h5ad"
    ZARR_NAME="${DATASET}_preprocessed.zarr"
    ADATA_PATH="${FOLDER}/${ADATA_NAME}"
    ZARR_PATH="${FOLDER}/${ZARR_NAME}"

    echo ""
    echo "--- [${DATASET}] (${FOLDER}) ---"

    # Step 1: Merge per-FOV CSVs into <folder>_merged.csv
    if [[ "${FORCE_MERGE}" == "true" || ! -f "${MERGED_CSV}" ]]; then
        echo "[${DATASET}] Merging per-FOV CSVs -> ${MERGED_CSV_NAME}"
        run_cmd python3 "${SCRIPT_DIR}/generate_merged_csv.py" "${FOLDER}"
    else
        echo "[${DATASET}] Merged CSV already exists, skipping merge: ${MERGED_CSV_NAME}"
    fi

    # Step 2: Aggregate transcripts into cell-by-gene counts and save .h5ad + .zarr
    if [[ "${FORCE}" == "true" || ! -f "${ADATA_PATH}" || ! -d "${ZARR_PATH}" ]]; then
        echo "[${DATASET}] Preprocessing and counting -> ${ADATA_NAME}, ${ZARR_NAME}"
        run_cmd python3 "${SCRIPT_DIR}/preprocess_cosmx.py" \
            --data_dir "${FOLDER}" \
            --counts_file "${MERGED_CSV_NAME}" \
            --dataset "${DATASET}" \
            --save_dir "${FOLDER}" \
            --adata_nm "${ADATA_NAME}" \
            --zarr_nm "${ZARR_NAME}"
    else
        echo "[${DATASET}] Preprocessed outputs already exist, skipping: ${ADATA_NAME}, ${ZARR_NAME}"
    fi
done

echo ""
echo "All patient folders processed."
