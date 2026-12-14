import os
import re

import matplotlib
# Use a non-interactive backend so plotting works cleanly on headless compute servers
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import anndata as ad
import fire
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from scipy.sparse import coo_matrix
from tqdm import tqdm


# Regex matching CosMx control/negative probes to exclude from gene counts
CONTROL_PROBE_RE = re.compile(r"Negative|SystemControl|Neg|FalseCode", flags=re.IGNORECASE)
# Columns that vary per transcript (everything else in the header is treated as constant per-cell metadata)
TRANSCRIPT_ONLY_COLS = {
    "Unnamed: 0",
    "fov",
    "cell_ID",
    "x_global_px",
    "y_global_px",
    "x_local_px",
    "y_local_px",
    "z",
    "target",
    "source_file",
}


def extract_patient_id(dataset):
    """Extract patient ID (e.g., 'P52') from a dataset name like 'P52' or 'P52_hybrid_counts'."""
    match = re.search(r"(P\d+)", str(dataset), flags=re.IGNORECASE)
    return match.group(1).upper() if match else str(dataset)


def aggregate_merged_csv(csv_path, patient_id, chunksize=1_000_000):
    """Stream a transcript-level merged CSV into a cell-by-gene CSR matrix and cell metadata."""
    # Peek at header only to detect available per-cell metadata columns (e.g., Size, protein stains)
    header_cols = list(pd.read_csv(csv_path, nrows=0).columns)
    meta_cols = [c for c in header_cols if c not in TRANSCRIPT_ONLY_COLS]
    required_cols = ["fov", "cell_ID", "x_global_px", "y_global_px", "target"]
    missing = [c for c in required_cols if c not in header_cols]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    usecols = required_cols + meta_cols

    # Map string IDs ("c_<patient_id>_<fov>_<cell_ID>" and gene symbols) to 0-based matrix row/col indices
    cell_to_idx = {}
    gene_to_idx = {}
    # Running sums/counts of transcript global coordinates for computing each cell's centroid
    coord_x_sum = {}
    coord_y_sum = {}
    coord_n = {}
    # First-seen per-cell metadata (morphological/stain columns are constant across a cell's transcripts)
    cell_meta_records = {}

    # Per-chunk sparse COO triplets (row=cell_idx, col=gene_idx, val=transcript_count)
    row_parts = []
    col_parts = []
    val_parts = []

    # Stream the multi-GB transcript CSV in chunks to keep memory usage bounded
    reader = pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize)
    for chunk in reader:
        # Drop malformed rows and unassigned background transcripts (cell_ID == 0)
        chunk = chunk.dropna(subset=["fov", "cell_ID", "target"])
        chunk = chunk[chunk["cell_ID"] != 0]
        if chunk.empty:
            continue

        # Construct canonical CosMx cell identifiers: c_<patient_id>_<fov>_<cell_ID>
        fov_int = chunk["fov"].astype(np.int64)
        cell_int = chunk["cell_ID"].astype(np.int64)
        cell_ids = (
            f"c_{patient_id}_" + fov_int.astype(str) + "_" + cell_int.astype(str)
        )
        chunk = chunk.assign(fov=fov_int, cell_ID=cell_int, cell=cell_ids)

        # Register any newly seen cells in order of appearance
        for cid in cell_ids.unique():
            if cid not in cell_to_idx:
                cell_to_idx[cid] = len(cell_to_idx)
                coord_x_sum[cid] = 0.0
                coord_y_sum[cid] = 0.0
                coord_n[cid] = 0

        # Record constant cell-level metadata once per cell
        unseen_mask = ~chunk["cell"].isin(cell_meta_records)
        if unseen_mask.any():
            first_seen = chunk.loc[
                unseen_mask, ["cell", "fov", "cell_ID"] + meta_cols
            ].drop_duplicates(subset="cell")
            for rec in first_seen.to_dict(orient="records"):
                cid = rec["cell"]
                cell_meta_records[cid] = rec

        # Accumulate global transcript coordinates to compute cell centroids after all chunks
        valid_coords = chunk.dropna(subset=["x_global_px", "y_global_px"])
        if not valid_coords.empty:
            coord_agg = valid_coords.groupby("cell", sort=False)[
                ["x_global_px", "y_global_px"]
            ].agg(["sum", "count"])
            x_sums = coord_agg[("x_global_px", "sum")]
            y_sums = coord_agg[("y_global_px", "sum")]
            counts_n = coord_agg[("x_global_px", "count")]
            for cid, xs, ys, cnt in zip(
                coord_agg.index, x_sums, y_sums, counts_n
            ):
                coord_x_sum[cid] += float(xs)
                coord_y_sum[cid] += float(ys)
                coord_n[cid] += int(cnt)

        # --- Gene counting ---
        # Exclude negative/system control probes so only RNA gene targets are counted
        targets = chunk["target"].astype(str)
        keep_mask = ~targets.str.contains(CONTROL_PROBE_RE, regex=True, na=True)
        filtered = chunk.loc[keep_mask, ["cell", "target"]]
        if filtered.empty:
            continue

        # Each row in `filtered` is one detected transcript; grouping by (cell, target)
        # gives the raw transcript count per cell-gene pair within this chunk
        grouped = filtered.groupby(["cell", "target"], sort=False).size()
        g_cells = grouped.index.get_level_values(0)
        g_genes = grouped.index.get_level_values(1)

        # Assign a column index to each newly encountered gene symbol
        for gene in g_genes.unique():
            if gene not in gene_to_idx:
                gene_to_idx[gene] = len(gene_to_idx)

        # Append COO triplets for this chunk; if a (cell, gene) pair appears across multiple
        # chunks, coo_matrix(...).tocsr() below automatically sums duplicate (row, col) entries
        row_parts.append(np.fromiter((cell_to_idx[c] for c in g_cells), dtype=np.int64, count=len(g_cells)))
        col_parts.append(np.fromiter((gene_to_idx[g] for g in g_genes), dtype=np.int64, count=len(g_genes)))
        val_parts.append(grouped.to_numpy(dtype=np.float32))

    n_cells = len(cell_to_idx)
    n_genes = len(gene_to_idx)
    if n_cells == 0 or n_genes == 0:
        raise ValueError(f"No valid assigned transcripts found in {csv_path}")

    # Concatenate all chunk triplets and convert to CSR, summing duplicate (cell, gene) pairs
    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    vals = np.concatenate(val_parts)
    raw = coo_matrix((vals, (rows, cols)), shape=(n_cells, n_genes), dtype=np.float32).tocsr()

    # Finalize cell metadata table in the exact row order of `raw`
    ordered_cells = list(cell_to_idx.keys())
    meta_rows = []
    for cid in ordered_cells:
        rec = dict(cell_meta_records[cid])
        n = coord_n[cid]
        rec["CenterX_global_px"] = coord_x_sum[cid] / n if n > 0 else np.nan
        rec["CenterY_global_px"] = coord_y_sum[cid] / n if n > 0 else np.nan
        meta_rows.append(rec)

    cell_meta = pd.DataFrame(meta_rows)
    cell_meta.set_index("cell", inplace=True, drop=False)
    cell_meta["patient_id"] = str(patient_id)
    # Alias "Size (pixels)" to "Area" for consistency with standard CosMx metadata naming
    if "Size (pixels)" in cell_meta.columns and "Area" not in cell_meta.columns:
        cell_meta["Area"] = cell_meta["Size (pixels)"]

    gene_names = list(gene_to_idx.keys())
    return raw, cell_meta, gene_names


def preprocess_cosmx(
    data_dir,
    counts_file,
    dataset,
    save_dir=None,
    pixel_size=0.12028,
    min_counts=10,
    min_cells=5,
    chunksize=1_000_000,
):
    csv_path = (
        counts_file
        if os.path.isabs(counts_file)
        else os.path.join(data_dir, counts_file)
    )
    out_dir = save_dir if save_dir is not None else data_dir
    os.makedirs(out_dir, exist_ok=True)
    patient_id = extract_patient_id(dataset)

    # Aggregate transcript rows into a cell-by-gene count matrix and cell metadata
    raw, cell_meta, gene_names = aggregate_merged_csv(
        csv_path, patient_id=patient_id, chunksize=chunksize
    )

    # Build AnnData object with raw counts in X
    adata = ad.AnnData(
        X=raw,
        obs=cell_meta,
        var=pd.DataFrame({"gene": gene_names}, index=gene_names),
    )

    # Store both pixel and micrometer global coordinates in obs and obsm
    coords_px = cell_meta[["CenterX_global_px", "CenterY_global_px"]].to_numpy(dtype=np.float64)
    coords_um = coords_px * pixel_size
    adata.obs["CenterX_global_um"] = coords_um[:, 0]
    adata.obs["CenterY_global_um"] = coords_um[:, 1]
    adata.obsm["spatial"] = coords_um
    adata.obsm["spatial_um"] = coords_um
    adata.obsm["spatial_px"] = coords_px
    adata.uns["pixel_size_um"] = float(pixel_size)

    adata.strings_to_categoricals()

    # Compute per-cell and per-gene QC metrics (guard percent_top against panels with fewer genes)
    percent_top = tuple(p for p in (10, 20, 50, 150) if p < adata.n_vars)
    sc.pp.calculate_qc_metrics(adata, percent_top=percent_top, inplace=True)

    # Build QC summary histograms dynamically based on available metadata columns
    panels = [
        ("Total transcripts", adata.obs["total_counts"]),
        ("Unique transcripts", adata.obs["n_genes_by_counts"]),
    ]
    if "Area" in adata.obs:
        panels.append(("Cell area (px)", adata.obs["Area"]))
    if "DAPI_mean" in adata.obs:
        panels.append(("DAPI mean", adata.obs["DAPI_mean"]))

    fig, axs = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    if len(panels) == 1:
        axs = [axs]
    for ax, (title, data) in zip(axs, panels):
        ax.set_title(title)
        sns.histplot(data, kde=False, ax=ax)

    plt.tight_layout()
    qc_path = os.path.join(out_dir, f"{dataset}_qc.png")
    fig.savefig(qc_path, dpi=300)
    plt.close(fig)
    print(f"Saved QC plot: {qc_path}")

    # Filter out low-count cells and rarely detected genes, then save filtered raw counts
    sc.pp.filter_cells(adata, min_counts=min_counts)
    sc.pp.filter_genes(adata, min_cells=min_cells)

    out_path = os.path.join(out_dir, f"{dataset}_filtered.h5ad")
    adata.write_h5ad(out_path)
    print(f"Saved filtered AnnData: {out_path}")
    zarr_out_path = os.path.join(out_dir, f"{dataset}_filtered.zarr")
    adata.write_zarr(zarr_out_path)
    print(f"Saved filtered Zarr: {zarr_out_path}")

    # Preserve raw filtered counts in layers["counts"] before normalization and clustering
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.pca(adata)
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)
    sc.tl.leiden(adata, flavor="igraph", n_iterations=2)

    return adata


def main(
    data_dir,
    counts_file,
    dataset,
    save_dir=None,
    adata_nm="preprocessed_adata.h5ad",
    zarr_nm=None,
    pixel_size=0.12028,
    min_counts=10,
    min_cells=5,
    chunksize=1_000_000,
):
    out_dir = save_dir if save_dir is not None else data_dir
    os.makedirs(out_dir, exist_ok=True)
    if zarr_nm is None:
        zarr_nm = os.path.splitext(adata_nm)[0] + ".zarr"

    with tqdm(total=1, desc="Preprocessing COSMX") as pbar:
        adata = preprocess_cosmx(
            data_dir=data_dir,
            counts_file=counts_file,
            dataset=dataset,
            save_dir=out_dir,
            pixel_size=pixel_size,
            min_counts=min_counts,
            min_cells=min_cells,
            chunksize=chunksize,
        )
        pbar.update(1)

    # Write final processed AnnData (normalized + PCA/UMAP/Leiden) as both .h5ad and .zarr
    with tqdm(total=2, desc="Saving outputs") as pbar:
        adata.write_h5ad(os.path.join(out_dir, adata_nm))
        pbar.update(1)
        adata.write_zarr(os.path.join(out_dir, zarr_nm))
        pbar.update(1)


if __name__ == "__main__":
    fire.Fire(main)
