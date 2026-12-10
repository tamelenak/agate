# Preparing your data

AGATE takes two [AnnData](https://anndata.readthedocs.io) objects and nothing else. This page
says what each must hold. Every check below is enforced: if one fails, `annotate()` stops with a
message saying what to change.

## The tissue

- **`tissue.X`: cells x antibodies, raw per-cell intensities.** Mean intensity per cell from your
  segmentation is the usual choice. Background-subtracted values are fine; negative values are
  treated as 0. Do not z-score, rank, arcsinh-transform or otherwise rescale: Stage C
  learns from the intensities' own scale (it uses `log1p(x)` and `arcsinh(x / 150)` itself).
  Data that look z-scored or rank-normalized still run, with a warning (see [Limitations](limitations.md)).
- **No missing or infinite values.** AGATE does not impute. If an antibody has missing or infinite values, the error names
  it; drop that antibody (or those cells) and rerun.
- **`tissue.var_names`: antibody names** as written on your panel (`CD3`, `Ki-67`, `HLA-DR`).
  Drop morphology and background channels (area, DNA, empty metal channels) before you start:
  the network would otherwise learn from them.
- **`tissue.obsm["spatial"]`: x/y coordinates**, one row per cell. AGATE averages each cell's
  labels with its 10 nearest spatial neighbours (weight 0.2). If your data come from a tissue
  microarray, offset each core so that cells of different cores are never neighbours. Without
  coordinates, pass `spatial_key=None`.

## The atlas

- **`atlas.X`: cells x genes, raw counts** (the integers from Cell Ranger or STARsolo). If your file
  keeps counts in `atlas.layers["counts"]` or `atlas.raw`, copy them into `.X` first. Negative,
  missing, or infinite values are refused.
- **`atlas.var_names`: gene symbols** matching the bridge table (human HGNC symbols for the built-in
  table).
- **`atlas.obs[<label column>]`: the expert cell types.** They become AGATE's classes, all of them,
  including types that do not occur in your tissue. Cells without a label are dropped and reported.
  Choose the label level that your panel can tell apart: if no antibody separates two subtypes, merge
  them before running.
- **Size.** Atlases with more than 100,000 cells are subsampled to 100,000 at random (the run's
  seed decides which); the report says so.

## The bridge table: which genes encode each antibody's target

The bridge is the only connection between the two datasets. `annotate()` uses the built-in table
unless you pass `bridge=`:

```python
import agate_sc

bridge = {"CD3": ["CD3D", "CD3E", "CD3G"], "Ki-67": "MKI67", "Pan-Cytokeratin": ["KRT8", "KRT18"]}
result = agate_sc.annotate(tissue, atlas, bridge=bridge)
```

or a CSV with columns `antibody,gene`, one row per gene (an antibody with several genes takes
several rows; their mean is used). Lines starting with `#` are comments.

**Built-in table.** AGATE ships a two-part built-in table:
1. `src/agate_sc/data/bridge.csv`: ~600 antibody names built reproducibly from open sources by
   `scripts/build_bridge.py` (the UniProt CD list, the Hao et al. 2021 CITE-seq antibody sheet,
   and the HGNC "CD molecules" gene group).
2. `src/agate_sc/data/bridge_imaging.csv`: a hand-curated supplement for common protein-named
   imaging antibodies absent from `bridge.csv` (e.g., Ki-67, Vimentin, pan-cytokeratin, Collagen IV,
   aSMA, NeuN, Iba1, HER2, ER, PR). It never overrides entries in `bridge.csv`.

For organism-specific panels (e.g., mouse) or specialized intracellular/signalling targets not in the
built-in table, supply a custom `bridge` dict or CSV (see [`benchmarks/tables/bridges/`](../benchmarks/tables/bridges/)
for examples across 16 panels).

**How names are matched.** Both sides are compared after one normalization (`agate_sc.norm_name`):
a clone suffix such as `.1` is removed first, then case, spaces, `-`, `_` and `.` are ignored.
So `Ki-67` matches `Ki67`, `PD-1` matches `PD1`, and `CD3.1` (clone 1 of CD3) matches `CD3`, never
`CD31` (`PECAM1`, an endothelial marker).

**Check the report.** `print(result)` lists every link made, every antibody left unlinked and why,
and linked genes missing from the atlas. `result.report` holds the same as a dictionary. At least 5
antibodies must link; with fewer, AGATE stops. Unlinked antibodies are not wasted: the network in
Stage C uses every antibody of the panel.

## Runtime and memory

Measured on CPU with 6 threads on a shared server, through `annotate()`:

| tissue | atlas | time | peak memory |
|---|---|---|---|
| tonsil CODEX, 178,919 cells, 46 antibodies | 12,977 cells | 14–17 min | not measured |
| breast IMC, 150,000 cells, 31 antibodies | 96,540 cells | 17 min | 12.1 GB |

Most of the memory is the atlas: the ~8,000 selected genes are held as a dense float32 matrix
(about 3 GB per 100,000 atlas cells, plus a standardized copy). By default (`device="auto"`), AGATE
uses a CUDA GPU when available to accelerate neighbour searches and neural network training.

## Same answers every time

The same seed, machine, device, and thread count give the same labels. Different thread counts or
switching between CPU and GPU can change floating-point rounding in intermediate sums, and through
self-training a small share of labels (~0.6% on tonsil). Cap threads with `n_threads=` for
reproducible CPU runs on shared machines. On many-core Linux servers, pass `n_threads=4`
(`--threads 4` on the CLI, or `OMP_NUM_THREADS=4`) when running on `cpu` to prevent
OpenMP/BLAS/Numba thread contention.
