# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [1.0.0] - 2026-12-08

First public release, reproducing the NeurIPS 2026 ML4SpatialBio / bioRxiv v1 paper
(*Zero-Annotation Cell Typing for Spatial Proteomics in the Weak-Linkage Regime*).

### Added

- Core three-stage pipeline (`agate_sc.annotate`):
  - Stage A: class-pure atlas metacells, rank-normalized query smoothing, class-mix-aware linear assignment, and three cycles of regularized CCA.
  - Stage B: 15-NN inverse-distance vote in the shared space with anchored Gaussian-weighted diffusion over expression (30-NN) and spatial (10-NN) tissue graphs.
  - Stage C: six rounds of class-balanced self-training with a two-hidden-layer MLP (512, 256) on `[log1p(x), arcsinh(x / 150)]` intensities using GCE loss ($q = 0.7$), averaging raw posteriors over the last three rounds.
- `Result` object with `.labels` (`pd.Categorical`), `.probabilities`, `.confidence`, `.shared_space`, `.report`, and `.write(tissue)` (preserving `pd.Categorical` categories on `obs["agate_label"]`).
- `expected_expression(result, atlas, genes)` for probability-weighted atlas expression projection (accepting a single gene `str` or a sequence of gene names).
- Command-line interface: `agate annotate tissue.h5ad atlas.h5ad --labels cell_type --out out.h5ad` and `agate --version` (exiting with status `2` on `InputError` or missing files).
- Built-in antibody-to-gene bridge: `src/agate_sc/data/bridge.csv` (built by `scripts/build_bridge.py` from UniProt, Hao et al. 2021, and HGNC) plus imaging supplement `src/agate_sc/data/bridge_imaging.csv` (used only for unmapped names).
- Input validation and warnings: raises `InputError` on missing, infinite, or empty matrices, non-raw atlas counts, missing columns/keys, conflicting bridge entries, or `< 5` linked antibodies; warns on negative or standardized tissue values and atlases `> 100,000` cells.
- Automatic device selection (`device="auto"` uses CUDA GPU when available, else CPU) and deterministic thread capping (`n_threads`, including scanpy/numba/BLAS/OpenMP thread pools).
- Worked tutorial notebooks (`docs/notebooks/tonsil.ipynb`, `docs/notebooks/intestine.ipynb`) and reproducible data-preparation script (`scripts/make_tutorial_data.py`).
- `benchmarks/` directory containing all 16 public pairs' antibody–gene bridge tables, class label maps, provenance manifest, and a runnable evaluation script (`benchmarks/run_benchmark.py`).
