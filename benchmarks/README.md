# AGATE v1.0.0 Benchmark Tables and Reproduction Guide

This directory contains the complete, frozen **antibody–gene bridge tables** (`tables/bridges/*.csv`), **class label maps** (`tables/label_maps/*.csv`), **provenance metadata** (`pairs_manifest.csv`), and a **verification and evaluation runner** (`run_benchmark.py`) for all **16 public pairs** evaluated in the AGATE v1 paper (*Zero-Annotation Cell Typing for Spatial Proteomics in the Weak-Linkage Regime*, NeurIPS 2026 ML4SpatialBio / bioRxiv v1).

All author-defined label maps and antibody–gene tables were fixed prior to evaluating any method on the corresponding pair. Every bridge CSV can be passed directly to `agate_sc.annotate(..., bridge="benchmarks/tables/bridges/<pair_id>.csv")`.

## All 16 public pairs

### Main benchmark pairs (Table 1, Appendix B)

| `pair_id` | Paper name | Modality | Query cells | Markers (linked) | Classes (in query) | Label map provenance | Bridge provenance | Files |
|---|---|---|---:|---:|---:|---|---|---|
| `tonsil` | Tonsil (MaxFuse benchmark) | CODEX | 178,919 | 46 (46) | 6 (6) | Published (MaxFuse) | Published (MaxFuse) | [bridge](tables/bridges/tonsil.csv), [labels](tables/label_maps/tonsil.csv) |
| `basel` | Breast (Basel IMC) | IMC | 150,000 | 31 (31) | 6 (6) | Pre-registered (ours) | Pre-registered (ours) | [bridge](tables/bridges/basel.csv), [labels](tables/label_maps/basel.csv) |
| `crc` | Colorectal cancer (Schurch CODEX) | CODEX | 150,000 | 56 (56) | 14 (13) | Pre-registered (ours) | Pre-registered (ours) | [bridge](tables/bridges/crc.csv), [labels](tables/label_maps/crc.csv) |

### Thirteen further public pairs (Table 4, Appendix C)

| `pair_id` | Paper name | Modality | Query cells | Markers (linked) | Classes (in query) | Label map provenance | Bridge provenance | Files |
|---|---|---|---:|---:|---:|---|---|---|
| `danenberg` | Breast, METABRIC | IMC | 150,000 | 37 (37) | 6 (6) | Pre-registered (ours) | Pre-registered (ours) | [bridge](tables/bridges/danenberg.csv), [labels](tables/label_maps/danenberg.csv) |
| `nolan_tonsil` | 3 tonsils, MaxFuse's scRNA | CODEX | 150,000 | 43 (43) | 6 (6) | Published (authors') | Published (MaxFuse) | [bridge](tables/bridges/nolan_tonsil.csv), [labels](tables/label_maps/nolan_tonsil.csv) |
| `tonsil_king` | 3 tonsils, King atlas | CODEX | 150,000 | 43 (39) | 10 (8) | Pre-registered (ours) | AGATE built-in (`bridge.csv`) | [bridge](tables/bridges/tonsil_king.csv), [labels](tables/label_maps/tonsil_king.csv) |
| `tonsil_atlas` | 3 tonsils, Tonsil Atlas | CODEX | 150,000 | 43 (43) | 10 (8) | Pre-registered (ours) | Published (MaxFuse) | [bridge](tables/bridges/tonsil_atlas.csv), [labels](tables/label_maps/tonsil_atlas.csv) |
| `lymph_node_ts2` | Lymph node | CODEX | 150,000 | 43 (43) | 10 (10) | Pre-registered (ours) | Published (MaxFuse) | [bridge](tables/bridges/lymph_node_ts2.csv), [labels](tables/label_maps/lymph_node_ts2.csv) |
| `spleen_ts2` | Spleen | CODEX | 150,000 | 43 (43) | 10 (10) | Pre-registered (ours) | Published (MaxFuse) | [bridge](tables/bridges/spleen_ts2.csv), [labels](tables/label_maps/spleen_ts2.csv) |
| `intestine` | Intestine | CODEX | 150,000 | 47 (47) | 18 (17) | Pre-registered (ours) | Pre-registered (ours) | [bridge](tables/bridges/intestine.csv), [labels](tables/label_maps/intestine.csv) |
| `glioma_phgg` | Paediatric glioma | CODEX | 150,000 | 51 (50) | 7 (6) | Pre-registered (ours) | Pre-registered (ours) | [bridge](tables/bridges/glioma_phgg.csv), [labels](tables/label_maps/glioma_phgg.csv) |
| `glioma_idhm` | IDH-mutant glioma | CODEX | 150,000 | 66 (66) | 7 (7) | Pre-registered (ours) | Pre-registered (ours) | [bridge](tables/bridges/glioma_idhm.csv), [labels](tables/label_maps/glioma_idhm.csv) |
| `glioma_gbm` | Glioblastoma | CODEX | 150,000 | 66 (66) | 8 (7) | Pre-registered (ours) | Pre-registered (ours) | [bridge](tables/bridges/glioma_gbm.csv), [labels](tables/label_maps/glioma_gbm.csv) |
| `mouse_spleen` | Mouse spleen | CODEX | 150,000 | 30 (24) | 11 (7) | Pre-registered (ours) | Pre-registered (ours) | [bridge](tables/bridges/mouse_spleen.csv), [labels](tables/label_maps/mouse_spleen.csv) |
| `pbmc_cite` | Blood, CITE-seq | CITE-seq ADT | 94,674 | 224 (169) | 8 (8) | Published (authors') | Published (MaxFuse) | [bridge](tables/bridges/pbmc_cite.csv), [labels](tables/label_maps/pbmc_cite.csv) |
| `combat_rna` | Blood, mass cytometry | CyTOF | 150,000 | 45 (45) | 10 (10) | Pre-registered (ours) | Pre-registered (ours) | [bridge](tables/bridges/combat_rna.csv), [labels](tables/label_maps/combat_rna.csv) |

See [`pairs_manifest.csv`](pairs_manifest.csv) for machine-readable metadata including public dataset sources, accessions, and DOIs.

## Table format and conventions

- **Bridge tables (`tables/bridges/<pair_id>.csv`):** standard AGATE CSV format (`antibody,gene`, one row per gene) with `#` header comments stating provenance and any intentionally unlinked antibodies (e.g., mutation-specific `H3K27M` in `glioma_phgg`, antibodies whose genes are absent from the mouse spleen atlas, or non-CD markers absent from `bridge.csv` in `tonsil_king`).
- **Label maps (`tables/label_maps/<pair_id>.csv`):** columns `side` (`query` or `reference`), `original_label`, `mapped_class`, `status` (`mapped`, `atlas_only`, or `dropped`), and `notes`.
  - Reference vocabularies define the class set; atlas classes without a query counterpart are retained (`status=atlas_only`) because public atlases are typically supersets of a tissue.
  - Query clusters that are explicit mixtures, imaging artefacts, or unassigned (`status=dropped`) are excluded from evaluation and never guessed into a class.

## Benchmark protocol notes (Appendices B & C)

- **Subsampling:** Each query is a fixed random draw of 150,000 cells (full 178,919 cells for `tonsil`; all 94,674 cells of held-out donors P5–P8 for `pbmc_cite`), identical across methods and seeds. Reference atlases above 100,000 cells are subsampled to 100,000 cells (`seed=0`).
- **Spatial coordinates:** Multi-core TMA and multi-section cohorts (`basel`, `crc`, `danenberg`, `intestine`, `nolan_tonsil`, `tonsil_king`, `tonsil_atlas`, `glioma_phgg`, `glioma_idhm`, `glioma_gbm`, `mouse_spleen`) offset each core/section onto disjoint tiles so the 10-NN spatial graph never connects cells across different cores or specimens. Blood pairs (`pbmc_cite`, `combat_rna`) have no spatial coordinates and run with `spatial_key=None`.
- **Pre-standardized releases:** `intestine`, `glioma_idhm`, and `glioma_gbm` are released publicly only as per-marker standardized values; `nolan_tonsil`, `tonsil_king`, `tonsil_atlas`, `lymph_node_ts2`, `spleen_ts2`, and `mouse_spleen` contain negative background-subtracted values. Negative values are clipped at zero in Stage C (`agate_sc.learn`), matching MaxFuse and CelLink.
- **Seeds & metrics:** Seeded methods run across seeds `0, 1, 2`. Primary evaluation metrics are overall accuracy and balanced accuracy over all scored query cells.

## Quick usage

Verify all 16 bridge tables and label maps locally (takes < 1 second, no external data required):

```bash
python benchmarks/run_benchmark.py list
python benchmarks/run_benchmark.py verify
```

Run AGATE on any prepared `(tissue.h5ad, atlas.h5ad)` pair (for example, the tutorial datasets built by `scripts/make_tutorial_data.py` or downloaded from the `tutorial-data-v1` release):

```bash
python benchmarks/run_benchmark.py run \
    --pair tonsil_king \
    --tissue /path/to/tonsil_tissue.h5ad \
    --atlas /path/to/tonsil_atlas.h5ad \
    --atlas-labels cell_type \
    --truth-col author_label \
    --seeds 0 1 2 \
    --out tonsil_king_results.json
```
