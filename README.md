# AGATE

**Atlas-Guided Annotation of Tissue Expression.** Label every cell of a spatial-proteomics image from a public single-cell RNA atlas, without manual labels on the target tissue.

[![bioRxiv](https://img.shields.io/badge/bioRxiv-v1%20(DOI%20pending)-b31b1b)](#paper-and-preprint)
[![Python](https://img.shields.io/badge/python-%3E%3D3.11-3776ab)](pyproject.toml)

## Paper and Preprint

> **Zero-Annotation Cell Typing for Spatial Proteomics in the Weak-Linkage Regime**
> *Tamara Künzle, Maks Ovsjanikov, Agusti Alentorn* (NeurIPS 2026 ML4SpatialBio / bioRxiv v1)
>
> - **bioRxiv v1 preprint:** *DOI and PDF link will be added upon bioRxiv posting.*
> - **Release (`v1.0.0`):** reproduces the v1 paper (active v2 development continues separately). Citation details are in [`CITATION.cff`](CITATION.cff).

## Why AGATE

Multiplexed imaging datasets (CODEX, IMC, MIBI) often contain hundreds of thousands to millions of cells measured across a few dozen noisy protein markers, making manual phenotyping slow and difficult. Public single-cell RNA-seq atlases already carry expert cell-type labels, but transferring them to spatial proteomics is hard because the two modalities overlap on only a few dozen genes.

**How AGATE works:** embed both datasets in a shared space, seed rough labels from the atlas, discard the atlas, and self-train a neural network on the tissue's own protein panel alone.

1. **Align (Stage A):** condense each atlas class into metacells and align them to rank-normalized tissue cells via linear assignment and regularized CCA.
2. **Seed once, then set RNA aside (Stage B):** transfer distance-weighted votes from the nearest atlas metacells and diffuse them over the tissue's expression and spatial neighbour graphs. The atlas is not used again.
3. **Self-train on protein alone (Stage C):** train a neural network across six rounds directly on the tissue's antibody intensities and return the averaged class probabilities.

Every tissue cell gets an atlas class and a confidence score; there is no "unknown" class.

## Install

```bash
pip install git+https://github.com/tamelenak/agate.git@v1.0.0
# or from a local checkout:
# pip install -e .
```

Requires Python >=3.11. Once published on PyPI, `pip install agate-sc` will also be available. With `device="auto"` (default), AGATE uses a CUDA GPU when available and falls back to CPU.

## Quick start

```python
import anndata as ad
import agate_sc

tissue = ad.read_h5ad("tissue.h5ad")
atlas = ad.read_h5ad("atlas.h5ad")

result = agate_sc.annotate(tissue, atlas, atlas_labels="cell_type")
print(result)  # linked/unlinked antibodies, class counts, warnings
result.write(tissue)  # adds obs/obsm/uns outputs below
```

To override the built-in bridge, pass `bridge="panel.csv"` (columns `antibody,gene`) or a `dict` (`>=5` linked antibodies, e.g. `{"CD3": ["CD3D", "CD3E", "CD3G"], "Ki-67": "MKI67", ...}`; see [Preparing your data](docs/preparing.md)).

From the command line:

```bash
agate annotate tissue.h5ad atlas.h5ad --labels cell_type --out out.h5ad
agate --version
```

## Inputs and outputs

| Object / key | Requirement / content |
|---|---|
| `tissue` (`AnnData`) | Raw or background-subtracted intensities in `.X` (finite; negatives treated as `0`), antibody names in `.var_names`, optional 2D coordinates in `.obsm["spatial"]` (`spatial_key=None` disables spatial graph). |
| `atlas` (`AnnData`) | Raw non-negative counts in `.X` (finite; `>100,000` labelled cells subsampled with `seed`), gene symbols in `.var_names`, cell-type labels in `.obs[atlas_labels]` (`>=2` classes). |
| `bridge` | `None` (built-in human `bridge.csv` + `bridge_imaging.csv`), `dict`, or CSV path (`antibody,gene`); requires `>=5` linked antibodies. |
| `obs["agate_label"]` | Predicted atlas class (`pd.Categorical`, preserving all atlas categories). |
| `obs["agate_confidence"]` | Per-cell maximum class probability. |
| `obsm["agate_proba"]` | Full `cells x classes` probability `DataFrame`. |
| `uns["agate_report"]` | JSON string of `result.report` (links, unlinked antibodies, warnings, run metadata). |
| `result.shared_space` | Stage A alignment `AnnData` (`.X`, `obs["dataset"]`, `obs["atlas_class"]`). |

## Documentation, tutorials, and benchmarks

- **[Preparing your data](docs/preparing.md)** and **[API reference](docs/api.md):** input formatting, custom bridges, `expected_expression()`, `Result`, and CLI options.
- **Tutorials:** [Tonsil CODEX](docs/notebooks/tonsil.ipynb) and [Small intestine CODEX](docs/notebooks/intestine.ipynb).
- **[Benchmarks (`benchmarks/`)](benchmarks/):** frozen antibody-to-gene bridge tables, class label maps, provenance metadata, and evaluation runner for all 16 public pairs in the paper.
- **[Limitations](docs/limitations.md):** when AGATE works well and where it fails (atlas missing tissue types, classes defined by absent markers with RNA dropout, z-scored inputs, tumour-dominated tissues where self-training drifts, and no "unknown" class).

## Citation and licence

Code is [MIT-licensed](LICENSE); `src/agate_sc/data/bridge.csv` is CC BY 4.0 and `bridge_imaging.csv` is MIT. Cite [`CITATION.cff`](CITATION.cff) or:

```bibtex
@inproceedings{kunzle2026agate,
  title     = {Zero-Annotation Cell Typing for Spatial Proteomics in the Weak-Linkage Regime},
  author    = {K{\"u}nzle, Tamara and Ovsjanikov, Maks and Alentorn, Agusti},
  booktitle = {NeurIPS 2026 Workshop on ML for Spatially Resolved High-Dimensional Biology (ML4SpatialBio)},
  year      = {2026},
  note      = {Software v1.0.0: \url{https://github.com/tamelenak/agate}; bioRxiv v1 preprint DOI pending}
}
```
