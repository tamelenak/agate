# Limitations

AGATE's initial labels come from the atlas; everything after that is learned from the tissue's own
antibody panel. Each limitation below follows from one of those two facts. The measurements are
from the v1.0.0 benchmark evaluation (see [`benchmarks/`](../benchmarks/)).

## The atlas must contain the tissue's cell types

Each tissue cell's first label is a vote of its 15 nearest atlas metacells. A cell type that is
rare in the atlas therefore rarely wins a vote, however clearly the panel marks it, and Stage C can
only refine classes it was given.

*Measured:* glioblastoma imaging mass cytometry labelled from a glioblastoma RNA atlas reached **27%
accuracy**. The atlas is a tumour atlas: neurons, astrocytes and endothelial cells make up 36% of
the tissue but 0.8% of the atlas (neurons alone: 9.7% of the tissue, 0.02% of the atlas). A classifier
trained on the same panel with expert labels reaches 88%, so the panel is not the problem; the atlas
is.

*What to do:* compare the atlas's class shares with what you expect in the tissue before running. Add
a reference covering the missing types if one exists.

## A class defined by an absent marker cannot be seeded

If a class is defined by a marker being *off*, the atlas must show that marker as off in exactly that
class. RNA often misses a gene that is actually expressed, so "no RNA" does not single the class out.

*Measured:* in blood mass cytometry labelled from a CITE-seq atlas, every class was found at 79–99%
recall except double-negative T cells (CD3+, no CD4, no CD8): **0 of 1,636** found. CD4 RNA is
detected in only 33% of the atlas's true CD4 T cells, so the atlas's "no CD4" cells are mostly
ordinary CD4 T cells. The first vote never proposes the class, and the network cannot create a class
it was never shown.

*What to do:* merge such a class into its parent before running, or label it afterwards with a gate
on the protein markers.

## Self-training can degrade on imbalanced tumour-dominated tissues

Stage C improves accuracy when the cells selected for training grow purer across rounds (e.g., from
.79 to .93 on tonsil). When a dominant class (70%+ of tissue) overlaps poorly with the atlas's
definition (for instance, tumour cells defined in snRNA by inferred copy-number variation rather
than antibody-measurable markers), selected training cells can grow less accurate across rounds and
push dominant-class cells into rare classes (observed on paediatric and IDH-mutant glioma CODEX).

*What to do:* inspect `result.report` class proportions against biological expectations and check
marker expression of rare predicted classes.

## Normalized-only data cost a little accuracy

Stage C trains on the tissue's raw intensity scale (`log1p` and `arcsinh`). Data shipped only as
per-marker z-scores or ranks have lost that scale. AGATE still runs them (values below 0 count as 0)
and records a warning in `result.report`. On z-scored copies of three benchmark pairs the cost
against raw intensities was, in accuracy / balanced accuracy points: tonsil −1.9 / −1.1,
breast −0.3 / +1.1, colorectal −2.4 / −2.1. Rescaled data that keep the order but not the scale
(for example values clipped to [0, 1] between percentiles) are accepted and work, but raw intensities
are preferable when available.

## Every cell gets an atlas class

There is no "unknown" class, and `result.confidence` does not replace one. Cells of a type missing
from the atlas are given the closest atlas class, mostly with high confidence: in the tutorials, 62%
(tonsil: vessels, stroma, epithelium) and 74% (intestine) of such cells still have confidence at
least 0.99. Confidence does separate right from wrong labels *among* the atlas's own types: keeping
cells at 0.99 or above retains roughly three quarters of them and raises agreement with expert labels
by about 8 points on both tutorials. If your tissue holds cell types your atlas lacks, use an atlas
that includes them.

## The bridge decides what the atlas can see

Only antibodies linked to atlas genes carry information from the atlas; the built-in table covers
CD antigens and common protein-named imaging targets (see [Preparing your data](preparing.md)), while
species-specific or specialized panels require a custom bridge CSV/dict. With fewer than 5 linked
antibodies AGATE stops. More accurate links improve Stage A/B; Stage C uses every antibody in the
panel regardless of whether it was linked.
