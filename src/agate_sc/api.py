"""`annotate()`, its `Result`, and the command line."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from . import bridge as _bridge
from . import inputs, learn, start


@dataclass
class Result:
    """What `annotate` returns.

    Attributes
    ----------
    probabilities
        Cells x atlas classes; each row sums to 1.
    report
        What was linked, dropped and warned about, and how the run was made.
    shared_space
        Stage A alignment space (AnnData): tissue cells followed by atlas metacells (~3 cells per class,
        averaged). Coordinates are in ``X``, with ``obs['dataset']`` (``'tissue'`` or ``'atlas'``) and
        ``obs['atlas_class']``. For a joint UMAP: ``sc.pp.neighbors(space, use_rep="X")`` then
        ``sc.tl.umap(space)``.
    """

    probabilities: pd.DataFrame
    report: dict
    shared_space: ad.AnnData | None = None

    @property
    def labels(self) -> pd.Series:
        """One atlas class per tissue cell: the most probable one."""
        P = self.probabilities
        codes = P.to_numpy().argmax(1)
        return pd.Series(pd.Categorical.from_codes(codes, P.columns), index=P.index, name="agate_label")

    @property
    def confidence(self) -> pd.Series:
        """The probability of each cell's label."""
        return self.probabilities.max(axis=1).rename("agate_confidence")

    def write(self, tissue):
        """Add the result to the tissue AnnData it was computed from.

        Adds ``obs['agate_label']``, ``obs['agate_confidence']``, ``obsm['agate_proba']`` (cells x classes)
        and ``uns['agate_report']`` (the report as JSON).
        """
        if not tissue.obs_names.equals(self.probabilities.index):
            raise ValueError("This result was computed for a different tissue (cell names differ).")
        tissue.obs["agate_label"] = self.labels
        tissue.obs["agate_confidence"] = self.confidence.to_numpy()
        tissue.obsm["agate_proba"] = self.probabilities
        tissue.uns["agate_report"] = json.dumps(self.report)
        return tissue

    def __str__(self):
        r = self.report
        lines = [
            f"AGATE {r['version']}: {r['tissue_cells']:,} tissue cells labelled with {len(r['classes'])} atlas classes",
            f"atlas cells used: {r['atlas_cells_used']:,}" + (f" ({r['atlas_cap']})" if r["atlas_cap"] else ""),
            f"linked antibodies ({len(r['links'])} of {r['tissue_antibodies']}):",
            *[f"  {m}: {', '.join(g)}" for m, g in r["links"].items()],
            f"unlinked antibodies ({len(r['unlinked'])}):",
            *[f"  {m}: {why}" for m, why in r["unlinked"].items()],
            *[
                f"note: {m} is linked without {', '.join(g)} (not in the atlas)"
                for m, g in r["link_genes_missing_from_atlas"].items()
                if m in r["links"]
            ],
            "labels: " + ", ".join(f"{c} {n:,}" for c, n in self.labels.value_counts().items()),
            *[f"warning: {w}" for w in r["warnings"]],
        ]
        return "\n".join(lines)


@contextmanager
def _threads(n):
    """Limit torch, numba, and BLAS/OpenMP thread pools to ``n`` (None leaves them unchanged)."""
    if n is None:
        yield
        return
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
        raise inputs.InputError(f"n_threads must be a positive integer or None (got {n!r}).")
    n = int(n)
    import numba
    import scanpy  # noqa: F401  import before threadpool_limits so its OpenMP/numba pools are capped
    from threadpoolctl import threadpool_limits

    old, old_numba = torch.get_num_threads(), numba.get_num_threads()
    torch.set_num_threads(n)
    numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
    try:
        with threadpool_limits(limits=n):
            yield
    finally:
        torch.set_num_threads(old)
        numba.set_num_threads(old_numba)


def _device(device):
    """Return a CUDA device if ``device == 'auto'`` and a GPU is available, else CPU."""
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _run(prep, raw, seed=0, device="cpu"):
    """Run Stages A-C on prepared inputs; return (probabilities, Stage A shared space)."""
    zloop = learn.tissue_space(raw)
    vote, space = start.first_vote(prep, seed, device)
    first = start.smooth_vote(vote, zloop, prep.XYq, device)
    return learn.learn(first, raw, zloop, prep.XYq, seed, device), space


def annotate(
    tissue,
    atlas,
    atlas_labels: str = "cell_type",
    bridge=None,
    spatial_key: str | None = "spatial",
    seed: int = 0,
    device: str = "auto",
    n_threads: int | None = None,
) -> Result:
    """Label every cell of a spatial-proteomics image from a labelled single-cell RNA atlas.

    Parameters
    ----------
    tissue
        AnnData, cells x antibodies, raw (or background-subtracted) intensities in ``.X``.
    atlas
        AnnData, cells x genes, raw counts in ``.X``, expert cell types in ``.obs[atlas_labels]``.
    atlas_labels
        The atlas column with the cell types. They become the classes, including types absent from the tissue.
    bridge
        Antibody -> gene table. None uses the built-in table; otherwise a dict ``{antibody: gene or [genes]}``
        or a CSV path with columns ``antibody,gene`` (one row per gene).
    spatial_key
        Key of the cell coordinates in ``tissue.obsm``; None runs without the spatial neighbour graph.
    seed
        Random seed. Same seed, machine and thread count give the same labels.
    device
        ``"auto"`` (use a CUDA GPU when available, else CPU), ``"cpu"``, or a torch device such as ``"cuda"``.
        Floating-point rounding can cause minor label differences between CPU and GPU.
    n_threads
        Cap on CPU threads for the run (None = library defaults).

    Returns
    -------
    `Result` with ``labels``, ``probabilities``, ``confidence``, ``report`` and ``write(tissue)``.

    Raises
    ------
    InputError
        Missing values in the tissue, a missing label
        column or spatial key, an atlas without raw counts, or fewer than 5 linked antibodies.
    """
    from . import __version__

    device = _device(device)
    report = {"version": __version__, "seed": seed, "device": device, "atlas_labels": atlas_labels, "warnings": []}
    X, xy, markers = inputs.read_tissue(tissue, spatial_key, report)
    counts, genes, yr, classes = inputs.read_atlas(atlas, atlas_labels, seed, report)
    report["bridge"] = "built-in table" if bridge is None else (str(bridge) if not isinstance(bridge, dict) else "dict")
    links = _bridge.link(markers, genes, _bridge.load_table(bridge), report)
    with _threads(n_threads):
        prep = start.prepare(X, xy, counts, yr, classes, links, device)
        P, (zq, zr, yg) = _run(prep, X, seed, device)
    proba = pd.DataFrame(P, index=tissue.obs_names.copy(), columns=pd.Index(classes))
    obs = pd.DataFrame(
        {
            "dataset": pd.Categorical(["tissue"] * len(zq) + ["atlas"] * len(zr)),
            "atlas_class": pd.Categorical([None] * len(zq) + [classes[i] for i in yg], categories=classes),
        },
        index=[*map(str, tissue.obs_names), *(f"atlas_group_{i}" for i in range(len(zr)))],
    )
    space = ad.AnnData(np.vstack([zq, zr]).astype(np.float32), obs=obs)
    return Result(probabilities=proba, report=report, shared_space=space)


def expected_expression(result, atlas, genes) -> pd.DataFrame:
    """Estimate per-cell RNA expression of ``genes`` from predicted class probabilities.

    Atlas counts are normalized to 10,000 per cell, ``log1p``-transformed, and averaged per atlas class;
    each tissue cell receives the probability-weighted average of those class means. This reflects
    predicted class composition, not within-class variation.

    Parameters
    ----------
    result
        What `annotate` returned for this atlas.
    atlas
        The atlas given to `annotate`.
    genes
        Gene name or sequence of gene names in ``atlas.var_names``.

    Returns
    -------
    Tissue cells x genes.
    """
    if atlas.X is None:
        raise inputs.InputError("atlas.X is None; store the raw counts in atlas.X.")
    label_col = result.report["atlas_labels"]
    if label_col not in atlas.obs:
        raise inputs.InputError(f"atlas.obs has no column '{label_col}'.")
    genes = [genes] if isinstance(genes, str) else list(genes)
    labels = atlas.obs[label_col].astype(str).to_numpy()
    classes = list(result.probabilities.columns)
    pos = {}
    for i, g in enumerate(map(str, atlas.var_names)):
        pos.setdefault(g, i)
    missing = [g for g in genes if g not in pos]
    if missing:
        raise inputs.InputError(f"Not in atlas.var_names: {missing}.")
    X = sparse.csr_matrix(atlas.X)
    totals = np.maximum(np.asarray(X.sum(axis=1, dtype=np.float64)).ravel(), 1)
    E = np.log1p(X[:, [pos[g] for g in genes]].toarray() / totals[:, None] * 1e4)
    means = np.stack(
        [E[labels == c].mean(0) if (labels == c).any() else np.zeros(len(genes), dtype=E.dtype) for c in classes]
    )
    return pd.DataFrame(result.probabilities.to_numpy() @ means, index=result.probabilities.index, columns=genes)


def main(argv=None):
    """``agate annotate tissue.h5ad atlas.h5ad --labels cell_type --out out.h5ad``."""
    from . import __version__

    p = argparse.ArgumentParser(prog="agate", description="Atlas-Guided Annotation of Tissue Expression")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("annotate", help="label every tissue cell from a labelled RNA atlas")
    a.add_argument("tissue", help="h5ad, cells x antibodies, raw intensities")
    a.add_argument("atlas", help="h5ad, cells x genes, raw counts")
    a.add_argument("--labels", default="cell_type", help="atlas.obs column with the cell types")
    a.add_argument("--out", required=True, help="output h5ad: the tissue with the labels added")
    a.add_argument("--bridge", help="CSV with columns antibody,gene (default: the built-in table)")
    a.add_argument(
        "--spatial-key", default="spatial", help="tissue.obsm key of the coordinates; 'none' = no spatial graph"
    )
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--device", default="auto")
    a.add_argument("--threads", type=int, help="cap on CPU threads")
    args = p.parse_args(argv)

    key = None if args.spatial_key.lower() == "none" else args.spatial_key
    try:
        tissue, atlas = ad.read_h5ad(args.tissue), ad.read_h5ad(args.atlas)
        res = annotate(
            tissue,
            atlas,
            atlas_labels=args.labels,
            bridge=args.bridge,
            spatial_key=key,
            seed=args.seed,
            device=args.device,
            n_threads=args.threads,
        )
        res.write(tissue).write_h5ad(args.out)
    except (inputs.InputError, FileNotFoundError) as e:
        print(f"agate: {e}", file=sys.stderr)
        return 2
    print(res)
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
