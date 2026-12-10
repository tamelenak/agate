"""AnnData in, plain arrays out, with the intake checks.

Every check that fails raises `InputError` with a message that says what to change. AGATE never
imputes or guesses: missing values are refused, unlabelled atlas cells are dropped and reported.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

MAX_ATLAS = 100_000  # larger atlases are subsampled to this many cells, uniformly, with the run's seed


class InputError(ValueError):
    """The inputs cannot be used as given; the message says what to change."""


def _looks_standardized(X):
    """True if >50% of antibodies have >25% negative values (typical of z-scored or rank-normalized data).

    Checks the negative-value tail rather than column means, because study-wide z-scores need not be
    centred within a single region.
    """
    return ((X < 0).mean(0) > 0.25).mean() > 0.5


def read_tissue(tissue, spatial_key, report):
    """Raw intensities (cells x antibodies), coordinates (or None) and antibody names, after the checks."""
    if tissue.X is None:
        raise InputError("tissue.X is None; store the raw intensities in tissue.X.")
    if tissue.n_obs == 0 or tissue.n_vars == 0:
        raise InputError(f"tissue must have at least 1 cell and 1 antibody (got {tissue.n_obs} x {tissue.n_vars}).")
    X = tissue.X.toarray() if sparse.issparse(tissue.X) else np.asarray(tissue.X)
    if not np.issubdtype(X.dtype, np.floating):
        X = X.astype(np.float32)
    markers = [str(v) for v in tissue.var_names]
    bad = ~np.isfinite(X).all(0)
    if bad.any():
        counts = {m: int((~np.isfinite(X[:, j])).sum()) for j, m in enumerate(markers) if bad[j]}
        raise InputError(
            f"The tissue has missing or infinite values in {len(counts)} antibodies "
            f"(antibody: cells affected): {counts}. AGATE does not impute; drop these antibodies "
            "(e.g. tissue[:, [m not in bad for m in tissue.var_names]]) or the affected cells, then retry."
        )
    if _looks_standardized(X):
        report["warnings"].append(
            "Tissue intensities look z-scored or rank-normalized (many negative values); negatives are treated as "
            "0. Use raw or background-subtracted intensities when available for best accuracy."
        )
    neg = float((X < 0).mean())
    if neg > 0:
        report["warnings"].append(f"{neg:.2%} of tissue values are negative; they are treated as 0.")
    xy = None
    if spatial_key is not None:
        if spatial_key not in tissue.obsm:
            raise InputError(
                f"tissue.obsm has no '{spatial_key}' (it has: {list(tissue.obsm.keys()) or 'nothing'}). Store the "
                "cell coordinates (cells x 2) there, pass spatial_key=<their key>, or spatial_key=None to run "
                "without the spatial neighbour graph."
            )
        xy = np.asarray(tissue.obsm[spatial_key], dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] < 2 or len(xy) != len(X) or not np.isfinite(xy).all():
            raise InputError(
                f"tissue.obsm['{spatial_key}'] must be finite coordinates (cells x 2+), one row per cell."
            )
    report.update(tissue_cells=len(X), tissue_antibodies=len(markers), spatial_key=spatial_key)
    return X, xy, markers


def read_atlas(atlas, labels, seed, report):
    """Raw counts (CSR, cells x genes), gene names, class index per cell and the class names, after the checks."""
    if atlas.X is None:
        raise InputError("atlas.X is None; store the raw counts in atlas.X.")
    if atlas.n_obs == 0 or atlas.n_vars == 0:
        raise InputError(f"atlas must have at least 1 cell and 1 gene (got {atlas.n_obs} x {atlas.n_vars}).")
    if labels not in atlas.obs:
        raise InputError(
            f"atlas.obs has no column '{labels}'. Its columns are {list(atlas.obs.columns)}; pass "
            "atlas_labels=<the column holding the cell types>."
        )
    y = atlas.obs[labels]
    rows = np.flatnonzero(y.notna().to_numpy())
    if len(rows) < len(y):
        report["warnings"].append(f"{len(y) - len(rows)} atlas cells have no label in '{labels}' and were dropped.")
    report["atlas_cells_given"] = int(atlas.n_obs)
    report["atlas_cap"] = None
    if len(rows) > MAX_ATLAS:
        report["atlas_cap"] = (
            f"{MAX_ATLAS:,} of {len(rows):,} labelled atlas cells drawn uniformly at random (seed {seed})"
        )
        rows = np.sort(np.random.default_rng(seed).choice(rows, MAX_ATLAS, replace=False))
    X = atlas.X[rows] if len(rows) < atlas.n_obs else atlas.X
    counts = sparse.csr_matrix(X)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise InputError(
            "The atlas needs raw counts in atlas.X, but it has negative, missing, or infinite values "
            "(it looks normalized). If the counts are in a layer or in atlas.raw, put them in .X first."
        )
    if (counts.data != np.round(counts.data)).any():
        report["warnings"].append("Atlas values are not all whole numbers; AGATE expects raw counts in atlas.X.")
    names = y.to_numpy()[rows].astype(str)
    classes = sorted(set(names))
    if len(classes) < 2:
        raise InputError(f"The atlas column '{labels}' holds {len(classes)} class; AGATE needs at least 2.")
    index = {c: i for i, c in enumerate(classes)}
    genes = [str(g) for g in atlas.var_names]
    if len(set(genes)) < len(genes):
        report["warnings"].append(
            f"{len(genes) - len(set(genes))} atlas gene names repeat; the first occurrence is used for linking."
        )
    yr = np.array([index[c] for c in names])
    report["atlas_cells_used"] = int(len(rows))
    report["classes"] = {c: int((yr == i).sum()) for i, c in enumerate(classes)}
    return counts, genes, yr, classes
