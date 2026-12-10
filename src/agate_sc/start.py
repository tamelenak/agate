"""Stages A and B: cross-modal alignment and initial label diffusion from the atlas.

Preparation (`prepare`), done once:
  - tissue: each antibody is rank-transformed to a standard normal within the tissue, removing
    panel scale; 30 principal components give each cell's 30 nearest neighbours
  - atlas: counts are normalized to 10,000 per cell and log1p-transformed; ~8,000 variable genes
    (plus every linked gene) give 30 principal components; each linked antibody takes the
    standardized mean of its genes

Stage A (alignment: `first_vote` via `condense`, `pairs`, `cca`):
  1. condense each atlas class into metacells of ~3 cells
  2. initialize on the linked block: atlas metacells directly, tissue cells averaged over 30
     nearest neighbours
  3. three cycles: match atlas metacells and tissue cells 1-to-1 in batches sampled to the
     estimated tissue class mix; fit regularized CCA on all features of both sides; re-embed

Stage B (initial labels and diffusion: `first_vote`, `smooth_vote`):
  4. each tissue cell takes a distance-weighted vote of its 15 nearest atlas metacells
  5. diffuse the votes over the tissue's 30 expression and 10 spatial neighbours, anchored to
     the initial votes
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm, rankdata
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ._graph import average, knn, l2n, vote, zc

SPATIAL_W = 0.2  # weight of the spatial graph against the expression graph


@dataclass
class Prepared:
    """Prepared arrays for cross-modal alignment and label transfer."""

    Qa: np.ndarray  # tissue panel, rank-transformed per antibody (cells x antibodies)
    lc: np.ndarray  # columns of Qa that link to atlas genes
    qidx: np.ndarray  # each tissue cell's 30 nearest neighbours in the panel's 30 components
    XYq: np.ndarray | None  # tissue coordinates; None = no spatial graph
    Rl: np.ndarray  # atlas linked block, one standardized column per linked antibody
    Zr: np.ndarray  # atlas 30 principal components
    yr: np.ndarray  # atlas class index per cell
    classes: list


def rank_norm(X):
    """Rank every column (ties share their average rank) and map the ranks to a standard normal."""
    X = np.asarray(X, dtype=np.float64)
    R = np.empty_like(X)
    for j in range(X.shape[1]):
        R[:, j] = norm.ppf((rankdata(X[:, j], method="average") - 0.5) / X.shape[0])
    return R.astype(np.float32)


def _variable_genes(counts, linked):
    """Positions of the ~8,000 most variable atlas genes (Seurat v3 rule on raw counts) plus every linked gene."""
    import anndata as ad
    import numba
    import scanpy as sc

    # Run scanpy's Numba HVG kernel single-threaded so its OpenMP runtime cannot collide with torch's libomp on macOS.
    old_threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        hv = sc.pp.highly_variable_genes(
            ad.AnnData(counts), flavor="seurat_v3", n_top_genes=min(8000, counts.shape[1] - 1), inplace=False
        )
    finally:
        numba.set_num_threads(old_threads)
    idx = np.where(np.asarray(hv["highly_variable"].values))[0]
    return np.union1d(idx, np.asarray(sorted(set(linked)), dtype=int))


def _lognorm(counts, totals, chunk=4096):
    """log1p(count / cell total * 10,000) for the given columns, in row blocks to bound memory.

    Column-major layout is preserved so that the randomized PCA that follows matches the published
    benchmark runs identically.
    """
    out = np.empty(counts.shape, np.float32, order="F")
    for s in range(0, counts.shape[0], chunk):
        x = counts[s : s + chunk].toarray().astype(np.float64)
        out[s : s + chunk] = np.log1p(x / np.clip(totals[s : s + chunk, None], 1e-9, None) * 1e4)
    return out


def prepare(X, xy, counts, yr, classes, links, device="cpu"):
    """Build `Prepared` from raw inputs.

    ``X``: tissue intensities (cells x antibodies); ``xy``: coordinates or None; ``counts``: atlas raw
    counts (CSR, cells x genes); ``yr``: atlas class indices; ``links``: (antibody column, [gene columns]).
    """
    lc = np.array([j for j, _ in links])
    lg = [g for _, g in links]
    hvg = _variable_genes(counts, [i for g in lg for i in g])
    # Totals over ALL genes (exact for integer counts), then only the needed columns are normalized:
    # the same values as normalizing the whole atlas and slicing, without a cells x genes dense matrix.
    totals = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    R = _lognorm(counts[:, hvg], totals)
    Zr = PCA(n_components=min(30, *R.shape), random_state=0).fit_transform(StandardScaler().fit_transform(R)).astype(
        np.float32
    )
    pos = {g: i for i, g in enumerate(hvg)}
    block = [R[:, [pos[i] for i in g]].mean(1) if len(g) > 1 else R[:, pos[g[0]]] for g in lg]
    Rl = StandardScaler().fit_transform(np.stack(block, 1)).astype(np.float32)
    Qa = rank_norm(X)
    Zq = PCA(n_components=min(30, *Qa.shape), random_state=0).fit_transform(Qa).astype(np.float32)
    qidx = knn(Zq, Zq, 30, device)[1]
    return Prepared(Qa=Qa, lc=lc, qidx=qidx, XYq=xy, Rl=Rl, Zr=Zr, yr=np.asarray(yr), classes=list(classes))


def condense(Rl, Zr, yr, seed):
    """Stage A, step 1: atlas metacells of ~3 cells of one class (k-means within each class), averaged."""
    groups = []
    for c in np.unique(yr):
        idx = np.nonzero(yr == c)[0]
        k = int(max(1, round(len(idx) / 3)))
        if k >= len(idx):
            groups += [np.array([i]) for i in idx]
            continue
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=min(4096, len(idx)), max_iter=200)
        lab = km.fit_predict(Zr[idx])
        groups += [idx[lab == j] for j in range(k) if (lab == j).any()]
    Rl_m = np.stack([Rl[g].mean(0) for g in groups]).astype(np.float32)
    Zr_m = np.stack([Zr[g].mean(0) for g in groups]).astype(np.float32)
    return Rl_m, Zr_m, np.array([yr[g[0]] for g in groups])


def cca(X, Y, k, reg=1e-3):
    """Closed-form canonical correlation analysis: SVD of the whitened cross-covariance."""
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    n = len(Xc)
    Sxx = Xc.T @ Xc / n + reg * np.eye(Xc.shape[1])
    Syy = Yc.T @ Yc / n + reg * np.eye(Yc.shape[1])
    Sxy = Xc.T @ Yc / n

    def invsqrt(S):
        w, V = np.linalg.eigh(S)
        return V @ np.diag(np.clip(w, 1e-10, None) ** -0.5) @ V.T

    Kx, Ky = invsqrt(Sxx), invsqrt(Syy)
    U, s, Vt = np.linalg.svd(Kx @ Sxy @ Ky, full_matrices=False)
    k = min(k, len(s))
    return (Kx @ U[:, :k]).astype(np.float32), (Ky @ Vt[:k].T).astype(np.float32)


def pairs(zr, zq, yr, mix, seed, batch=3000, max_pairs=8000, keep_frac=0.5):
    """Stage A, step 3: select the cheapest ``max_pairs`` (atlas, tissue) pairs.

    Exact one-to-one assignment (cosine cost) in random batches; the atlas side of each batch is drawn
    to the class shares ``mix``.
    """
    rng = np.random.default_rng(seed)
    b = int(min(batch, len(zr), len(zq)))
    n_batch = max(1, int(np.ceil(max_pairs / (b * keep_frac))))
    rng.permutation(len(zr))  # unused draw, kept so the random stream matches the published runs
    n = np.round(np.asarray(mix) * b).astype(int)
    found, costs = [], []
    for _ in range(n_batch):
        parts = [
            rng.choice(np.nonzero(yr == c)[0], n[c], replace=int((yr == c).sum()) < n[c])
            for c in range(len(n))
            if n[c] and (yr == c).any()
        ]
        if not parts:
            return np.empty((0, 2), dtype=int)
        ridx = np.concatenate(parts)
        qidx = rng.choice(len(zq), b, replace=False)
        cost = 1.0 - l2n(zr[ridx]) @ l2n(zq[qidx]).T
        r, c = linear_sum_assignment(cost)
        found.append(np.stack([ridx[r], qidx[c]], 1))
        costs.append(cost[r, c])
    return np.concatenate(found)[np.argsort(np.concatenate(costs))[:max_pairs]]


def first_vote(prep, seed, device="cpu"):
    """Stage A (steps 1-3) and Stage B vote (step 4): atlas vote (cells x classes) and shared space.

    The shared space holds (tissue coordinates, atlas metacell coordinates, atlas metacell classes).
    """
    Rl, Zr, yr = condense(prep.Rl, prep.Zr, prep.yr, seed)
    C = len(prep.classes)
    zr = zc(average(Rl, knn(Zr, Zr, 1, device)[1]))
    zq = zc(average(prep.Qa[:, prep.lc], prep.qidx))
    npc = min(30, prep.Qa.shape[1], Zr.shape[1])
    for it in range(3):
        if it == 0:
            mix = np.full(C, 1.0 / C)
        else:  # the class shares the current vote gives a sample of 20,000 tissue cells
            q = np.random.default_rng(seed + 100 + it).choice(len(zq), min(20000, len(zq)), replace=False)
            mix = np.bincount(vote(zr, yr, zq[q], C, device).argmax(1), minlength=C) / len(q)
        p = pairs(zr, zq, yr, mix, seed + it)
        if len(p) < 200:
            break
        ar, aq = cca(Zr[p[:, 0]], prep.Qa[p[:, 1]], npc)
        zr, zq = l2n(Zr @ ar), l2n(prep.Qa @ aq)
    return vote(zr, yr, zq, C, device), (zq, zr, yr)


def _weighted_neighbours(X, k, device, f64=False):
    """K neighbours of every row (itself excluded) with Gaussian weights, bandwidth = median distance."""
    dist, idx = knn(X, X, k + 1, device, f64=f64)
    if np.all(idx[:, 0] == np.arange(len(X))):
        dist, idx = dist[:, 1:], idx[:, 1:]
    else:
        dist, idx = dist[:, :k], idx[:, :k]
    sigma = float(np.median(dist)) or 1.0
    w = np.exp(-(dist**2) / (2 * sigma * sigma)).astype(np.float32)
    return idx.astype(np.int64), w / np.clip(w.sum(1, keepdims=True), 1e-8, None)


def smooth_vote(P0, zloop, xy, device="cpu", mu=0.5):
    """Stage B, step 5: diffuse the vote over the tissue's neighbours, anchored to the initial vote.

    Repeats P <- normalize(neighbour average of P + mu * P0) up to 50 times over 30 expression and 10
    spatial neighbours (weight 0.2). Cells whose vote is already confident (>= 0.9) or agrees with 90%
    of their neighbours keep it unchanged.
    """
    P0 = np.clip(np.asarray(P0, np.float32), 1e-8, None)
    P0 = P0 / P0.sum(1, keepdims=True)
    if len(P0) < 2:
        return P0.astype(np.float64)
    ne, we = _weighted_neighbours(zloop, 30, device)
    if xy is not None:
        ns, ws = _weighted_neighbours(xy, 10, device, f64=True)
        ne = np.concatenate([ne, ns], 1)
        we = np.concatenate([we * (1 - SPATIAL_W), ws * SPATIAL_W], 1)
        we = we / np.clip(we.sum(1, keepdims=True), 1e-8, None)
    pred0 = P0.argmax(1)
    freeze = (P0.max(1) >= 0.9) | ((pred0[ne] == pred0[:, None]).mean(1) >= 0.9)

    t0 = torch.as_tensor(P0, device=device)
    nb = torch.as_tensor(ne, device=device)
    wb = torch.as_tensor(we, device=device).unsqueeze(-1)
    fz = torch.as_tensor(freeze, device=device)
    P = t0.clone()
    for _ in range(50):
        Pn = torch.clamp((wb * P[nb]).sum(1) + mu * t0, min=1e-8)
        Pn = Pn / Pn.sum(1, keepdim=True)
        Pn[fz] = t0[fz]
        done = torch.max(torch.abs(Pn - P)) < 1e-6
        P = Pn
        if done:
            break
    return P.cpu().numpy().astype(np.float64)
