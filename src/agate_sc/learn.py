"""Stage C: self-training on the tissue's own panel. The atlas is not used again.

Six rounds. In each round:
  1. take the most confident 30% of cells in each predicted class; classes with at least 20
     predicted cells are topped up to 500 cells by probability
  2. train a fresh network (`_net.Net`) on log1p(x) and arcsinh(x / 150) intensities and
     predict every cell
  3. smooth predictions over 30 expression and 10 spatial neighbours (weight 0.2), add half of
     the Stage B labels back, and renormalize to form the next teacher
The final output averages the unsmoothed network predictions over the last 3 rounds.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from ._graph import knn
from ._net import Net

ROUNDS, TOP, FLOOR, MIN_PRESENT, ANCHOR, LAST = 6, 0.3, 500, 20, 0.5, 3
SPATIAL_W = 0.2


def tissue_space(raw):
    """The tissue's own geometry for its neighbour graphs: arcsinh(intensity / 150), standardized, 30 components."""
    a = np.arcsinh(np.clip(np.asarray(raw), 0, None) / 150.0)
    a = (a - a.mean(0)) / np.clip(a.std(0), 1e-6, None)
    return PCA(n_components=min(30, *a.shape), random_state=0).fit_transform(a).astype(np.float32)


def select(P, C):
    """Training cells and their labels for one round (step 1)."""
    conf, lab = P.max(1), P.argmax(1)
    sel = np.zeros(len(lab), bool)
    for c in range(C):
        mc = lab == c
        n_arg = int(mc.sum())
        keep = mc & (conf >= np.quantile(conf[mc], 1.0 - TOP)) if n_arg >= MIN_PRESENT else mc.copy()
        q = 0 if n_arg < MIN_PRESENT else int(min(FLOOR, np.floor(P[:, c].sum())))
        if q > keep.sum():
            order = np.argsort(-P[:, c])
            extra = order[~keep[order]][: q - int(keep.sum())]
            keep[extra] = True
            lab[extra] = c
        sel |= keep
    if len(np.unique(lab[sel])) < 2:
        sel[:] = True
    return sel, lab


def features(raw):
    """What the network sees: log1p(x) and arcsinh(x / 150) of the raw intensities (negatives set to 0)."""
    x = np.clip(np.asarray(raw, dtype=np.float32), 0, None)
    return np.hstack([np.log1p(x), np.arcsinh(x / 150.0)])


def learn(start, raw, zloop, xy, seed=0, device="cpu"):
    """Stage C: run six self-training rounds from Stage B labels ``start``; return cells x classes probabilities."""
    C = start.shape[1]
    x = features(raw)
    nbr = knn(zloop, zloop, min(30, len(zloop)), device)[1]
    snbr = None if xy is None else knn(xy, xy, min(10, len(xy)), device, f64=True)[1]
    anchor = start / np.clip(start.sum(1, keepdims=True), 1e-12, None)
    teacher, out = start, []
    for _ in range(ROUNDS):
        sel, lab = select(teacher, C)
        net = Net(seed, device).fit(x[sel], lab[sel])
        p = np.zeros((len(x), C))
        p[:, net.classes_] = net.predict_proba(x)
        out.append(p)
        s = p[nbr].mean(1)
        if snbr is not None:
            s = (1 - SPATIAL_W) * s + SPATIAL_W * s[snbr].mean(1)
        s = s + ANCHOR * anchor
        teacher = s / np.clip(s.sum(1, keepdims=True), 1e-12, None)
    return np.mean(out[-LAST:], axis=0)
