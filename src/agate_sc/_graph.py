"""Nearest neighbours and the small array helpers every step shares.

All neighbour searches are exact brute force with torch, on the CPU or a GPU.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler


def knn(A, B, k, device="cpu", f64=False, chunk=4096):
    """For every row of ``B``, its ``k`` nearest rows of ``A``: ``(distances, indices)``.

    Coordinates need ``f64=True``: torch computes distances as |a|^2 + |b|^2 - 2ab, which in
    float32 loses all precision once coordinates reach the tens of thousands.
    """
    dt = torch.float64 if f64 else torch.float32
    At = torch.as_tensor(np.ascontiguousarray(A), dtype=dt, device=device)
    k = int(min(k, len(A)))
    dist, idx = [], []
    for s in range(0, len(B), chunk):
        Bt = torch.as_tensor(np.ascontiguousarray(B[s : s + chunk]), dtype=dt, device=device)
        d, i = torch.topk(torch.cdist(Bt, At), k, dim=1, largest=False, sorted=True)
        dist.append(d.cpu().numpy())
        idx.append(i.cpu().numpy())
    return np.concatenate(dist).astype(np.float32), np.concatenate(idx).astype(np.int64)


def vote(Zr, yr, Zq, n_classes, device, k=15):
    """Each row of ``Zq`` votes for the classes of its ``k`` nearest rows of ``Zr``, weighted by 1/distance."""
    dist, idx = knn(Zr, Zq, k, device)
    w = 1.0 / (dist + 1e-8)
    lab = yr[idx]
    P = np.zeros((len(Zq), n_classes), dtype=np.float64)
    for c in range(n_classes):
        P[:, c] = (w * (lab == c)).sum(1)
    return P / np.clip(P.sum(1, keepdims=True), 1e-12, None)


def average(F, idx):
    """Average the rows of ``F`` over each row's neighbours ``idx``."""
    return F[idx].mean(1).astype(np.float32)


def l2n(X):
    """Scale every row to unit length."""
    return (X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)).astype(np.float32)


def zc(A):
    """Standardize every column, then scale every row to unit length."""
    return l2n(StandardScaler().fit_transform(A).astype(np.float32))
