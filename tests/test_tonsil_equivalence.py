"""Slow regression test: verify AGATE reproduces reference predictions on the full tonsil benchmark.

Requires an external prepared tonsil cache and reference prediction file pointed to by environment
variables ``AGATE_TONSIL_CACHE`` and ``AGATE_TONSIL_PRED`` (and optionally ``AGATE_TONSIL_EXTRA_PYTHONPATH``
if unpickling legacy prepared objects). Skipped automatically when these paths are not provided.

Run with::

    AGATE_TONSIL_CACHE=/path/to/full_tonsil.pkl \\
    AGATE_TONSIL_PRED=/path/to/pred_tonsil_full_s0.npz \\
    pytest -m slow
"""

import os
import pickle
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from agate_sc import annotate, api, start

_CACHE_ENV = os.environ.get("AGATE_TONSIL_CACHE")
_PRED_ENV = os.environ.get("AGATE_TONSIL_PRED")
_EXTRA_PY = os.environ.get("AGATE_TONSIL_EXTRA_PYTHONPATH")

CACHE = Path(_CACHE_ENV) if _CACHE_ENV else None
PUBLISHED = Path(_PRED_ENV) if _PRED_ENV else None

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        CACHE is None or PUBLISHED is None or not (CACHE.exists() and PUBLISHED.exists()),
        reason="external tonsil benchmark cache not configured (set AGATE_TONSIL_CACHE and AGATE_TONSIL_PRED)",
    ),
]


@pytest.fixture(scope="module")
def cache():
    if _EXTRA_PY:
        sys.path.insert(0, _EXTRA_PY)
    with open(CACHE, "rb") as fh:
        d, ref = pickle.load(fh)
    return d, ref, np.load(PUBLISHED, allow_pickle=True)


def test_method_gives_identical_labels(cache):
    """On prepared benchmark inputs, every cell receives the reference label."""
    d, ref, pub = cache
    prep = start.Prepared(Qa=d.Qa, lc=d.lc, qidx=d.qidx, XYq=d.XYq, Rl=d.Rl, Zr=d.Zr, yr=d.yr, classes=d.classes)
    P, _ = api._run(prep, np.asarray(ref["Xq_raw"]), seed=0)
    assert (P.argmax(1) == pub["ours"]).all()
    np.testing.assert_allclose(P.max(1), pub["ours_conf"], atol=1e-6)


def test_annotate_from_anndata_matches(cache):
    """End-to-end from AnnData through annotate(): every cell receives the reference label."""
    d, ref, pub = cache
    tissue = ad.AnnData(
        np.asarray(ref["Xq_raw"]), var=pd.DataFrame(index=list(ref["markers"])), obsm={"spatial": d.XYq}
    )
    labels = np.asarray(d.classes, dtype=object)[d.yr]
    atlas = ad.AnnData(
        ref["R_raw"], obs=pd.DataFrame({"cell_type": labels}), var=pd.DataFrame(index=list(ref["genes"]))
    )
    res = annotate(tissue, atlas, bridge=ref["marker_genes"], seed=0)
    assert list(res.probabilities.columns) == list(d.classes)
    assert (res.probabilities.to_numpy().argmax(1) == pub["ours"]).all()
