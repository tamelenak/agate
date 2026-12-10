import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import agate_sc

CLASSES = ["B cell", "T cell", "myeloid"]
# antibody -> (genes it encodes, mean log-intensity per class B/T/myeloid)
PANEL = {
    "CD3.1": (["CD3D", "CD3E", "CD3G"], [1, 4, 1]),  # clone 1 of CD3: must link to CD3, never to CD31
    "CD31": (["PECAM1"], [1, 1, 3]),
    "CD4": (["CD4"], [1, 3.5, 2.5]),
    "CD8": (["CD8A", "CD8B"], [1, 3, 1]),
    "CD19": (["CD19"], [4, 1, 1]),
    "CD20": (["MS4A1"], [4, 1, 1]),
    "CD14": (["CD14"], [1, 1, 4]),
    "CD68": (["CD68"], [1, 1, 3.5]),
    "HLA-DR": (["HLA-DRA"], [3.5, 1, 3.5]),
    "CD45RA": (["PTPRC"], [3, 3, 2]),
    "PD-1": (["PDCD1"], [1, 2.5, 1]),
    "Ki-67": (["MKI67"], [2, 1.5, 1]),  # only in the hand-curated supplement
    "Histone H3": ([], [3, 3, 3]),  # no gene at all
}


def make_pair(seed=0, n_tissue=1500, n_atlas=600, n_filler=200):
    """A small tissue / atlas pair with three classes and known tissue labels."""
    rng = np.random.default_rng(seed)
    genes = list(dict.fromkeys(g for gs, _ in PANEL.values() for g in gs)) + ["PTPRCAP"]
    genes += [f"GENE{i}" for i in range(n_filler)]
    ya = rng.integers(0, 3, n_atlas)
    rate = np.tile(rng.gamma(0.5, 1.0, len(genes)), (3, 1))
    for gs, prof in PANEL.values():
        for g in gs:
            rate[:, genes.index(g)] = np.exp(np.array(prof) - 1.5)
    module = rng.integers(0, 3, n_filler)  # filler genes: one module per class
    rate[module, len(genes) - n_filler + np.arange(n_filler)] *= 6
    counts = rng.poisson(rate[ya] * rng.uniform(0.5, 2.0, (n_atlas, 1)))
    atlas = ad.AnnData(
        sparse.csr_matrix(counts.astype(np.float32)),
        obs=pd.DataFrame({"cell_type": np.array(CLASSES)[ya]}, index=[f"a{i}" for i in range(n_atlas)]),
        var=pd.DataFrame(index=genes),
    )
    yt = rng.integers(0, 3, n_tissue)
    mean = np.array([prof for _, prof in PANEL.values()]).T  # classes x antibodies
    X = np.exp(mean[yt] + rng.normal(0, 0.6, (n_tissue, len(PANEL)))) * 20
    xy = np.column_stack([rng.uniform(0, 2000, n_tissue) + yt * 400, rng.uniform(0, 2000, n_tissue)])
    tissue = ad.AnnData(
        X.astype(np.float32),
        obs=pd.DataFrame({"truth": np.array(CLASSES)[yt]}, index=[f"t{i}" for i in range(n_tissue)]),
        var=pd.DataFrame(index=list(PANEL)),
        obsm={"spatial": xy},
    )
    return tissue, atlas


@pytest.fixture
def pair():
    """A fresh synthetic pair (tests may modify it)."""
    return make_pair()


@pytest.fixture(scope="session")
def result():
    """One run with the built-in bridge table, shared by the tests that only read it."""
    tissue, atlas = make_pair()
    return tissue, agate_sc.annotate(tissue, atlas)
