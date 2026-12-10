"""Rebuild the tutorial files from the original public data.

    python scripts/make_tutorial_data.py RAW_DIR OUT_DIR

RAW_DIR holds the original files; missing ones are downloaded, except the intestine table, which Dryad
serves only to web browsers (the script says where to get it). Every original is checked against its
checksum. OUT_DIR receives the five files attached to the GitHub release `tutorial-data-v1`:
tonsil_tissue.h5ad, tonsil_atlas.h5ad, intestine_tissue.h5ad, intestine_atlas.h5ad, intestine_bridge.csv.

Tonsil
  tissue  Kennedy-Darling et al. 2021, figshare 13079291 (CC BY 4.0): tonsil 9338, the region
          x in [.45, .9), y in [.65, 1) of the authors' 0-1 coordinates, every cell; the HOECHST DNA stain
          is left out. Positions in pixels. obs: the authors' `author_cluster` and its `author_label`.
  atlas   King, Orban, Riches et al. 2021, Sci Immunol eabe6291 (CELLxGENE, CC BY 4.0): raw counts of the
          cells whose `author_cell_type` maps to a shared class (`cell_type`).
Intestine
  tissue  Hickey et al. 2023, Nature (Dryad doi:10.5061/dryad.pk0p2ngrf, CC0): region B006_Ileum, every
          cell; the authors' per-antibody z-scores; MUC6 (not measured in this region) left out.
  atlas   Elmentaite et al. 2021, Nature (CELLxGENE, CC BY 4.0): healthy adult and child mucosa (no
          mesenteric lymph node), the cells whose ontology `cell_type` maps to a shared class, drawn per class
          in proportion to 30,000 cells with at least 1,000 (or all) per class, seed 0: 34,038 cells.
  bridge  antibody -> gene table for this panel.

The shared classes and the bridge table were written by the AGATE authors before any result and are
frozen; they are the tables of the AGATE benchmark. Names that do not map are dropped, never guessed.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

SOURCES = {  # file: (download URL, hash type, hash)
    "Lymphoid_Data.csv": (
        "https://ndownloader.figshare.com/files/25029515",
        "md5",
        "042ccebda13835fdd28e6433bf9e0a8f",
    ),
    "king2021_tonsil.h5ad": (
        "https://datasets.cellxgene.cziscience.com/dcbec15c-73aa-4976-bea1-552dda21ecaa.h5ad",
        "sha256",
        "e71e89410be93d3a87fd7ffd4d3c4fc13a7b406df285f552e499df03830ca3c7",
    ),
    "gut_cell_atlas.h5ad": (
        "https://datasets.cellxgene.cziscience.com/c54fbb37-2a1f-451a-815b-3b1fc034b62e.h5ad",
        "sha256",
        "23aaf7376fe0d43cb67b68095aa4938080d75a95b769e399dea4444d1459af6c",
    ),
    "23_09_CODEX_HuBMAP_alldata_Dryad_merged.csv": (
        None,  # https://doi.org/10.5061/dryad.pk0p2ngrf, browser download only
        "sha256",
        "2e466b80980588c19585906a37547c91f227d2ff88b184f6f2f9015af8bab432",
    ),
}

TONSIL_CROP = (0.45, 0.9, 0.65, 1.0)  # x0, x1, y0, y1 in the authors' 0-1 coordinates
GUT_REGION, GUT_N, GUT_FLOOR = "B006_Ileum", 30_000, 1_000
GUT_MARKERS = list(range(1, 48)) + list(range(58, 64))  # antibody columns of the Dryad table, by position

TONSIL_TISSUE = {
    "B cells (CD19)": "B cell", "B cells (CD19/IgM)": "B cell", "B cells - (CD19/CD22/CD40)": "B cell",
    "Proliferating B cells (CD19/Ki67)": "B cell", "T-Helper cells (CD4)": "CD4 T",
    "Activated T-Helper cells (CD278/CD4)": "CD4 T", "T Follicular Helper cells": "CD4 T",
    "T-Killer cells (CD8)": "CD8 T", "NK cells": "NK", "Plasma cells (CD38)": "plasma cell",
    "Plasma cells (CD38/CD31)": "plasma cell", "DCs (CD123)": "pDC", "DCs (CD123 near tetraspanins)": "pDC",
    "FDCs": "FDC", "Macrophages": "macrophage", "Macrophages near ECM": "macrophage",
}  # fmt: skip
TONSIL_ATLAS = {
    **dict.fromkeys(["Naive", "Activated", "preGC", "GC", "DZ GC", "LZ GC", "FCRL2/3high GC", "MBC", "MBC FCRL4+"],
                    "B cell"),
    **dict.fromkeys(["CD4+", "CD4+ NCM", "TfH", "TfR", "Treg"], "CD4 T"),
    **dict.fromkeys(["CD8+ Cytotoxic", "CD8+ NCM"], "CD8 T"),
    "NK": "NK", "ILC": "ILC", "prePB": "plasma cell", "Plasmablast": "plasma cell", "pDC": "pDC", "cDC1": "cDC1",
    "FDC": "FDC", "MAC1": "macrophage", "MAC2": "macrophage", "MAC3": "macrophage",
}  # fmt: skip
GUT_TISSUE = {
    "Enterocyte": "enterocyte", "CD66+ Enterocyte": "enterocyte", "MUC1+ Enterocyte": "enterocyte",
    "CD57+ Enterocyte": "enterocyte", "Goblet": "goblet", "Paneth": "paneth", "TA": "TA/stem",
    "Cycling TA": "TA/stem", "Neuroendocrine": "neuroendocrine", "Plasma": "plasma", "B": "B", "CD8+ T": "CD8 T",
    "CD4+ T cell": "CD4 T", "NK": "NK", "M1 Macrophage": "macrophage", "M2 Macrophage": "macrophage", "DC": "DC",
    "Stroma": "stroma", "Smooth muscle": "smooth muscle", "Endothelial": "endothelial", "Lymphatic": "lymphatic",
    "Nerve": "nerve",
}  # fmt: skip
GUT_ATLAS = {
    "transit amplifying cell": "TA/stem", "stem cell": "TA/stem", "progenitor cell": "TA/stem",
    "enterocyte": "enterocyte", "colonocyte": "enterocyte", "intestine goblet cell": "goblet",
    "paneth cell": "paneth",
    **dict.fromkeys(["enteroendocrine cell", "type EC enteroendocrine cell", "type L enteroendocrine cell",
                     "type N enteroendocrine cell", "type D enteroendocrine cell", "type I enteroendocrine cell"],
                    "neuroendocrine"),
    **dict.fromkeys(["IgA plasma cell", "IgG plasma cell", "IgM plasma cell", "plasma cell"], "plasma"),
    **dict.fromkeys(["naive B cell", "memory B cell", "germinal center B cell", "B cell"], "B"),
    **dict.fromkeys(["activated CD8-positive, alpha-beta T cell", "CD8-positive, alpha-beta memory T cell",
                     "CD8-positive, alpha-beta T cell"], "CD8 T"),
    **dict.fromkeys(["CD4-positive, alpha-beta T cell", "activated CD4-positive, alpha-beta T cell",
                     "T follicular helper cell", "regulatory T cell", "T-helper 17 cell", "T-helper 1 cell"],
                    "CD4 T"),
    "natural killer cell": "NK", "macrophage": "macrophage", "M1 macrophage": "macrophage", "monocyte": "macrophage",
    "conventional dendritic cell": "DC", "plasmacytoid dendritic cell": "DC", "mast cell": "mast",
    "stromal cell": "stroma", "stromal cell of lamina propria of small intestine": "stroma",
    "reticular cell": "stroma", "pericyte": "smooth muscle", "enteric smooth muscle cell": "smooth muscle",
    "vein endothelial cell": "endothelial", "endothelial cell of artery": "endothelial",
    "capillary endothelial cell": "endothelial", "endothelial cell": "endothelial",
    "endothelial cell of lymphatic vessel": "lymphatic", "mesenchymal lymphangioblast": "lymphatic",
    "glial cell": "nerve",
}  # fmt: skip
GUT_BRIDGE = {
    "MUC2": ["MUC2"], "SOX9": ["SOX9"], "MUC1": ["MUC1"], "CD31": ["PECAM1"], "Synapto": ["SYP"],
    "CD49f": ["ITGA6"], "CD15": ["FUT4"], "CHGA": ["CHGA"], "CDX2": ["CDX2"], "ITLN1": ["ITLN1"], "CD4": ["CD4"],
    "CD127": ["IL7R"], "Vimentin": ["VIM"], "HLADR": ["HLA-DRA", "HLA-DRB1"], "CD8": ["CD8A"], "CD11c": ["ITGAX"],
    "CD44": ["CD44"], "CD16": ["FCGR3A"], "BCL2": ["BCL2"], "CD3": ["CD3D", "CD3E", "CD3G"], "CD123": ["IL3RA"],
    "CD38": ["CD38"], "CD90": ["THY1"], "aSMA": ["ACTA2"], "CD21": ["CR2"], "NKG2D": ["KLRK1"],
    "CD66": ["CEACAM1", "CEACAM5"], "CD57": ["B3GAT1"], "CD206": ["MRC1"], "CD68": ["CD68"], "CD34": ["CD34"],
    "aDef5": ["DEFA5"], "CD7": ["CD7"], "CD36": ["CD36"], "CD138": ["SDC1"], "CD45RO": ["PTPRC"],
    "Cytokeratin": ["KRT8", "KRT18", "KRT19"], "CD117": ["KIT"], "CD19": ["CD19"], "Podoplanin": ["PDPN"],
    "CD45": ["PTPRC"], "CD56": ["NCAM1"], "CD69": ["CD69"], "Ki67": ["MKI67"], "CD49a": ["ITGA1"],
    "CD163": ["CD163"], "CD161": ["KLRB1"], "OLFM4": ["OLFM4"], "FAP": ["FAP"], "CD25": ["IL2RA"],
    "CollIV": ["COL4A1", "COL4A2"], "CK7": ["KRT7"],
}  # fmt: skip


def original(raw, name):
    """Path of an original file, downloaded if missing, after its checksum is checked."""
    url, kind, digest = SOURCES[name]
    path = raw / name
    if not path.exists():
        if url is None:
            sys.exit(f"Download {name} from https://doi.org/10.5061/dryad.pk0p2ngrf in a browser and put it in {raw}.")
        print(f"downloading {name}")
        urllib.request.urlretrieve(url, path)
    h = hashlib.new(kind)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != digest:
        sys.exit(f"{path} is not the expected file ({kind} {h.hexdigest()}, expected {digest}).")
    return path


def write(a, path):
    """Write an AnnData compressed and say what was written."""
    a.write_h5ad(path, compression="gzip")
    print(f"{path}: {a.n_obs:,} x {a.n_vars:,}")


def tonsil(raw, out):
    """The tonsil tissue and atlas files."""
    d = pd.read_csv(original(raw, "Lymphoid_Data.csv"), low_memory=False)
    d = d[d["sample"].astype(str) == "tonsil9338"]
    x0, x1, y0, y1 = TONSIL_CROP
    d = d[(d.x >= x0) & (d.x < x1) & (d.y >= y0) & (d.y < y1)]
    mk = [c for c in d.columns if c.startswith(":Cyc") and "HOECHST" not in c]
    obs = pd.DataFrame(
        {
            "author_cluster": d["Cluster name"].astype(str).to_numpy(),
            "author_label": d["Cluster name"].map(TONSIL_TISSUE).to_numpy(),
        },
        index=[f"cell{i}" for i in d.index],
    )
    xy = np.c_[d.x * d.max_x, d.y * d.max_y].astype(np.float32)
    var = pd.DataFrame(index=[c.split(".")[-1] for c in mk])
    write(ad.AnnData(d[mk].to_numpy(np.float32), obs=obs, var=var, obsm={"spatial": xy}), out / "tonsil_tissue.h5ad")

    a = ad.read_h5ad(original(raw, "king2021_tonsil.h5ad"))
    names = a.obs["author_cell_type"].astype(str)
    keep = names.map(TONSIL_ATLAS).notna().to_numpy()
    obs = pd.DataFrame(
        {
            "author_cell_type": names.to_numpy()[keep],
            "cell_type": names.map(TONSIL_ATLAS).to_numpy()[keep],
            "donor": a.obs["donor_id"].astype(str).to_numpy()[keep],
        },
        index=a.obs_names[keep],
    )
    var = pd.DataFrame(index=a.raw.var["feature_name"].astype(str).to_numpy())
    atlas = ad.AnnData(sp.csr_matrix(a.raw.X[keep]).astype(np.float32), obs=obs, var=var)
    atlas.var_names_make_unique()
    write(atlas, out / "tonsil_atlas.h5ad")


def intestine(raw, out):
    """The intestine tissue, atlas and bridge files."""
    csv = original(raw, "23_09_CODEX_HuBMAP_alldata_Dryad_merged.csv")
    mk = [pd.read_csv(csv, nrows=0).columns[i] for i in GUT_MARKERS]
    cols = [*mk, "Xcorr", "Ycorr", "unique_region", "Cell Type"]
    d = pd.concat(c[c["unique_region"] == GUT_REGION] for c in pd.read_csv(csv, usecols=cols, chunksize=500_000))
    measured = [m for m in mk if d[m].notna().all()]
    obs = pd.DataFrame(
        {
            "author_cluster": d["Cell Type"].astype(str).to_numpy(),
            "author_label": d["Cell Type"].map(GUT_TISSUE).to_numpy(),
        },
        index=[f"cell{i}" for i in d.index],
    )
    xy = d[["Xcorr", "Ycorr"]].to_numpy(np.float32)
    var = pd.DataFrame(index=measured)
    write(ad.AnnData(d[measured].to_numpy(np.float32), obs=obs, var=var, obsm={"spatial": xy}),
          out / "intestine_tissue.h5ad")  # fmt: skip
    rows = [(m, g) for m in measured for g in GUT_BRIDGE[m]]
    pd.DataFrame(rows, columns=["antibody", "gene"]).to_csv(out / "intestine_bridge.csv", index=False)

    with h5py.File(original(raw, "gut_cell_atlas.h5ad"), "r") as f:

        def column(g):
            cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
            return cats[g["codes"][:]]

        diagnosis, tissue, ontology = column(f["obs/Diagnosis"]), column(f["obs/tissue"]), column(f["obs/cell_type"])
        author, donor, genes = (
            column(f["obs/author_cell_type"]),
            column(f["obs/donor_id"]),
            column(f["raw/var/feature_name"]),
        )
        names = np.array([x.decode() for x in f["obs"][f["obs"].attrs["_index"]][:]])
        y = pd.Series(ontology).map(GUT_ATLAS).to_numpy()
        healthy = np.isin(diagnosis, ["Healthy adult", "Pediatric healthy"]) & (tissue != "mesenteric lymph node")
        idx = np.flatnonzero(healthy & pd.notna(y))
        rng, frac, take = np.random.default_rng(0), GUT_N / len(idx), []
        for c in pd.unique(y[idx]):
            ci = idx[y[idx] == c]
            take.append(rng.choice(ci, min(len(ci), max(int(round(frac * len(ci))), GUT_FLOOR)), replace=False))
        idx = np.sort(np.concatenate(take))
        ptr, data, ind = f["raw/X/indptr"][:], f["raw/X/data"], f["raw/X/indices"]
        X = sp.vstack(
            [sp.csr_matrix((data[ptr[i] : ptr[i + 1]], ind[ptr[i] : ptr[i + 1]], [0, ptr[i + 1] - ptr[i]]),
                           shape=(1, len(genes))) for i in idx]
        ).astype(np.float32).tocsr()  # fmt: skip
    obs = pd.DataFrame(
        {
            "author_cell_type": author[idx],
            "ontology_cell_type": ontology[idx],
            "cell_type": y[idx],
            "donor": donor[idx],
        },
        index=names[idx],
    )
    atlas = ad.AnnData(X, obs=obs, var=pd.DataFrame(index=genes))
    atlas.var_names_make_unique()
    write(atlas, out / "intestine_atlas.h5ad")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tonsil(raw, out)
    intestine(raw, out)
