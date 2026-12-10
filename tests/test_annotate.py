"""Everything goes through `annotate()` (and the command line that wraps it)."""

import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from conftest import CLASSES, PANEL, make_pair
from scipy import sparse

import agate_sc
from agate_sc import InputError, annotate


def test_synthetic_end_to_end(result):
    tissue, res = result
    assert list(res.probabilities.columns) == CLASSES
    assert res.probabilities.index.equals(tissue.obs_names)
    np.testing.assert_allclose(res.probabilities.sum(axis=1), 1, atol=1e-5)
    assert (res.confidence == res.probabilities.max(axis=1)).all()
    accuracy = (res.labels.astype(str).to_numpy() == tissue.obs["truth"].to_numpy()).mean()
    assert accuracy > 0.9, accuracy
    assert res.report["atlas_cells_used"] == 600 and res.report["atlas_cap"] is None
    out = res.write(tissue.copy())
    assert {"agate_label", "agate_confidence"} <= set(out.obs) and out.obsm["agate_proba"].shape == (1500, 3)


def test_builtin_bridge_and_name_rules(result):
    links, unlinked = result[1].report["links"], result[1].report["unlinked"]
    assert links["CD3.1"] == ["CD3D", "CD3E", "CD3G"]  # clone suffix stripped before the dot is removed
    assert links["CD31"] == ["PECAM1"]
    assert links["PD-1"] == ["PDCD1"]
    assert links["CD45RA"] == ["PTPRC"]
    assert links["HLA-DR"] == ["HLA-DRA"]
    assert links["Ki-67"] == ["MKI67"]  # from the hand-curated supplement
    assert set(unlinked) == {"Histone H3"}


def test_supplement_never_overrides_the_built_table():
    from agate_sc.bridge import DEFAULT_TABLE, load_table, norm_name

    built, table = load_table(DEFAULT_TABLE), load_table(None)
    assert all(table[k] == v for k, v in built.items())
    assert table["KI67"] == ["MKI67"] and table["CYTOKERATIN"] == ["KRT5", "KRT8", "KRT18", "KRT19"]
    assert norm_name("Collagen IV") in table and len(table) > len(built)


def test_user_bridge_names(pair):
    tissue, atlas = pair
    bridge = {
        "CD3": ["CD3D", "CD3E", "CD3G"],
        "CD31": "PECAM1",
        "Ki67": "MKI67",
        "PD1": "PDCD1",
        "CD45": ["PTPRC", "PTPRCAP"],
        "CD45RA": "PTPRC",
        "CD19": "CD19",
        "CD14": "CD14",
    }
    links = annotate(tissue, atlas, bridge=bridge).report["links"]
    assert links["CD3.1"] == ["CD3D", "CD3E", "CD3G"] and links["CD31"] == ["PECAM1"]
    assert links["Ki-67"] == ["MKI67"] and links["PD-1"] == ["PDCD1"]
    assert links["CD45RA"] == ["PTPRC"]  # its own entry, not CD45's


def test_same_seed_same_labels_and_cli(result, tmp_path):
    tissue, res = result
    _, atlas = make_pair()
    tissue.write_h5ad(tmp_path / "t.h5ad")
    atlas.write_h5ad(tmp_path / "a.h5ad")
    code = agate_sc.api.main(
        ["annotate", str(tmp_path / "t.h5ad"), str(tmp_path / "a.h5ad"), "--out", str(tmp_path / "o.h5ad")]
    )
    assert code == 0
    out = ad.read_h5ad(tmp_path / "o.h5ad")
    assert (out.obs["agate_label"].astype(str).to_numpy() == res.labels.astype(str).to_numpy()).all()
    np.testing.assert_array_equal(out.obsm["agate_proba"].to_numpy(), res.probabilities.to_numpy())


def _refused(match, tissue, atlas, **kw):
    with pytest.raises(InputError, match=match):
        annotate(tissue, atlas, **kw)


def test_refuses_missing_values(pair):
    tissue, atlas = pair
    tissue.X[3, list(PANEL).index("CD19")] = np.nan
    _refused(r"missing or infinite values.*CD19", tissue, atlas)


@pytest.mark.parametrize("shift", [0.0, -0.3])  # -0.3: z-scored over a whole study, one region kept (not centred)
def test_zscored_runs_with_warning(pair, shift):
    tissue, atlas = pair
    tissue.X = (tissue.X - tissue.X.mean(0)) / tissue.X.std(0) + shift
    res = annotate(tissue, atlas, seed=0, device="cpu", n_threads=4)
    assert any("z-scored or rank-normalized" in w for w in res.report["warnings"])


def test_refuses_too_few_links(pair):
    _refused("needs at least 5", *pair, bridge={"CD19": "CD19", "CD14": "CD14"})


def test_refuses_missing_label_column(pair):
    _refused("no column 'celltype'", *pair, atlas_labels="celltype")


def test_refuses_missing_spatial_key(pair):
    _refused("no 'xy'", *pair, spatial_key="xy")


def test_refuses_normalized_atlas(pair):
    tissue, atlas = pair
    atlas.X = atlas.X.toarray() - 1.0
    _refused("raw counts", tissue, atlas)


def test_refuses_conflicting_bridge_names(pair):
    _refused("same antibody after name normalization", *pair, bridge={"CD3": "CD3E", "cd-3": "CD3D"})


def test_atlas_cap_is_seeded_and_reported(pair, monkeypatch):
    monkeypatch.setattr(agate_sc.inputs, "MAX_ATLAS", 450)
    tissue, atlas = pair
    res = annotate(tissue, atlas)
    assert res.report["atlas_cells_used"] == 450
    assert res.report["atlas_cap"] == "450 of 600 labelled atlas cells drawn uniformly at random (seed 0)"


def test_shared_space(result):
    tissue, res = result
    space = res.shared_space
    assert (space.obs["dataset"] == "tissue").sum() == tissue.n_obs
    assert space.obs_names[: tissue.n_obs].equals(tissue.obs_names)
    atlas_rows = space.obs["dataset"] == "atlas"
    assert atlas_rows.sum() > 0 and space.obs.loc[atlas_rows, "atlas_class"].notna().all()
    assert set(space.obs.loc[atlas_rows, "atlas_class"]) <= set(CLASSES)


def test_expected_expression_is_class_means(pair):
    _, atlas = pair
    genes = list(map(str, atlas.var_names[:4]))
    onehot = pd.DataFrame(np.eye(len(CLASSES)), index=[f"c{i}" for i in range(len(CLASSES))], columns=CLASSES)
    res = agate_sc.Result(probabilities=onehot, report={"atlas_labels": "cell_type"})
    E = agate_sc.expected_expression(res, atlas, genes)
    X = np.asarray(atlas.X.toarray() if hasattr(atlas.X, "toarray") else atlas.X, dtype=np.float64)
    L = np.log1p(X / X.sum(1, keepdims=True) * 1e4)[:, :4]
    lab = atlas.obs["cell_type"].astype(str).to_numpy()
    for i, c in enumerate(CLASSES):
        np.testing.assert_allclose(E.iloc[i].to_numpy(), L[lab == c].mean(0), rtol=1e-6)
    with pytest.raises(InputError, match="NOT_A_GENE"):
        agate_sc.expected_expression(res, atlas, ["NOT_A_GENE"])


def test_n_threads_caps_pools_loaded_by_the_atlas_step():
    """n_threads reaches the thread pools scanpy loads later; a fresh interpreter, so no earlier test loaded them."""
    import subprocess
    import sys

    code = """
import numpy as np, numba
from scipy import sparse
from threadpoolctl import threadpool_info
from agate_sc import api, start
with api._threads(2):
    start._variable_genes(sparse.csr_matrix(np.random.default_rng(0).poisson(1.0, (200, 50)).astype(np.float32)), [0])
    print(max(p["num_threads"] for p in threadpool_info()), numba.get_num_threads())
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert [int(v) for v in out[-2:]] == [2, 2], out


def test_spatial_key_none_python_and_cli(tmp_path):
    tissue, atlas = make_pair(n_tissue=90, n_atlas=90, n_filler=40)
    del tissue.obsm["spatial"]
    res = annotate(tissue, atlas, spatial_key=None, device="cpu", n_threads=4)
    assert res.report["spatial_key"] is None
    assert res.probabilities.shape == (90, 3)
    assert (res.labels.astype(str).to_numpy() == tissue.obs["truth"].to_numpy()).mean() > 0.85

    t_path, a_path, out_path = tmp_path / "t.h5ad", tmp_path / "a.h5ad", tmp_path / "out.h5ad"
    tissue.write_h5ad(t_path)
    atlas.write_h5ad(a_path)
    code = agate_sc.api.main(
        [
            "annotate",
            str(t_path),
            str(a_path),
            "--spatial-key",
            "none",
            "--device",
            "cpu",
            "--threads",
            "4",
            "--out",
            str(out_path),
        ]
    )
    assert code == 0
    out = ad.read_h5ad(out_path)
    assert json.loads(out.uns["agate_report"])["spatial_key"] is None
    np.testing.assert_array_equal(out.obsm["agate_proba"].to_numpy(), res.probabilities.to_numpy())


def test_csv_bridge_comments_and_validation(tmp_path):
    csv_path = tmp_path / "bridge.csv"
    csv_path.write_text(
        "# custom panel bridge\n"
        "antibody,gene\n"
        "CD3,CD3D\n"
        "CD3,CD3E\n"
        "CD3,CD3G\n"
        "CD31,PECAM1\n"
        "CD4,CD4\n"
        "CD8,CD8A\n"
        "CD19,CD19\n"
        "CD14,CD14\n"
        "   ,CD68\n"
        "CD20,   \n"
    )
    table = agate_sc.bridge.load_table(csv_path)
    assert "" not in table and "CD68" not in table and "CD20" not in table
    assert table["CD3"] == ["CD3D", "CD3E", "CD3G"]

    tissue, atlas = make_pair(n_tissue=60, n_atlas=60, n_filler=30)
    res = annotate(tissue, atlas, bridge=csv_path, device="cpu", n_threads=4)
    assert res.report["links"]["CD3.1"] == ["CD3D", "CD3E", "CD3G"]
    assert "CD68" in res.report["unlinked"]

    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("marker,gene\nCD19,CD19\n")
    with pytest.raises(InputError, match="needs columns 'antibody' and 'gene'"):
        agate_sc.bridge.load_table(bad_cols)

    assert agate_sc.bridge.load_table({"   ": "CD3D"}) == {}
    _refused("needs at least 5", tissue, atlas, bridge={"   ": "CD3D"}, device="cpu")

    with pytest.raises(InputError, match="bridge must be None, a CSV path, or a dict"):
        agate_sc.bridge.load_table(123)
    for bad_val in (123, b"CD3D"):
        with pytest.raises(InputError, match="must be a gene string or iterable"):
            agate_sc.bridge.load_table({"CD3": bad_val})
    with pytest.raises(FileNotFoundError):
        agate_sc.bridge.load_table(tmp_path / "missing.csv")


def test_cli_version_flags_and_error_exit_codes(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        agate_sc.api.main(["--version"])
    assert exc.value.code == 0
    assert f"agate {agate_sc.__version__}" in capsys.readouterr().out

    cand = Path(sys.executable).with_name("agate")
    agate_exe = str(cand) if cand.exists() else shutil.which("agate")
    if agate_exe is not None:
        proc = subprocess.run([agate_exe, "--version"], check=True, capture_output=True, text=True)
        assert proc.stdout.strip() == f"agate {agate_sc.__version__}"

    tissue, atlas = make_pair(n_tissue=60, n_atlas=60, n_filler=30)
    atlas.obs["lineage"] = atlas.obs.pop("cell_type")
    tissue.obsm["xy"] = tissue.obsm.pop("spatial")
    t_path, a_path, out_path = tmp_path / "t.h5ad", tmp_path / "a.h5ad", tmp_path / "out.h5ad"
    b_path = tmp_path / "bridge.csv"
    b_path.write_text("antibody,gene\nCD3,CD3D\nCD31,PECAM1\nCD4,CD4\nCD8,CD8A\nCD19,CD19\nCD14,CD14\n")
    tissue.write_h5ad(t_path)
    atlas.write_h5ad(a_path)

    code = agate_sc.api.main(
        [
            "annotate",
            str(t_path),
            str(a_path),
            "--labels",
            "lineage",
            "--bridge",
            str(b_path),
            "--spatial-key",
            "xy",
            "--seed",
            "3",
            "--device",
            "cpu",
            "--threads",
            "1",
            "--out",
            str(out_path),
        ]
    )
    assert code == 0
    capsys.readouterr()
    report = json.loads(ad.read_h5ad(out_path).uns["agate_report"])
    assert report["seed"] == 3 and report["atlas_labels"] == "lineage" and report["spatial_key"] == "xy"

    for bad_args in (
        ["annotate", str(tmp_path / "missing.h5ad"), str(a_path), "--out", str(out_path)],
        ["annotate", str(t_path), str(a_path), "--bridge", str(tmp_path / "no.csv"), "--out", str(out_path)],
        ["annotate", str(t_path), str(a_path), "--labels", "nope", "--out", str(out_path)],
        ["annotate", str(t_path), str(a_path), "--labels", "lineage", "--threads", "0", "--out", str(out_path)],
    ):
        assert agate_sc.api.main(bad_args) == 2
        assert capsys.readouterr().err.startswith("agate: ")


def test_result_write_preserves_categories_and_checks_obs_names(tmp_path):
    tissue, _ = make_pair(n_tissue=20, n_atlas=20, n_filler=10)
    cols = ["B cell", "T cell", "atlas_only"]
    vals = np.tile([0.7, 0.3, 0.0], (tissue.n_obs, 1))
    probs = pd.DataFrame(vals, index=tissue.obs_names.copy(), columns=pd.Index(cols))
    report = {
        "classes": cols,
        "version": agate_sc.__version__,
        "tissue_cells": tissue.n_obs,
        "tissue_antibodies": tissue.n_vars,
        "atlas_cells_used": 20,
        "atlas_cap": None,
        "links": {},
        "unlinked": {},
        "link_genes_missing_from_atlas": {},
        "warnings": [],
    }
    res = agate_sc.Result(probabilities=probs, report=report)
    out = res.write(tissue.copy())
    assert isinstance(out.obs["agate_label"].dtype, pd.CategoricalDtype)
    assert list(out.obs["agate_label"].cat.categories) == cols
    np.testing.assert_allclose(out.obs["agate_confidence"].to_numpy(), probs.max(axis=1).to_numpy())
    assert out.obsm["agate_proba"].equals(probs)
    assert json.loads(out.uns["agate_report"]) == report

    h5 = tmp_path / "written.h5ad"
    out.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    assert isinstance(reloaded.obs["agate_label"].dtype, pd.CategoricalDtype)
    assert list(reloaded.obs["agate_label"].cat.categories) == cols
    assert reloaded.obsm["agate_proba"].equals(probs)
    assert json.loads(reloaded.uns["agate_report"]) == report

    bad = tissue.copy()
    bad.obs_names = [f"x{i}" for i in range(bad.n_obs)]
    with pytest.raises(ValueError, match="cell names differ"):
        res.write(bad)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("CD3.1", "CD3"),
        ("CD45.12", "CD45"),
        ("Ki-67", "KI67"),
        ("pan_cytokeratin", "PANCYTOKERATIN"),
        ("Collagen IV", "COLLAGENIV"),
        ("  pd-1 ", "PD1"),
        ("HLA.DR", "HLADR"),
        ("a.b.c", "ABC"),
        ("CD3.1.2", "CD31"),
    ],
)
def test_norm_name(raw, expected):
    assert agate_sc.norm_name(raw) == expected


def test_read_tissue_edge_cases():
    tissue, atlas = make_pair(n_tissue=40, n_atlas=40, n_filler=20)
    t_none = tissue.copy()
    t_none.X = None
    _refused("tissue.X is None", t_none, atlas)
    _refused("at least 1 cell and 1 antibody", tissue[:0, :].copy(), atlas)
    _refused("at least 1 cell and 1 antibody", tissue[:, :0].copy(), atlas)

    for bad_val in (np.inf, -np.inf):
        t_inf = tissue.copy()
        t_inf.X[0, 0] = bad_val
        _refused("missing or infinite values", t_inf, atlas)

    for bad_xy in (np.ones((tissue.n_obs, 1)), np.ones(tissue.n_obs), np.full((tissue.n_obs, 2), np.nan)):
        t_xy = tissue.copy()
        t_xy.obsm["spatial"] = bad_xy
        _refused("finite coordinates", t_xy, atlas)


def test_read_atlas_edge_cases():
    tissue, atlas = make_pair(n_tissue=60, n_atlas=60, n_filler=30)

    a_nan = atlas.copy()
    a_nan.obs["cell_type"] = a_nan.obs["cell_type"].astype(object)
    a_nan.obs.iloc[:5, a_nan.obs.columns.get_loc("cell_type")] = np.nan
    res_nan = annotate(tissue, a_nan, device="cpu", n_threads=4)
    assert res_nan.report["atlas_cells_used"] == 55
    assert any("were dropped" in w for w in res_nan.report["warnings"])

    a_frac = atlas.copy()
    a_frac.X = a_frac.X.toarray() + 0.5
    res_frac = annotate(tissue, a_frac, device="cpu", n_threads=4)
    assert any("not all whole numbers" in w for w in res_frac.report["warnings"])

    a_dup = ad.concat([atlas, atlas[:, ["CD19"]]], axis=1)
    a_dup.obs = atlas.obs.copy()
    res_dup = annotate(tissue, a_dup, device="cpu", n_threads=4)
    assert any("atlas gene names repeat; the first occurrence is used for linking" in w for w in res_dup.report["warnings"])
    five = {"CD19": ["CD19"], "CD4": ["CD4"], "CD14": ["CD14"], "CD68": ["CD68"], "CD31": ["PECAM1"]}
    links_dup = agate_sc.bridge.link(
        ["CD19", "CD4", "CD14", "CD68", "CD31"], ["CD19", "CD4", "CD14", "CD68", "PECAM1", "CD19"], five, {}
    )
    assert links_dup[0] == (0, [0])

    a_one = atlas.copy()
    a_one.obs["cell_type"] = "B cell"
    _refused("needs at least 2", tissue, a_one)
    a_all_nan = atlas.copy()
    a_all_nan.obs["cell_type"] = np.nan
    _refused("needs at least 2", tissue, a_all_nan)

    for bad_val in (np.inf, -np.inf, np.nan):
        a_dense = atlas.copy()
        a_dense.X = a_dense.X.toarray()
        a_dense.X[0, 0] = bad_val
        _refused("raw counts", tissue, a_dense)

        a_sp = atlas.copy()
        a_sp.X = sparse.csr_matrix(a_dense.X)
        _refused("raw counts", tissue, a_sp)

    a_none = atlas.copy()
    a_none.X = None
    _refused("atlas.X is None", tissue, a_none)
    _refused("at least 1 cell and 1 gene", tissue, atlas[:0, :].copy())
    _refused("at least 1 cell and 1 gene", tissue, atlas[:, :0].copy())

    a_lin = atlas.copy()
    a_lin.obs["lineage"] = a_lin.obs.pop("cell_type")
    res_lin = annotate(tissue, a_lin, atlas_labels="lineage", device="cpu", n_threads=4)
    assert res_lin.report["atlas_labels"] == "lineage"


def test_sparse_tissue_small_cell_counts_and_guards():
    tissue, atlas = make_pair(n_tissue=80, n_atlas=90, n_filler=40)
    res_dense = annotate(tissue, atlas, device="cpu", n_threads=4)
    t_sparse = tissue.copy()
    t_sparse.X = sparse.csr_matrix(t_sparse.X)
    res_sparse = annotate(t_sparse, atlas, device="cpu", n_threads=4)
    np.testing.assert_allclose(res_sparse.probabilities.to_numpy(), res_dense.probabilities.to_numpy(), atol=1e-6)

    tissue_s, atlas_s = make_pair(seed=1, n_tissue=12, n_atlas=25, n_filler=20)
    res_small = annotate(tissue_s, atlas_s, device="cpu", n_threads=4)
    assert res_small.probabilities.shape == (12, len(res_small.report["classes"]))
    np.testing.assert_allclose(res_small.probabilities.sum(axis=1), 1.0, atol=1e-5)

    assert agate_sc.start.smooth_vote(np.array([[0.8, 0.2]]), np.zeros((1, 4), np.float32), None).shape == (1, 2)
    empty = agate_sc.start.pairs(
        np.ones((4, 3), np.float32), np.ones((4, 3), np.float32), np.array([0, 0, 1, 1]), np.array([0.0, 0.0]), seed=0
    )
    assert empty.shape == (0, 2)


@pytest.mark.parametrize("bad_threads", [0, -1, True, False, 1.5])
def test_invalid_n_threads_raises_input_error(bad_threads):
    tissue, atlas = make_pair(n_tissue=30, n_atlas=30, n_filler=20)
    _refused("positive integer", tissue, atlas, n_threads=bad_threads)


def test_expected_expression_str_sparse_zero_totals_and_subset_atlas():
    _, atlas = make_pair(n_tissue=30, n_atlas=60, n_filler=20)
    onehot = pd.DataFrame(np.eye(len(CLASSES)), index=[f"c{i}" for i in range(len(CLASSES))], columns=CLASSES)
    res = agate_sc.Result(probabilities=onehot, report={"atlas_labels": "cell_type"})

    single = agate_sc.expected_expression(res, atlas, "CD19")
    seq = agate_sc.expected_expression(res, atlas, ("CD19",))
    assert list(single.columns) == ["CD19"]
    assert single.equals(seq)

    atlas_z = atlas.copy()
    X_z = atlas_z.X.toarray()
    X_z[0, :] = 0.0
    atlas_z.X = sparse.csr_matrix(X_z)
    ez = agate_sc.expected_expression(res, atlas_z, ["CD19", "CD14"])
    assert np.isfinite(ez.to_numpy()).all()

    sub = atlas[atlas.obs["cell_type"] != "myeloid"].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        esub = agate_sc.expected_expression(res, sub, ["CD19", "CD14"])
    assert np.allclose(esub.loc["c2"].to_numpy(), 0.0)

    a_none = atlas.copy()
    a_none.X = None
    with pytest.raises(InputError, match="atlas.X is None"):
        agate_sc.expected_expression(res, a_none, "CD19")
    a_nocol = atlas.copy()
    del a_nocol.obs["cell_type"]
    with pytest.raises(InputError, match="no column 'cell_type'"):
        agate_sc.expected_expression(res, a_nocol, "CD19")
