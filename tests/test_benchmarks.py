"""Verify that all 16 v1.0.0 benchmark bridge tables and label maps are valid and match the manifest."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from conftest import make_pair

from agate_sc.bridge import load_table

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
MANIFEST = BENCH / "pairs_manifest.csv"

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="benchmarks/ directory not present in installed package")


def _manifest_rows():
    if not MANIFEST.exists():
        return []
    with open(MANIFEST, newline="") as fh:
        return list(csv.DictReader(fh))


def test_manifest_has_all_16_pairs():
    rows = _manifest_rows()
    assert len(rows) == 16
    assert sum(r["split"] == "main" for r in rows) == 3
    assert sum(r["split"] == "further" for r in rows) == 13


@pytest.mark.parametrize("row", _manifest_rows(), ids=lambda r: r["pair_id"])
def test_pair_bridge_and_label_map_are_valid(row):
    bpath = BENCH / row["bridge_file"]
    lpath = BENCH / row["label_map_file"]
    assert bpath.exists(), f"missing {bpath}"
    assert lpath.exists(), f"missing {lpath}"

    table = load_table(bpath)
    assert len(table) == int(row["markers_linked"])

    ldf = pd.read_csv(lpath, comment="#", dtype=str).fillna("")
    assert {"side", "original_label", "mapped_class", "status", "notes"} <= set(ldf.columns)
    ref_classes = set(
        ldf.loc[(ldf["side"] == "reference") & (ldf["status"].isin(["mapped", "atlas_only"])), "mapped_class"]
    )
    qry_classes = set(ldf.loc[(ldf["side"] == "query") & (ldf["status"] == "mapped"), "mapped_class"])
    assert len(ref_classes) == int(row["classes_total"])
    assert len(qry_classes) == int(row["classes_in_query"])
    assert qry_classes <= ref_classes


def test_run_benchmark_cli_list_verify_run(tmp_path):
    runner = str(BENCH / "run_benchmark.py")
    env = os.environ.copy()
    src_dir = str(ROOT / "src")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir

    listed = subprocess.run([sys.executable, runner, "list"], env=env, capture_output=True, text=True, check=True)
    for row in _manifest_rows():
        assert row["pair_id"] in listed.stdout

    verified = subprocess.run([sys.executable, runner, "verify"], env=env, capture_output=True, text=True, check=True)
    assert "Verified all 16 benchmark pairs" in verified.stdout

    tissue, atlas = make_pair(n_tissue=80, n_atlas=90, n_filler=40)
    t_path, a_path, out_json = tmp_path / "tissue.h5ad", tmp_path / "atlas.h5ad", tmp_path / "results.json"
    tissue.write_h5ad(t_path)
    atlas.write_h5ad(a_path)
    subprocess.run(
        [
            sys.executable,
            runner,
            "run",
            "--pair",
            "tonsil",
            "--tissue",
            str(t_path),
            "--atlas",
            str(a_path),
            "--truth-col",
            "truth",
            "--seeds",
            "0",
            "--device",
            "cpu",
            "--threads",
            "4",
            "--out",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(out_json.read_text())
    assert summary["pair_id"] == "tonsil"
    assert summary["spatial_key"] == "spatial"
    assert len(summary["runs"]) == 1
    run = summary["runs"][0]
    assert run["n_linked"] >= 5
    assert run["n_scored"] == 80
    assert 0.5 < run["accuracy"] <= 1.0
    assert 0.0 < run["balanced_accuracy"] <= 1.0
    assert 0.0 < run["macro_f1"] <= 1.0
    assert summary["mean_accuracy"] == pytest.approx(run["accuracy"])
    assert summary["mean_balanced_accuracy"] == pytest.approx(run["balanced_accuracy"])
    assert summary["mean_macro_f1"] == pytest.approx(run["macro_f1"])
    assert summary["std_accuracy"] == 0.0
    assert summary["std_balanced_accuracy"] == 0.0
    assert summary["std_macro_f1"] == 0.0
