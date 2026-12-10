#!/usr/bin/env python
r"""Run or verify AGATE v1.0.0 benchmark configurations across the 16 public pairs.

Examples
--------
List all 16 benchmark pairs and provenance metadata::

    python benchmarks/run_benchmark.py list

Verify that all 16 bridge tables and label maps parse cleanly and match the manifest::

    python benchmarks/run_benchmark.py verify

Evaluate AGATE on a prepared AnnData pair using its exact v1.0.0 benchmark bridge table::

    python benchmarks/run_benchmark.py run \
        --pair tonsil \
        --tissue /path/to/tonsil_tissue.h5ad \
        --atlas /path/to/tonsil_atlas.h5ad \
        --atlas-labels cell_type \
        --truth-col author_label \
        --seeds 0 1 2 \
        --out tonsil_results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
MANIFEST = BENCH_DIR / "pairs_manifest.csv"


def load_manifest() -> list[dict[str, str]]:
    """Load the 16-pair benchmark manifest."""
    with open(MANIFEST, newline="") as fh:
        return list(csv.DictReader(fh))


def cmd_list(_args) -> int:
    """Print the 16 benchmark pairs, counts, and table provenance."""
    rows = load_manifest()
    header = f"{'pair_id':<16} {'split':<7} {'modality':<12} {'markers':>9} {'classes':>9}  {'label_map / bridge provenance'}"
    print(header)
    print("-" * len(header))
    for r in rows:
        mk = f"{r['markers_total']} ({r['markers_linked']})"
        cl = f"{r['classes_total']} ({r['classes_in_query']})"
        prov = f"{r['label_map_provenance']} / {r['bridge_provenance']}"
        print(f"{r['pair_id']:<16} {r['split']:<7} {r['modality']:<12} {mk:>9} {cl:>9}  {prov}")
    return 0


def cmd_verify(_args) -> int:
    """Verify all 16 bridge CSVs and label-map CSVs against pairs_manifest.csv."""
    from agate_sc.bridge import load_table

    rows = load_manifest()
    if len(rows) != 16:
        raise SystemExit(f"Expected 16 pairs in manifest, found {len(rows)}")

    for r in rows:
        pid = r["pair_id"]
        bpath = BENCH_DIR / r["bridge_file"]
        lpath = BENCH_DIR / r["label_map_file"]
        if not bpath.exists():
            raise SystemExit(f"Missing bridge file for {pid}: {bpath}")
        if not lpath.exists():
            raise SystemExit(f"Missing label map file for {pid}: {lpath}")

        table = load_table(bpath)
        expected_linked = int(r["markers_linked"])
        if len(table) != expected_linked:
            raise SystemExit(f"{pid}: expected {expected_linked} linked antibodies, got {len(table)}")

        ldf = pd.read_csv(lpath, comment="#", dtype=str).fillna("")
        ref_classes = set(ldf.loc[(ldf["side"] == "reference") & (ldf["status"].isin(["mapped", "atlas_only"])), "mapped_class"])
        qry_classes = set(ldf.loc[(ldf["side"] == "query") & (ldf["status"] == "mapped"), "mapped_class"])
        if len(ref_classes) != int(r["classes_total"]):
            raise SystemExit(f"{pid}: expected {r['classes_total']} reference classes, got {len(ref_classes)}")
        if len(qry_classes) != int(r["classes_in_query"]):
            raise SystemExit(f"{pid}: expected {r['classes_in_query']} query classes, got {len(qry_classes)}")

    print(f"Verified all {len(rows)} benchmark pairs: bridge tables and label maps match pairs_manifest.csv.")
    return 0


def cmd_run(args) -> int:
    """Run AGATE on a prepared AnnData pair using the benchmark bridge CSV and protocol."""
    import anndata as ad
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    import agate_sc

    by_id = {r["pair_id"]: r for r in load_manifest()}
    if args.pair not in by_id:
        raise SystemExit(f"Unknown pair '{args.pair}'. Choose from: {', '.join(by_id)}")
    meta = by_id[args.pair]
    bridge_path = BENCH_DIR / meta["bridge_file"]
    has_spatial = meta["has_spatial"].lower() == "true"
    spatial_key = None if (args.spatial_key and args.spatial_key.lower() == "none") else args.spatial_key
    if not has_spatial and args.spatial_key == "auto":
        spatial_key = None
    elif args.spatial_key == "auto":
        spatial_key = "spatial"

    tissue = ad.read_h5ad(args.tissue)
    atlas = ad.read_h5ad(args.atlas)

    runs = []
    for seed in args.seeds:
        res = agate_sc.annotate(
            tissue,
            atlas,
            atlas_labels=args.atlas_labels,
            bridge=bridge_path,
            spatial_key=spatial_key,
            seed=seed,
            device=args.device,
            n_threads=args.threads,
        )
        entry = {
            "seed": seed,
            "n_tissue": int(tissue.n_obs),
            "n_atlas_used": int(res.report["atlas_cells_used"]),
            "n_linked": len(res.report["links"]),
            "warnings": res.report["warnings"],
        }
        if args.truth_col:
            if args.truth_col not in tissue.obs:
                raise SystemExit(f"tissue.obs has no column '{args.truth_col}'")
            y_true = tissue.obs[args.truth_col].astype(str).to_numpy()
            y_pred = res.labels.astype(str).to_numpy()
            valid = tissue.obs[args.truth_col].notna().to_numpy() & (y_true != "")
            yt, yp = y_true[valid], y_pred[valid]
            entry["n_scored"] = int(valid.sum())
            entry["accuracy"] = float(accuracy_score(yt, yp))
            entry["balanced_accuracy"] = float(balanced_accuracy_score(yt, yp))
            entry["macro_f1"] = float(f1_score(yt, yp, average="macro", zero_division=0))
            print(
                f"[{args.pair} seed={seed}] acc={entry['accuracy']:.4f}  "
                f"bacc={entry['balanced_accuracy']:.4f}  macro_f1={entry['macro_f1']:.4f}  "
                f"(linked={entry['n_linked']})"
            )
        else:
            print(f"[{args.pair} seed={seed}] completed ({entry['n_tissue']:,} cells, linked={entry['n_linked']})")
        runs.append(entry)

    summary = {"pair_id": args.pair, "bridge": str(bridge_path), "spatial_key": spatial_key, "runs": runs}
    if args.truth_col and runs:
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            vals = [r[metric] for r in runs]
            summary[f"mean_{metric}"] = float(np.mean(vals))
            summary[f"std_{metric}"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        print(
            f"[{args.pair} mean over {len(runs)} seed(s)] "
            f"acc={summary['mean_accuracy']:.4f} +/- {summary['std_accuracy']:.4f}  "
            f"bacc={summary['mean_balanced_accuracy']:.4f} +/- {summary['std_balanced_accuracy']:.4f}"
        )

    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {args.out}")
    return 0


def main(argv=None) -> int:
    """CLI entry point for listing, verifying, and running benchmark evaluations."""
    p = argparse.ArgumentParser(description="AGATE v1.0.0 benchmark verification and evaluation runner")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list all 16 benchmark pairs and their provenance")
    sub.add_parser("verify", help="verify all 16 bridge tables and label maps against pairs_manifest.csv")
    r = sub.add_parser("run", help="run AGATE on a prepared tissue/atlas h5ad pair")
    r.add_argument("--pair", required=True, help="pair_id from pairs_manifest.csv (e.g. tonsil, basel, crc)")
    r.add_argument("--tissue", required=True, help="prepared tissue AnnData (.h5ad)")
    r.add_argument("--atlas", required=True, help="prepared reference atlas AnnData (.h5ad)")
    r.add_argument("--atlas-labels", default="cell_type", help="atlas.obs column holding mapped reference classes")
    r.add_argument("--truth-col", help="optional tissue.obs column holding mapped expert labels for scoring")
    r.add_argument("--spatial-key", default="auto", help="tissue.obsm spatial key ('auto' uses pair default, 'none' disables)")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="random seeds (default: 0 1 2)")
    r.add_argument("--device", default="auto", help="torch device: auto, cpu, or cuda")
    r.add_argument("--threads", type=int, help="optional CPU thread cap")
    r.add_argument("--out", help="optional output JSON path for run metrics")
    args = p.parse_args(argv)

    return {"list": cmd_list, "verify": cmd_verify, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
