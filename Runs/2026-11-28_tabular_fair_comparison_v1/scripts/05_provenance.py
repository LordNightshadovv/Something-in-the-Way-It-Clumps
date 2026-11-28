#!/usr/bin/env python3
"""Stage 5 (Mac): provenance.json = SHA-256 of every file of this run and of every upstream input it read.

Re-run it after the real fits so that the new predictions and tables are hashed too.  The file does not list itself.
Run:  python -B scripts/05_provenance.py [--out provenance.json]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tfc_common as C

UPSTREAM = [   # (path under ROOT, why)
    ("Runs/2026-11-21_week9_maruccia/scripts/data.py", "frozen loader, imported unchanged"),
    ("Runs/2026-11-21_week9_maruccia/scripts/model.py", "frozen model code, imported unchanged"),
    ("Runs/2026-11-21_week9_maruccia/scripts/sweep_cell_d.py", "frozen grid, parsed (not imported)"),
    ("Runs/2026-11-21_week9_maruccia/cell_D_presence_v1/sweep.json", "frozen presence selection receipt"),
    ("Runs/2026-11-21_week9_maruccia/cell_D_sweep_v1/sweep.json", "frozen classification selection receipt"),
    ("Runs/2026-11-21_model_ready_assembly_v2/outputs/assembly_summary.json", "read (hash-checked) by the frozen loader"),
    ("Runs/2026-11-15_model_ready_assembly_v1/outputs/assembly_summary.json", "read (hash-checked) by the frozen loader"),
    ("Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/shared_sets/membership.csv", "shared cohort membership"),
    ("Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/pt10_inputs/membership.csv", "membership as copied to pt10"),
    ("Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/predictions/B__presence_shared_validation_predictions.csv", "image comparators"),
    ("Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/predictions/A__presence_shared_validation_predictions.csv", "image comparators"),
    ("Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/predictions/B__binary_class_shared_validation_predictions.csv", "image comparators"),
    ("Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/predictions/A__binary_class_shared_validation_predictions.csv", "image comparators"),
    ("Runs/2026-11-27_image_probe_v1/outputs/results_validation.csv", "probe's recorded validation scores"),
    ("Runs/2026-11-02_evo_stats_v1/outputs/cell_D_primary_clump_stats.csv", "N_classified / N_eligible_non_excess (read in chunks, filtered to train/validation ids)"),
]
UPSTREAM += [(f"Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/cat_preds/{v}__{t}__{f}.csv", "tie-flip audit (validation predictions)")
             for v in ("own", "shared_B", "shared_A") for t in ("presence", "binary_class") for f in ("random_forest", "lightgbm")]
UPSTREAM += [(f"Runs/2026-11-27_image_probe_v1/outputs/val_predictions_{s}_{t}.csv", "probe's own-training validation predictions")
             for s in ("A", "B") for t in ("presence", "binary_class")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=C.RUN / "provenance.json")
    a = ap.parse_args()
    run_files = {}
    for p in sorted(C.RUN.rglob("*")):
        if not p.is_file() or p == a.out or "__pycache__" in p.parts or p.name == ".DS_Store" or p.suffix == ".pyc":
            continue
        run_files[str(p.relative_to(C.RUN))] = C.sha256_file(p)
    upstream = {}
    for rel, why in UPSTREAM:
        p = C.ROOT / rel
        upstream[rel] = {"sha256": C.sha256_file(p), "why": why}
    # the week-9 sweep prediction files read by tfc_week9 (validation predictions only)
    for task, (directory, prefix) in __import__("tfc_week9").SWEEP_DIRS.items():
        for f, setting, seed, path in __import__("tfc_week9").sweep_files(task):
            upstream[str(path.relative_to(C.ROOT))] = {"sha256": C.sha256_file(path), "why": "week-9 sweep validation predictions"}
    assembly = {}
    for part in C.PARTITIONS:
        for kind in ("X", "y", "ids"):
            p = C.ASSEMBLY_V2 / f"{kind}_{part}_buffer_0arcmin.csv"
            assembly[str(p.relative_to(C.ROOT))] = {"sha256": C.sha256_file(p), "why": "read by the frozen loader (train / validation only)"}
        p = C.ROOT / "Runs/2026-11-15_spatial_datasets_v1/outputs" / f"{part}_buffer_0arcmin.csv"
        assembly[str(p.relative_to(C.ROOT))] = {"sha256": C.sha256_file(p), "why": "read by the frozen loader (train / validation only)"}
    upstream.update(assembly)
    out = {"run": "Runs/2026-11-28_tabular_fair_comparison_v1", "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
           "python": platform.python_version(), "frozen_scripts_expected_sha256": C.FROZEN_SHA256,
           "files": run_files, "upstream_inputs_read": upstream,
           "note": "provenance.json does not list itself; test partition files are not among the inputs"}
    C.write_json(a.out, out)
    print("wrote", a.out, len(run_files), "run files,", len(upstream), "upstream inputs")


if __name__ == "__main__":
    main()
