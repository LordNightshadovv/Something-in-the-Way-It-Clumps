#!/usr/bin/env python3
"""Step 4: catalogue inputs (X, X_core, ids, cutouts, y, diagnostics) for the split ID sets of samples A, B and C,
at training buffers 0 / 1 / 5 arcmin, in the assembly v2 format and column order.

How
---
``catalogue_assembly.py`` runs the assembly v1 and v2 functions themselves (imported, see its docstring) on the new
partition ID lists from ``outputs/splits/{A,B,C}/``.  Labels are the v3.1 labels, applied by the v2 function
``revise_partition``.  Nothing is imputed, scaled or selected.

Validation of the code path
---------------------------
``--reproduce-v2`` first rebuilds assembly v2 from the November ID lists (``ids_*.csv`` and ``cutouts_*.csv`` of v2:
no label file) through the same path into a scratch directory and requires all 54 CSVs to have exactly the sha256
recorded in ``Runs/2026-11-21_model_ready_assembly_v2/outputs/assembly_summary.json``.  Test ``y`` / ``diagnostics`` are
compared by HASH ONLY (no test label file is opened for comparison).  The result is ``outputs/catalogue_inputs/
reproduction_of_v2.json``.

Restartable: each sample is built in ``<sample>.tmp`` and renamed; a sample whose directory and summary exist is skipped
(``--force`` rebuilds).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import pandas as pd

import cutouts_v2_lib as C
import catalogue_assembly as CA

O = C.O
ROOT = C.ROOT
V2_OUT = ROOT / "Runs/2026-11-21_model_ready_assembly_v2/outputs"
PREFIXES = ("X", "X_core", "ids", "cutouts", "y", "diagnostics")


def stems():
    return [f"{s}_buffer_{b}arcmin" for b in C.BUFFERS for s in C.PARTS]


def partitions_for_sample(S: str, out: Path) -> dict:
    """Partition tables (clump_id in parent-table order + cutout columns) from the split exports."""
    master = pd.read_csv(out / "splits" / "master_split_v2.csv", dtype={"clump_id": "string"})
    mi = master.set_index("clump_id")
    parts = {}
    for b in C.BUFFERS:
        for part in C.PARTS:
            f = pd.read_csv(out / "splits" / S / f"{part}_buffer_{b}arcmin.csv", dtype={"clump_id": "string"})
            sub = mi.loc[f.clump_id]
            t = pd.DataFrame({"clump_id": f.clump_id.astype(str).to_numpy(),
                              "cutout_file": f.cutout_file.to_numpy(),
                              "coverage_reason": [("" if r == "included" else r) for r in sub.reason_A.to_numpy()],
                              "all_five_band_coverage": sub.strict_coverage.astype(bool).to_numpy()})
            parts[f"{part}_buffer_{b}arcmin"] = t
    return parts


def reproduce_v2(vi, work: Path, log) -> dict:
    """Rebuild assembly v2 from its own ID and pointer files; compare the 54 CSV hashes with the recorded ones."""
    rec = json.loads((V2_OUT / "assembly_summary.json").read_text())["output_sha256"]
    parts = {}
    for stem in stems():
        ids = pd.read_csv(V2_OUT / f"ids_{stem}.csv", dtype=str, keep_default_na=False)
        cut = pd.read_csv(V2_OUT / f"cutouts_{stem}.csv", dtype=str, keep_default_na=False)
        assert ids.clump_id.tolist() == cut.clump_id.tolist()
        parts[stem] = cut
    stage = work / "repro_v2"
    if stage.exists():
        shutil.rmtree(stage)
    res = CA.assemble_sets(vi, parts, stage)
    got = {f"{p}_{stem}.csv": CA.sha256(stage / f"{p}_{stem}.csv") for stem in stems() for p in PREFIXES}
    same = {k: got[k] == rec.get(k) for k in got}
    out = {"n_files": len(got), "n_identical_to_v2_recorded_sha256": int(sum(same.values())),
           "all_identical": bool(all(same.values()) and set(got) == set(rec)),
           "differing_files": sorted(k for k, v in same.items() if not v),
           "test_y_and_diagnostics_compared_by_hash_only": True,
           "affected_in_partition_used_as_expected_delta": res["affected_in_partition"],
           "affected_counts_equal_v2_expected_deltas_2_6_5": bool(all(
               v == {"train": 2, "validation": 6, "test": 5}[k.split("_buffer_")[0]] for k, v in res["affected_in_partition"].items())),
           "v2_assembly_summary_sha256": CA.sha256(V2_OUT / "assembly_summary.json")}
    log(f"reproduction of v2: {out['n_identical_to_v2_recorded_sha256']}/{out['n_files']} files byte-identical")
    shutil.rmtree(stage)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs")
    ap.add_argument("--work-dir", type=Path, required=True, help="scratch directory for the v2 reproduction")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-reproduce", action="store_true")
    args = ap.parse_args()
    out = args.out_dir
    base = out / "catalogue_inputs"
    base.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out / "progress" / "build_catalogue_inputs.log", "a")
    log = lambda m: C.log_line(logf, m)  # noqa: E731
    t0 = time.time()
    log("loading and verifying assembly v1 inputs with the v1 functions (hashes, labels, Evo-Stats, parent order)")
    vi = CA.VerifiedInputs()
    log("inputs verified")
    if not args.skip_reproduce:
        rp = base / "reproduction_of_v2.json"
        if args.force or not rp.exists():
            res = reproduce_v2(vi, args.work_dir, log)
            C.atomic_write_json(rp, res)
            if not res["all_identical"]:
                raise SystemExit(f"reproduction of v2 differs: {res['differing_files'][:5]}")
        else:
            log("reproduction_of_v2.json exists; skipped")
    shas = C.policy_hashes()
    for S in C.SAMPLES:
        final = base / S
        if final.exists() and (final / "assembly_summary.json").exists() and not args.force:
            log(f"sample {S}: exists; skipped")
            continue
        stage = base / f"{S}.tmp"
        if stage.exists():
            shutil.rmtree(stage)
        parts = partitions_for_sample(S, out)
        res = CA.assemble_sets(vi, parts, stage)
        files = {f"{p}_{stem}.csv": CA.sha256(stage / f"{p}_{stem}.csv") for stem in stems() for p in PREFIXES}
        summary = {
            "sample": S, "n_files": len(files), "formats": "assembly v2 (v1 file set with v3.1 y and diagnostics)",
            "split_exports_sha256": {f"{part}_buffer_{b}arcmin.csv": CA.sha256(out / "splits" / S / f"{part}_buffer_{b}arcmin.csv")
                                     for b in C.BUFFERS for part in C.PARTS},
            "rows_by_partition": CA.redact_test(res["counts_v2"]),
            "v3_1_affected_clumps_in_partition": {k: v for k, v in res["affected_in_partition"].items()},
            "revised_label_input_sha256": res["revised_label_input_sha256"],
            "builder_sha256": {str(Path(p).relative_to(ROOT)): CA.sha256(Path(p)) for p in
                               (CA.A1_PATH, CA.A2_PATH, Path(CA.__file__), Path(__file__))},
            "policy_sha256": shas,
            "output_sha256": files,
            "test_label_policy": "y_test_* and diagnostics_test_* were written by the same code path; never printed, read back "
                                 "into an analysis or summarised (row counts only)",
        }
        C.atomic_write_json(stage / "assembly_summary.json", summary)
        if final.exists():
            shutil.rmtree(final)
        stage.replace(final)
        log(f"sample {S}: written; rows " + "; ".join(f"{k}={v['rows']}" for k, v in summary["rows_by_partition"].items() if "buffer_0" in k))
    log(f"done in {time.time() - t0:.0f} s")
    logf.close()


if __name__ == "__main__":
    main()
