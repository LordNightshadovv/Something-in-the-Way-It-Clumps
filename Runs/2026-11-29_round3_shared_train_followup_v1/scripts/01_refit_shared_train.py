#!/usr/bin/env python3
"""A2: refit the primary image probes on the SHARED-TRAIN cohort (pt10, CPU; train and validation only).

Like-for-like with the catalogue models of round 3: the training rows of every (sample, task) are exactly the shared-train cohort of
``shared_membership_v3_2.csv`` (the tabular bundle's train rows), the validation rows the shared-validation cohort.  Everything else is the
FROZEN ``fit_probe_v2.py`` machinery of ``Runs/2026-11-28_image_probe_v2`` (imported by path, not reimplemented): the penalty grid
(lambda = 1e-7 ... 1e2, 19 values, plus lambda = 0 for the low-dimensional controls), standardisation with the TRAINING rows' statistics,
cold lbfgs / least-squares fits (``max_iter`` 1000, ``tol`` 1e-4), selection of the smallest validation main metric (ties to the stronger
penalty), mean-class clipping to [1, 2], and one allow_pickle-free npz + json head per configuration (``v2_heads``).

Configurations (only these; ``st_lib.build_specs``): samples B and A, buffer 0, label_version v3.2, grey input, ln none, area none;
CNN: variant allsub x {resnet18, convnext_tiny} x {field, field_target}; controls: bright_ell and bright_field for allsub, v1, nosub; tasks
presence, binary_class, mean_class (60 configurations; the constant needs no fit).  Warm starts are NOT used (cold fits, as the frozen run).

Threads: set OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = OMP_NUM_THREADS = T before starting and use --jobs J with J * T <= number of cores
(the script refuses otherwise): the frozen run ignored OMP_NUM_THREADS=2 (workers used 3.5 to 4.5 cores each).

Usage (pt10):
  export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
  ~/astro-probe-20261127/venv/bin/python -B 01_refit_shared_train.py --jobs 16 --frozen-scripts ~/astro-probe-20261128/scripts \\
      --membership shared_membership_v3_2.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def check_threads(jobs: int) -> int:
    names = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    vals = {n: os.environ.get(n) for n in names}
    if len(set(vals.values())) != 1 or None in vals.values():
        raise SystemExit(f"set {', '.join(names)} to ONE common value before starting (got {vals})")
    threads = int(next(iter(vals.values())))
    cores = os.cpu_count() or 1
    if jobs * threads > cores:
        raise SystemExit(f"--jobs {jobs} x {threads} threads = {jobs * threads} > {cores} cores: oversubscribed")
    return threads


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path.home() / "astro-probe-20261129-shared-train",
                    help="output work directory: fits/, Models/, cohort/ (new; never the frozen run's work directory)")
    ap.add_argument("--probe-work", type=Path, default=Path.home() / "astro-probe-20261128",
                    help="the frozen run's work directory: export/ and features/ are read from it (read only)")
    ap.add_argument("--membership", type=Path, default=None)
    ap.add_argument("--frozen-scripts", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--run-id", default="2026-11-29_round3_shared_train_followup_v1__label_v3_2")
    ap.add_argument("--samples", nargs="+", default=None)
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    threads = check_threads(a.jobs)
    import st_lib as S
    FP, V, HD, LB, M = S.load_probe_modules(a.frozen_scripts)
    import numpy as np
    import pandas as pd
    mem = S.read_membership(a.membership)
    specs = S.build_specs(V, a.samples or S.SAMPLES, a.tasks or S.TASKS)
    if a.work.resolve() == a.probe_work.resolve():
        raise SystemExit("--work must not be the frozen run's work directory")
    ws = S.make_workspace_class(FP)(a.probe_work, a.work / "fits", mem)
    log(f"{len(specs)} configurations; label_version {S.LABEL_VERSION}; primary variant {S.PRIMARY_VARIANT}; jobs {a.jobs} x {threads} threads "
        f"({os.cpu_count()} cores); frozen scripts {S.frozen_scripts_dir(a.frozen_scripts)}")
    rows = []
    for (sm, task), (ntr, nva) in sorted(S.COHORT_SIZES.items()):
        if (a.samples and sm not in a.samples) or (a.tasks and task not in a.tasks):
            continue
        tr, va, y = ws.task_rows(sm, 0, task)
        ix, _ = ws.meta(sm, 0)
        ids = ix.clump_id.to_numpy().astype(np.int64)
        for part, rr in (("train", tr), ("validation", va)):
            rows.append(pd.DataFrame({"sample": sm, "task": task, "partition": part, "clump_id": ids[rr], "y": y[rr]}))
        log(f"cohort {sm}/{task}: train {len(tr)} (image own {ws.cohort_log[(sm, task)]['n_image_own_train']}), validation {len(va)} "
            f"(image own {ws.cohort_log[(sm, task)]['n_image_own_validation']})")
    cohort = pd.concat(rows, ignore_index=True)
    if a.dry_run:
        for s in specs:
            print(s.key())
        return
    (a.work / "cohort").mkdir(parents=True, exist_ok=True)
    cohort.to_csv(a.work / "cohort/cohort_rows.csv", index=False, float_format="%.17g")
    decision = HD.choose_mode("all", specs, 2.0)
    dest = HD.resolve_models_dir(a.work / "Models/round3_post_antigravity/image_probe_v2_shared_train" / a.run_id, smoke=False,
                                 work=a.work, run_id=a.run_id)
    saver = HD.HeadSaver(dest, decision, label_version=S.LABEL_VERSION, label_receipt=LB.LabelSource.for_version(S.LABEL_VERSION).describe(),
                         run_id=a.run_id, smoke=False, primary_variant=S.PRIMARY_VARIANT)
    log(f"heads saved to {dest} (mode {decision['mode']}, about {decision['estimated_gb_all']} GB)")
    t0 = time.time()
    FP.run_all(ws, specs, a.jobs, a.max_iter, a.tol, saver)
    wall = time.time() - t0
    receipt = {"run_id": a.run_id, "label_version": S.LABEL_VERSION, "primary_variant": S.PRIMARY_VARIANT,
               "membership_sha256": S.sha256_file(a.membership or S.MEMBERSHIP), "cohort_rows_sha256": S.sha256_file(a.work / "cohort/cohort_rows.csv"),
               "cohort": {f"{k[0]}/{k[1]}": v for k, v in sorted(ws.cohort_log.items())},
               "training_rows": "exactly the shared-train cohort of the task (shared_membership_v3_2.csv); validation rows: the shared-validation cohort",
               "fit": {"max_iter": a.max_iter, "tol": a.tol, "warm_start": False, "jobs": a.jobs, "threads_per_job": threads, "cores": os.cpu_count()},
               "wall_seconds_fit": round(wall, 1), "n_configurations": len(specs), "frozen_scripts": str(S.frozen_scripts_dir(a.frozen_scripts)),
               "frozen_scripts_sha256": {p: S.sha256_file(S.frozen_scripts_dir(a.frozen_scripts) / p) for p in
                                         ("fit_probe_v2.py", "v2_lib.py", "v2_heads.py", "v2_labels.py", "v2_metrics.py", "probe_lib_v1.py", "repr_plans.py")},
               "finished": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    (a.work / "cohort/cohort_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    (dest / "cohort_receipt.txt").write_text(json.dumps(receipt, indent=1) + "\n")     # JSON text; .txt so that the sidecar check (*.json) ignores it
    log(f"manifest {saver.finish()} ({saver.n_saved} heads written)")
    log(f"all done: {len(specs)} configurations in {wall:.0f}s ({wall / 60:.1f} min)")


if __name__ == "__main__":
    main()
