"""Validation-only configuration selection for TabPFN v2 (no test access).

Context = the TRAIN partition (or a seeded 10,000-row subsample of it for the presence
subsample arm). Each configuration is scored on the VALIDATION partition with three
random_state seeds. Rows are appended to outputs/selection_trials.csv as they finish, so an
interrupted run resumes where it stopped. This script never requests the test partition.

    python Runs/2026-11-26_tabpfn_v2/scripts/select_config.py [--root DIR] [--tasks ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

BINARY_KEYS = list(common.binary_metrics([0, 1], [0.2, 0.8]).keys())
REGRESSION_KEYS = list(common.regression_metrics([1.0, 2.0], [1.2, 1.8]).keys())
BASE_COLUMNS = [
    "task", "config", "n_estimators", "context", "ignore_pretraining_limits", "seed",
    "context_rows", "val_rows", "fit_s", "predict_validation_s", "peak_gpu_mem_mb",
    "selection_metric", "selection_value", "error",
]
COLUMNS = list(dict.fromkeys(BASE_COLUMNS + BINARY_KEYS + REGRESSION_KEYS))


def append_row(path: Path, row: dict) -> None:
    frame = pd.DataFrame([row]).reindex(columns=COLUMNS)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=common.DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=common.RUN_DIR / "outputs")
    parser.add_argument("--tasks", nargs="+", default=list(common.TASKS), choices=common.TASKS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trials = args.out / "selection_trials.csv"

    done = set()
    if trials.exists():
        existing = pd.read_csv(trials)
        done = set(zip(existing.task, existing.config, existing.seed))

    for task in args.tasks:
        common.verify_checkpoint(task)
        Xtr, ytr, _, _ = common.load(args.root, task, "train")
        Xva, yva, _, _ = common.load(args.root, task, "validation")
        print(f"[{task}] train rows {len(Xtr)}, validation rows {len(Xva)}", flush=True)
        for config in common.grid(task):
            for seed in common.SEEDS:
                if (task, config["config"], seed) in done:
                    continue
                row = {
                    "task": task, "config": config["config"],
                    "n_estimators": config["n_estimators"], "context": config["context"],
                    "ignore_pretraining_limits": config["ignore_pretraining_limits"],
                    "seed": seed, "val_rows": len(Xva),
                    "selection_metric": common.primary_metric(task),
                }
                try:
                    preds, timing = common.fit_predict(
                        task, config, seed, Xtr, ytr, {"validation": Xva}, args.device)
                    metrics = common.metrics_for(task, yva, preds["validation"])
                    row.update(metrics)
                    row.update({
                        "context_rows": timing["context_rows"], "fit_s": timing["fit_s"],
                        "predict_validation_s": timing["predict_validation_s"],
                        "peak_gpu_mem_mb": timing["peak_gpu_mem_mb"],
                        "selection_value": metrics[common.primary_metric(task)],
                    })
                except torch.cuda.OutOfMemoryError as exc:  # recorded, excluded from selection
                    row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                    torch.cuda.empty_cache()
                append_row(trials, row)
                shown = row.get("selection_value", row.get("error"))
                print(f"[{task}] {config['config']} seed={seed} "
                      f"{common.primary_metric(task)}={shown} fit={row.get('fit_s')}", flush=True)


if __name__ == "__main__":
    main()
