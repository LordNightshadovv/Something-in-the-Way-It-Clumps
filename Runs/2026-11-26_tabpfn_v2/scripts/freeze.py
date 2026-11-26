"""Pick the configuration per task from validation trials and write FROZEN.json.

Rule: the configuration with the lowest 3-seed mean of the selection metric (log loss for
classification/presence; MSE of the [1, 2]-clipped prediction for regression). Ties go to the
earlier grid entry (smaller n_estimators, "all rows" before "subsample"). Configurations with
any failed seed are excluded. Run this BEFORE the test partition is copied to the server or
loaded: it refuses to freeze if any test-named file is found under the project root.

    python Runs/2026-11-26_tabpfn_v2/scripts/freeze.py [--root DIR]
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as metadata
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def find_test_files(root: Path) -> list[str]:
    found = []
    for sub in ("Runs/2026-11-21_model_ready_assembly_v2/outputs", "Runs/2026-11-15_spatial_datasets_v1/outputs"):
        directory = root / sub
        if directory.is_dir():
            found += [str((directory / p.name).relative_to(root)) for p in directory.iterdir()
                      if "test" in p.name]
    return sorted(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=common.DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=common.RUN_DIR / "outputs")
    args = parser.parse_args()

    frozen_path = common.RUN_DIR / "FROZEN.json"
    if frozen_path.exists():
        raise SystemExit(f"{frozen_path} already exists; a freeze is final.")
    test_files = find_test_files(args.root)
    if test_files:
        raise SystemExit(f"Test files present before freeze: {test_files}")

    trials_path = args.out / "selection_trials.csv"
    trials = pd.read_csv(trials_path)
    trials["error"] = trials["error"].fillna("") if "error" in trials else ""
    summaries, selected = [], {}
    for task in common.TASKS:
        subset = trials[trials.task == task]
        metric = common.primary_metric(task)
        for order, config in enumerate(common.grid(task)):
            rows = subset[subset.config == config["config"]]
            have = sorted(rows.seed.tolist())
            complete = have == sorted(common.SEEDS) and not rows["error"].astype(bool).any()
            entry = {
                "task": task, "config": config["config"], "grid_order": order,
                "n_estimators": config["n_estimators"], "context": config["context"],
                "ignore_pretraining_limits": config["ignore_pretraining_limits"],
                "selection_metric": metric, "complete": complete, "n_seeds": len(have),
            }
            if complete:
                values = rows.set_index("seed")[metric]
                entry.update({
                    "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                    "per_seed": {int(s): float(values[s]) for s in common.SEEDS},
                    "mean_fit_s": float(rows.fit_s.mean()),
                    "mean_predict_validation_s": float(rows.predict_validation_s.mean()),
                })
            summaries.append(entry)
        valid = sorted((e for e in summaries if e["task"] == task and e["complete"]),
                       key=lambda e: (e["mean"], e["grid_order"]))
        if not valid:
            raise SystemExit(f"No complete configuration for {task}")
        best = valid[0]
        for rank, entry in enumerate(valid, start=1):
            entry["rank"] = rank
        best["selected"] = True
        selected[task] = {k: best[k] for k in (
            "config", "n_estimators", "context", "ignore_pretraining_limits", "selection_metric",
            "mean", "sd", "per_seed")}
        selected[task]["subsample_rule"] = (
            "np.random.RandomState(seed).choice(n_train, 10000, replace=False), sorted; seed = the "
            "TabPFN random_state" if best["context"] == "subsample_10000" else None)
    summary = pd.DataFrame(summaries)
    summary.drop(columns=["per_seed"]).to_csv(args.out / "selection_summary.csv", index=False)

    scripts = {name: common.sha256_file(common.HERE / name)
               for name in ("score_frozen.py", "common.py", "select_config.py", "freeze.py")}
    loader = args.root / common.LOADER_RELATIVE
    frozen = {
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "model": "official pretrained TabPFN v2 (tabpfn.constants.ModelVersion.V2), in-context only",
            "cell": common.CELL, "buffer_arcmin": common.BUFFER,
            "feature_set": common.FEATURE_SET, "complete_physical": common.COMPLETE_PHYSICAL,
            "context": "train partition only", "seeds": list(common.SEEDS),
            "selection_data": "validation partition only; test partition not loaded or present",
            "selection_rule": "lowest 3-seed mean of log loss (classification, presence) or "
                              "MSE of clipped prediction (regression); ties to earlier grid entry",
            "regression_clip": list(common.CLIP),
            "other_settings": "TabPFN v2 defaults (create_default_for_version) except n_estimators, "
                              "random_state, device, explicit model_path, ignore_pretraining_limits where listed",
        },
        "selected": selected,
        "test_files_under_root_at_freeze": test_files,
        "versions": {
            "tabpfn": metadata.version("tabpfn"),
            "torch": __import__("torch").__version__,
            "python": sys.version.split()[0],
        },
        "sha256": {
            "scripts": scripts,
            "project_loader_data.py": common.sha256_file(loader),
            "outputs/selection_trials.csv": common.sha256_file(trials_path),
            "checkpoints": {t: common.verify_checkpoint(t) for t in ("classification", "regression")},
        },
    }
    common.save_json(frozen_path, frozen)
    print(frozen_path.read_text())


if __name__ == "__main__":
    main()
