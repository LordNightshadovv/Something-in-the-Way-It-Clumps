"""Join the TabPFN v2 held-out scores with the existing Cell D benchmark rows.

Run locally AFTER score_frozen.py (it reads the benchmarks' held-out outputs). Every model's
per-row predictions are re-scored with the same functions as TabPFN (common.metrics_for), so
metric definitions are identical. The metric values the earlier runs stored in their own files
are carried alongside as `stored_value`, with `abs_diff`, as a cross-check of the re-scoring.
Predictions are aligned on clump_id and the observed labels are asserted equal to TabPFN's.

Inputs (read-only):
  Runs/2026-11-21_cell_D_neural/{task}_{split}.csv   linear, neural_{42,17,103}, random_forest, lightgbm
  Runs/2026-11-21_cell_D_neural/metrics.csv           their stored RMSE/MAE/accuracy/log_loss/AP
  Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/{task}_{lightgbm,random_forest}_{split}.csv, metrics.json
  Runs/2026-11-21_handwritten_nn/outputs/predictions_{presence,regression}_{split}.csv,
      comparison_with_benchmarks.csv

Outputs: outputs/comparison.csv (long) and outputs/comparison_wide.csv (seed-mean key metrics).

    python Runs/2026-11-26_tabpfn_v2/scripts/build_comparison.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ROOT = common.DEFAULT_ROOT
OUT = common.RUN_DIR / "outputs"
NEURAL = ROOT / "Runs/2026-11-21_cell_D_neural"
MARUCCIA = ROOT / "Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1"
HAND = ROOT / "Runs/2026-11-21_handwritten_nn/outputs"
SPLITS = ("validation", "test")
SEEDS = [str(s) for s in common.SEEDS]


def read_ids(path, **kw):
    return pd.read_csv(path, dtype={"clump_id": "string"}, **kw)


def tabpfn_frame(task: str, split: str) -> pd.DataFrame:
    frame = read_ids(OUT / f"predictions_{task}_{split}.csv")
    return frame


def aligned(base: pd.DataFrame, other: pd.DataFrame, y_col: str) -> pd.DataFrame:
    merged = base[["clump_id", "y"]].merge(other, on="clump_id", how="left", validate="1:1")
    if merged.drop(columns=["clump_id"]).isna().any().any():
        raise ValueError("Benchmark predictions miss some clump_ids")
    if not np.allclose(merged["y"], merged[y_col]):
        raise ValueError("Observed labels differ from the TabPFN run")
    return merged


def stored_values() -> pd.DataFrame:
    """Metric values stored by the earlier runs, as (task, split, model, seed, metric, value, source)."""
    rows = []
    name_map = {"RMSE": "rmse", "MAE": "mae", "accuracy": "accuracy", "log_loss": "log_loss",
                "AP": "average_precision"}
    metrics = pd.read_csv(NEURAL / "metrics.csv")
    src = "Runs/2026-11-21_cell_D_neural/metrics.csv"
    for rec in metrics.to_dict("records"):
        model, seed = rec["model"], "none"
        if model.startswith("neural_"):
            model, seed = "neural", model.split("_")[1]
        for column, metric in name_map.items():
            if pd.notna(rec.get(column)):
                rows.append((rec["task"], rec["split"], model, seed, metric, rec[column], src))
    report = json.loads((MARUCCIA / "metrics.json").read_text())["models"]
    src = "Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/metrics.json"
    for key, entry in report.items():
        task, model = key.split("_", 1)
        for split in SPLITS:
            block = entry[split]
            for metric, name in (("accuracy", "accuracy"), ("macro_f1", "macro_f1"),
                                 ("class1_recall", "recall_class1"), ("rmse", "rmse"), ("mae", "mae")):
                if metric in block:
                    rows.append((task, split, model, "maruccia_json", name, block[metric], src))
    hand = pd.read_csv(HAND / "comparison_with_benchmarks.csv")
    src = "Runs/2026-11-21_handwritten_nn/outputs/comparison_with_benchmarks.csv"
    hmap = {"log_loss": "log_loss", "ap": "average_precision", "acc@0.5": "accuracy",
            "rmse": "rmse", "mae": "mae"}
    for rec in hand[hand.source == "this run"].to_dict("records"):
        model = {"handwritten_v0_first": "handwritten_v0_first", "handwritten_final": "handwritten_final",
                 "constant_train": "constant"}[rec["model"]]
        for column, metric in hmap.items():
            if pd.notna(rec.get(column)):
                rows.append((rec["task"], rec["split"], model, "none", metric, rec[column], src))
    return pd.DataFrame(rows, columns=["task", "split", "model", "seed", "metric", "stored_value", "stored_source"])


def main() -> None:
    long_rows = []
    tabpfn = pd.read_csv(OUT / "metrics.csv", dtype={"seed": "string"})
    for rec in tabpfn.to_dict("records"):
        if rec["seed"] == "sd":
            continue
        model = "constant" if rec["model"] == "constant" else "tabpfn_v2"
        seed = "none" if rec["model"] == "constant" else rec["seed"]
        for metric, value in rec.items():
            if metric in ("task", "split", "model", "seed") or pd.isna(value):
                continue
            long_rows.append({"task": rec["task"], "split": rec["split"], "model": model, "seed": seed,
                              "metric": metric, "value": value, "scored_from": "outputs/metrics.csv"})

    checks = []
    for task in common.TASKS:
        for split in SPLITS:
            base = tabpfn_frame(task, split)
            # reproducibility check: re-score the saved TabPFN predictions locally
            for seed in SEEDS:
                col = f"pred_seed{seed}" if task == "regression" else f"prob_seed{seed}"
                local = common.metrics_for(task, base["y"], base[col])
                ref = tabpfn[(tabpfn.task == task) & (tabpfn.split == split) & (tabpfn.model == "tabpfn_v2")
                             & (tabpfn.seed == seed)].iloc[0]
                checks.append(max(abs(local[k] - ref[k]) for k in local if k in ref and pd.notna(ref[k])
                                  and not isinstance(local[k], str)))
            models = {}  # (model, seed) -> prediction vector, from the cell_D_neural prediction files
            neural = aligned(base, read_ids(NEURAL / f"{task}_{split}.csv"), "observed")
            for column in ("linear", "random_forest", "lightgbm"):
                models[(column, "none")] = neural[column].to_numpy()
            for seed in SEEDS:
                models[("neural", seed)] = neural[f"neural_{seed}"].to_numpy()
            # second source for the two Week 9 estimators: must agree with the neural-run copy
            for estimator in ("random_forest", "lightgbm"):
                other = aligned(base, read_ids(MARUCCIA / f"{task}_{estimator}_{split}.csv"), "observed")
                column = "raw_prediction" if task == "regression" else "probability_class_1"
                gap = np.abs(other[column].to_numpy() - models[(estimator, "none")]).max()
                checks.append(float(gap) if task != "regression" else float(
                    np.abs(np.clip(other[column].to_numpy(), 1, 2) - np.clip(models[(estimator, "none")], 1, 2)).max()))
            if task != "classification":
                hand = read_ids(HAND / f"predictions_{task}_{split}.csv").rename(columns={"y": "y_h"})
                hand = aligned(base, hand, "y_h")
                models[("handwritten_v0_first", "none")] = hand["first_pred"].to_numpy()
                models[("handwritten_final", "none")] = hand["final_pred"].to_numpy()
            for (model, seed), prediction in models.items():
                for metric, value in common.metrics_for(task, base["y"], prediction).items():
                    long_rows.append({"task": task, "split": split, "model": model, "seed": seed,
                                      "metric": metric, "value": value,
                                      "scored_from": "saved per-row predictions, re-scored with common.metrics_for"})

    frame = pd.DataFrame(long_rows)
    # seed means for models with several seeds that do not already have one (neural)
    seeded = frame[(frame.model == "neural") & frame.seed.isin(SEEDS)]
    means = seeded.groupby(["task", "split", "model", "metric"], as_index=False).value.mean()
    means["seed"], means["scored_from"] = "mean", "mean of the three per-seed values"
    frame = pd.concat([frame, means[frame.columns]], ignore_index=True)

    stored = stored_values()
    stored_mean = stored[(stored.model == "neural") & stored.seed.isin(SEEDS)].groupby(
        ["task", "split", "model", "metric", "stored_source"], as_index=False).stored_value.mean()
    stored_mean["seed"] = "mean"
    stored = pd.concat([stored, stored_mean[stored.columns]], ignore_index=True)
    # Maruccia hard-decision metrics were stored without a seed tag; attach to seed "none"
    stored.loc[stored.seed == "maruccia_json", "seed"] = "none"
    # collapse duplicate stored values for one key (e.g. accuracy stored in two files) by keeping both rows
    key = ["task", "split", "model", "seed", "metric"]
    merged = frame.merge(stored, on=key, how="left")
    merged["abs_diff"] = (merged["value"] - merged["stored_value"]).abs()
    merged = merged.drop_duplicates(subset=key + ["stored_source"]).sort_values(key + ["stored_source"]).reset_index(drop=True)
    merged.to_csv(OUT / "comparison.csv", index=False)

    compared = merged.dropna(subset=["abs_diff"])
    print(f"re-score reproducibility checks: max abs diff {max(checks):.3e}")
    print(f"{len(compared)} stored values cross-checked; max abs diff {compared.abs_diff.max():.3e}")
    worst = compared.sort_values("abs_diff", ascending=False).head(8)
    print(worst[["task", "split", "model", "seed", "metric", "value", "stored_value", "abs_diff", "stored_source"]].to_string())

    # wide, seed-mean key metrics
    key_metrics = {
        "binary": ["log_loss", "average_precision", "roc_auc", "accuracy", "macro_f1", "recall_class1",
                   "mean_pred", "observed_rate"],
        "regression": ["rmse", "mae", "mse", "mean_pred", "observed_mean", "derived_binary_accuracy",
                       "derived_binary_roc_auc"],
    }
    wide = []
    for (task, split), group in frame.groupby(["task", "split"]):
        metrics = key_metrics["regression" if task == "regression" else "binary"]
        pick = group[group.metric.isin(metrics) & group.seed.isin(["mean", "none"])]
        table = pick.pivot_table(index="model", columns="metric", values="value", aggfunc="first")[metrics]
        table.insert(0, "split", split)
        table.insert(0, "task", task)
        wide.append(table.reset_index())
    wide = pd.concat(wide, ignore_index=True)
    order = ["tabpfn_v2", "constant", "linear", "random_forest", "lightgbm", "neural",
             "handwritten_final", "handwritten_v0_first"]
    wide["order"] = wide.model.map({m: i for i, m in enumerate(order)})
    wide = wide.sort_values(["task", "split", "order"]).drop(columns="order")
    wide.to_csv(OUT / "comparison_wide.csv", index=False)
    pd.set_option("display.width", 250)
    print(wide.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
