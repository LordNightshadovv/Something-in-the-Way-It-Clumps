#!/usr/bin/env python3
"""Stage 5 (Mac, one light process): assemble the per-clump predictions, metrics, bootstrap intervals and tables.

HEADLINE (the comparison): every model refit on the shared-train clumps (catalogue-eligible AND image-eligible) and scored
on the shared-validation clumps.  Sample B is the main one, sample A alongside.
  constant | catalogue LightGBM (frozen) | catalogue random forest (frozen) | brightness-only | ResNet-18 field+target |
  ConvNeXt-Tiny field+target
EXPLORATORY (clearly marked): catalogue-only linear model; catalogue + brightness-only; catalogue + ResNet-18;
  catalogue + ConvNeXt-Tiny; linear models with the penalty chosen on the shared-validation clumps.
SECONDARY, NOT PART OF THE COMPARISON: (fit 2) catalogue models fitted on their own full original training set, scored on
  the shared-validation clumps; (fit 3a / 4a) the image probe's, brightness control's and constant's existing validation
  predictions (fitted on the probe's own training set) restricted to the shared-validation clumps.

Metrics as in Policies/image_probe_plan_v1.md (presence / binary: log loss main, average precision, accuracy at 0.5, Brier
(presence) / balanced accuracy (binary); regression: RMSE main, MAE).  The functions are the probe's (`probe_lib`, unchanged).
Bootstrap: 1,000 resamples of the shared-validation clumps per (sample, task), drawn once and shared by every method (paired);
percentile 95% intervals; seed = 20261127 + 1000 * sample index (B 0, A 1) + 10 * task index (presence 0, binary 1, mean 2),
the probe's scheme (the clump counts differ here, so the draws differ).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd

import cr_common as C

sys.path.insert(0, str(C.PROBE_RUN / "scripts"))
import probe_lib as PL                                    # noqa: E402

OUT = C.RUN / "outputs"
PRED_OUT = OUT / "predictions"
PRED_OUT.mkdir(exist_ok=True)
SAMPLE_IDX = {"B": 0, "A": 1}
TASK_IDX = {"presence": 0, "binary_class": 1, "mean_class": 2}
N_BOOT = 1000
PROBE_COL = {  # (sample) -> probe val_predictions column names
    "B": {"resnet18": "resnet18 field+target (no validity)", "convnext_tiny": "convnext_tiny field+target (no validity)",
          "brightness": "brightness-only"},
    "A": {"resnet18": "resnet18 field+target", "convnext_tiny": "convnext_tiny field+target", "brightness": "brightness-only"}}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


members = pd.read_csv(OUT / "shared_sets" / "membership.csv", dtype={"clump_id": str})
refit_results = json.loads((OUT / "probe_refit_results.json").read_text())

HEAD = "headline_shared_train"
EXPL = "exploratory"
SEC = "secondary_not_part_of_comparison"

LABELS = {
    "constant": "constant (shared-train rate / mean)",
    "cat_lgbm": "catalogue LightGBM (frozen)", "cat_rf": "catalogue random forest (frozen)",
    "brightness": "brightness-only", "resnet18": "ResNet-18 field+target", "convnext_tiny": "ConvNeXt-Tiny field+target",
    "combo_catalogue_only": "catalogue only, linear (penalty on shared-val)",
    "combo_catalogue+brightness": "catalogue + brightness-only (penalty on shared-val)",
    "combo_catalogue+resnet18": "catalogue + ResNet-18 field+target (penalty on shared-val)",
    "combo_catalogue+convnext_tiny": "catalogue + ConvNeXt-Tiny field+target (penalty on shared-val)",
    "sec_cat_lgbm": "catalogue LightGBM, own full training set", "sec_cat_rf": "catalogue random forest, own full training set",
    "sec_const_cat": "constant (catalogue own training rate / mean)",
    "sec_const_probe": "constant (probe own training rate / mean)",
    "sec_brightness": "brightness-only, probe own training set", "sec_resnet18": "ResNet-18 field+target, probe own training set",
    "sec_convnext_tiny": "ConvNeXt-Tiny field+target, probe own training set",
}

all_metric_rows, all_diff_rows, summary = [], [], {"bootstrap": {}, "clipped_catalogue_regression": {}, "alignment_checks": {}}
tables_md = []


def fmt(v, d=3):
    return f"{v:.{d}f}"


for sample in C.SAMPLES:
    probe_csv_cache = {}
    for task in C.TASKS:
        t0 = time.time()
        tag = f"{sample}__{task}"
        kind = PL.TASK_KIND[task]
        main = PL.TASK_MAIN_METRIC[task]
        metrics_list = PL.TASK_METRICS[task]
        ids_va = members[(members["sample"] == sample) & (members.task == task) & (members.partition == "validation")].clump_id.tolist()
        ids_tr = members[(members["sample"] == sample) & (members.task == task) & (members.partition == "train")].clump_id.tolist()
        n = len(ids_va)
        methods = {}          # key -> (group, prediction vector, extra dict)
        y = None
        # ---- catalogue frozen models: shared-train refits (stage 2), shared-validation predictions
        for fam, k in (("lightgbm", "cat_lgbm"), ("random_forest", "cat_rf")):
            d = pd.read_csv(OUT / "cat_preds" / f"shared_{sample}__{task}__{fam}.csv", dtype={"clump_id": str},
                            float_precision="round_trip")
            assert d.clump_id.tolist() == ids_va, (tag, fam)
            if y is None:
                y = d.y.to_numpy(float)
            assert np.array_equal(y, d.y.to_numpy(float))
            col = "predicted" if task == "mean_class" else "probability_class_1"       # regression: bounded to [1, 2]
            methods[k] = (HEAD, d[col].to_numpy(float), {})
            if task == "mean_class":
                summary["clipped_catalogue_regression"][f"{tag}__{fam}__shared_train"] = int(
                    np.count_nonzero(d.raw_prediction.to_numpy() != d.predicted.to_numpy()))
        # ---- probe refits on shared-train
        for k in ("resnet18", "convnext_tiny", "brightness"):
            z = np.load(OUT / "probe_preds" / f"refit_shared__{tag}__{k}.npz")["val_pred"]
            assert len(z) == n
            methods[k] = (HEAD, z, {})
        ytr_const = float(np.load(OUT / "probe_preds" / f"refit_shared__{tag}__constant.npz")["val_pred"][0])
        methods["constant"] = (HEAD, np.full(n, ytr_const), {})
        # ---- exploratory combinations
        for k in ("combo_catalogue_only", "combo_catalogue+brightness", "combo_catalogue+resnet18", "combo_catalogue+convnext_tiny"):
            z = np.load(OUT / "probe_preds" / f"{k}__{tag}.npz")["val_pred"]
            assert len(z) == n
            methods[k] = (EXPL, z, {})
        # ---- secondary: catalogue models on their own full training set, restricted to the shared-validation clumps
        for fam, k in (("lightgbm", "sec_cat_lgbm"), ("random_forest", "sec_cat_rf")):
            d = pd.read_csv(OUT / "cat_preds" / f"own__{task}__{fam}.csv", dtype={"clump_id": str}, float_precision="round_trip")
            d = d.set_index("clump_id").loc[ids_va]
            assert np.array_equal(d.y.to_numpy(float), y)
            col = "predicted" if task == "mean_class" else "probability_class_1"
            methods[k] = (SEC, d[col].to_numpy(float), {})
        own_tr = pd.read_csv(C.RUN / "outputs" / "pt10_inputs" / f"catalogue_{task}_train.csv", usecols=["y"])
        methods["sec_const_cat"] = (SEC, np.full(n, float(own_tr.y.mean())), {})
        # ---- secondary: the probe's existing validation predictions (probe own training set), restricted by clump id
        pc = probe_csv_cache.setdefault(task, pd.read_csv(C.PROBE_RUN / "outputs" / f"val_predictions_{sample}_{task}.csv",
                                                           dtype={"clump_id": str}, float_precision="round_trip"))
        pcs = pc.set_index("clump_id").loc[ids_va]
        assert np.max(np.abs(pcs.y.to_numpy(float) - y)) < 5e-10      # the probe's csv is rounded to 10 decimals
        methods["sec_const_probe"] = (SEC, pcs["constant"].to_numpy(float), {})
        for k in ("resnet18", "convnext_tiny", "brightness"):
            methods["sec_" + k] = (SEC, pcs[PROBE_COL[sample][k]].to_numpy(float), {})
        # the probe's csv equals its saved npz predictions at the selected penalty (pipeline check, row order of the csv)
        for k in ("resnet18", "convnext_tiny", "brightness"):
            saved = np.load(OUT / "probe_preds" / f"refit_probe_own__{tag}__{k}.npz")["saved"]
            col = pc[PROBE_COL[sample][k]].to_numpy(float)
            assert len(saved) == len(col) and np.max(np.abs(saved - col)) < 5e-10, (tag, k)
        summary["alignment_checks"][tag] = "probe csv == probe npz (selected penalty) within 5e-10; catalogue ids and labels equal"

        # ---- per-clump predictions file
        pred_df = pd.DataFrame({"clump_id": ids_va, "y": y})
        for k, (grp, v, _) in methods.items():
            pred_df[f"{grp}__{k}"] = v
        if task == "mean_class":
            for fam in ("lightgbm", "random_forest"):
                d = pd.read_csv(OUT / "cat_preds" / f"shared_{sample}__{task}__{fam}.csv", dtype={"clump_id": str})
                pred_df[f"{HEAD}__cat_{'lgbm' if fam == 'lightgbm' else 'rf'}__raw_unbounded"] = d.raw_prediction.to_numpy(float)
        pred_df.to_csv(PRED_OUT / f"{tag}_shared_validation_predictions.csv", index=False, float_format="%.12g")

        # ---- metrics and bootstrap
        seed = 20261127 + 1000 * SAMPLE_IDX[sample] + 10 * TASK_IDX[task]
        W = PL.bootstrap_counts(n, N_BOOT, seed)
        summary["bootstrap"][tag] = {"n_val": n, "n_resamples": N_BOOT, "seed": seed, "n_shared_train": len(ids_tr)}
        point, boot = {}, {}
        for k, (grp, v, _) in methods.items():
            point[k] = PL.all_metrics(task, y, v)
            boot[k] = PL.weighted_metrics(task, y, v, W)
            for m in metrics_list:
                lo, hi = PL.percentile_interval(boot[k][m])
                all_metric_rows.append((sample, task, grp, k, LABELS[k], n, m, point[k][m], lo, hi))
        # paired differences in the main metric: configuration minus reference; negative = better
        refs = {HEAD: {"constant": "constant", "catalogue LightGBM (frozen)": "cat_lgbm", "brightness-only": "brightness"},
                EXPL: {"constant": "constant", "catalogue LightGBM (frozen)": "cat_lgbm", "brightness-only": "brightness"},
                SEC: {"constant": "sec_const_probe", "catalogue LightGBM (frozen)": "sec_cat_lgbm", "brightness-only": "sec_brightness"}}
        diffs = {}
        for k, (grp, v, _) in methods.items():
            for rname, rk in refs[grp].items():
                if k == rk:
                    continue
                dd = boot[k][main] - boot[rk][main]
                lo, hi = PL.percentile_interval(dd)
                est = point[k][main] - point[rk][main]
                diffs[(k, rname)] = (est, lo, hi)
                all_diff_rows.append((sample, task, grp, k, LABELS[k], rname, main, est, lo, hi))

        # ---- markdown table
        def row_md(k, extra_cols):
            grp = methods[k][0]
            ci = [x for x in all_metric_rows if x[0] == sample and x[1] == task and x[3] == k]
            cim = {r[6]: r for r in ci}
            r = cim[main]
            cells = [LABELS[k], f"{r[7]:.4f} [{r[8]:.4f}, {r[9]:.4f}]"]
            for rname in ("constant", "catalogue LightGBM (frozen)", "brightness-only"):
                dv = diffs.get((k, rname))
                cells.append("-" if dv is None else f"{dv[0]:+.4f} [{dv[1]:+.4f}, {dv[2]:+.4f}]")
            for m in extra_cols:
                rr = cim[m]
                cells.append(f"{rr[7]:.3f} [{rr[8]:.3f}, {rr[9]:.3f}]")
            return "| " + " | ".join(cells) + " |"

        extra = [m for m in metrics_list if m != main]
        head = ["Model", f"{main} [95% CI]", "diff vs constant", "diff vs catalogue LightGBM", "diff vs brightness-only"] + extra
        md = [f"#### Sample {sample}, task {task} (shared-validation clumps {n}; shared-train clumps {len(ids_tr)})", "",
              "| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
        for k in ("constant", "cat_lgbm", "cat_rf", "brightness", "resnet18", "convnext_tiny"):
            md.append(row_md(k, extra))
        md.append("| *exploratory (penalty chosen on the shared-validation clumps; optimistic)* |" + " |" * (len(head) - 1))
        for k in ("combo_catalogue_only", "combo_catalogue+brightness", "combo_catalogue+resnet18", "combo_catalogue+convnext_tiny"):
            md.append(row_md(k, extra))
        md.append("| *secondary, NOT part of the comparison: models fitted on their own full training sets* |" + " |" * (len(head) - 1))
        for k in ("sec_const_cat", "sec_const_probe", "sec_cat_lgbm", "sec_cat_rf", "sec_brightness", "sec_resnet18", "sec_convnext_tiny"):
            md.append(row_md(k, extra))
        tables_md.append("\n".join(md))
        log(f"{tag}: n_val={n}  " + "  ".join(f"{k}={point[k][main]:.4f}" for k in ("constant", "cat_lgbm", "cat_rf", "brightness", "resnet18", "convnext_tiny")))

metrics_df = pd.DataFrame(all_metric_rows, columns=["sample", "task", "group", "method", "label", "n_val", "metric", "value", "ci95_lo", "ci95_hi"])
diff_df = pd.DataFrame(all_diff_rows, columns=["sample", "task", "group", "method", "label", "reference", "metric", "difference", "ci95_lo", "ci95_hi"])
metrics_df.to_csv(OUT / "results_metrics.csv", index=False, float_format="%.10g")
diff_df.to_csv(OUT / "results_paired_differences.csv", index=False, float_format="%.10g")
(OUT / "results_tables.md").write_text("\n\n".join(tables_md) + "\n")

# the settings of the exploratory combinations
combo_rows = []
for tag, info in refit_results.items():
    for k in ("combo_catalogue_only", "combo_catalogue+brightness", "combo_catalogue+resnet18", "combo_catalogue+convnext_tiny"):
        e = info[k]
        combo_rows.append((tag, k, e["n_features"], e["selected_penalty"], e["at_grid_edge"], e["n_nonconverged_in_grid"],
                           e["selected_converged"]))
pd.DataFrame(combo_rows, columns=["sample__task", "combination", "n_features", "selected_lambda", "at_grid_edge",
                                  "n_nonconverged_in_grid_of_13", "selected_fit_converged"]).to_csv(
    OUT / "combination_selected_penalties.csv", index=False)
C.write_json(OUT / "aggregate_summary.json", summary)
log("done")
