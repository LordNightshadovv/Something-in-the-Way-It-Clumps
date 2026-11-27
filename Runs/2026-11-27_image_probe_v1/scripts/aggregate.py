#!/usr/bin/env python3
"""Aggregate the probe fits (Mac, light, single process): selection on validation, bootstrap intervals, tables.

Reads  outputs/fits/*.json|npz (copied back from pt10) and outputs/export_meta/{S}_{index,labels}.csv.
Writes outputs/grid_results.csv, selected_configs.csv, results_validation.csv, val_predictions_{S}_{task}.csv,
results_tables.md, aggregate_summary.json.

Selection: for every configuration the penalty with the smallest validation main metric (log loss, or RMSE for the mean
class; ties go to the stronger penalty).  Intervals: 1,000 bootstrap resamples of the validation clumps (same resamples
for every configuration of a sample and task, so differences are paired), percentile 95%.  The intervals do NOT
include the optimism of tuning the penalty on the same validation clumps.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as PL          # noqa: E402

RUN = HERE.parent
N_BOOT = 1000
BASE_SEED = 20261127
SAMPLES = ("B", "A")
CTRL_PRIMARY = "brightness"
CTRL_VARIANT = "brightness_allsub"
NET_ORDER = ["resnet18", "convnext_tiny"]
FS_LABEL = {"field": "field", "field_target": "field+target"}


def cfg_label(r: dict) -> str:
    if r["net"] in (CTRL_PRIMARY, CTRL_VARIANT):
        return {CTRL_PRIMARY: "brightness-only", CTRL_VARIANT: "brightness-only (variant: background removed in all bands)"}[r["net"]]
    s = f"{r['net']} {FS_LABEL[r['feature_set']]}"
    if r["sample"] == "B":
        s += " +validity" if r["validity"] == "validity" else " (no validity)"
    return s


def sort_key(r: dict):
    return (SAMPLES.index(r["sample"]), PL.TASKS.index(r["task"]),
            0 if r["net"] in NET_ORDER else 1, NET_ORDER.index(r["net"]) if r["net"] in NET_ORDER else 9,
            r["feature_set"], r["validity"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", default=str(RUN / "outputs/fits"))
    ap.add_argument("--meta", default=str(RUN / "outputs/export_meta"))
    ap.add_argument("--out", default=str(RUN / "outputs"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    fits, meta, out = Path(a.fits), Path(a.meta), Path(a.out)
    t0 = time.time()
    recs = []
    for jf in sorted(fits.glob("*.json")):
        r = json.loads(jf.read_text())
        r["_pred"] = np.load(jf.with_suffix(".npz"))["val_pred"]
        recs.append(r)
    recs.sort(key=sort_key)
    print(len(recs), "configurations")

    grid_rows, sel_rows, res_rows = [], [], []
    max_metric_discrepancy = 0.0
    summary = {"n_configs": len(recs), "n_boot": N_BOOT, "base_seed": BASE_SEED}
    for si, sample in enumerate(SAMPLES):
        ix = pd.read_csv(meta / f"{sample}_index.csv")
        lab = pd.read_csv(meta / f"{sample}_labels.csv")
        assert np.array_equal(ix.clump_id.to_numpy(), lab.clump_id.to_numpy())
        is_tr = (ix.partition == "train").to_numpy()
        is_va = (ix.partition == "validation").to_numpy()
        for ti, task in enumerate(PL.TASKS):
            kind = PL.TASK_KIND[task]
            main_m = PL.TASK_MAIN_METRIC[task]
            elig = lab[f"eligible_{task}"].to_numpy(bool) & lab[task].notna().to_numpy()
            y = lab[task].to_numpy(float)
            tr = np.flatnonzero(is_tr & elig)
            va = np.flatnonzero(is_va & elig)
            ytr, yva = y[tr], y[va]
            ids_va = ix.clump_id.to_numpy()[va]
            W = PL.bootstrap_counts(len(va), N_BOOT, BASE_SEED + 1000 * si + 10 * ti)
            preds = {}      # label -> (selected prediction vector, record, selected index)
            # constant baseline
            const_val = float(ytr.mean())
            const_pred = np.full(len(va), const_val)
            entries = [("constant", None, const_pred, None)]
            for r in [r for r in recs if r["sample"] == sample and r["task"] == task]:
                assert r["n_val"] == len(va) and r["n_train"] == len(tr), (r["key"], r["n_val"], len(va))
                vals = np.array([g["val"][main_m] for g in r["grid"]])
                # recompute every grid metric from the stored prediction vectors and compare with the stored ones
                for gi, g in enumerate(r["grid"]):
                    mm = PL.all_metrics(task, yva, r["_pred"][gi])
                    for k, v in mm.items():
                        max_metric_discrepancy = max(max_metric_discrepancy, abs(v - g["val"][k]))
                best = int(np.flatnonzero(vals == vals.min())[-1])      # ties -> stronger penalty (later index)
                for gi, g in enumerate(r["grid"]):
                    row = {"sample": sample, "task": task, "net": r["net"], "feature_set": r["feature_set"],
                           "validity": r["validity"], "penalty": g["penalty"], "sk_param": g["sk_param"],
                           **{f"val_{k}": v for k, v in g["val"].items()}, f"train_{main_m}": g[f"train_{main_m}"],
                           "n_iter": g["n_iter"], "converged": g["converged"], "fit_seconds": g["fit_seconds"],
                           "selected": gi == best, "n_train": r["n_train"], "n_val": r["n_val"],
                           "n_features": r["n_features"]}
                    grid_rows.append(row)
                entries.append((cfg_label(r), r, r["_pred"][best], best))
            point, boot = {}, {}
            for label, r, pred, best in entries:
                point[label] = PL.all_metrics(task, yva, pred)
                boot[label] = PL.weighted_metrics(task, yva, pred, W)
            blab = cfg_label({"net": CTRL_PRIMARY, "sample": sample, "feature_set": "", "validity": ""})
            for label, r, pred, best in entries:
                row = {"sample": sample, "task": task, "config": label,
                       "net": "constant" if r is None else r["net"], "feature_set": "" if r is None else r["feature_set"],
                       "validity": "" if r is None else r["validity"], "n_train": len(tr), "n_val": len(va),
                       "n_features": 0 if r is None else r["n_features"],
                       "penalty": np.nan if r is None else r["grid"][best]["penalty"],
                       "penalty_index": -1 if r is None else best,
                       "at_grid_edge": False if r is None else best in (0, 12),
                       "n_nonconverged_in_grid": 0 if r is None else sum(not g["converged"] for g in r["grid"]),
                       "selected_converged": True if r is None else bool(r["grid"][best]["converged"]),
                       "main_metric": main_m}
                for k, v in point[label].items():
                    lo, hi = PL.percentile_interval(boot[label][k])
                    row[k] = v
                    row[k + "_lo"] = lo
                    row[k + "_hi"] = hi
                for ref_name, ref in (("constant", "constant"), ("brightness", blab)):
                    if ref not in boot:
                        continue
                    d = boot[label][main_m] - boot[ref][main_m]
                    lo, hi = PL.percentile_interval(d)
                    row[f"delta_{main_m}_vs_{ref_name}"] = point[label][main_m] - point[ref][main_m]
                    row[f"delta_{main_m}_vs_{ref_name}_lo"] = lo
                    row[f"delta_{main_m}_vs_{ref_name}_hi"] = hi
                res_rows.append(row)
            # selected predictions per clump
            pdf = pd.DataFrame({"clump_id": ids_va, "y": yva})
            for label, r, pred, best in entries:
                pdf[label] = pred
            pdf.to_csv(out / f"val_predictions_{sample}_{task}{a.tag}.csv", index=False, float_format="%.10g")
            print(sample, task, "n_train", len(tr), "n_val", len(va), "constant", const_val, flush=True)
    pd.DataFrame(grid_rows).to_csv(out / f"grid_results{a.tag}.csv", index=False, float_format="%.10g")
    res = pd.DataFrame(res_rows)
    res.to_csv(out / f"results_validation{a.tag}.csv", index=False, float_format="%.10g")
    res[res.net.isin(["constant"]) == False].to_csv(out / f"selected_configs{a.tag}.csv", index=False, float_format="%.10g",
                                                     columns=["sample", "task", "config", "penalty", "penalty_index",
                                                              "at_grid_edge", "n_features", "n_train", "n_val",
                                                              "n_nonconverged_in_grid", "selected_converged"])
    summary["max_abs_discrepancy_stored_vs_recomputed_grid_metrics"] = max_metric_discrepancy
    summary["seconds"] = round(time.time() - t0, 1)
    (out / f"aggregate_summary{a.tag}.json").write_text(json.dumps(summary, indent=2))
    write_tables(res, out / f"results_tables{a.tag}.md")
    print(json.dumps(summary))


def fmt(v, lo=None, hi=None, d=4):
    if lo is None:
        return f"{v:.{d}f}"
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def write_tables(res: pd.DataFrame, path: Path) -> None:
    lines = []
    for sample in SAMPLES:
        for task in PL.TASKS:
            sub = res[(res["sample"] == sample) & (res.task == task)]
            main_m = PL.TASK_MAIN_METRIC[task]
            others = [m for m in PL.TASK_METRICS[task] if m != main_m]
            lines.append(f"### Sample {sample}, task {task} (validation clumps {int(sub.n_val.iloc[0]):,}; training {int(sub.n_train.iloc[0]):,})\n")
            hdr = ["Configuration", "features", "penalty", main_m + " [95% CI]", f"diff vs constant [95% CI]",
                   f"diff vs brightness-only [95% CI]"] + others
            lines.append("| " + " | ".join(hdr) + " |")
            lines.append("|" + "|".join(["---"] + ["---:"] * (len(hdr) - 1)) + "|")
            for _, r in sub.iterrows():
                dc = (fmt(r[f"delta_{main_m}_vs_constant"], r[f"delta_{main_m}_vs_constant_lo"], r[f"delta_{main_m}_vs_constant_hi"])
                      if r["config"] != "constant" else "-")
                db = (fmt(r[f"delta_{main_m}_vs_brightness"], r[f"delta_{main_m}_vs_brightness_lo"], r[f"delta_{main_m}_vs_brightness_hi"])
                      if r["config"] not in ("constant", "brightness-only") else "-")
                pen = "-" if np.isnan(r["penalty"]) else f"{r['penalty']:.3g}" + ("*" if r["at_grid_edge"] else "")
                lines.append("| " + " | ".join([r["config"], str(int(r["n_features"])) if r["n_features"] else "-", pen,
                                                fmt(r[main_m], r[main_m + "_lo"], r[main_m + "_hi"]), dc, db]
                                               + [fmt(r[m], r[m + "_lo"], r[m + "_hi"], 3) for m in others]) + " |")
            lines.append("")
    lines.append("`*` = selected penalty is the first or last value of the grid.  Differences: configuration minus reference "
                 "(negative = better for log loss and RMSE), paired over the same bootstrap resamples.\n")
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
