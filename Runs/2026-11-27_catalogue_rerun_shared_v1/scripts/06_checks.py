#!/usr/bin/env python3
"""Stage 6 (Mac, light): independent checks of the outputs.  Plain asserts; the printed lines are the check log.

 1. no test file or test unlock appears in the code of this run (static scan of the scripts' code);
 2. the shared sets recomputed with different code (the frozen loader's own rows intersected with the image labels);
 3. prediction files: ids equal the membership order, no NaN, probabilities in [0, 1];
 4. metrics recomputed with scikit-learn (log loss with eps 1e-15, average precision, accuracy, Brier, balanced accuracy,
    RMSE, MAE) equal results_metrics.csv for every row;
 5. bootstrap: weighted metrics equal metrics of explicit resamples for several resamples;
 6. frozen configuration used by stage 2 equals the frozen sweep receipts; frozen scripts equal the snapshot;
 7. probe pipeline check (refit on the probe's own training clumps reproduces its saved predictions) and the
    reproduction check summary.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, log_loss, mean_absolute_error,
                             mean_squared_error)

import cr_common as C

sys.path.insert(0, str(C.PROBE_RUN / "scripts"))
import probe_lib as PL                                    # noqa: E402

sys.path.insert(0, str(C.FROZEN_SCRIPTS))
import data as FD                                          # noqa: E402

OUT = C.RUN / "outputs"
n_checks = 0


def ok(msg):
    global n_checks
    n_checks += 1
    print(f"ok {n_checks:2d}  {msg}", flush=True)


# 1 ----------------------------------------------------------------------------------------------------------------
bad = re.compile(r"allow_test\s*=\s*True|_test_buffer|test_buffer|y_test|ids_test|X_test|diagnostics_test|X_core_test|"
                 r"partition\s*==\s*[\"']test[\"']|[\"']test[\"']\s*[,)\]]|cutouts_test")
for p in sorted(HERE.glob("*.py")):
    if p.name == "06_checks.py":
        continue
    code = []
    in_doc = False
    for line in p.read_text().splitlines():
        s = line.strip()
        if s.startswith('"""') or s.startswith("'''"):
            if not (s.count('"""') == 2 or s.count("'''") == 2):
                in_doc = not in_doc
            continue
        if in_doc or s.startswith("#"):
            continue
        code.append(line)
    hits = [l for l in code if bad.search(l)]
    assert not hits, (p.name, hits)
ok("no script contains a test file name, a test partition literal or an allow_test unlock (static scan of code lines)")
assert C.PARTITIONS == ("train", "validation")
ok("the partitions this run may name are train and validation only (cr_common.PARTITIONS)")

# 2 ----------------------------------------------------------------------------------------------------------------
members = pd.read_csv(OUT / "shared_sets" / "membership.csv", dtype={"clump_id": str})
counts = pd.read_csv(OUT / "shared_counts.csv")
for s in C.SAMPLES:
    for task in C.TASKS:
        for p in C.PARTITIONS:
            X, y, ids, groups, meta = FD.load_split(C.ROOT, p, C.CELL, C.BUFFER, feature_set="base", complete_physical=True,
                                                    task=C.TASK_TO_CAT[task])
            cat_ids = ids.astype(str).tolist()
            base = C.IMG_RUN / "outputs" / "catalogue_inputs" / s
            yi = pd.read_csv(base / f"y_{p}_buffer_0arcmin.csv", dtype={"clump_id": str})
            tcol, ecol = C.LABEL_COLS[task]
            img_ids = set(yi.clump_id[yi[ecol] & yi[tcol].notna()])
            expect = [c for c in cat_ids if c in img_ids]
            got = members[(members["sample"] == s) & (members.task == task) & (members.partition == p)].clump_id.tolist()
            assert expect == got, (s, task, p)
            row = counts[(counts["sample"] == s) & (counts.task == task) & (counts.partition == p)].iloc[0]
            assert row.shared == len(got) and row.cat_eligible_in_sky_complete_physical == len(cat_ids) \
                and row.img_label_eligible == len(img_ids)
ok("shared sets recomputed from the frozen loader's rows and the image dataset's labels equal the membership file, in order, for every sample, task and partition; the counts table agrees")
for s in C.SAMPLES:
    for task in C.TASKS:
        a = set(members[(members["sample"] == s) & (members.task == task) & (members.partition == "train")].clump_id)
        b = set(members[(members["sample"] == s) & (members.task == task) & (members.partition == "validation")].clump_id)
        assert not (a & b)
ok("shared-train and shared-validation clumps are disjoint")

# 3 ----------------------------------------------------------------------------------------------------------------
for s in C.SAMPLES:
    for task in C.TASKS:
        pf = pd.read_csv(OUT / "predictions" / f"{s}__{task}_shared_validation_predictions.csv", dtype={"clump_id": str})
        ids = members[(members["sample"] == s) & (members.task == task) & (members.partition == "validation")].clump_id.tolist()
        assert pf.clump_id.tolist() == ids and pf.clump_id.is_unique
        assert not pf.isna().any().any()
        cols = [c for c in pf.columns if "__" in c and "raw_unbounded" not in c]
        if C.TASK_TO_CAT[task] != "regression":
            assert all(((pf[c] >= 0) & (pf[c] <= 1)).all() for c in cols), (s, task)
        else:
            catcols = [c for c in cols if "cat_" in c]
            assert all(((pf[c] >= 1) & (pf[c] <= 2)).all() for c in catcols)
ok("per-clump prediction files: ids equal the membership order, unique, no NaN, probabilities in [0, 1], catalogue regression predictions in [1, 2]")

# 4 ----------------------------------------------------------------------------------------------------------------
metrics = pd.read_csv(OUT / "results_metrics.csv")
n_rows = 0
for (s, task), grp in metrics.groupby(["sample", "task"]):
    pf = pd.read_csv(OUT / "predictions" / f"{s}__{task}_shared_validation_predictions.csv", dtype={"clump_id": str})
    y = pf.y.to_numpy(float)
    for _, r in grp.iterrows():
        col = f"{r.group}__{r.method}"
        v = pf[col].to_numpy(float)
        if task == "mean_class":
            ref = {"rmse": mean_squared_error(y, v) ** 0.5, "mae": mean_absolute_error(y, v)}[r.metric]
        else:
            yb = y.astype(int)
            ref = {"log_loss": log_loss(yb, v, eps=1e-15, labels=[0, 1]), "average_precision": average_precision_score(yb, v),
                   "accuracy": accuracy_score(yb, v >= 0.5), "brier": float(np.mean((v - y) ** 2)),
                   "balanced_accuracy": balanced_accuracy_score(yb, v >= 0.5)}[r.metric]
        assert abs(ref - r.value) < 1e-8, (s, task, r.method, r.metric, ref, r.value)
        n_rows += 1
ok(f"{n_rows} reported point estimates equal an independent scikit-learn recomputation (< 1e-8)")

# 5 ----------------------------------------------------------------------------------------------------------------
summ = json.loads((OUT / "aggregate_summary.json").read_text())
SAMPLE_IDX, TASK_IDX = {"B": 0, "A": 1}, {"presence": 0, "binary_class": 1, "mean_class": 2}
for s in C.SAMPLES:
    for task in C.TASKS:
        pf = pd.read_csv(OUT / "predictions" / f"{s}__{task}_shared_validation_predictions.csv")
        y = pf.y.to_numpy(float)
        n = len(y)
        seed = 20261127 + 1000 * SAMPLE_IDX[s] + 10 * TASK_IDX[task]
        assert summ["bootstrap"][f"{s}__{task}"]["seed"] == seed
        W = PL.bootstrap_counts(n, 1000, seed)
        assert (W.sum(axis=1) == n).all()
        col = "headline_shared_train__resnet18"
        v = pf[col].to_numpy(float)
        wm = PL.weighted_metrics(task, y, v, W)
        rng = np.random.default_rng(1)
        for b in rng.choice(1000, 6, replace=False):
            idx = np.repeat(np.arange(n), W[b].astype(int))
            m = PL.all_metrics(task, y[idx], v[idx])
            for k in m:
                assert abs(m[k] - wm[k][b]) < 1e-9, (s, task, k, b)
ok("weighted bootstrap metrics equal the metrics of explicit resamples (6 resamples per sample and task, headline ResNet-18 predictions)")
diffs = pd.read_csv(OUT / "results_paired_differences.csv")
for (s, task), grp in diffs.groupby(["sample", "task"]):
    main = PL.TASK_MAIN_METRIC[task]
    m = metrics[(metrics["sample"] == s) & (metrics.task == task) & (metrics.metric == main)].set_index("method").value
    for _, r in grp.iterrows():
        ref = {"constant": "constant", "catalogue LightGBM (frozen)": "cat_lgbm", "brightness-only": "brightness"}[r.reference]
        if r.group == "secondary_not_part_of_comparison":
            ref = {"constant": "sec_const_probe", "catalogue LightGBM (frozen)": "sec_cat_lgbm", "brightness-only": "sec_brightness"}[r.reference]
        assert abs((m[r.method] - m[ref]) - r.difference) < 1e-9
ok("paired-difference point estimates equal the difference of the point estimates")

# 6 ----------------------------------------------------------------------------------------------------------------
cfg = json.loads((OUT / "pt10_inputs" / "frozen_configs.json").read_text())["configs"]
for task in C.TASKS:
    for fam in ("lightgbm", "random_forest"):
        key = f"{C.TASK_TO_CAT[task]}_{fam}"
        for var in ("own", "shared_B", "shared_A"):
            m = json.loads((OUT / "cat_preds" / f"{var}__{task}__{fam}.json").read_text())
            assert m["parameter_overrides"] == cfg[key]["overrides"] and m["seed"] == 42 and m["device"] == cfg[key]["device"]
            assert m["parameters"] == cfg[key]["parameters"], (key, m["parameters"], cfg[key]["parameters"])
            assert m["selected_features"] == list(FD.BASE_FEATURES) and m["feature_set"] == "base" and m["selection"] == "all"
ok("every catalogue refit used the parameters, overrides, seed 42, device and 14 base features recorded in the frozen sweep receipts")
fh = json.loads((OUT / "verification" / "frozen_script_hashes.json").read_text())
assert all(v["equal"] for v in fh.values())
ok("frozen data.py, model.py, run.py, score_frozen.py, sweep_cell_d.py equal the snapshot's recorded hashes")

# 7 ----------------------------------------------------------------------------------------------------------------
res = json.loads((OUT / "probe_refit_results.json").read_text())
worst = 0.0
for tag, info in res.items():
    for k, v in info.items():
        if k.startswith("pipeline_check__"):
            worst = max(worst, v["max_abs_diff_vs_probe_saved_validation_prediction"])
        if k.startswith("refit_shared__"):
            assert v["converged"]
        if k.startswith("combo_"):
            assert v["selected_converged"]
assert worst == 0.0, worst
ok(f"probe pipeline check: refits on the probe's own training clumps reproduce its saved validation predictions exactly (max |diff| = {worst})")
rc = json.loads((OUT / "reproduction_check.json").read_text())
for d in rc["models"]:
    assert d["ids_equal"] and d["labels_equal"]
    if d["key"] != "presence_lightgbm":
        tol = 1e-8
        v = d.get("max_abs_diff_probability", d.get("max_abs_diff_raw_prediction"))
        assert v < tol, (d["key"], v)
ok("reproduction check: five of six frozen models reproduce the 21 November validation predictions to <= 1e-8; presence LightGBM (CUDA) is reported separately")
print(f"all {n_checks} checks passed")
