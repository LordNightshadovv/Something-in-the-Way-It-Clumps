#!/usr/bin/env python3
"""Stage 4 (Mac, light): reproduction check of the 21 November frozen validation scores.

The six frozen cell-D models (presence, binary class, mean-class regression; LightGBM and random forest) were refit by
stage 2 on the full original catalogue training set ("own") and scored on the full original catalogue validation set.
Here they are compared with the frozen validation predictions of the 21 November run
(Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/{key}_validation.csv) and with the validation scores recorded in
that run's metrics.json (ONLY the "validation" entries and "validation_rows" are read from it; no test entry is accessed).
This check is not part of the comparison.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import cr_common as C

sys.path.insert(0, str(C.PROBE_RUN / "scripts"))
import probe_lib as PL                                    # noqa: E402

OUT = C.RUN / "outputs"
FROZEN = C.FROZEN_RUN / "cell_D_frozen_test_v1"
KEYS = [("presence", "lightgbm"), ("presence", "random_forest"), ("binary_class", "lightgbm"),
        ("binary_class", "random_forest"), ("mean_class", "lightgbm"), ("mean_class", "random_forest")]

recorded_all = json.loads((FROZEN / "metrics.json").read_text())["models"]
recorded = {k: {"validation_rows": v["validation_rows"], "validation": v["validation"]} for k, v in recorded_all.items()}
del recorded_all                                            # nothing but validation entries is used below

rows, detail = [], {}
for task, fam in KEYS:
    fkey = f"{C.TASK_TO_CAT[task]}_{fam}"
    fz = pd.read_csv(FROZEN / f"{fkey}_validation.csv", dtype={"clump_id": "string"}, float_precision="round_trip")
    rf = pd.read_csv(OUT / "cat_preds" / f"own__{task}__{fam}.csv", dtype={"clump_id": "string"}, float_precision="round_trip")
    ids_equal = bool(fz.clump_id.astype(str).equals(rf.clump_id.astype(str)))
    y_equal = bool(np.array_equal(fz.observed.to_numpy(float), rf.y.to_numpy(float)))
    rec = recorded[fkey]
    d = {"key": fkey, "task": task, "estimator": fam, "n_rows": int(len(fz)), "recorded_validation_rows": rec["validation_rows"],
         "ids_equal": ids_equal, "labels_equal": y_equal}
    y = fz.observed.to_numpy(float)
    if task == "mean_class":
        raw_diff = np.abs(fz.raw_prediction.to_numpy() - rf.raw_prediction.to_numpy())
        pred_diff = np.abs(fz.predicted.to_numpy() - rf.predicted.to_numpy())
        d.update(max_abs_diff_raw_prediction=float(raw_diff.max()), max_abs_diff_bounded_prediction=float(pred_diff.max()),
                 bit_identical=bool(np.array_equal(fz.raw_prediction.to_numpy(), rf.raw_prediction.to_numpy())))
        for lab, pr in (("frozen_csv", fz.predicted.to_numpy()), ("refit", rf.predicted.to_numpy())):
            res = pr - y
            d[f"{lab}_mse"] = float(np.mean(res ** 2))
            d[f"{lab}_rmse"] = float(np.sqrt(np.mean(res ** 2)))
            d[f"{lab}_mae"] = float(np.mean(np.abs(res)))
        d["clipped_count_frozen_csv"] = int(np.count_nonzero(fz.raw_prediction.to_numpy() != fz.predicted.to_numpy()))
        d["clipped_count_refit"] = int(np.count_nonzero(rf.raw_prediction.to_numpy() != rf.predicted.to_numpy()))
        r = rec["validation"]
        d.update(recorded_mse=r["mse"], recorded_rmse=r["rmse"], recorded_mae=r["mae"], recorded_clipped_count=r["clipped_count"],
                 frozen_csv_rmse_minus_recorded=d["frozen_csv_rmse"] - r["rmse"], refit_rmse_minus_recorded=d["refit_rmse"] - r["rmse"])
    else:
        pf, pr = fz.probability_class_1.to_numpy(), rf.probability_class_1.to_numpy()
        diff = np.abs(pf - pr)
        lab_f, lab_r = (pf > 0.5).astype(int), (pr > 0.5).astype(int)
        assert np.array_equal(fz.predicted.to_numpy(int), lab_f)          # frozen label rule = probability > 0.5
        d.update(max_abs_diff_probability=float(diff.max()), mean_abs_diff_probability=float(diff.mean()),
                 n_rows_with_probability_difference_gt_1em6=int((diff > 1e-6).sum()),
                 bit_identical=bool(np.array_equal(pf, pr)), n_label_flips=int((lab_f != lab_r).sum()))
        for lab, pp, ll in (("frozen_csv", pf, lab_f), ("refit", pr, lab_r)):
            rep = classification_report(y, ll, labels=[0, 1], output_dict=True, zero_division=0)
            d[f"{lab}_accuracy"] = float(np.mean(ll == y))
            d[f"{lab}_macro_f1"] = rep["macro avg"]["f1-score"]
            d[f"{lab}_class1_recall"] = rep["1"]["recall"]
            d[f"{lab}_confusion_true_by_pred"] = confusion_matrix(y, ll, labels=[0, 1]).tolist()
            d[f"{lab}_log_loss"] = PL.log_loss(y, pp)
            d[f"{lab}_average_precision"] = PL.average_precision(y, pp)
        r = rec["validation"]
        d.update(recorded_accuracy=r["accuracy"], recorded_macro_f1=r["macro_f1"], recorded_class1_recall=r["class1_recall"],
                 recorded_confusion=r["confusion_matrix_true_by_predicted_0_1"],
                 frozen_csv_matches_recorded=bool(abs(d["frozen_csv_accuracy"] - r["accuracy"]) < 1e-12 and
                                                  abs(d["frozen_csv_macro_f1"] - r["macro_f1"]) < 1e-12 and
                                                  d["frozen_csv_confusion_true_by_pred"] == r["confusion_matrix_true_by_predicted_0_1"]),
                 refit_matches_recorded=bool(abs(d["refit_accuracy"] - r["accuracy"]) < 1e-12 and
                                             abs(d["refit_macro_f1"] - r["macro_f1"]) < 1e-12 and
                                             d["refit_confusion_true_by_pred"] == r["confusion_matrix_true_by_predicted_0_1"]))
    rows.append(d)

# the spread of the frozen presence LightGBM (CUDA build) over N refits of the identical configuration on identical data
rep = {}
for name in ("own", "shared_B", "shared_A"):
    z = np.load(OUT / "cat_preds_repeats" / f"{name}__presence__lightgbm_repeats.npz", allow_pickle=True)
    P, y = z["probability_class_1"], z["y"].astype(float)
    ll = np.array([PL.log_loss(y, p) for p in P])
    acc = np.array([PL.accuracy(y, p) for p in P])
    pairwise = float(max(np.max(np.abs(P[i] - P[j])) for i in range(len(P)) for j in range(i)))
    rep[name] = {"n_repeats": int(len(P)), "n_validation_rows": int(P.shape[1]),
                 "log_loss_min": float(ll.min()), "log_loss_median": float(np.median(ll)), "log_loss_max": float(ll.max()),
                 "log_loss_sd": float(ll.std(ddof=1)), "accuracy_min": float(acc.min()), "accuracy_max": float(acc.max()),
                 "max_pairwise_abs_probability_difference": pairwise,
                 "first_repeat_log_loss": float(ll[0])}
    if name == "own":
        fz = pd.read_csv(FROZEN / "presence_lightgbm_validation.csv", float_precision="round_trip")
        pf = fz.probability_class_1.to_numpy()
        rep[name]["frozen_21_nov_log_loss"] = PL.log_loss(y, pf)
        rep[name]["frozen_21_nov_accuracy"] = PL.accuracy(y, pf)
        rep[name]["max_abs_diff_frozen_vs_each_repeat_min"] = float(min(np.max(np.abs(pf - p)) for p in P))
        rep[name]["max_abs_diff_frozen_vs_each_repeat_max"] = float(max(np.max(np.abs(pf - p)) for p in P))
        rep[name]["frozen_log_loss_rank_among_repeats"] = int((ll < rep[name]["frozen_21_nov_log_loss"]).sum())

C.write_json(OUT / "reproduction_check.json", {"models": rows, "presence_lightgbm_gpu_repeats": rep,
             "determinism_two_fits": json.loads((OUT / "cat_determinism.json").read_text()),
             "note": "validation entries of metrics.json only; no test entry or test file accessed"})
pd.set_option("display.width", 250)
df = pd.DataFrame(rows)
show = [c for c in ("key", "n_rows", "ids_equal", "labels_equal", "bit_identical", "max_abs_diff_probability",
                    "max_abs_diff_raw_prediction", "n_label_flips", "frozen_csv_matches_recorded", "refit_matches_recorded",
                    "frozen_csv_accuracy", "refit_accuracy", "recorded_accuracy", "frozen_csv_rmse", "refit_rmse", "recorded_rmse") if c in df]
print(df[show].to_string())
print(json.dumps(rep, indent=1))
