#!/usr/bin/env python3
"""PATCHED COPY (remediation S1, 2026-11-28) of Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/04_reproduction_check.py.

Differences from the original (the original is SHA-256 recorded in that run's outputs/provenance.json and is NOT edited):
  * The repeats ``.npz`` files are loaded with ``np.load(..., allow_pickle=False)`` (``safe_npz.load_npz_safe``).  Only the numeric
    members (``probability_class_1``, ``y``) are read, so the legacy files (whose ``clump_id`` member is a ``dtype=object`` pickle)
    still load without enabling pickle.
  * If the ``clump_id`` member of a legacy object-dtype file is wanted (an added id-alignment check for "own"), it is loaded only
    through ``safe_npz.load_legacy_object_npz_verified``: the file's full SHA-256 must equal the value pinned below
    (``LEGACY_NPZ_SHA256``, copied from the run's outputs/provenance.json) BEFORE ``allow_pickle=True`` is used.  Files written by the
    patched ``02b_presence_gpu_repeats.py`` (``<U32`` ids) never need pickle.
  * Reads from ``--run-outputs`` (default: the original run's outputs, read-only) and writes ONLY to ``--out-json`` (default:
    Runs/2026-11-28_security_fixes_v1/outputs/04_reproduction_check/reproduction_check.json); the original ``reproduction_check.json``
    is never overwritten.
  * ``cr_common`` (constants, ``write_json``) is imported UNMODIFIED from the original scripts directory by path
    (``ORIGINAL_SCRIPTS``).  The module-level code was wrapped in ``main()``.  Metrics and checks are unchanged EXCEPT the hard-label
    rule of the repeats' accuracy (added in the 2026-11-28 fix pass, audit M6): ``accuracy`` below uses the STRICT scikit-learn rule
    ``p > 0.5`` (an exact tie is class 0) instead of ``probe_lib.accuracy``'s ``p >= 0.5`` (``rep[...]["accuracy_min"|"accuracy_max"|
    "frozen_21_nov_accuracy"]``).  The classification block of ``models`` already used ``p > 0.5`` (and asserts it equals the frozen
    csv's saved label).  Reproduction of the original ``reproduction_check.json`` is NOT affected: none of the LightGBM probability
    vectors it scores (20 repeats x 3 cohorts, and the frozen 21 November vector) has an exact 0.5, so the two rules give the same
    numbers, bit for bit (``tests/test_reproduction_check_accuracy.py`` recomputes them from validation-only files and compares with the saved json).
    There is deliberately no parity switch: a vector WITH exact ties should be scored strictly.

Original docstring:
Stage 4 (Mac, light): reproduction check of the 21 November frozen validation scores.

The six frozen cell-D models (presence, binary class, mean-class regression; LightGBM and random forest) were refit by
stage 2 on the full original catalogue training set ("own") and scored on the full original catalogue validation set.
Here they are compared with the frozen validation predictions of the 21 November run
(Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/{key}_validation.csv) and with the validation scores recorded in
that run's metrics.json (ONLY the "validation" entries and "validation_rows" are read from it; no test entry is accessed).
This check is not part of the comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                                   # patched/catalogue_rerun_shared_v1 -> patched -> run -> Runs -> project
ORIGINAL_SCRIPTS = ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1" / "scripts"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ORIGINAL_SCRIPTS))                # cr_common, unmodified

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import cr_common as C                                      # noqa: E402  (original, unmodified)
from safe_npz import UnpinnedLegacyFile, load_legacy_object_npz_verified, load_npz_safe   # noqa: E402

# Full SHA-256 of the three legacy repeats files (object-dtype clump_id), from the run's outputs/provenance.json
# ("outputs_sha256 ..." section).  A legacy file is unpickled only if it equals one of these.
LEGACY_NPZ_SHA256 = {
    "own__presence__lightgbm_repeats.npz": "f405ed6e5e7c5554bd16f0acb4e24c68443f66031d7e6b0073e0330ef34738fb",
    "shared_A__presence__lightgbm_repeats.npz": "77f8112a6b5e100b13a2881b70c77c2b110a794e432c8832dea2554e8abfb099",
    "shared_B__presence__lightgbm_repeats.npz": "3bbe1c2659666e6846adde531d5072459c8b01e7ca140a8fe9ecd9d212c1c74c",
}
KEYS = [("presence", "lightgbm"), ("presence", "random_forest"), ("binary_class", "lightgbm"),
        ("binary_class", "random_forest"), ("mean_class", "lightgbm"), ("mean_class", "random_forest")]
DEFAULT_OUT_JSON = HERE.parents[1] / "outputs" / "04_reproduction_check" / "reproduction_check.json"


def accuracy(y, p, thr: float = 0.5) -> float:
    """Accuracy of the hard label ``p > thr`` (STRICT: an exact tie is class 0, as scikit-learn's ``predict`` does).

    Replaces ``probe_lib.accuracy`` (``p >= thr``) of the original script; every other metric still comes from ``probe_lib``."""
    return float(np.mean((np.asarray(p, dtype=np.float64) > thr) == (np.asarray(y) > 0.5)))


def load_repeats_numeric(path):
    """(probability_class_1 [repeats x rows], y) with allow_pickle=False; works on legacy files (clump_id is not touched)."""
    z = load_npz_safe(path, keys=("probability_class_1", "y"))
    return z["probability_class_1"], z["y"].astype(float)


def load_repeats_ids(path, pinned=LEGACY_NPZ_SHA256):
    """Clump ids of a repeats file as ``<U32``: no pickle for new files; hash-verified pickle path for legacy files."""
    try:
        return load_npz_safe(path, keys=("clump_id",))["clump_id"], "<U32 (allow_pickle=False)"
    except ValueError:                                     # numpy: "Object arrays cannot be loaded when allow_pickle=False"
        ids = load_legacy_object_npz_verified(path, pinned, keys=("clump_id",))["clump_id"]
        return ids, "legacy object npz; SHA-256 verified against the pinned value before allow_pickle=True"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-outputs", type=Path, default=C.RUN / "outputs", help="outputs/ of the original run (read only)")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON, help="where reproduction_check.json is written (never the original)")
    args = ap.parse_args(argv)
    OUT = args.run_outputs
    if args.out_json.exists():
        raise SystemExit(f"refusing to overwrite {args.out_json}")
    if args.out_json.resolve().is_relative_to(C.RUN.resolve()):
        raise SystemExit("refusing to write inside the original run directory")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(C.PROBE_RUN / "scripts"))
    import probe_lib as PL                                    # noqa: E402

    FROZEN = C.FROZEN_RUN / "cell_D_frozen_test_v1"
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
        path = OUT / "cat_preds_repeats" / f"{name}__presence__lightgbm_repeats.npz"
        P, y = load_repeats_numeric(path)                      # S1: allow_pickle=False
        ll = np.array([PL.log_loss(y, p) for p in P])
        acc = np.array([accuracy(y, p) for p in P])
        pairwise = float(max(np.max(np.abs(P[i] - P[j])) for i in range(len(P)) for j in range(i)))
        rep[name] = {"n_repeats": int(len(P)), "n_validation_rows": int(P.shape[1]),
                     "log_loss_min": float(ll.min()), "log_loss_median": float(np.median(ll)), "log_loss_max": float(ll.max()),
                     "log_loss_sd": float(ll.std(ddof=1)), "accuracy_min": float(acc.min()), "accuracy_max": float(acc.max()),
                     "max_pairwise_abs_probability_difference": pairwise,
                     "first_repeat_log_loss": float(ll[0])}
        if name == "own":
            fz = pd.read_csv(FROZEN / "presence_lightgbm_validation.csv", float_precision="round_trip", dtype={"clump_id": str})
            pf = fz.probability_class_1.to_numpy()
            rep[name]["frozen_21_nov_log_loss"] = PL.log_loss(y, pf)
            rep[name]["frozen_21_nov_accuracy"] = accuracy(y, pf)
            rep[name]["max_abs_diff_frozen_vs_each_repeat_min"] = float(min(np.max(np.abs(pf - p)) for p in P))
            rep[name]["max_abs_diff_frozen_vs_each_repeat_max"] = float(max(np.max(np.abs(pf - p)) for p in P))
            rep[name]["frozen_log_loss_rank_among_repeats"] = int((ll < rep[name]["frozen_21_nov_log_loss"]).sum())
            # added in the patched copy: the repeats' row order equals the frozen validation file's (needs the id member)
            ids, how = load_repeats_ids(path)
            rep[name]["clump_id_member_loaded_as"] = how
            rep[name]["ids_equal_to_frozen_validation_file"] = bool(ids.astype(str).tolist() == fz.clump_id.astype(str).tolist())

    C.write_json(args.out_json, {"models": rows, "presence_lightgbm_gpu_repeats": rep,
                 "determinism_two_fits": json.loads((OUT / "cat_determinism.json").read_text()),
                 "note": "validation entries of metrics.json only; no test entry or test file accessed; patched copy "
                         "(allow_pickle=False for the repeats files); original reproduction_check.json not touched"})
    pd.set_option("display.width", 250)
    df = pd.DataFrame(rows)
    show = [c for c in ("key", "n_rows", "ids_equal", "labels_equal", "bit_identical", "max_abs_diff_probability",
                        "max_abs_diff_raw_prediction", "n_label_flips", "frozen_csv_matches_recorded", "refit_matches_recorded",
                        "frozen_csv_accuracy", "refit_accuracy", "recorded_accuracy", "frozen_csv_rmse", "refit_rmse", "recorded_rmse") if c in df]
    print(df[show].to_string())
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
