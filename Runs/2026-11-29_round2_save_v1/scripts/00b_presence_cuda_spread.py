#!/usr/bin/env python3
"""Environment check: does the new venv's CUDA LightGBM show the same run-to-run spread as round 2?

The frozen presence LightGBM (800 rounds, 25 leaves, CUDA) is not bit-reproducible: round 2 refit it 20 times
(`02b_presence_gpu_repeats.py`) and the predictions differed by up to 0.12.  This script repeats that experiment (same frozen
`fit_model`, seed 42, jobs 4, device cuda, `own` cohort: the full original training set) N times in THIS environment and compares the
validation log loss and the predictions with round 2's 20 repeats.  Validation only; nothing is saved but a small json (no model).

Usage (pt10, new venv):  python scripts/00b_presence_cuda_spread.py --inputs inputs --orig-dir orig --ref-repeats <round-2 cat_preds_repeats>
                                                                     --ref-preds ref/cat_preds --out env_presence_spread.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

import r2s_common as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--orig-dir", default=None)
    ap.add_argument("--ref-repeats", required=True, help="round-2 outputs/cat_preds_repeats (the npz is read with allow_pickle=False, one key)")
    ap.add_argument("--ref-preds", required=True, help="round-2 outputs/cat_preds (for the labels)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    extra = [Path(a.orig_dir)] if a.orig_dir else []
    fm = C.frozen_model(extra)
    import importlib.util
    spec = importlib.util.spec_from_file_location("cat_save", str(HERE / "01_catalogue_save.py"))
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)
    cs.fit_model = fm.fit_model
    inputs = Path(a.inputs)
    C.verify_pinned(inputs, C.PINNED_CATALOGUE_INPUTS, required=["frozen_configs.json", "catalogue_presence_train.csv", "catalogue_presence_validation.csv"])
    cfg = json.loads((inputs / "frozen_configs.json").read_text())["configs"]["presence_lightgbm"]
    assert cfg["device"] == "cuda" and cfg["seed"] == 42
    tr, va = cs.load_split(inputs, "presence", "train"), cs.load_split(inputs, "presence", "validation")
    y = va.y.to_numpy(float)
    preds = []
    t0 = time.time()
    for r in range(a.n):
        model, meta, cat_task = cs.fit_one("presence", cfg, tr, cfg["seed"])
        preds.append(cs.predict(model, cat_task, va)["probability_class_1"])
    P = np.array(preds)
    ll = np.array([C.log_loss(y, p) for p in P])
    with np.load(Path(a.ref_repeats) / "own__presence__lightgbm_repeats.npz", allow_pickle=False) as z:
        R = z["probability_class_1"]                         # only this key is read (the clump_id key of that file is a pickled object array)
    ref = C.read_input_csv(Path(a.ref_preds) / "own__presence__lightgbm.csv", dtype={"clump_id": str}, float_precision="round_trip")
    assert np.array_equal(ref.y.to_numpy(float), y)
    llr = np.array([C.log_loss(y, p) for p in R])

    def stat(v):
        return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}

    pair_new = [float(np.max(np.abs(P[i] - P[j]))) for i in range(len(P)) for j in range(i)]
    pair_ref = [float(np.max(np.abs(R[i] - R[j]))) for i in range(len(R)) for j in range(i)]
    cross = [float(np.max(np.abs(P[i] - R[j]))) for i in range(len(P)) for j in range(len(R))]
    out = {"cohort": "own", "task": "presence", "n_repeats_new": int(len(P)), "n_repeats_round2": int(len(R)),
           "log_loss_new_env": stat(ll), "log_loss_round2_repeats": stat(llr),
           "difference_of_means": float(ll.mean() - llr.mean()),
           "difference_of_means_in_pooled_sd": float((ll.mean() - llr.mean()) / np.sqrt(0.5 * (ll.var(ddof=1) + llr.var(ddof=1)))),
           "max_abs_pred_diff_within_new_env_pairs": {"median": float(np.median(pair_new)), "max": float(max(pair_new))},
           "max_abs_pred_diff_within_round2_pairs": {"median": float(np.median(pair_ref)), "max": float(max(pair_ref))},
           "max_abs_pred_diff_new_vs_round2_pairs": {"median": float(np.median(cross)), "max": float(max(cross)), "min": float(min(cross))},
           "seconds": round(time.time() - t0, 1), "environment": C.capture_env()}
    print(json.dumps(out, indent=1))
    if a.out:
        C.write_json(a.out, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
