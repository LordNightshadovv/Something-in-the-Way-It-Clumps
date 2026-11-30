#!/usr/bin/env python3
"""Reload every saved shared-train head and check it against the fit it came from (pt10, after ``01_refit_shared_train.py``; train / validation only).

Like ``verify_heads_v2.py`` of the frozen run, but on the SHARED cohort rows: for every configuration the saved head (``v2_heads.SavedHead``,
``np.load(allow_pickle=False)``, npz SHA-256 against its sidecar) is applied to the shared-validation rows of the same feature / brightness
files, and the raw prediction of every saved penalty is compared with ``val_pred_raw`` of the fit; the standardisation stored in the head is compared
with the one recomputed from the shared-train rows (must be exact); the head's recorded ``n_train`` / ``n_val`` must be the shared cohort sizes.
Writes ``<work>/outputs/heads_verification_shared_train.json``.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path.home() / "astro-probe-20261129-shared-train")
    ap.add_argument("--probe-work", type=Path, default=Path.home() / "astro-probe-20261128")
    ap.add_argument("--membership", type=Path, default=None)
    ap.add_argument("--frozen-scripts", type=Path, default=None)
    ap.add_argument("--heads", type=Path, required=True)
    ap.add_argument("--tol", type=float, default=1e-12)
    a = ap.parse_args()
    import numpy as np
    import st_lib as S
    FP, V, HD, LB, M = S.load_probe_modules(a.frozen_scripts)
    ws = S.make_workspace_class(FP)(a.probe_work, a.work / "fits", S.read_membership(a.membership))
    t0 = time.time()
    rows, worst, worst_std, n_heads, problems, cache = [], 0.0, 0.0, 0, [], {}
    for jf in sorted((a.work / "fits").glob("*.json")):
        fit = json.loads(jf.read_text())
        spec = V.Spec(**fit["spec"])
        side = json.loads((a.heads / f"{spec.key()}.json").read_text())
        head = HD.SavedHead(a.heads / f"{spec.key()}.npz", expected_sha256=side["npz_sha256"])
        gk = (spec.sample, spec.buffer, spec.family, spec.variant, spec.rep, spec.net, spec.ln, spec.featset)
        if gk not in cache:
            cache.clear()
            cache[gk] = ws.matrix(spec)
        F = cache[gk]
        logn = ws.logn(spec.sample, spec.buffer)
        tr, va, y = ws.task_rows(spec.sample, spec.buffer, spec.task)
        pred = np.load(a.work / "fits" / f"{spec.key()}.npz")["val_pred_raw"]
        Ftr, Fva = (None if F is None else F[tr]), (None if F is None else F[va])
        area_tr = None if spec.area == "none" else logn[tr]
        area_va = None if spec.area == "none" else logn[va]
        mu, sd, area_scale = V.standardization_params(Ftr, area_tr, spec.area)
        d_std = max(float(np.max(np.abs(head.a["feature_mean"] - mu))) if mu.size else 0.0,
                    float(np.max(np.abs(head.a["feature_scale"] - sd))) if sd.size else 0.0, abs(float(head.a["area_scale"]) - float(area_scale)))
        d = 0.0
        for row, gi in enumerate(head.grid_index.tolist()):
            d = max(d, float(np.max(np.abs(head.predict_raw(Fva, area_va, row) - pred[gi]))))
        n_heads += len(head.grid_index)
        worst, worst_std = max(worst, d), max(worst_std, d_std)
        n_ok = side["n_train"] == len(tr) == S.COHORT_SIZES[(spec.sample, spec.task)][0] and side["n_val"] == len(va) == S.COHORT_SIZES[(spec.sample, spec.task)][1]
        if d > a.tol or d_std > 0.0 or not n_ok or fit["label_version"] != side["label_version"] or fit["primary_variant"] != side["primary_variant"]:
            problems.append({"key": spec.key(), "max_abs_diff_prediction": d, "max_abs_diff_standardisation": d_std, "n_train_ok": bool(n_ok)})
        rows.append({"key": spec.key(), "n_saved_penalties": int(len(head.grid_index)), "n_train": int(side["n_train"]), "n_val": int(side["n_val"]),
                     "max_abs_diff_prediction": d, "max_abs_diff_standardisation": d_std})
    out = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "n_configurations": len(rows), "n_penalty_heads_checked": n_heads, "tolerance_prediction": a.tol,
           "max_abs_diff_prediction_over_all": worst, "max_abs_diff_standardisation_over_all": worst_std, "n_problems": len(problems),
           "problems": problems[:20], "seconds": round(time.time() - t0, 1), "rows": rows}
    (a.work / "outputs").mkdir(exist_ok=True)
    (a.work / "outputs/heads_verification_shared_train.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
