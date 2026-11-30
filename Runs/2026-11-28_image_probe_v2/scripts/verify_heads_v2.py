#!/usr/bin/env python3
"""Reload every saved probe head and check it against the fit it came from (pt10, after ``fit_probe_v2.py``; train / validation only).

Written and run on 2026-11-29 by the Claude Sonnet subagent that ran the round-3 training (README, "Round 3 training run").

For every configuration of ``<work>/fits``: the saved head (``v2_heads.SavedHead``, ``np.load(allow_pickle=False)``, the npz SHA-256 checked
against its sidecar) is applied to the validation rows of the SAME feature / brightness files the fit used, and the raw validation
prediction of every saved penalty is compared with ``val_pred_raw`` of the fit (``fits/<key>.npz``).  The standardisation stored in the head
is also compared with the one recomputed from the training rows.  Writes ``<work>/outputs/heads_verification_v2.json``.

Usage: PROBE_WORK_V2=$PWD python -I scripts/verify_heads_v2.py --heads Models/round3_post_antigravity/image_probe_v2/<run-id>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_probe_v2 as FP      # noqa: E402
import v2_heads as HD          # noqa: E402
import v2_lib as V             # noqa: E402

WORK = Path(os.environ.get("PROBE_WORK_V2", Path.home() / "astro-probe-20261128"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--heads", type=Path, required=True)
    ap.add_argument("--tol", type=float, default=1e-12)
    a = ap.parse_args()
    ws = FP.Workspace(a.work)
    t0 = time.time()
    recs = sorted(a.work.joinpath("fits").glob("*.json"))
    rows, worst, worst_std, n_heads, problems = [], 0.0, 0.0, 0, []
    cache = {}
    for jf in recs:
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
        z = np.load(a.work / "fits" / f"{spec.key()}.npz")
        pred = z["val_pred_raw"]
        Ftr, Fva = (None if F is None else F[tr]), (None if F is None else F[va])
        area_tr = None if spec.area == "none" else logn[tr]
        area_va = None if spec.area == "none" else logn[va]
        mu, sd, area_scale = V.standardization_params(Ftr, area_tr, spec.area)
        d_std = max(float(np.max(np.abs(head.a["feature_mean"] - mu))) if mu.size else 0.0,
                    float(np.max(np.abs(head.a["feature_scale"] - sd))) if sd.size else 0.0, abs(float(head.a["area_scale"]) - float(area_scale)))
        d = 0.0
        for row, gi in enumerate(head.grid_index.tolist()):
            p = head.predict_raw(Fva, area_va, row)
            d = max(d, float(np.max(np.abs(p - pred[gi]))))
        n_heads += len(head.grid_index)
        worst, worst_std = max(worst, d), max(worst_std, d_std)
        if d > a.tol or d_std > 0.0 or fit["label_version"] != side["label_version"] or fit["primary_variant"] != side["primary_variant"]:
            problems.append({"key": spec.key(), "max_abs_diff_prediction": d, "max_abs_diff_standardisation": d_std})
        rows.append({"key": spec.key(), "n_saved_penalties": int(len(head.grid_index)), "max_abs_diff_prediction": d, "max_abs_diff_standardisation": d_std})
    out = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "n_configurations": len(recs), "n_penalty_heads_checked": n_heads,
           "tolerance_prediction": a.tol, "max_abs_diff_prediction_over_all": worst, "max_abs_diff_standardisation_over_all": worst_std,
           "n_problems": len(problems), "problems": problems[:20], "seconds": round(time.time() - t0, 1), "rows": rows}
    (a.work / "outputs/heads_verification_v2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
