#!/usr/bin/env python3
"""Environment check of the round-2 save-run venv on pt10 (Python 3.11, LightGBM 4.6.0 built with CUDA).

Records the package versions, the SHA-256 of lib_lightgbm.so (round 1 and round 2 trained with the binary whose SHA-256 is
77f73279...; recorded in Models/round1.../frozen_snapshot/training_environment.txt and Runs/2026-11-27_catalogue_rerun_shared_v1/
outputs/env_catalogue.json), and three functional checks on a small synthetic dataset (no project data):

  1. LightGBM with device_type='cuda' trains (the CUDA build works on this GPU) and two identical CUDA fits are compared;
  2. LightGBM with device_type='cpu', deterministic=True, force_col_wise=True (what round 3 will use) trains and is bit-identical
     across repeats and across n_jobs;
  3. a scikit-learn random forest is bit-identical across repeats and n_jobs.

Usage:  ~/astro-r2save-20261129/venv/bin/python scripts/00_check_env.py [--out env_check.json]
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

ROUND2_LIB_SHA256 = "77f732793f3b723b64d461f4458e65207f58f628d0d41f04264ce7aff4abaad9"     # env_catalogue.json (round 2)


def synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 14))
    X[rng.random(X.shape) < 0.1] = np.nan                         # LightGBM treats missing values natively
    z = np.nan_to_num(X[:, 0]) - 0.5 * np.nan_to_num(X[:, 1]) + rng.normal(scale=0.5, size=n)
    return X, (z > 0).astype(int), z


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import lightgbm as lgb
    import pandas, scipy, sklearn, joblib
    from sklearn.ensemble import RandomForestClassifier

    so = Path(lgb.__file__).parent / "lib" / "lib_lightgbm.so"
    import hashlib
    sha = hashlib.sha256(so.read_bytes()).hexdigest()
    res = {"captured": time.strftime("%Y-%m-%d %H:%M:%S %z"), "python": sys.version, "executable": sys.executable,
           "platform": platform.platform(),
           "versions": {"numpy": np.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
                        "scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__, "joblib": joblib.__version__},
           "lib_lightgbm_so": {"path": str(so), "sha256": sha, "bytes": so.stat().st_size,
                               "equals_round2_binary": sha == ROUND2_LIB_SHA256, "round2_sha256": ROUND2_LIB_SHA256},
           "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                        capture_output=True, text=True).stdout.strip()}
    X, y, z = synthetic()
    # 1. CUDA
    cuda = {}
    try:
        preds = []
        for rep in range(2):
            m = lgb.LGBMClassifier(learning_rate=0.2, n_estimators=200, num_leaves=25, objective="binary", device_type="cuda",
                                   random_state=42, n_jobs=4, verbosity=-1).fit(X, y)
            preds.append(m.predict_proba(X)[:, 1])
        cuda = {"trains": True, "max_abs_diff_between_two_cuda_fits": float(np.max(np.abs(preds[0] - preds[1]))),
                "bit_identical_two_fits": bool(np.array_equal(preds[0], preds[1])), "device_type": "cuda"}
    except Exception as e:                                                      # pragma: no cover - reported, not raised
        cuda = {"trains": False, "error": repr(e)[:300]}
    res["cuda_check"] = cuda
    # 2. CPU deterministic
    cpu_preds = {}
    for jobs in (1, 4, 8):
        for rep in range(2):
            m = lgb.LGBMClassifier(learning_rate=0.2, n_estimators=200, num_leaves=25, objective="binary", device_type="cpu",
                                   deterministic=True, force_col_wise=True, random_state=42, n_jobs=jobs, verbosity=-1).fit(X, y)
            cpu_preds[(jobs, rep)] = m.predict_proba(X)[:, 1]
    ref = cpu_preds[(1, 0)]
    res["cpu_deterministic_check"] = {"settings": {"device_type": "cpu", "deterministic": True, "force_col_wise": True},
                                      "bit_identical_across_repeats_and_n_jobs_1_4_8": all(np.array_equal(ref, v) for v in cpu_preds.values()),
                                      "max_abs_diff_vs_cuda_fit": None if not cuda.get("trains") else float(np.max(np.abs(ref - preds[0])))}
    # 3. random forest
    rf = {}
    for jobs in (1, 4):
        rf[jobs] = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=jobs).fit(np.nan_to_num(X), y).predict_proba(np.nan_to_num(X))
    res["random_forest_check"] = {"bit_identical_n_jobs_1_vs_4": bool(np.array_equal(rf[1], rf[4]))}
    res["ok"] = bool(cuda.get("trains")) and res["cpu_deterministic_check"]["bit_identical_across_repeats_and_n_jobs_1_4_8"]
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
