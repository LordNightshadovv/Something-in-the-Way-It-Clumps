#!/usr/bin/env python3
"""Stage 2 (pt10; the week-9 runtime: Python 3.11, LightGBM 4.6.0 built with CUDA): the frozen cell-D catalogue
configurations, refit with the frozen `model.fit_model` (unchanged) and the frozen seed and hyper-parameters.

Variants
  shared_B / shared_A : fit on the shared-train clumps of the task (catalogue-eligible AND image-eligible), predict the
                        shared-validation clumps.  THIS IS THE COMPARISON.
  own                 : fit on the full original catalogue training set (as on 21 Nov), predict the full original catalogue
                        validation set.  REPRODUCTION CHECK of the 21 Nov validation scores only; not part of the comparison.

Validation only.  Test files are not on this machine and are not read.  No new tuning: the settings come from the frozen
sweep receipts (`inputs/frozen_configs.json`, written by stage 1 from the hash-checked receipts).  Every LightGBM fit is
repeated once to measure the run-to-run determinism of the GPU build.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "frozen"))

import numpy as np
import pandas as pd

from model import fit_model                     # frozen model.py, unchanged (hash checked below)   # noqa: E402

FROZEN_MODEL_SHA256 = "0ecb592471936ffcaa816d88e7520089f054cedff1fa44489ab679d07a3cfb4f"
IN = WORK / "inputs"
OUT = WORK / "outputs" / "cat_preds"
OUT.mkdir(parents=True, exist_ok=True)
TASKS = ("presence", "binary_class", "mean_class")
TASK_TO_CAT = {"presence": "presence", "binary_class": "classification", "mean_class": "regression"}
FEATURES = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass", "f70_1kpc", "f160_1kpc",
            "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_70_250", "color_250_350"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


assert sha256_file(WORK / "frozen" / "model.py") == FROZEN_MODEL_SHA256, "model.py is not the frozen one"

import lightgbm, sklearn, scipy, joblib          # noqa: E402
lgb_so = Path(lightgbm.__file__).parent / "lib" / "lib_lightgbm.so"
env = {
    "captured": time.strftime("%Y-%m-%d %H:%M:%S %z"), "python": sys.version, "executable": sys.executable,
    "platform": platform.platform(),
    "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
    "lightgbm": lightgbm.__version__, "joblib": joblib.__version__,
    "lib_lightgbm_so_sha256": sha256_file(lgb_so),
    "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip(),
    "frozen_model_py_sha256": FROZEN_MODEL_SHA256,
}
(WORK / "outputs" / "env_catalogue.json").write_text(json.dumps(env, indent=1) + "\n")
log("env:", {k: env[k] for k in ("python", "numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib")})

cfg_all = json.loads((IN / "frozen_configs.json").read_text())["configs"]
members = pd.read_csv(IN / "membership.csv", dtype={"clump_id": str})


def load(task, partition):
    d = pd.read_csv(IN / f"catalogue_{task}_{partition}.csv", dtype={"clump_id": str, "component": str},
                    float_precision="round_trip")
    return d


def fit_one(key, cfg, train, seed):
    X, y = train[FEATURES], train["y"].to_numpy()
    task = cfg["task"]
    cat_task = "regression" if task == "regression" else "classification"
    if cat_task == "classification":
        y = y.astype(np.int8)
    model, meta = fit_model(X, y, train["component"], seed=seed, jobs=cfg["jobs"], device=cfg["device"],
                            estimator=cfg["estimator"], selection="all", feature_set=cfg["feature_set"], task=cat_task,
                            overrides=cfg["overrides"])
    return model, meta, cat_task


def predict(model, cat_task, frame):
    X = frame[FEATURES]
    if cat_task == "regression":
        raw = model.predict_raw(X)
        return {"predicted": np.clip(raw, 1.0, 2.0), "raw_prediction": raw}
    return {"probability_class_1": model.predict_proba(X)[:, 1]}


def write_pred(path, ids, y, preds):
    d = pd.DataFrame({"clump_id": ids, "y": y, **preds})
    d.to_csv(path, index=False, float_format="%.17g")


determinism = {}
summary = []
for task in TASKS:
    tr_all, va_all = load(task, "train"), load(task, "validation")
    for fam in ("lightgbm", "random_forest"):
        key = f"{TASK_TO_CAT[task]}_{fam}".replace("classification", "classification")
        cfg = cfg_all[f"{TASK_TO_CAT[task]}_{fam}"]
        assert cfg["seed"] == 42 and cfg["selection"] == "all" and cfg["feature_set"] == "base"
        variants = [("own", tr_all, va_all)]
        for s in ("B", "A"):
            m_tr = set(members[(members["sample"] == s) & (members.task == task) & (members.partition == "train")].clump_id)
            m_va = set(members[(members["sample"] == s) & (members.task == task) & (members.partition == "validation")].clump_id)
            tr = tr_all[tr_all.clump_id.isin(m_tr)].reset_index(drop=True)
            va = va_all[va_all.clump_id.isin(m_va)].reset_index(drop=True)
            assert len(tr) == len(m_tr) and len(va) == len(m_va)
            variants.append((f"shared_{s}", tr, va))
        for name, tr, va in variants:
            reps = []
            for rep in range(2 if fam == "lightgbm" else 1):
                t0 = time.time()
                model, meta, cat_task = fit_one(key, cfg, tr, cfg["seed"])
                pr = predict(model, cat_task, va)
                sec = time.time() - t0
                reps.append(pr)
                if rep == 0:
                    write_pred(OUT / f"{name}__{task}__{fam}.csv", va.clump_id.to_numpy(), va.y.to_numpy(), pr)
                    meta_out = {k: meta[k] for k in ("estimator", "task", "seed", "jobs", "device", "feature_set",
                                                     "selection", "parameters", "parameter_overrides", "missing_treatment",
                                                     "selected_features", "constant_or_unobserved_features")}
                    meta_out.update(variant=name, task_name=task, n_train=int(len(tr)), n_predict=int(len(va)),
                                    frozen_key=f"{TASK_TO_CAT[task]}_{fam}", setting=cfg["setting"],
                                    fit_predict_seconds=round(sec, 2))
                    (OUT / f"{name}__{task}__{fam}.json").write_text(json.dumps(meta_out, indent=1, default=float) + "\n")
            if len(reps) == 2:
                col = list(reps[0])[0]
                diff = float(np.max(np.abs(reps[0][col] - reps[1][col])))
                determinism[f"{name}__{task}__{fam}"] = {"max_abs_diff_between_two_fits": diff,
                                                         "bit_identical": bool(np.array_equal(reps[0][col], reps[1][col]))}
            log(f"{name:9s} {task:12s} {fam:13s} n_train={len(tr):6d} n_pred={len(va):5d} device={cfg['device']} "
                f"{cfg['setting']} {sec:.1f}s")
            summary.append((name, task, fam, len(tr), len(va), cfg["device"], cfg["setting"]))

(WORK / "outputs" / "cat_determinism.json").write_text(json.dumps(determinism, indent=1) + "\n")
log("done; determinism:", {k: v["max_abs_diff_between_two_fits"] for k, v in determinism.items()})
