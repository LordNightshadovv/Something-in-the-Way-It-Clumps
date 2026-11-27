#!/usr/bin/env python3
"""Fit the probe classifiers (pt10, CPU, restartable).  Plan: Policies/image_probe_plan_v1.md.

For every (sample, network, feature set, validity, task) and for the brightness-only controls, fit the 13-value
penalty grid on the TRAINING clumps of the task and predict the VALIDATION clumps.  One json (all grid metrics) and one
npz (the 13 validation prediction vectors) per configuration; finished configurations are skipped on restart.

Tasks (cell D labels, buffer 0): presence (logistic, log loss), binary class (logistic, log loss), mean class (ridge,
RMSE).  Rows of a task = clumps with the task's eligibility flag and a non-null label.  Features are standardised with the
training rows' statistics.  No class weighting.  Nothing here reads a test clump (the export holds none).

Penalty reading ("primary", declared before any result): the plan's penalty strength lam multiplies 0.5*||w||^2 added to
the MEAN loss (see probe_lib.sk_param).  ``--reading native`` is a supplementary run that passes the same 13 numbers
directly as scikit-learn's C (logistic) / alpha (ridge); it is stored apart and never used for selection.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as PL          # noqa: E402

WORK = Path(os.environ.get("PROBE_WORK", Path.home() / "astro-probe-20261127"))
EXPORT = WORK / "export"
FEAT = WORK / "features"
NETS = ("resnet18", "convnext_tiny")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_predict(kind, param, Xtr, ytr, Xva, max_iter, tol):
    """One fit; returns (val prediction, train prediction, n_iter, converged, seconds)."""
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        if kind == "clf":
            m = LogisticRegression(C=param, penalty="l2", solver="lbfgs", max_iter=max_iter, tol=tol,
                                   fit_intercept=True)
            m.fit(Xtr, ytr.astype(int))
            pv = m.predict_proba(Xva)[:, 1]
            pt = m.predict_proba(Xtr)[:, 1]
            n_iter = int(m.n_iter_[0])
            conv = not any(issubclass(w.category, ConvergenceWarning) for w in wl)
        else:
            m = Ridge(alpha=param, fit_intercept=True)
            m.fit(Xtr, ytr)
            pv = m.predict(Xva)
            pt = m.predict(Xtr)
            n_iter, conv = 0, True
    return pv, pt, n_iter, conv, time.time() - t0


def run_config(key, meta, Ftr, ytr, Fva, yva, task, reading, max_iter, tol, jobs, fits_dir):
    jf = fits_dir / f"{key}.json"
    nf = fits_dir / f"{key}.npz"
    if jf.exists() and nf.exists():
        log("skip (done)", key)
        return json.loads(jf.read_text())
    kind = PL.TASK_KIND[task]
    main = PL.TASK_MAIN_METRIC[task]
    t0 = time.time()
    Xtr, Xva = PL.standardize(Ftr, Fva)
    ntr = len(ytr)
    params = [PL.sk_param(kind, lam, ntr) if reading == "primary" else float(lam) for lam in PL.PENALTY_GRID]
    res = Parallel(n_jobs=jobs, backend="loky", max_nbytes="1M")(
        delayed(fit_predict)(kind, p, Xtr, ytr, Xva, max_iter, tol) for p in params)
    grid, preds = [], []
    for lam, p, (pv, pt, n_it, conv, sec) in zip(PL.PENALTY_GRID, params, res):
        mv = PL.all_metrics(task, yva, pv)
        grid.append({"penalty": float(lam), "sk_param": float(p), "val": mv,
                     "train_" + main: PL.all_metrics(task, ytr, pt)[main], "n_iter": n_it, "converged": bool(conv),
                     "fit_seconds": round(sec, 2)})
        preds.append(pv)
    out = dict(meta, key=key, task=task, reading=reading, n_train=int(ntr), n_val=int(len(yva)),
               n_features=int(Xtr.shape[1]), main_metric=main, grid=grid,
               seconds_total=round(time.time() - t0, 1), max_iter=max_iter, tol=tol)
    np.savez(nf.with_suffix(".tmp.npz"), val_pred=np.array(preds))
    os.replace(nf.with_suffix(".tmp.npz"), nf)
    jf.with_suffix(".tmp").write_text(json.dumps(out, indent=1))
    os.replace(jf.with_suffix(".tmp"), jf)
    best = min(range(13), key=lambda i: grid[i]["val"][main])
    log(f"done {key}: n_tr={ntr} n_va={len(yva)} p={Xtr.shape[1]} best lam={grid[best]['penalty']:.2e} "
        f"{main}={grid[best]['val'][main]:.4f} nonconv={sum(not g['converged'] for g in grid)} {out['seconds_total']}s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", default=["B", "A"])
    ap.add_argument("--nets", nargs="+", default=list(NETS))
    ap.add_argument("--tasks", nargs="+", default=list(PL.TASKS))
    ap.add_argument("--reading", default="primary", choices=["primary", "native"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--controls-only", action="store_true")
    a = ap.parse_args()
    fits_dir = WORK / ("fits" if a.reading == "primary" else "fits_native")
    fits_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for sample in a.samples:
        ix = pd.read_csv(EXPORT / f"{sample}_index.csv")
        lab = pd.read_csv(EXPORT / f"{sample}_labels.csv")
        assert np.array_equal(ix.clump_id.to_numpy(), lab.clump_id.to_numpy())
        is_tr = (ix.partition == "train").to_numpy()
        is_va = (ix.partition == "validation").to_numpy()
        assert set(ix.partition.unique()) == {"train", "validation"}
        bright = {"brightness": np.load(EXPORT / f"{sample}_brightness.npy"),
                  "brightness_allsub": np.load(EXPORT / f"{sample}_brightness_allsub.npy")}
        validity = np.load(EXPORT / "B_validity.npy") if sample == "B" else None
        task_rows = {}
        for task in a.tasks:
            elig = lab[f"eligible_{task}"].to_numpy(bool) & lab[task].notna().to_numpy()
            y = lab[task].to_numpy(float)
            task_rows[task] = (np.flatnonzero(is_tr & elig), np.flatnonzero(is_va & elig), y)
        # controls
        for ctrl, F in bright.items():
            for task in a.tasks:
                tr, va, y = task_rows[task]
                meta = {"sample": sample, "net": ctrl, "feature_set": "brightness", "validity": "none"}
                run_config(f"{sample}__{ctrl}__brightness__none__{task}", meta, F[tr], y[tr], F[va], y[va], task,
                           a.reading, a.max_iter, a.tol, a.jobs, fits_dir)
        if a.controls_only:
            continue
        for net in a.nets:
            fld = np.load(FEAT / f"{sample}_{net}_field.npy")
            tgt = np.load(FEAT / f"{sample}_{net}_target.npy")
            n = fld.shape[0]
            sets = {"field": fld.reshape(n, -1),
                    "field_target": np.concatenate([fld.reshape(n, -1), tgt.reshape(n, -1)], axis=1)}
            del tgt
            for fs, F0 in sets.items():
                for vflag in (["none", "validity"] if sample == "B" else ["none"]):
                    F = F0 if vflag == "none" else np.concatenate([F0, validity[:, None]], axis=1)
                    for task in a.tasks:
                        tr, va, y = task_rows[task]
                        meta = {"sample": sample, "net": net, "feature_set": fs, "validity": vflag}
                        run_config(f"{sample}__{net}__{fs}__{vflag}__{task}", meta, F[tr], y[tr], F[va], y[va], task,
                                   a.reading, a.max_iter, a.tol, a.jobs, fits_dir)
    log(f"all done in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
