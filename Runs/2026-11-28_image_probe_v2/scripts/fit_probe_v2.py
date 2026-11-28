#!/usr/bin/env python3
"""Fit the probe classifiers (pt10, CPU, restartable; also runs on the Mac for small / synthetic data).  NOT RUN in the
2026-11-28 session on real features (they do not exist yet).

Differences from ``Runs/2026-11-27_image_probe_v1/scripts/fit_probe.py`` (SHA-256 26725c3a...; unchanged there):

  M3b  penalty grid lambda in {1e-7 ... 1e2} (19 values, 0.5 dex) for every model, plus lambda = 0 (unregularised: plain
       logistic regression / least squares) for low-dimensional models (<= 64 features: the brightness / area controls).
       The mapping of lambda to scikit-learn's C / alpha is v1's primary reading (mean loss + lambda/2 ||w||^2; C = 1/(n lambda),
       alpha = n lambda).  The v1 grid (1e-4 ... 1e2) is a subset of the new grid.
  M3a  the mean-class predictions of EVERY lambda are stored RAW (unclipped); the stored validation / training metrics are for
       the prediction clipped to [1, 2] (the catalogue regressors' convention) and the unclipped metrics are stored as well
       (``val_unclipped``), so the aggregation can select and score either way.
  M3c  ``area`` = none | logN | logN_free: log N_ellipse appended to the features (standardised with training statistics;
       ``logN_free`` multiplies that column by 100 so that it is effectively unpenalised).  Controls: ``bright_ell`` (v1's
       20 brightness features, ellipse + field), ``bright_field`` (the 10 field-only features, ellipse-free), ``area_only``
       (log N alone), each with the v1 (70/160 um subtracted) or the all-band background rule.
  one json (all grid metrics) and one npz (the raw validation predictions of every lambda) per configuration, named by
  ``Spec.key()``; finished configurations are skipped on restart.

Rows of a task = clumps of the partition with the task's eligibility flag and a non-null label.  Features are standardised with
the training rows' statistics; no class weighting.  The export holds train and validation clumps only.
Environment: ``PROBE_WORK_V2`` (default ~/astro-probe-20261128: ``export/``, ``features/``, ``fits/``).
Usage: python -I fit_probe_v2.py --config configs/rerun_config.json [--tiers core ...] --jobs 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_metrics as M          # noqa: E402  (strict p > 0.5 hard labels; probe_lib_v1 is not used for metrics)
import v2_lib as V                 # noqa: E402

WORK = Path(os.environ.get("PROBE_WORK_V2", Path.home() / "astro-probe-20261128"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_predict(kind: str, lam: float, n_train: int, Xtr, ytr, Xva, max_iter: int, tol: float):
    """One fit; returns (raw validation prediction, raw training prediction, n_iter, converged, seconds).  lam == 0: unregularised."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
    t0 = time.time()
    param = V.sk_param(kind, lam, n_train)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        if kind == "clf":
            m = (LogisticRegression(penalty=None, solver="lbfgs", max_iter=max_iter, tol=tol) if param is None else
                 LogisticRegression(C=param, penalty="l2", solver="lbfgs", max_iter=max_iter, tol=tol))
            m.fit(Xtr, ytr.astype(int))
            pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xtr)[:, 1]
            n_iter = int(m.n_iter_[0])
            conv = not any(issubclass(w.category, ConvergenceWarning) for w in wl)
        else:
            m = LinearRegression() if param is None else Ridge(alpha=param)
            m.fit(Xtr, ytr)
            pv, pt = m.predict(Xva), m.predict(Xtr)
            n_iter, conv = 0, True
    return pv, pt, n_iter, conv, time.time() - t0


def grid_record(task: str, lam: float, param, yva, ytr, pv_raw, pt_raw, n_iter, conv, sec) -> dict:
    kind = V.TASK_KIND[task]
    main = V.TASK_MAIN_METRIC[task]
    pv = V.finalize_prediction(task, pv_raw, clipped=True)
    pt = V.finalize_prediction(task, pt_raw, clipped=True)
    rec = {"penalty": float(lam), "sk_param": None if param is None else float(param), "val": M.all_metrics(task, yva, pv),
           "train_" + main: M.all_metrics(task, ytr, pt)[main], "n_iter": int(n_iter), "converged": bool(conv),
           "fit_seconds": round(float(sec), 2)}
    if kind == "reg":
        rec["val_unclipped"] = M.all_metrics(task, yva, np.asarray(pv_raw, dtype=np.float64))
        rec["train_" + main + "_unclipped"] = M.all_metrics(task, ytr, np.asarray(pt_raw, dtype=np.float64))[main]
        rec["n_clipped_val"] = V.n_clipped(pv_raw)
    return rec


def run_spec(spec: V.Spec, F: Optional[np.ndarray], logn: np.ndarray, tr: np.ndarray, va: np.ndarray, y: np.ndarray,
             fits_dir: Path, jobs: int, max_iter: int, tol: float) -> dict:
    jf, nf = fits_dir / f"{spec.key()}.json", fits_dir / f"{spec.key()}.npz"
    if jf.exists() and nf.exists():
        log("skip (done)", spec.key())
        return json.loads(jf.read_text())
    t0 = time.time()
    kind, task = V.TASK_KIND[spec.task], spec.task
    main = V.TASK_MAIN_METRIC[task]
    ytr, yva = y[tr], y[va]
    Ftr = None if F is None else F[tr]
    Fva = None if F is None else F[va]
    area_tr = None if spec.area == "none" else logn[tr]
    area_va = None if spec.area == "none" else logn[va]
    Xtr, Xva = V.standardize_with_area(Ftr, Fva, area_tr, area_va, spec.area)
    ntr = len(ytr)
    low = V.is_low_dim(Xtr.shape[1])
    grid = V.penalty_grid(low)
    if low or jobs <= 1:
        res = [fit_predict(kind, lam, ntr, Xtr, ytr, Xva, max_iter, tol) for lam in grid]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=jobs, backend="loky", max_nbytes="1M")(
            delayed(fit_predict)(kind, lam, ntr, Xtr, ytr, Xva, max_iter, tol) for lam in grid)
    recs, preds = [], []
    for lam, (pv, pt, n_it, conv, sec) in zip(grid, res):
        recs.append(grid_record(task, lam, V.sk_param(kind, lam, ntr), yva, ytr, pv, pt, n_it, conv, sec))
        preds.append(pv)
    out = {"spec": spec.to_dict(), "key": spec.key(), "task": task, "n_train": int(ntr), "n_val": int(len(yva)),
           "n_features": int(Xtr.shape[1]), "low_dim": bool(low), "main_metric": main, "lambda_grid": [float(x) for x in grid],
           "grid": recs, "seconds_total": round(time.time() - t0, 1), "max_iter": max_iter, "tol": tol,
           "reading": "primary (mean loss + lambda/2 ||w||^2; C = 1/(n lambda); alpha = n lambda)",
           "mean_class_scoring": "metrics in 'val' are for predictions clipped to [1, 2]; 'val_unclipped' for the raw ones"
           if kind == "reg" else None}
    np.savez(nf.with_suffix(".tmp.npz"), val_pred_raw=np.array(preds), lam=np.array(grid))
    os.replace(nf.with_suffix(".tmp.npz"), nf)
    jf.with_suffix(".tmp").write_text(json.dumps(out, indent=1))
    os.replace(jf.with_suffix(".tmp"), jf)
    best = V.select_best([g["val"][main] for g in recs])
    log(f"done {spec.key()}: n_tr={ntr} n_va={len(yva)} p={Xtr.shape[1]} best lam={grid[best]:.2e} {main}={recs[best]['val'][main]:.4f} "
        f"nonconv={sum(not g['converged'] for g in recs)} {out['seconds_total']}s")
    return out


class Workspace:
    """Where the export, the features and the fits are (``PROBE_WORK_V2`` on pt10; any directory in tests)."""
    def __init__(self, root: Path):
        self.root = Path(root)
        self.export = self.root / "export"
        self.features = self.root / "features"
        self.fits = self.root / "fits"
        self._meta: Dict[tuple, tuple] = {}

    def meta(self, sample: str, buffer: int):
        k = (sample, buffer)
        if k not in self._meta:
            d = self.export / f"b{buffer}"
            ix = pd.read_csv(d / f"{sample}_index.csv")
            lab = pd.read_csv(d / f"{sample}_labels.csv")
            assert np.array_equal(ix.clump_id.to_numpy(), lab.clump_id.to_numpy())
            assert set(ix.partition.unique()) == {"train", "validation"}
            self._meta[k] = (ix, lab)
        return self._meta[k]

    def task_rows(self, sample: str, buffer: int, task: str):
        ix, lab = self.meta(sample, buffer)
        elig = lab[f"eligible_{task}"].to_numpy(bool) & lab[task].notna().to_numpy()
        is_tr = (ix.partition == "train").to_numpy()
        is_va = (ix.partition == "validation").to_numpy()
        return np.flatnonzero(is_tr & elig), np.flatnonzero(is_va & elig), lab[task].to_numpy(float)

    def logn(self, sample: str, buffer: int) -> np.ndarray:
        return self.meta(sample, buffer)[0]["log_n_ellipse"].to_numpy(float)

    def matrix(self, spec: V.Spec) -> Optional[np.ndarray]:
        """Feature matrix (n_all, p) of the spec WITHOUT the area column; None for ``area_only``."""
        if spec.family == "control":
            if spec.net == "area_only":
                return None
            B = np.load(self.export / f"b{spec.buffer}" / f"{spec.sample}_brightness_{spec.variant}.npy")
            return B[:, V.brightness_columns("ell" if spec.net == "bright_ell" else "field")]
        fld = np.load(self.features / spec.feature_file("field"))
        n = fld.shape[0]
        F = fld.reshape(n, -1)
        if spec.featset == "field_target":
            tgt = np.load(self.features / spec.feature_file("target"))
            F = np.concatenate([F, tgt.reshape(n, -1)], axis=1)
        return F


def run_all(ws: Workspace, specs, jobs: int = 8, max_iter: int = 1000, tol: float = 1e-4) -> int:
    ws.fits.mkdir(parents=True, exist_ok=True)
    groups: Dict[tuple, list] = {}
    for s in specs:
        groups.setdefault((s.sample, s.buffer, s.family, s.variant, s.rep, s.net, s.ln, s.featset), []).append(s)
    n_done = 0
    for gk, members in groups.items():
        if all((ws.fits / f"{s.key()}.json").exists() and (ws.fits / f"{s.key()}.npz").exists() for s in members):
            n_done += len(members)
            continue
        F = ws.matrix(members[0])
        logn = ws.logn(members[0].sample, members[0].buffer)
        if F is not None:
            assert F.shape[0] == len(logn), "feature rows do not match the export index"
        for s in members:
            tr, va, y = ws.task_rows(s.sample, s.buffer, s.task)
            run_spec(s, F, logn, tr, va, y, ws.fits, jobs, max_iter, tol)
            n_done += 1
    return n_done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=HERE.parent / "configs/rerun_config.json")
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--tiers", nargs="+", default=None)
    ap.add_argument("--samples", nargs="+", default=None)
    ap.add_argument("--buffers", nargs="+", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--controls-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = V.load_config(a.config)
    specs = [s for s in V.enumerate_specs(cfg, a.tiers)
             if (not a.samples or s.sample in a.samples) and (not a.buffers or s.buffer in a.buffers)
             and (not a.controls_only or s.family == "control")]
    log(f"{len(specs)} configurations")
    if a.dry_run:
        for s in specs[:50]:
            print(s.key())
        return
    t0 = time.time()
    run_all(Workspace(a.work), specs, a.jobs, a.max_iter, a.tol)
    log(f"all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
