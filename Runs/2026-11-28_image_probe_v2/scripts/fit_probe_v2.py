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

Round 3 additions.
  label_version  (config key, ``--label-version``): the labels in ``export/b*/{S}_labels.csv`` must be the ones of the version: the
       export manifest, the SHA-256 of every labels file and the pinned hash of the version are checked before a label is read
       (``v2_labels.verify_export_pair``, fail closed; needs only the export directory, so it works on pt10) and the version is
       written into every fit json (the aggregation refuses a fit of another version).
  primary_variant (config key, 2026-11-29; ``v2_labels.resolve_primary_variant``): which background variant is the primary one (the
       user chose ``allsub``; ``v1`` and ``nosub`` stay as comparisons).  It changes nothing that is fitted: it is recorded in every fit
       json (``primary_variant``, ``is_primary_variant``) and in every saved head's sidecar, and the aggregation orients by it.
  model saving   every fitted probe head is saved (``v2_heads``): per configuration an allow_pickle-free ``.npz`` (coef, intercept,
       standardisation, penalty, classes) and a json sidecar, plus ``manifest.csv`` with SHA-256 per file, in
       ``<work>/Models/round3_post_antigravity/image_probe_v2/<run-id>/`` (copy to the repository's ``Models/`` with rsync).  The CNN
       backbone is not saved (external, hash-pinned).  ``--save-heads auto|all|selected`` (default from the config: ``auto`` = all
       penalties if the estimated total is at most 2 GB, else only the penalties the aggregation can select; the grid scores of every
       penalty are always in ``fits/``).  ``--smoke``: a smoke run (needs an explicit ``--work``), heads go to ``<work>/saved_heads/``
       and never below a ``Models`` directory.
Environment: ``PROBE_WORK_V2`` (default ~/astro-probe-20261128: ``export/``, ``features/``, ``fits/``).
Usage: python -I fit_probe_v2.py --config configs/rerun_config.json [--tiers core ...] --jobs 8 [--label-version v3.1] [--save-heads all]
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
import v2_labels as LB             # noqa: E402
import v2_heads as HD              # noqa: E402

WORK = Path(os.environ.get("PROBE_WORK_V2", Path.home() / "astro-probe-20261128"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_predict(kind: str, lam: float, n_train: int, Xtr, ytr, Xva, max_iter: int, tol: float):
    """One fit; returns (raw validation prediction, raw training prediction, n_iter, converged, seconds).  lam == 0: unregularised."""
    return fit_predict_model(kind, lam, n_train, Xtr, ytr, Xva, max_iter, tol)[:5]


def fit_predict_model(kind: str, lam: float, n_train: int, Xtr, ytr, Xva, max_iter: int, tol: float):
    """``fit_predict`` plus the fitted head: (..., coef (p,) float64, intercept float).  The same fit, nothing else changed."""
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
    coef = np.asarray(m.coef_, dtype=np.float64).reshape(-1)
    return pv, pt, n_iter, conv, time.time() - t0, coef, float(np.asarray(m.intercept_, dtype=np.float64).reshape(-1)[0])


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
             fits_dir: Path, jobs: int, max_iter: int, tol: float, saver: Optional[HD.HeadSaver] = None,
             label_version: Optional[str] = None, input_files: Optional[Dict[str, Path]] = None,
             feature_names: Optional[list] = None, primary_variant: Optional[str] = None) -> dict:
    jf, nf = fits_dir / f"{spec.key()}.json", fits_dir / f"{spec.key()}.npz"
    if jf.exists() and nf.exists():
        if saver is not None and not saver.has(spec):
            raise RuntimeError(f"{spec.key()}: fitted earlier without saving its head; use a new work directory "
                               "(every fitted model of a real run must be saved)")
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
        res = [fit_predict_model(kind, lam, ntr, Xtr, ytr, Xva, max_iter, tol) for lam in grid]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=jobs, backend="loky", max_nbytes="1M")(
            delayed(fit_predict_model)(kind, lam, ntr, Xtr, ytr, Xva, max_iter, tol) for lam in grid)
    recs, preds = [], []
    for lam, (pv, pt, n_it, conv, sec, _c, _b) in zip(grid, res):
        recs.append(grid_record(task, lam, V.sk_param(kind, lam, ntr), yva, ytr, pv, pt, n_it, conv, sec))
        preds.append(pv)
    saved = None
    if saver is not None:                  # the heads first: a fit file on disk implies that its head is saved
        vals = np.array([g["val"][main] for g in recs])
        vals_u = np.array([g["val_unclipped"][main] for g in recs]) if kind == "reg" else None
        mu, sd, area_scale = V.standardization_params(Ftr, area_tr, spec.area)
        body = saver.save(spec, coef=np.vstack([r[5] for r in res]), intercept=np.array([r[6] for r in res]), lam=grid,
                          sk_param=[V.sk_param(kind, lam, ntr) for lam in grid], std_mu=mu, std_sd=sd, area_scale=area_scale,
                          selected=HD.selected_indices(grid, vals, vals_u), n_train=ntr, n_val=len(yva), max_iter=max_iter, tol=tol,
                          input_files=input_files or {}, feature_names=feature_names)
        saved = {"mode": saver.mode, "grid_indices": body["saved_grid_indices"], "npz_sha256": body["npz_sha256"]}
    out = {"spec": spec.to_dict(), "key": spec.key(), "label_version": label_version,
           "primary_variant": primary_variant, "is_primary_variant": (spec.variant == primary_variant) if primary_variant else None,
           "saved_head": saved, "task": task,
           "n_train": int(ntr), "n_val": int(len(yva)),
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
    """Where the export, the features and the fits are (``PROBE_WORK_V2`` on pt10; any directory in tests).

    ``label_version``: the version the labels of the export must have (default: the config key); the labels file of every
    (sample, buffer) is checked against the export manifest and the pinned hash before its first use (fail closed).
    ``primary_variant``: the primary background variant recorded in every fit (default: the config key; it changes no fit)."""
    def __init__(self, root: Path, label_version: Optional[str] = None, primary_variant: Optional[str] = None):
        self.root = Path(root)
        self.export = self.root / "export"
        self.features = self.root / "features"
        self.fits = self.root / "fits"
        self.label_version = label_version if label_version is not None else LB.resolve_label_version()
        self.primary_variant = LB.check_primary_variant(primary_variant) if primary_variant is not None else LB.resolve_primary_variant()
        self._meta: Dict[tuple, tuple] = {}

    def meta(self, sample: str, buffer: int):
        k = (sample, buffer)
        if k not in self._meta:
            LB.verify_export_pair(self.export, sample, buffer, self.label_version)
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

    def input_files(self, spec: V.Spec) -> Dict[str, Path]:
        """The files a configuration is fitted on (hashed into its saved head's sidecar)."""
        d = self.export / f"b{spec.buffer}"
        files = {"export_labels": d / f"{spec.sample}_labels.csv", "export_index": d / f"{spec.sample}_index.csv"}
        if spec.family == "control":
            if spec.net != "area_only":
                files["brightness"] = d / f"{spec.sample}_brightness_{spec.variant}.npy"
        else:
            files["features_field"] = self.features / spec.feature_file("field")
            if spec.featset == "field_target":
                files["features_target"] = self.features / spec.feature_file("target")
        return files

    @staticmethod
    def feature_names(spec: V.Spec):
        """Column names of a head (controls only; the CNN columns are described by the layout in the sidecar)."""
        if spec.family != "control" or spec.net == "area_only":
            return ["log_n_ellipse"] if spec.family == "control" else None
        import probe_lib_v1 as PL
        names = PL.brightness_feature_names()
        return [names[i] for i in V.brightness_columns("ell" if spec.net == "bright_ell" else "field")] + (["log_n_ellipse"] if spec.area != "none" else [])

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


def run_all(ws: Workspace, specs, jobs: int = 8, max_iter: int = 1000, tol: float = 1e-4, saver: Optional[HD.HeadSaver] = None) -> int:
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
            run_spec(s, F, logn, tr, va, y, ws.fits, jobs, max_iter, tol, saver, ws.label_version,
                     ws.input_files(s) if saver is not None else None, ws.feature_names(s), ws.primary_variant)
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
    ap.add_argument("--label-version", choices=list(LB.VERSIONS), default=None,
                    help="default: the label_version key of the config (v3.2 in round 3); the export must have been built with it")
    ap.add_argument("--save-heads", choices=list(HD.MODES), default=None, help="default: model_saving.mode of the config (auto)")
    ap.add_argument("--models-dir", type=Path, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--smoke", action="store_true", help="a smoke run: needs an explicit --work, heads go to <work>/saved_heads, never below 'Models'")
    a = ap.parse_args()
    cfg = V.load_config(a.config)
    version = LB.resolve_label_version(cfg, a.label_version)
    primary = LB.resolve_primary_variant(cfg)
    specs = [s for s in V.enumerate_specs(cfg, a.tiers)
             if (not a.samples or s.sample in a.samples) and (not a.buffers or s.buffer in a.buffers)
             and (not a.controls_only or s.family == "control")]
    saving = cfg.get("model_saving", {})
    decision = HD.choose_mode(a.save_heads or saving.get("mode", "auto"), V.enumerate_specs(cfg), float(saving.get("all_heads_max_gb", 2.0)))
    log(f"label_version {version}; primary variant {primary} (comparisons: {', '.join(LB.comparison_variants(primary))}); {len(specs)} configurations; heads: mode {decision['mode']} "
        f"(all heads {decision['estimated_gb_all']} GB, selected only {decision['estimated_gb_selected']} GB, limit {decision['all_heads_max_gb']} GB)")
    if decision["mode"] == "none" and not a.smoke:
        raise SystemExit("--save-heads none is only allowed in a --smoke run: every fitted head of a real run is saved")
    if a.smoke and "--work" not in sys.argv and not os.environ.get("PROBE_WORK_V2"):
        raise SystemExit("--smoke needs an explicit --work (or PROBE_WORK_V2)")
    if a.dry_run:
        for s in specs[:50]:
            print(s.key())
        return
    saver = None
    if decision["mode"] != "none":
        run_id = a.run_id or HD.default_run_id(version)
        dest = HD.resolve_models_dir(a.models_dir, smoke=a.smoke, work=a.work, run_id=run_id)
        saver = HD.HeadSaver(dest, decision, label_version=version, label_receipt=LB.LabelSource.for_version(version).describe(),
                             run_id=run_id, smoke=a.smoke, primary_variant=primary)
        log(f"heads saved to {dest}")
    t0 = time.time()
    run_all(Workspace(a.work, version, primary), specs, a.jobs, a.max_iter, a.tol, saver)
    if saver is not None:
        log(f"manifest {saver.finish()} ({saver.n_saved} heads written in this invocation)")
    log(f"all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
