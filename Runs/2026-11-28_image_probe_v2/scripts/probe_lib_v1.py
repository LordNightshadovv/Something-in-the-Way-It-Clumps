#!/usr/bin/env python3
"""Numpy-only helpers of the image probe (importable on the Mac and on pt10; no torch here).

Plan: Policies/image_probe_plan_v1.md.  Everything in this file is deterministic and has no test-data access.

Contents
  * ellipse -> 7 x 7 cell weights (area of the ellipse covered by each feature-map cell),
  * brightness-only features (per band: background-subtracted total and peak, ellipse and field),
  * the penalty grid and its mapping to scikit-learn parameters,
  * metrics (log loss, average precision, accuracy, balanced accuracy, Brier, RMSE, MAE),
  * weighted-bootstrap metrics (resampling by clump counts) with percentile intervals.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np

BANDS: Tuple[int, ...] = (70, 160, 250, 350, 500)
FIELD_PIX = 50          # cutout is 50 x 50 pixels
IMG_PIX = 224           # network input size
N_CELLS = 7             # final feature map is 7 x 7 for both networks at 224 x 224
SUBTRACT_BANDS = (70, 160)   # dataset convention: stored background removed at 70 and 160 um only

# 13 values, 1e-4 .. 1e2, evenly spaced in log10 (step 0.5 dex)
PENALTY_GRID = np.logspace(-4, 2, 13)

TASKS = ("presence", "binary_class", "mean_class")
TASK_KIND = {"presence": "clf", "binary_class": "clf", "mean_class": "reg"}
TASK_MAIN_METRIC = {"presence": "log_loss", "binary_class": "log_loss", "mean_class": "rmse"}
TASK_METRICS = {
    "presence": ("log_loss", "average_precision", "accuracy", "brier"),
    "binary_class": ("log_loss", "average_precision", "accuracy", "balanced_accuracy"),
    "mean_class": ("rmse", "mae"),
}


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------
# ellipse -> map-cell weights
# ----------------------------------------------------------------------------------------------------------------
def cell_overlap_matrix(n_cells: int = N_CELLS, n_pix: int = FIELD_PIX) -> np.ndarray:
    """P[i, k] = length of the overlap between feature-map cell i (an interval [i, i+1) * n_pix / n_cells of the
    cutout, because the 224-pixel enlarged image is the 50-pixel cutout stretched edge to edge and each of the 7 cells
    covers 32 of its 224 pixels) and cutout pixel k (the interval [k, k+1))."""
    edges = np.arange(n_cells + 1, dtype=np.float64) * n_pix / n_cells
    P = np.zeros((n_cells, n_pix), dtype=np.float64)
    for i in range(n_cells):
        for k in range(n_pix):
            P[i, k] = max(0.0, min(edges[i + 1], k + 1.0) - max(edges[i], float(k)))
    return P


def ellipse_cell_weights(ellipse: np.ndarray) -> np.ndarray:
    """(n, 50, 50) 0/1 ellipse -> (n, 7, 7) weights, each summing to 1.

    weight(i, j) is proportional to the ellipse area (in cutout-pixel units) inside map cell (i, j); a pixel that is
    split between cells contributes to each cell in proportion to the overlap.  A full mask gives 1/49 everywhere."""
    e = np.asarray(ellipse, dtype=np.float64)
    if e.ndim == 2:
        e = e[None]
    P = cell_overlap_matrix()
    area = np.einsum("ik,nkl,jl->nij", P, e, P, optimize=True)
    tot = area.sum(axis=(1, 2), keepdims=True)
    if not (tot > 0).all():
        raise ValueError("a clump has an empty ellipse mask")
    return area / tot


# ----------------------------------------------------------------------------------------------------------------
# brightness-only features
# ----------------------------------------------------------------------------------------------------------------
def signed_log(v: np.ndarray) -> np.ndarray:
    """Sign-preserving log transform: sign(v) * log1p(|v|)."""
    v = np.asarray(v, dtype=np.float64)
    return np.sign(v) * np.log1p(np.abs(v))


def brightness_feature_names() -> List[str]:
    return [f"{b}um_{reg}_{stat}" for b in BANDS for reg in ("ellipse", "field") for stat in ("total", "peak")]


def brightness_features(raw: np.ndarray, valid: np.ndarray, bkg: np.ndarray, ellipse: np.ndarray,
                        subtract_bands: Sequence[int] = SUBTRACT_BANDS) -> np.ndarray:
    """(n, 20) float64: per band [ellipse total, ellipse peak, field total, field peak] of x = raw - background
    (background removed only in ``subtract_bands``; the dataset convention is 70 and 160 um), over VALID REAL pixels
    only (valid == 1; nearest-valid filled pixels never enter), then the sign-preserving log transform.

    raw (n, 5, 50, 50) with NaN where invalid, valid (n, 5, 50, 50), bkg (n, 5), ellipse (n, 50, 50)."""
    raw = np.asarray(raw, dtype=np.float64)
    v = np.asarray(valid).astype(bool) & np.isfinite(raw)
    n = raw.shape[0]
    x = raw.copy()
    for j, b in enumerate(BANDS):
        if b in subtract_bands:
            x[:, j] -= np.asarray(bkg, dtype=np.float64)[:, j][:, None, None]
    ell = np.asarray(ellipse).astype(bool)[:, None, :, :]
    out = np.empty((n, len(BANDS), 4), dtype=np.float64)
    for region, r0 in (("ellipse", 0), ("field", 2)):
        m = v & ell if region == "ellipse" else v
        cnt = m.sum(axis=(2, 3))
        if (cnt == 0).any():
            raise ValueError(f"a clump has no valid pixel in the {region}")
        out[:, :, r0] = np.where(m, x, 0.0).sum(axis=(2, 3))
        out[:, :, r0 + 1] = np.where(m, x, -np.inf).max(axis=(2, 3))
    return signed_log(out.reshape(n, -1))


# ----------------------------------------------------------------------------------------------------------------
# penalty grid and scikit-learn parameters
# ----------------------------------------------------------------------------------------------------------------
def sk_param(kind: str, lam: float, n_train: int) -> float:
    """Map the plan's penalty strength lam to scikit-learn's parameter.

    Reading used (declared before any result): objective = mean loss + (lam / 2) * ||w||^2 (intercept not penalised),
    the same for the logistic and the ridge model.  Logistic: sklearn minimises 0.5||w||^2 + C * sum(loss), so
    C = 1 / (n_train * lam).  Ridge: sklearn minimises sum((y - f)^2) + alpha ||w||^2, i.e. n times
    (mean squared error + (alpha / n) ||w||^2), so with the mean loss written as 0.5 * MSE, alpha = n_train * lam."""
    if kind == "clf":
        return 1.0 / (n_train * lam)
    if kind == "reg":
        return n_train * lam
    raise ValueError(kind)


def standardize(train: np.ndarray, *others: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Standardise with TRAINING mean and population std (columns with zero std are left centred, divided by 1)."""
    mu = train.mean(axis=0, dtype=np.float64)
    sd = train.std(axis=0, dtype=np.float64)
    sd = np.where(sd > 0, sd, 1.0)
    return tuple(((a.astype(np.float64) - mu) / sd) for a in (train,) + others)


# ----------------------------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------------------------
EPS = 1e-15


def log_loss(y, p) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def brier(y, p) -> float:
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


def accuracy(y, p, thr: float = 0.5) -> float:
    return float(np.mean((np.asarray(p) >= thr) == (np.asarray(y) > 0.5)))


def balanced_accuracy(y, p, thr: float = 0.5) -> float:
    y = np.asarray(y) > 0.5
    pred = np.asarray(p) >= thr
    tpr = np.mean(pred[y]) if y.any() else np.nan
    tnr = np.mean(~pred[~y]) if (~y).any() else np.nan
    return float(0.5 * (tpr + tnr))


def average_precision(y, s) -> float:
    """Step-wise average precision (the scikit-learn definition) with ties grouped."""
    return float(weighted_average_precision(np.asarray(y), np.asarray(s), np.ones(len(y)))[0])


def rmse(y, f) -> float:
    d = np.asarray(f, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


def mae(y, f) -> float:
    return float(np.mean(np.abs(np.asarray(f, dtype=np.float64) - np.asarray(y, dtype=np.float64))))


def all_metrics(task: str, y, pred) -> Dict[str, float]:
    if TASK_KIND[task] == "reg":
        return {"rmse": rmse(y, pred), "mae": mae(y, pred)}
    d = {"log_loss": log_loss(y, pred), "accuracy": accuracy(y, pred)}
    if task == "presence":
        d["average_precision"] = average_precision(y, pred)
        d["brier"] = brier(y, pred)
    else:
        d["average_precision"] = average_precision(y, pred)
        d["balanced_accuracy"] = balanced_accuracy(y, pred)
    return d


# ----------------------------------------------------------------------------------------------------------------
# weighted (bootstrap-by-counts) metrics.  Resampling n clumps with replacement is the same as giving each clump an
# integer weight (its number of draws); every metric below is the weighted version of the plain one above.
# ----------------------------------------------------------------------------------------------------------------
def weighted_average_precision(y: np.ndarray, s: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Average precision for weights W of shape (n,) or (B, n); returns shape (B,) (or (1,)).

    AP = sum over distinct score thresholds t (descending) of (R_t - R_{t-1}) * P_t, as in scikit-learn (ties grouped).
    The sort is done once; weighted cumulative sums are taken along the sorted order."""
    y = (np.asarray(y) > 0.5).astype(np.float64)
    s = np.asarray(s, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    order = np.argsort(-s, kind="mergesort")
    ss = s[order]
    last_of_group = np.r_[ss[1:] != ss[:-1], True]            # last index of each run of tied scores
    yw = W[:, order] * y[order][None, :]
    tp = np.cumsum(yw, axis=1)
    cnt = np.cumsum(W[:, order], axis=1)
    tp_g, cnt_g = tp[:, last_of_group], cnt[:, last_of_group]
    pos = tp_g[:, -1:]
    prec = np.divide(tp_g, cnt_g, out=np.zeros_like(tp_g), where=cnt_g > 0)
    rec = np.divide(tp_g, pos, out=np.zeros_like(tp_g), where=pos > 0)
    rec_prev = np.concatenate([np.zeros((rec.shape[0], 1)), rec[:, :-1]], axis=1)
    return np.sum((rec - rec_prev) * prec, axis=1)


def weighted_metrics(task: str, y: np.ndarray, pred: np.ndarray, W: np.ndarray) -> Dict[str, np.ndarray]:
    """All reported metrics for bootstrap weights W (B, n); each value has shape (B,)."""
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    N = W.sum(axis=1)
    out: Dict[str, np.ndarray] = {}
    if TASK_KIND[task] == "reg":
        d = pred - y
        out["rmse"] = np.sqrt((W @ (d * d)) / N)
        out["mae"] = (W @ np.abs(d)) / N
        return out
    p = np.clip(pred, EPS, 1 - EPS)
    ll = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    out["log_loss"] = (W @ ll) / N
    yb = y > 0.5
    ph = pred >= 0.5
    out["accuracy"] = (W @ (ph == yb).astype(np.float64)) / N
    out["average_precision"] = weighted_average_precision(y, pred, W)
    if task == "presence":
        out["brier"] = (W @ ((pred - y) ** 2)) / N
    else:
        npos = W @ yb.astype(np.float64)
        nneg = N - npos
        tpr = (W @ (ph & yb).astype(np.float64)) / npos
        tnr = (W @ (~ph & ~yb).astype(np.float64)) / nneg
        out["balanced_accuracy"] = 0.5 * (tpr + tnr)
    return out


def bootstrap_counts(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) integer draw counts: row b = counts of a with-replacement sample of n clumps (multinomial)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)


def percentile_interval(v: np.ndarray, level: float = 0.95) -> Tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.quantile(np.asarray(v, dtype=np.float64), [a, 1 - a])
    return float(lo), float(hi)
