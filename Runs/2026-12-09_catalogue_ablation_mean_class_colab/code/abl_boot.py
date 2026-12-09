#!/usr/bin/env python3
"""Sky blocks and the paired group bootstrap of the catalogue feature ablation.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.

`sky_blocks`, `group_bootstrap_counts` and `interval` are copies of `v2_gate.sky_blocks`, `v2_lib.group_bootstrap_counts` and
`v2_lib.interval` of image probe v2 (`Runs/2026-11-28_image_probe_v2/scripts/`), the functions `aggregate_v2.py` uses for its 0.5 degree
sky-block and component-cluster intervals; `tests/test_bootstrap.py` compares them with the originals on the Mac.

Bootstrap design (one weight matrix per (task, scheme), shared by every feature set and model, so differences are PAIRED):
  * the K distinct groups (0.5 x 0.5 degree sky blocks, or `component` ids) are resampled with replacement (K draws, multinomial with
    equal probability) and every validation row gets the draw count of its group, so a group is always taken whole;
  * a statistic of a resample is the weighted metric, rows weighted by their draw count;
  * Delta = statistic(feature set) - statistic(full) is formed replicate by replicate, from the same weights and the same rows;
  * the interval is the 2.5 / 97.5 percentile of the finite replicates (a resample with one class only gives NaN for AP / AUC).
The weighted AP and ROC AUC are vectorised over replicates; `tests/test_bootstrap.py` checks them against scikit-learn's
`average_precision_score` / `roc_auc_score` with `sample_weight`, and against the metric of an explicitly replicated sample.
"""
from __future__ import annotations

import sys
from typing import Dict, Optional, Tuple

sys.dont_write_bytecode = True

import numpy as np

EPS = 1e-15                         # the primary log-loss clip of the harness (tfc_metrics.EPS)
SCHEMES = ("block", "component")   # primary, secondary
BLOCK_DEG = 0.5
METRICS = ("log_loss", "average_precision", "roc_auc")


# --- verbatim copies --------------------------------------------------------------------------------------------------------------
def sky_blocks(l: np.ndarray, b: np.ndarray, block_l: float, block_b: float) -> np.ndarray:
    """Integer id of the (block_l x block_b) sky cell of each clump."""
    il = np.floor((np.asarray(l, float) - np.floor(np.min(l))) / block_l).astype(np.int64)
    ib = np.floor((np.asarray(b, float) - np.floor(np.min(b))) / block_b).astype(np.int64)
    _, inv = np.unique(il * 100000 + ib, return_inverse=True)
    return inv.astype(np.int64)


def group_bootstrap_counts(labels: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) draw counts of a GROUP bootstrap: the K distinct groups (clusters, tiles, sky blocks) are resampled with
    replacement (K draws, multinomial with equal probability) and every row gets the draw count of its group, so a group is
    always taken whole.  Rows of one group share one weight; a resample has a variable number of rows."""
    lab = np.asarray(labels)
    uniq, inv = np.unique(lab, return_inverse=True)
    K = len(uniq)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(K, np.full(K, 1.0 / K), size=n_boot)
    return counts[:, inv].astype(np.float64)


def interval(v: np.ndarray, level: float = 0.95) -> Tuple[float, float]:
    """Percentile interval ignoring NaN resamples."""
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    lo, hi = np.quantile(v, [a, 1 - a])
    return float(lo), float(hi)


# --- seeds -------------------------------------------------------------------------------------------------------------------------
def bootstrap_seed(base_seed: int, task_index: int, scheme: str) -> int:
    """Fixed, recorded seed of the weight matrix of (task, scheme): base + 1000 * task index + 100 * scheme index."""
    return int(base_seed) + 1000 * int(task_index) + 100 * SCHEMES.index(scheme)


def make_weights(scheme: str, block_labels: np.ndarray, component_labels: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    if scheme == "block":
        return group_bootstrap_counts(block_labels, n_boot, seed)
    if scheme == "component":
        return group_bootstrap_counts(component_labels, n_boot, seed)
    raise ValueError(scheme)


# --- weighted metrics, vectorised over replicates ---------------------------------------------------------------------------------
def pointwise_log_loss(y, p, eps: float = EPS) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def weighted_log_loss(y, p, W: np.ndarray) -> np.ndarray:
    ell = pointwise_log_loss(y, p)
    return (W @ ell) / W.sum(axis=1)


def _tie_groups(sorted_scores: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.r_[True, sorted_scores[1:] != sorted_scores[:-1]])


def weighted_roc_auc(y, p, W: np.ndarray) -> np.ndarray:
    """ROC AUC of every weighted resample (ties count 1/2, as scikit-learn's trapezoid rule); NaN if a resample has one class only."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    ps, ys = p[order], y[order]
    starts = _tie_groups(ps)
    Ws = W[:, order]
    gp = np.add.reduceat(Ws * ys, starts, axis=1)
    gn = np.add.reduceat(Ws * (1.0 - ys), starts, axis=1)
    neg_before = np.cumsum(gn, axis=1) - gn
    num = (gp * (neg_before + 0.5 * gn)).sum(axis=1)
    den = gp.sum(axis=1) * gn.sum(axis=1)
    out = np.full(W.shape[0], np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def weighted_average_precision(y, p, W: np.ndarray) -> np.ndarray:
    """Average precision of every weighted resample, scikit-learn's step-wise definition (thresholds at the distinct scores, descending);
    NaN if a resample has no positive or no negative row."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    starts = _tie_groups(-ps)
    Ws = W[:, order]
    gp = np.add.reduceat(Ws * ys, starts, axis=1)
    gn = np.add.reduceat(Ws * (1.0 - ys), starts, axis=1)
    tp = np.cumsum(gp, axis=1)
    fp = np.cumsum(gn, axis=1)
    ptot = tp[:, -1]
    ntot = fp[:, -1]
    seen = tp + fp
    prec = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)      # groups before the first weighted row have precision 0 and gp = 0
    safe_ptot = np.where(ptot > 0, ptot, 1.0)
    ap = (gp / safe_ptot[:, None] * prec).sum(axis=1)
    return np.where((ptot > 0) & (ntot > 0), ap, np.nan)


def draw_metrics(y, p, W: np.ndarray) -> Dict[str, np.ndarray]:
    """The three bootstrap statistics of one prediction vector over all replicates (arrays of length W.shape[0])."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"log_loss": weighted_log_loss(y, p, W),
                "average_precision": weighted_average_precision(y, p, W),
                "roc_auc": weighted_roc_auc(y, p, W)}


def paired_delta(draws_set: np.ndarray, draws_full: np.ndarray, point_set: float, point_full: float) -> dict:
    """Delta = set - full, replicate by replicate (same weights, same rows): point value, 95% percentile interval, bootstrap sign shares."""
    d = np.asarray(draws_set, dtype=np.float64) - np.asarray(draws_full, dtype=np.float64)
    lo, hi = interval(d)
    fin = d[np.isfinite(d)]
    return {"delta": float(point_set - point_full), "lo": lo, "hi": hi,
            "boot_mean": float(fin.mean()) if fin.size else float("nan"),
            "share_positive": float((fin > 0).mean()) if fin.size else float("nan"),
            "n_finite": int(fin.size)}
