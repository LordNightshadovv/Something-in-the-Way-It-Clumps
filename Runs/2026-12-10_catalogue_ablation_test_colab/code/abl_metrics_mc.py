#!/usr/bin/env python3
"""Regression metrics of the mean-class catalogue ablation: point metrics and the weighted metrics of the paired bootstrap.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.

The target is the mean YSO class of a clump (Class I = 1, Class II = 2), in [1, 2].  Predictions are clipped to [1, 2] exactly as the frozen
week-9 scoring (`run.py: np.clip(raw, 1.0, 2.0)`) and round 2 did.  Metrics:

    rmse               sqrt(mean((p - y)^2))                                  primary
    mae                mean(|p - y|)
    r2_vs_constant     1 - SSE(model) / SSE(constant), the constant being the TRAIN mean of y predicted for every validation clump

The bootstrap versions take a weight matrix W (replicates x rows; one row of W is a resample, the weight of a row being the draw count of its
group) and compute the same quantities as weighted means, for all replicates at once:  RMSE = sqrt(sum(w e^2) / sum(w)).
"""
from __future__ import annotations

import sys
from typing import Dict

sys.dont_write_bytecode = True

import numpy as np

LOW, HIGH = 1.0, 2.0
METRICS = ("rmse", "mae", "r2_vs_constant")             # the three bootstrap statistics; rmse is primary
POINT_METRICS = ("rmse", "mae", "r2_vs_constant", "bias", "mean_prediction")


def clip_pred(p) -> np.ndarray:
    """Predictions bounded to [1, 2] (the frozen scoring's `np.clip(raw, 1.0, 2.0)`)."""
    return np.clip(np.asarray(p, dtype=np.float64), LOW, HIGH)


def rmse(y, p) -> float:
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    return float(np.sqrt(np.mean((p - y) ** 2)))


def mae(y, p) -> float:
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    return float(np.mean(np.abs(p - y)))


def r2_vs_constant(y, p, c: float) -> float:
    """1 - SSE(model) / SSE(constant c); the constant is the train mean (not the validation mean), so the value can be negative."""
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    return float(1.0 - np.sum((p - y) ** 2) / np.sum((y - c) ** 2))


def score_regression(y, p, c: float) -> Dict[str, float]:
    """Point metrics of one prediction vector (already clipped by the caller)."""
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    return {"n": int(len(y)), "rmse": rmse(y, p), "mae": mae(y, p), "r2_vs_constant": r2_vs_constant(y, p, c),
            "bias": float(np.mean(p - y)), "mean_prediction": float(np.mean(p))}


def constant_scores(y, c: float) -> Dict[str, float]:
    """Scores of the constant predictor `c` (the train mean) on the validation rows."""
    y = np.asarray(y, dtype=np.float64)
    return score_regression(y, np.full(len(y), float(c)), c)


# --- weighted metrics, vectorised over bootstrap replicates ------------------------------------------------------------------------
def weighted_rmse(y, p, W: np.ndarray) -> np.ndarray:
    """sqrt(sum(w e^2) / sum(w)) for every row of W."""
    e2 = (np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2
    return np.sqrt((W @ e2) / W.sum(axis=1))


def weighted_mae(y, p, W: np.ndarray) -> np.ndarray:
    ae = np.abs(np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    return (W @ ae) / W.sum(axis=1)


def weighted_r2_vs_constant(y, p, c: float, W: np.ndarray) -> np.ndarray:
    """1 - sum(w e^2) / sum(w (y - c)^2); NaN where a resample has no spread around the constant."""
    y = np.asarray(y, dtype=np.float64)
    e2 = (np.asarray(p, dtype=np.float64) - y) ** 2
    num, den = W @ e2, W @ ((y - c) ** 2)
    out = np.full(W.shape[0], np.nan)
    ok = den > 0
    out[ok] = 1.0 - num[ok] / den[ok]
    return out


def draw_metrics(y, p, c: float, W: np.ndarray) -> Dict[str, np.ndarray]:
    """The three bootstrap statistics of one prediction vector over all replicates (arrays of length W.shape[0])."""
    return {"rmse": weighted_rmse(y, p, W), "mae": weighted_mae(y, p, W), "r2_vs_constant": weighted_r2_vs_constant(y, p, c, W)}
