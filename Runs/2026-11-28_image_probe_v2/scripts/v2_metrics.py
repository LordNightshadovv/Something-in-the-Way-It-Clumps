#!/usr/bin/env python3
"""Metrics of image probe v2: ``probe_lib_v1`` with a STRICT hard-label rule (``p > 0.5``).

``probe_lib_v1.py`` is a verbatim, byte-pinned copy of image probe v1's ``probe_lib.py``; it turns a probability into a hard
label with ``p >= 0.5`` (``accuracy``, ``balanced_accuracy`` and the weighted versions inside ``weighted_metrics``).  scikit-learn's
``predict`` is ``argmax(predict_proba)``, which returns class 0 on an exact tie, so the matching rule is ``p > 0.5`` (audit M6;
the tabular fair-comparison run implements the same rule).  This module is the only place where v2 turns a probability into a
label:

  * ``accuracy`` / ``balanced_accuracy`` / ``hard_labels``        strict ``p > threshold``
  * ``all_metrics``      = ``probe_lib_v1.all_metrics``  with accuracy (and balanced accuracy) replaced by the strict versions
  * ``weighted_metrics`` = ``probe_lib_v1.weighted_metrics`` likewise (bootstrap-by-counts)

Everything that does not use a threshold (log loss, average precision, Brier, RMSE, MAE) is taken from ``probe_lib_v1`` unchanged,
so it stays equal to v1's number bit for bit.  For probabilities with no exact 0.5 the strict and the ``>=`` rule give identical
accuracy; ``probe_lib_v1`` is kept as the reference for v1 parity (``tests/test_metrics_strict.py`` documents and tests both).
v2-owned scripts must call ``v2_metrics`` (never ``probe_lib_v1.accuracy`` / ``all_metrics`` / ``weighted_metrics``) for any
hard-label metric; a static test enforces that and forbids a greater-or-equal threshold in every v2-owned script.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib_v1 as PL   # noqa: E402  (verbatim copy of the v1 library; its ``>=`` rule is NOT used for hard labels here)

THRESHOLD = 0.5
TASK_KIND = PL.TASK_KIND


def hard_labels(p, threshold: float = THRESHOLD) -> np.ndarray:
    """scikit-learn's rule: class 1 only if the probability is STRICTLY above the threshold (an exact tie is class 0)."""
    return np.asarray(p, dtype=np.float64) > threshold


def accuracy(y, p, thr: float = THRESHOLD) -> float:
    return float(np.mean(hard_labels(p, thr) == (np.asarray(y) > 0.5)))


def balanced_accuracy(y, p, thr: float = THRESHOLD) -> float:
    y = np.asarray(y) > 0.5
    pred = hard_labels(p, thr)
    tpr = np.mean(pred[y]) if y.any() else np.nan
    tnr = np.mean(~pred[~y]) if (~y).any() else np.nan
    return float(0.5 * (tpr + tnr))


def all_metrics(task: str, y, pred) -> Dict[str, float]:
    """``probe_lib_v1.all_metrics`` with the hard-label metrics recomputed under the strict rule (same keys, same order)."""
    out = PL.all_metrics(task, y, pred)
    if TASK_KIND[task] == "clf":
        out["accuracy"] = accuracy(y, pred)
        if "balanced_accuracy" in out:
            out["balanced_accuracy"] = balanced_accuracy(y, pred)
    return out


def weighted_metrics(task: str, y: np.ndarray, pred: np.ndarray, W: np.ndarray) -> Dict[str, np.ndarray]:
    """``probe_lib_v1.weighted_metrics`` (bootstrap-by-counts, W of shape (B, n)) with strict hard-label metrics."""
    out = PL.weighted_metrics(task, y, pred, W)
    if TASK_KIND[task] == "reg":
        return out
    y = np.asarray(y, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    N = W.sum(axis=1)
    yb = y > 0.5
    ph = hard_labels(pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["accuracy"] = (W @ (ph == yb).astype(np.float64)) / N
        if "balanced_accuracy" in out:
            npos = W @ yb.astype(np.float64)
            nneg = N - npos
            tpr = (W @ (ph & yb).astype(np.float64)) / npos
            tnr = (W @ (~ph & ~yb).astype(np.float64)) / nneg
            out["balanced_accuracy"] = 0.5 * (tpr + tnr)
    return out
