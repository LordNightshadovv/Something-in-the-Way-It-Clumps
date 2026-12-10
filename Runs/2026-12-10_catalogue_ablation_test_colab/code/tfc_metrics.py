#!/usr/bin/env python3
"""Binary-classification metrics with scikit-learn's hard-label convention (audit M6a).

scikit-learn's `predict` for a probabilistic classifier is `argmax(predict_proba)`, which returns class 0 on an exact tie.
A hard label from a probability is therefore `p > 0.5` (STRICT).  The image-probe helper `probe_lib.accuracy` used
`p >= 0.5`, which flips every exact-0.50 tie to class 1; for a 100-tree forest this happens whenever exactly 50 trees
vote for class 1 (19 validation clumps in sample B, 14 in sample A of the catalogue re-run).

Rules of this run:
  * the hard label of a scikit-learn model is `model.predict(X)`, saved explicitly next to the probability;
  * where only a probability is available, the hard label is `hard_labels(p)` = `p > 0.5`, never `p >= 0.5`;
  * accuracy and macro F1 are computed from the hard labels; log loss, AP, ROC AUC and Brier from the probability.

Log loss has TWO reported definitions that differ only in the probability clip (they differ when a probability lies within
1e-15 of 0 or 1, e.g. an exact 0.0 or 1.0 from a fully grown random forest that is wrong):
  * `log_loss` (PRIMARY): clip to [1e-15, 1 - 1e-15].  This is the definition of the image probes (`probe_lib.log_loss`,
    EPS = 1e-15) and of the catalogue re-run built on them (whose `06_checks.py` cross-checks it against scikit-learn with
    `eps=1e-15`), so the side-by-side tables compare like with like.  It is NOT scikit-learn's default.
  * `log_loss_sklearn_eps`: clip to [eps, 1 - eps] with eps = `np.finfo(np.float64).eps` (2.22e-16), which is what the
    scikit-learn 1.3.0 default `log_loss(y, p)` (`eps="auto"`) does for float64 (the `eps` argument is deprecated in 1.3 and
    removed in 1.5, after which the machine epsilon is always used).  The cell-D neural evaluation (`evaluate.py`) and the
    TabPFN v2 run (`common.py`) reported this one.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

EPS = 1e-15                                          # primary log-loss clip (the image probes' / catalogue re-run's)
EPS_SKLEARN_AUTO = float(np.finfo(np.float64).eps)   # scikit-learn's default clip for float64 probabilities (eps="auto")
THRESHOLD = 0.5
METRICS = ("log_loss", "average_precision", "roc_auc", "brier", "accuracy", "macro_f1")
EXTRA_METRICS = ("class1_recall", "mean_prediction", "log_loss_sklearn_eps")
# the six headline metrics plus the scikit-learn-default log loss, for the markdown tables
REPORT_METRICS = METRICS + ("log_loss_sklearn_eps",)


def hard_labels(p, threshold: float = THRESHOLD) -> np.ndarray:
    """scikit-learn's rule: class 1 only if the probability is STRICTLY above the threshold."""
    return (np.asarray(p, dtype=np.float64) > threshold).astype(np.int8)


def hard_labels_ge(p, threshold: float = THRESHOLD) -> np.ndarray:
    """The BUGGY rule (`>=`), kept only to quantify the flips; never used for a reported score."""
    return (np.asarray(p, dtype=np.float64) >= threshold).astype(np.int8)


def n_ties(p, threshold: float = THRESHOLD) -> int:
    return int(np.count_nonzero(np.asarray(p, dtype=np.float64) == threshold))


def log_loss(y, p, eps: float = EPS) -> float:
    """Mean binary cross-entropy with the probability clipped to [eps, 1 - eps]; `eps` defaults to the PRIMARY 1e-15."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def log_loss_sklearn_eps(y, p) -> float:
    """The same loss with scikit-learn's default clip (machine epsilon of float64, eps="auto" in scikit-learn 1.3.0)."""
    return log_loss(y, p, eps=EPS_SKLEARN_AUTO)


def brier(y, p) -> float:
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


def accuracy_from_labels(y, yhat) -> float:
    return float(np.mean(np.asarray(yhat).astype(int) == np.asarray(y).astype(int)))


def macro_f1_from_labels(y, yhat) -> float:
    return float(f1_score(np.asarray(y).astype(int), np.asarray(yhat).astype(int), average="macro", zero_division=0))


def class1_recall_from_labels(y, yhat) -> float:
    y = np.asarray(y).astype(int)
    yhat = np.asarray(yhat).astype(int)
    pos = y == 1
    return float(np.mean(yhat[pos] == 1)) if pos.any() else float("nan")


def score_binary(y, p, yhat=None) -> dict:
    """All metrics for one prediction vector.

    `yhat` is the model's explicit hard label (`model.predict(X)`); if None it is `p > 0.5`.  The result also reports how
    many exact ties there are and how many rows an explicit `yhat` disagrees with `p > 0.5` (0 for scikit-learn models)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError("y and p must have the same shape")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("probabilities must be finite and in [0, 1]")
    strict = hard_labels(p)
    if yhat is None:
        yhat_used = strict
        disagree = 0
    else:
        yhat_used = np.asarray(yhat).astype(np.int8)
        if yhat_used.shape != y.shape:
            raise ValueError("yhat and y must have the same shape")
        disagree = int(np.count_nonzero(yhat_used != strict))
    two_classes = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "log_loss": log_loss(y, p),
        "log_loss_sklearn_eps": log_loss_sklearn_eps(y, p),
        "average_precision": float(average_precision_score(y, p)) if two_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if two_classes else float("nan"),
        "brier": brier(y, p),
        "accuracy": accuracy_from_labels(y, yhat_used),
        "macro_f1": macro_f1_from_labels(y, yhat_used),
        "class1_recall": class1_recall_from_labels(y, yhat_used),
        "mean_prediction": float(p.mean()),
        "n_exact_ties": n_ties(p),
        "n_hard_label_disagreements_vs_strict": disagree,
    }


def tie_flip_report(y, p) -> dict:
    """What the buggy `>=` rule would change for this prediction vector."""
    y = np.asarray(y).astype(int)
    strict, ge = hard_labels(p), hard_labels_ge(p)
    flips = strict != ge
    return {
        "n": int(len(y)),
        "n_exact_ties": n_ties(p),
        "n_flipped_by_ge": int(flips.sum()),
        "ties_with_observed_1": int(((np.asarray(p) == THRESHOLD) & (y == 1)).sum()),
        "accuracy_strict": accuracy_from_labels(y, strict),
        "accuracy_ge_buggy": accuracy_from_labels(y, ge),
        "macro_f1_strict": macro_f1_from_labels(y, strict),
        "macro_f1_ge_buggy": macro_f1_from_labels(y, ge),
    }
