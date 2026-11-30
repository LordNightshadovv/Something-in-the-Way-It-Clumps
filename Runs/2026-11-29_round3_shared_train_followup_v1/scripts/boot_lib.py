#!/usr/bin/env python3
"""Library of the paired cluster bootstrap on the shared validation cohort (A1).  VALIDATION ONLY; for later statistical review by the user.

Resampling and metrics come from the frozen image-probe code (``v2_lib.group_bootstrap_counts`` / ``bootstrap_weights`` = the cluster bootstrap of
``aggregate_v2.py``: whole clusters of ``shared_entity_component_id`` are resampled with replacement, every clump gets the draw count of its
cluster; ``v2_lib.weighted_metrics_safe`` = log loss (clip 1e-15), average precision, RMSE / MAE by draw counts).  Added here: the weighted ROC AUC
(Mann-Whitney with ties 1/2; tested against scikit-learn) and the model container with the matched-seed aggregation of the tabular pipeline.

Matched-seed aggregation, exactly ``tfc_compare.aggregate_matched_seeds`` ("mean3"): a seeded catalogue comparator is scored once per seed
(fits of one seed repeated in CUDA mode are averaged first) and the three per-seed METRIC values are averaged.  It is the mean of the metrics, not
the metric of the mean probability.  In a bootstrap replicate every seed's metric is computed on the same resample and then averaged.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.dont_write_bytecode = True

import numpy as np

SCHEMES = ("cluster", "iid", "tile")                 # cluster = primary (shared_entity_component_id); iid and tile for comparison
CLF_METRICS = ("log_loss", "average_precision", "roc_auc")
REG_METRICS = ("rmse", "mae")
HIGHER_BETTER = {"log_loss": False, "average_precision": True, "roc_auc": True, "rmse": False, "mae": False}


def weighted_auc(y, s, W) -> np.ndarray:
    """ROC AUC for weights W of shape (B, n) (bootstrap draw counts) or (n,); shape (B,).  NaN if a resample lacks a class.
    AUC = P(score_pos > score_neg) + 0.5 P(tie) under the weights, via tie groups (the sort is done once)."""
    y = np.asarray(y) > 0.5
    s = np.asarray(s, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    order = np.argsort(s, kind="mergesort")
    ss, yo = s[order], y[order]
    first = np.r_[True, ss[1:] != ss[:-1]]
    starts = np.flatnonzero(first)
    Wo = W[:, order]
    wpos = np.add.reduceat(Wo * yo[None, :], starts, axis=1)
    wneg = np.add.reduceat(Wo * (~yo)[None, :], starts, axis=1)
    cum_neg_before = np.cumsum(wneg, axis=1) - wneg
    num = np.sum(wpos * (cum_neg_before + 0.5 * wneg), axis=1)
    den = wpos.sum(axis=1) * wneg.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def metrics_for_weights(V, task: str, y: np.ndarray, pred: np.ndarray, W: np.ndarray) -> Dict[str, np.ndarray]:
    """The reported metrics of one prediction vector for every row of W (``(B, n)``)."""
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    m = V.weighted_metrics_safe(task, y, pred, W)
    if V.TASK_KIND[task] == "reg":
        return {k: np.asarray(m[k]) for k in REG_METRICS}
    return {"log_loss": np.asarray(m["log_loss"]), "average_precision": np.asarray(m["average_precision"]), "roc_auc": weighted_auc(y, pred, W)}


@dataclass
class Model:
    """A comparator on the shared validation clumps: ``seed_groups`` = one entry per seed, each a list of prediction vectors (repeats of that
    seed); a seed-invariant model (constant, linear, probes) has one seed with one vector."""
    name: str
    label: str
    source: str                                   # catalogue (round 3) | catalogue_round2 | constant | image_own_train | image_shared_train
    seed_groups: List[List[np.ndarray]]
    role: str = ""                                # best_catalogue | linear | constant | other (catalogue references)
    meta: dict = field(default_factory=dict)

    def metrics(self, V, task: str, y: np.ndarray, W: np.ndarray) -> Dict[str, np.ndarray]:
        per_seed = []
        for reps in self.seed_groups:
            ms = [metrics_for_weights(V, task, y, p, W) for p in reps]
            per_seed.append({k: np.mean([m[k] for m in ms], axis=0) for k in ms[0]})
        return {k: np.mean([m[k] for m in per_seed], axis=0) for k in per_seed[0]}


def make_weights(V, n: int, labels: Dict[str, Optional[np.ndarray]], n_boot: int, seeds: Dict[str, int]) -> Dict[str, np.ndarray]:
    """Bootstrap draw counts per scheme; the SAME resamples serve every model of a (sample, task), so differences are paired."""
    out = {}
    for sc in SCHEMES:
        out[sc] = V.bootstrap_weights("iid" if sc == "iid" else "cluster" if sc == "cluster" else "tile", n, n_boot, seeds[sc], labels.get(sc))
    return out


def interval(V, v: np.ndarray, level: float = 0.95):
    return V.interval(v, level)
