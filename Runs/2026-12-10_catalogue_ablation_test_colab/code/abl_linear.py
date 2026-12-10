#!/usr/bin/env python3
"""The linear comparator with PINNED inner cross-validation folds (plan revision 4).

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.
Revision 4 (2026-12-09): created by the Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified),
supervised by the Claude Code primary assistant (claude-opus-5-5), after the Colab reproduction gate stopped the first run.

Why.  `tfc_linear.fit_linear` (the round-3 harness, vendored byte-identically and NOT edited) chooses the L2 strength C from `C_GRID` by 5-fold
`GroupKFold(n_splits=5).split(X, y, groups)` on the train rows, groups = `component`, and calls that splitter again at run time.  The fold
assignment of scikit-learn 1.3.0 depends on the groups only (see `groupkfold_fold_ids`): `np.unique(groups, return_inverse=True)`, the group
sizes, and `np.argsort(sizes)[::-1]` on which many groups of equal size tie.  The tie-break is not specified: it depends on the label order of
`np.unique`, on the numpy / scikit-learn version and, because numpy's `argsort` is not stable and has CPU-specific code paths, plausibly on the
CPU.  On Colab the binary-class full set picked C = 0.0316 instead of round 3's C = 0.1 (the two are about 4e-4 apart in inner-CV log loss), which
moved the validation log loss by 1.1e-3 and stopped the reproduction gate.

What.  The folds are computed ONCE, in the matched round-3 environment, by `groupkfold_fold_ids` (exactly the call `fit_linear` makes), shipped in
the input zip (`data/{task}_train_cv_folds.csv`: `clump_id`, `cv_fold`) and looked up BY `clump_id` at run time (`folds_by_clump`).
`fit_linear_pinned` below is `tfc_linear.fit_linear` line for line (same preprocessing, same `C_GRID`, same `LogisticRegression` settings
through the harness's own `_lr`, same selection `sort_values(["cv_log_loss", "C"])`, same refit on all train rows) except that the splits come from
the pinned fold ids.  Given the folds `GroupKFold` itself produces, it equals `fit_linear` bit for bit (`tests/test_pinned_cv_folds.py`).

Row subsets.  A caller that fits on a SUBSET of the train rows (only `abl_pipeline.compat_smoke`, a 900-row random subset that is not cached or
reported) passes the folds of those rows, looked up by `clump_id`; no fold is recomputed.  Every fold 0 .. n_splits - 1 must still have at least
one row in the subset or the fit raises (`ValueError`); nothing falls back to `GroupKFold`.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from tfc_features import assert_no_forbidden
from tfc_linear import C_GRID, LinearFitted, _lr          # the harness's own grid, result class and LogisticRegression settings
from tfc_metrics import log_loss
from tfc_preprocess import MissingnessPreprocessor

N_SPLITS = 5
FOLD_FILE_COLUMNS = ("clump_id", "cv_fold")


def groupkfold_fold_ids(X, y, groups, n_splits: int = N_SPLITS) -> np.ndarray:
    """Fold id (0 .. n_splits - 1) of every row under `GroupKFold(n_splits).split(X, y, groups)`, the call `tfc_linear.fit_linear` makes
    (`y` as int array, `groups` as `np.asarray`).  Fold `f` is the test set of the f-th split."""
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    fold = np.full(len(X), -1, dtype=np.int64)
    for f, (_, va) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        if (fold[va] >= 0).any():
            raise AssertionError("a row is in the test set of two folds")
        fold[va] = f
    if (fold < 0).any():
        raise AssertionError("a row is in no test fold")
    return fold


def validate_fold_ids(folds, n_splits: int = N_SPLITS, groups=None) -> np.ndarray:
    """Integer fold ids in 0 .. n_splits - 1, every fold non-empty, and (if `groups` is given) every group entirely inside one fold."""
    arr = np.asarray(folds)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise ValueError(f"the pinned CV folds must be a 1-D array of integers (got dtype {arr.dtype}, shape {arr.shape})")
    arr = arr.astype(np.int64)
    if len(arr) and (arr.min() < 0 or arr.max() >= n_splits):
        raise ValueError(f"the pinned CV fold ids must lie in 0 .. {n_splits - 1} (got {int(arr.min())} .. {int(arr.max())})")
    empty = [f for f in range(n_splits) if not (arr == f).any()]
    if empty:
        raise ValueError(f"pinned CV fold(s) {empty} have no row among the {len(arr)} rows being fitted: the inner cross-validation needs all "
                         f"{n_splits} folds (nothing falls back to GroupKFold)")
    if groups is not None:
        g = np.asarray(groups)
        if len(g) != len(arr):
            raise ValueError(f"{len(g)} groups for {len(arr)} pinned fold ids")
        spread = pd.Series(arr).groupby(g).nunique()
        if (spread > 1).any():
            raise ValueError(f"{int((spread > 1).sum())} group(s) are split over more than one pinned CV fold (first: {spread[spread > 1].index[0]!r}); "
                             "the folds do not belong to these rows")
    return arr


def folds_by_clump(fold_table: pd.DataFrame, clump_ids) -> np.ndarray:
    """The pinned fold id of each clump in `clump_ids` (in that order), looked up by `clump_id`.  Raises if any clump has no fold."""
    if tuple(fold_table.columns) != FOLD_FILE_COLUMNS:
        raise ValueError(f"fold table columns {list(fold_table.columns)} differ from {list(FOLD_FILE_COLUMNS)}")
    lookup = fold_table.set_index("clump_id")["cv_fold"]
    if lookup.index.has_duplicates:
        raise ValueError("duplicate clump_id in the pinned fold table")
    ids = pd.Index([str(c) for c in clump_ids])
    missing = ~ids.isin(lookup.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} of {len(ids)} train rows have no pinned CV fold (first clump_id: {ids[missing][0]!r}); "
                         "nothing falls back to GroupKFold")
    return lookup.loc[ids].to_numpy().astype(np.int64)


def fit_linear_pinned(X: pd.DataFrame, y, folds, add_indicators: bool, c_grid=C_GRID, n_splits: int = N_SPLITS, groups=None) -> LinearFitted:
    """`tfc_linear.fit_linear(X, y, groups, add_indicators, c_grid, n_splits)` with the inner folds given as `folds` (an integer array with one fold id per row of
    `X`) instead of `GroupKFold(n_splits).split(X, y, groups)`.  `groups` is optional and used only to check that no group straddles two folds."""
    assert_no_forbidden(X.columns, "linear training frame")
    y = np.asarray(y).astype(int)
    folds = validate_fold_ids(folds, n_splits, groups)
    if len(folds) != len(X) or len(y) != len(X):
        raise ValueError(f"{len(X)} rows, {len(y)} labels, {len(folds)} pinned fold ids")
    splits = [(np.where(folds != f)[0], np.where(folds == f)[0]) for f in range(n_splits)]     # as GroupKFold: ascending row indices, fold 0 first
    cv = []
    for c in c_grid:
        losses = []
        for tr, va in splits:
            pre = MissingnessPreprocessor(add_indicators=add_indicators).fit(X.iloc[tr])
            clf = _lr(c).fit(pre.transform(X.iloc[tr]).to_numpy(), y[tr])
            losses.append(log_loss(y[va], clf.predict_proba(pre.transform(X.iloc[va]).to_numpy())[:, 1]))
        cv.append({"C": c, "cv_log_loss": float(np.mean(losses))})
    cv_table = pd.DataFrame(cv)
    best = float(cv_table.sort_values(["cv_log_loss", "C"]).iloc[0]["C"])
    pre = MissingnessPreprocessor(add_indicators=add_indicators).fit(X)
    clf = _lr(best).fit(pre.transform(X).to_numpy(), y)
    return LinearFitted(pre, clf, best, cv_table)
