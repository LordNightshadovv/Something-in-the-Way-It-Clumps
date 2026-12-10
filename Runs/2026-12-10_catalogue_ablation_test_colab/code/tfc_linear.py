#!/usr/bin/env python3
"""Optional linear comparator (L2 logistic regression) that exercises the missingness preprocessing end to end (audit M6b).

Two variants on the same preprocessing except for the indicators:
  linear_l2_plain        log1p of the positive columns, train-median imputation, standardise      (what the earlier linear
                         and neural runs effectively did: a missing 70 um flux is moved onto the detected-clump median)
  linear_l2_missing_ind  the same plus a 0/1 was-missing indicator per column that has a missing value in train
The L2 strength is chosen by 5-fold group cross-validation on TRAIN rows only (groups = shared-entity component, the
preprocessing refitted inside every fold), minimising log loss.  Nothing is selected on validation.  No seed is involved
(deterministic folds, lbfgs), so both variants are `seed_invariant`.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from tfc_features import assert_no_forbidden
from tfc_metrics import log_loss
from tfc_preprocess import MissingnessPreprocessor

C_GRID = tuple(float(c) for c in np.logspace(-3, 2, 11))
VARIANTS = {"linear_l2_plain": False, "linear_l2_missing_ind": True}
PREPROCESSING_LABEL = {False: "log_median_standardise", True: "log_indicator_median_standardise"}


class LinearFitted:
    def __init__(self, pre, clf, c, cv_table):
        self.pre, self.clf, self.c, self.cv_table = pre, clf, c, cv_table

    def predict_proba(self, X):
        return self.clf.predict_proba(self.pre.transform(X).to_numpy())

    def predict(self, X):
        return self.clf.predict(self.pre.transform(X).to_numpy())


def _lr(c):
    return LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=5000)


def fit_linear(X: pd.DataFrame, y, groups, add_indicators: bool, c_grid=C_GRID, n_splits: int = 5):
    assert_no_forbidden(X.columns, "linear training frame")
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    cv = []
    for c in c_grid:
        losses = []
        for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
            pre = MissingnessPreprocessor(add_indicators=add_indicators).fit(X.iloc[tr])
            clf = _lr(c).fit(pre.transform(X.iloc[tr]).to_numpy(), y[tr])
            losses.append(log_loss(y[va], clf.predict_proba(pre.transform(X.iloc[va]).to_numpy())[:, 1]))
        cv.append({"C": c, "cv_log_loss": float(np.mean(losses))})
    cv_table = pd.DataFrame(cv)
    best = float(cv_table.sort_values(["cv_log_loss", "C"]).iloc[0]["C"])
    pre = MissingnessPreprocessor(add_indicators=add_indicators).fit(X)
    clf = _lr(best).fit(pre.transform(X).to_numpy(), y)
    return LinearFitted(pre, clf, best, cv_table)
