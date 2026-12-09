#!/usr/bin/env python3
"""Train-fitted preprocessing for LINEAR and NEURAL tabular models (audit M6b).

Problem: `f70_1kpc` and `color_70_250` are missing in about two thirds of the presence rows, and a missing 70 um flux is a
(non-)detection, i.e. a strong "starless / no YSO" signal.  Median imputation without an indicator moves those rows onto
the median of the DETECTED clumps and erases the signal (the cell-D neural net, the hand-written net and the linear
models of the catalogue re-run all did this).  Trees keep their native NaN handling (LightGBM) and are NOT preprocessed
here (the frozen random forest uses train-median imputation, unchanged).

Order of operations, every statistic fitted on TRAIN rows only:
  1. +-inf -> NaN;
  2. was-missing indicators (0/1) for every column that has a missing value in train, computed BEFORE imputation;
  3. signed log1p of the positive heavy-tailed columns (fluxes, masses, luminosities, ...; the two colours are left alone);
  4. median imputation (the median of the observed, log-transformed training values);
  5. standardise with the training mean and population std (std 0 -> 1) of the imputed training column.
The indicators stay 0/1 by default.  A column with no missing value in train gets no indicator (it would be constant in
train); a column that is missing only in validation is median-imputed without a flag, and `unseen_missing_counts`
reports how often that happens.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from tfc_features import POSITIVE_SCALE_COLUMNS

INDICATOR_SUFFIX = "__missing"


def signed_log1p(x):
    """sign(x) * log1p(|x|): equals log1p(x) for x >= 0 and is defined (odd) for the few non-positive values."""
    a = np.asarray(x, dtype=np.float64)
    return np.sign(a) * np.log1p(np.abs(a))


def _numeric(X: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame) or X.columns.has_duplicates:
        raise ValueError("X must be a DataFrame with unique column names")
    return X.astype(np.float64).replace([np.inf, -np.inf], np.nan)


class MissingnessPreprocessor:
    def __init__(self, log_columns=POSITIVE_SCALE_COLUMNS, add_indicators: bool = True,
                 standardize_indicators: bool = False):
        self.log_columns = tuple(log_columns)
        self.add_indicators = bool(add_indicators)
        self.standardize_indicators = bool(standardize_indicators)

    # ------------------------------------------------------------------------------------------------------------
    def _log(self, X: pd.DataFrame) -> pd.DataFrame:
        Xl = X.copy()
        for c in self.log_cols_:
            Xl[c] = signed_log1p(Xl[c].to_numpy())          # NaN stays NaN
        return Xl

    def fit(self, X: pd.DataFrame) -> "MissingnessPreprocessor":
        X = _numeric(X)
        self.columns_ = list(X.columns)
        self.log_cols_ = [c for c in self.columns_ if c in self.log_columns]
        self.indicator_cols_ = [c for c in self.columns_ if X[c].isna().any()] if self.add_indicators else []
        Xl = self._log(X)
        self.median_ = Xl.median()
        if self.median_.isna().any():
            raise ValueError(f"No observed training value in {self.median_.index[self.median_.isna()].tolist()}")
        filled = Xl.fillna(self.median_)
        self.center_ = filled.mean()
        scale = filled.std(ddof=0)
        self.scale_ = scale.where(scale > 0, 1.0)
        self.train_missing_rate_ = X.isna().mean()
        if self.indicator_cols_ and self.standardize_indicators:
            ind = X[self.indicator_cols_].isna().astype(np.float64)
            sd = ind.std(ddof=0)
            self.ind_center_ = ind.mean()
            self.ind_scale_ = sd.where(sd > 0, 1.0)
        return self

    @property
    def feature_names_out_(self):
        return list(self.columns_) + [c + INDICATOR_SUFFIX for c in self.indicator_cols_]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _numeric(X)
        if list(X.columns) != self.columns_:
            raise ValueError(f"Columns {list(X.columns)} differ from the fitted {self.columns_}")
        flags = X[self.indicator_cols_].isna().astype(np.float64)     # BEFORE any imputation
        Xl = self._log(X)
        z = (Xl.fillna(self.median_) - self.center_) / self.scale_
        if self.indicator_cols_:
            if self.standardize_indicators:
                flags = (flags - self.ind_center_) / self.ind_scale_
            flags.columns = [c + INDICATOR_SUFFIX for c in self.indicator_cols_]
            z = pd.concat([z, flags], axis=1)
        return z

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def unseen_missing_counts(self, X: pd.DataFrame) -> dict:
        """Rows missing a value in a column that had no indicator (no missing value in train)."""
        X = _numeric(X)
        no_flag = [c for c in self.columns_ if c not in self.indicator_cols_]
        return {c: int(X[c].isna().sum()) for c in no_flag if X[c].isna().any()}

    def describe(self) -> dict:
        return {
            "add_indicators": self.add_indicators,
            "standardize_indicators": self.standardize_indicators,
            "log_columns": self.log_cols_,
            "indicator_columns": self.indicator_cols_,
            "train_missing_rate": {c: float(self.train_missing_rate_[c]) for c in self.columns_},
            "median_log_scale": {c: float(self.median_[c]) for c in self.columns_},
        }
