#!/usr/bin/env python3
"""Tree models of the comparison: frozen week-9 hyper-parameter grids, deterministic LightGBM builder, RF fits.

Everything the week-9 sweep (`Runs/2026-11-21_week9_maruccia/scripts/sweep_cell_d.py`) did is reproduced from the frozen,
hash-checked `model.py` (z-score `TrainingTransform`; the random forest is the frozen `fit_model`).  Differences, all on
purpose and all listed in the README:
  * LightGBM runs on CPU with `deterministic=True`, `force_col_wise=True` and a fixed thread count, so seeds and repeats are
    reproducible; the week-9 sweep used the CUDA build (not bit-reproducible, audit M6).  A CUDA mode exists but refuses to
    run with fewer than three repeats and records the per-row probability spread.
  * `leaf5_sqrt` is dropped from the classification / presence random-forest grid: for `RandomForestClassifier` the default
    `max_features` is already "sqrt", so `leaf5_sqrt` builds the identical forest as `leaf5` (the week-9 trials show
    byte-identical scores).  It is kept for regression, where the default is all features and it differs.
`lightgbm` is imported lazily, so the parameter builders and their tests run where it is not installed.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np

from tfc_common import load_frozen
from tfc_features import assert_no_forbidden

# --- frozen hyper-parameters -------------------------------------------------------------------------------------
# Maruccia Table 3 base parameter set (the frozen model.PAPER_BASE["base"]); asserted equal in the tests.
LGBM_BASE = {"learning_rate": 0.2, "n_estimators": 800, "num_leaves": 25}

LGBM_GRID = {          # identical to week-9 GRID["lightgbm"]
    "original": {},
    "rate_005": {"learning_rate": 0.05},
    "short": {"learning_rate": 0.05, "n_estimators": 100},
    "small": {"learning_rate": 0.05, "n_estimators": 100, "num_leaves": 7},
    "shallow": {"learning_rate": 0.03, "n_estimators": 100, "num_leaves": 7, "min_child_samples": 50},
}
RF_GRID_FROZEN = {     # identical to week-9 GRID["random_forest"]
    "original": {},
    "leaf5": {"min_samples_leaf": 5},
    "leaf15": {"min_samples_leaf": 15},
    "leaf5_sqrt": {"min_samples_leaf": 5, "max_features": "sqrt"},
}
RF_DROPPED_FOR_CLASSIFICATION = {"leaf5_sqrt": "identical to leaf5: RandomForestClassifier's default max_features is 'sqrt'"}
RF_GRID_CLASSIFICATION = {k: v for k, v in RF_GRID_FROZEN.items() if k not in RF_DROPPED_FOR_CLASSIFICATION}
RF_N_ESTIMATORS = 100      # the frozen random forest's (frozen model.fit_model default)

# The comparators of audit M2.  `frozen` = selected on macro_f1 at a fixed 0.5 cut-off (what every later run froze);
# `logloss_optimal` = the best mean validation log loss over the same week-9 sweep (verified by 00_audit_inputs.py).
# For presence the two differ (the inversion of audit M2); for the binary-class task the macro_f1 choice already IS the
# log-loss optimum (shallow LightGBM, leaf15 forest), so there `*_logloss_optimal` is an alias of `*_frozen` and is not refitted.
COMPARATOR_FAMILY = {"lgbm_frozen": "lightgbm", "rf_frozen": "random_forest",
                     "lgbm_logloss_optimal": "lightgbm", "rf_logloss_optimal": "random_forest"}
COMPARATOR_SETTINGS = {
    "presence": {"lgbm_frozen": "original", "rf_frozen": "original",
                 "lgbm_logloss_optimal": "shallow", "rf_logloss_optimal": "leaf15"},
    "binary_class": {"lgbm_frozen": "shallow", "rf_frozen": "leaf15",
                     "lgbm_logloss_optimal": "shallow", "rf_logloss_optimal": "leaf15"},
}
COMPARATOR_ROLE = {"lgbm_frozen": "frozen (macro_f1@0.5-selected)", "rf_frozen": "frozen (macro_f1@0.5-selected)",
                   "lgbm_logloss_optimal": "log_loss-optimal in the week-9 sweep",
                   "rf_logloss_optimal": "log_loss-optimal in the week-9 sweep"}
# presence defaults, kept for code that only needs the names / families
COMPARATORS = {name: {"family": COMPARATOR_FAMILY[name], "setting": COMPARATOR_SETTINGS["presence"][name],
                      "role": COMPARATOR_ROLE[name]} for name in COMPARATOR_FAMILY}


def comparator_spec(name: str, task: str) -> dict:
    return {"family": COMPARATOR_FAMILY[name], "setting": COMPARATOR_SETTINGS[task][name], "role": COMPARATOR_ROLE[name]}


def comparator_alias_of(name: str, task: str):
    """`*_logloss_optimal` is an alias of `*_frozen` when both name the same setting (binary class)."""
    if name.endswith("_logloss_optimal"):
        frozen = name.replace("_logloss_optimal", "_frozen")
        if COMPARATOR_SETTINGS[task][name] == COMPARATOR_SETTINGS[task][frozen]:
            return frozen
    return None


def rf_grid(task: str) -> dict:
    """Random-forest settings for a task: classification / presence lose the duplicate `leaf5_sqrt`."""
    if task in ("classification", "presence", "binary_class"):
        return dict(RF_GRID_CLASSIFICATION)
    if task in ("regression", "mean_class"):
        return dict(RF_GRID_FROZEN)
    raise ValueError(task)


def rf_estimator_params(setting: str, task: str = "classification", n_estimators: int = RF_N_ESTIMATORS) -> dict:
    """Constructor parameters the frozen `fit_model` gives the forest (without seed / jobs)."""
    grid = RF_GRID_FROZEN if setting in RF_GRID_FROZEN else None
    if grid is None:
        raise KeyError(setting)
    return {"n_estimators": n_estimators, **grid[setting]}


def duplicate_rf_settings(task: str, grid: dict) -> list:
    """Settings in `grid` that build a forest identical (as scikit-learn parameters) to an earlier one."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    cls = RandomForestRegressor if task in ("regression", "mean_class") else RandomForestClassifier
    seen, dups = {}, []
    for name, overrides in grid.items():
        params = cls(**{"n_estimators": RF_N_ESTIMATORS, **overrides}, random_state=0).get_params()
        key = repr(sorted(params.items()))
        if key in seen:
            dups.append((name, seen[key]))
        else:
            seen[key] = name
    return dups


# --- LightGBM parameters (no lightgbm import) ----------------------------------------------------------------------
def lightgbm_params(setting: str, *, device: str = "cpu", seed: int = 42, n_jobs: int = 4) -> dict:
    """Keyword arguments for `lightgbm.LGBMClassifier` (binary objective).

    cpu : `deterministic=True`, `force_col_wise=True`, fixed `n_jobs` (LightGBM's scikit-learn alias of `num_threads`).
    cuda: no determinism guarantee exists; `require_cuda_repeats` forces >= 3 repeats and a per-row spread record.
    `n_jobs` must be a positive integer: -1 / None would make the thread count depend on the machine."""
    if setting not in LGBM_GRID:
        raise KeyError(f"unknown LightGBM setting {setting!r}; known: {sorted(LGBM_GRID)}")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    if not (isinstance(n_jobs, (int, np.integer)) and not isinstance(n_jobs, bool) and n_jobs >= 1):
        raise ValueError("n_jobs must be a positive integer (the thread count is fixed for reproducibility)")
    params = {**LGBM_BASE, **LGBM_GRID[setting]}
    params.update(objective="binary", device_type=device, random_state=int(seed), n_jobs=int(n_jobs), verbosity=-1)
    if device == "cpu":
        params.update(deterministic=True, force_col_wise=True)
    return params


def require_cuda_repeats(device: str, n_repeats: int) -> int:
    """CUDA LightGBM is not bit-reproducible (up to 0.124 in a probability across identical seed-42 fits, audit M6)."""
    if device == "cuda" and n_repeats < 3:
        raise ValueError("device='cuda' needs n_repeats >= 3: the CUDA build is not bit-reproducible and the "
                         "fit-to-fit spread must be reported")
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    return int(n_repeats)


def probability_spread(prob_matrix) -> dict:
    """Per-row spread of probabilities over repeated fits (rows = repeats, columns = clumps)."""
    m = np.asarray(prob_matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] < 2:
        raise ValueError("need a (n_repeats >= 2, n_rows) matrix")
    spread = m.max(axis=0) - m.min(axis=0)
    return {
        "n_repeats": int(m.shape[0]), "n_rows": int(m.shape[1]),
        "max_spread": float(spread.max()), "p95_spread": float(np.quantile(spread, 0.95)),
        "median_spread": float(np.median(spread)), "mean_spread": float(spread.mean()),
        "n_rows_bit_identical": int(np.count_nonzero(spread == 0)),
    }


# --- fitted objects ----------------------------------------------------------------------------------------------------
class FittedTree:
    """z-score transform (frozen `TrainingTransform`) + an estimator; `predict` and `predict_proba` like the frozen class."""

    def __init__(self, transform, estimator):
        self.transform = transform
        self.estimator = estimator

    def _t(self, X):
        fm = load_frozen("model")
        return self.transform.transform(fm._numeric_frame(X))

    def predict(self, X):
        return self.estimator.predict(self._t(X))

    def predict_proba(self, X):
        return self.estimator.predict_proba(self._t(X))


def fit_random_forest(X, y, groups, setting: str, seed: int, jobs: int = 2, task: str = "classification"):
    """The frozen week-9 random forest (unchanged `fit_model`) with one of the grid's settings."""
    if setting not in rf_grid(task):
        raise KeyError(f"RF setting {setting!r} is not in the {task} grid {sorted(rf_grid(task))}")
    assert_no_forbidden(X.columns, "random-forest training frame")
    fm = load_frozen("model")
    model, meta = fm.fit_model(X, np.asarray(y), groups, seed=seed, jobs=jobs, device="cpu", estimator="random_forest",
                               selection="all", feature_set="base", task="classification",
                               overrides=dict(RF_GRID_FROZEN[setting]))
    return model, meta


def fit_lightgbm(X, y, groups, setting: str, seed: int, device: str = "cpu", jobs: int = 4):
    """LightGBM on the frozen z-score transform, with `lightgbm_params` (deterministic on CPU).  Lazy import."""
    assert_no_forbidden(X.columns, "LightGBM training frame")
    params = lightgbm_params(setting, device=device, seed=seed, n_jobs=jobs)
    from lightgbm import LGBMClassifier                    # not installed on the Mac; used on pt10
    fm = load_frozen("model")
    Xn = fm._numeric_frame(X)
    y = np.asarray(y)
    transform = fm.TrainingTransform("all", seed, jobs, 0, "classification").fit(Xn, y)
    est = LGBMClassifier(**params).fit(transform.transform(Xn), y)
    meta = {"estimator": "lightgbm", "parameters": params, "seed": int(seed), "device": device, "jobs": int(jobs),
            "selected_features": list(transform.features_), "missing_treatment": "lightgbm_native"}
    return FittedTree(transform, est), meta


def fit_tree(family: str, setting: str, X, y, groups, seed: int, *, device: str = "cpu", jobs: int = 2):
    if family == "random_forest":
        return fit_random_forest(X, y, groups, setting, seed, jobs)
    if family == "lightgbm":
        return fit_lightgbm(X, y, groups, setting, seed, device=device, jobs=jobs)
    raise ValueError(family)


def predict_both(model, X):
    """(probability of class 1, EXPLICIT hard label from `model.predict`)."""
    p = np.asarray(model.predict_proba(X))[:, 1]
    yhat = np.asarray(model.predict(X)).astype(np.int8)
    return p, yhat
