#!/usr/bin/env python3
"""The three catalogue models of the ablation at their round-3 settings, CPU only.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.
Revision 4 (2026-12-09): the linear model's inner cross-validation folds are PINNED to the round-3 split (`abl_linear.fit_linear_pinned`; Claude Sonnet
subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the Claude Code primary assistant,
claude-opus-5-5); `fit_model` takes the folds as an argument.
Revision 5 (2026-12-10; same author line, in response to the independent Codex audit of 2026-12-10): docstring wording only, no code change (the
fixed-hyper-parameter statement below now separates the fixed tree settings from the linear model's fixed C-selection PROCEDURE).

Round-3 harness (`Runs/2026-11-28_tabular_fair_comparison_v1/scripts/tfc_models.py`, `tfc_linear.py`) settings, reproduced here without
importing `tfc_models` (it imports `tfc_common` / `tfc_labels`, which need the repository).  `tests/test_models_equivalence.py`
proves the equivalence against the harness on the Mac:

    lgbm_logloss_optimal   LightGBM `shallow` (learning_rate 0.03, n_estimators 100, num_leaves 7, min_child_samples 50) on the frozen
                           z-score transform; CPU, deterministic=True, force_col_wise=True, fixed n_jobs; seeds 42, 17, 103
    rf_logloss_optimal     the frozen week-9 random forest (`maruccia_model_frozen.fit_model`, a byte-identical copy of
                           `Runs/2026-11-21_week9_maruccia/scripts/model.py`), setting `leaf15` (min_samples_leaf 15, 100 trees)
    linear_l2_missing_ind  `tfc_linear.fit_linear(add_indicators=True)` (vendored byte-identically) with its inner folds pinned (`abl_linear`, plan
                           revision 4): L2 logistic regression, log1p + missingness indicators + median + standardise, C by 5-fold group CV
                           (groups = component) on train rows only, the folds being the round-3 `GroupKFold` split shipped in the input zip

Binary class uses the same settings (`shallow`, `leaf15`) as round 3 (there `*_logloss_optimal` is an alias of the frozen setting).
The tree settings (LightGBM, random forest) are fixed for every feature set and are not re-tuned.  The linear model's PROCEDURE is fixed, not its C: C is
re-selected for every feature set by the inner 5-fold group cross-validation on the train rows only (pinned folds, grid 1e-3 .. 1e2; the validation rows never
select C), so its ablation contrast measures the cost of removing features when C can readjust.  A GPU is never used: `lightgbm_params` refuses any device but 'cpu' (round 3
found that CUDA LightGBM is not bit-reproducible).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from abl_linear import fit_linear_pinned
from tfc_features import assert_no_forbidden

# SHA-256 of the frozen week-9 model.py (equal to the hash pinned by the round-3 harness, tfc_common.FROZEN_SHA256["model.py"])
FROZEN_MODEL_SHA256 = "0ecb592471936ffcaa816d88e7520089f054cedff1fa44489ab679d07a3cfb4f"

SEEDS = (42, 17, 103)
MAIN_SEED = 42
MODELS = {
    "lgbm_logloss_optimal": {"family": "lightgbm", "setting": "shallow", "seeded": True},
    "linear_l2_missing_ind": {"family": "logistic_l2", "setting": "cv_c_on_train", "seeded": False},
    "rf_logloss_optimal": {"family": "random_forest", "setting": "leaf15", "seeded": True},
}
MODEL_NAMES = tuple(MODELS)
DECISION_MODELS = ("lgbm_logloss_optimal", "linear_l2_missing_ind")

LGBM_BASE = {"learning_rate": 0.2, "n_estimators": 800, "num_leaves": 25}
LGBM_SHALLOW = {"learning_rate": 0.03, "n_estimators": 100, "num_leaves": 7, "min_child_samples": 50}
RF_LEAF15 = {"min_samples_leaf": 15}
RF_N_ESTIMATORS = 100


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def cpu_count() -> int:
    """Usable CPUs (affinity-aware where the platform offers it), at least 1.  This sets n_jobs of every model."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def lightgbm_params(seed: int, n_jobs: int, device: str = "cpu") -> dict:
    """Keyword arguments of `lightgbm.LGBMClassifier` for the `shallow` setting, as `tfc_models.lightgbm_params("shallow", device="cpu")`.

    Only the CPU is accepted: with `deterministic=True` and `force_col_wise=True` LightGBM gives the same result for the same data and
    parameters, also with a different thread count; the CUDA build gives no such guarantee."""
    if device != "cpu":
        raise ValueError("this run is CPU only: LightGBM device must be 'cpu' (CUDA / GPU LightGBM is not bit-reproducible)")
    if not (isinstance(n_jobs, (int, np.integer)) and not isinstance(n_jobs, bool) and n_jobs >= 1):
        raise ValueError("n_jobs must be a positive integer")
    params = {**LGBM_BASE, **LGBM_SHALLOW}
    params.update(objective="binary", device_type="cpu", random_state=int(seed), n_jobs=int(n_jobs), verbosity=-1)
    params.update(deterministic=True, force_col_wise=True)
    assert params["device_type"] == "cpu"
    return params


def load_frozen_model(code_dir=None):
    """The frozen week-9 `model.py` (vendored as `maruccia_model_frozen.py`), imported after a SHA-256 check."""
    path = Path(code_dir or Path(__file__).resolve().parent) / "maruccia_model_frozen.py"
    got = sha256_file(path)
    if got != FROZEN_MODEL_SHA256:
        raise ValueError(f"{path} is not the frozen model.py (sha256 {got}, expected {FROZEN_MODEL_SHA256})")
    key = "_abl_frozen_model"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


class FittedTree:
    """z-score transform (frozen `TrainingTransform`) + an estimator; as `tfc_models.FittedTree`."""

    def __init__(self, transform, estimator, fm):
        self.transform, self.estimator, self._fm = transform, estimator, fm

    def _t(self, X):
        return self.transform.transform(self._fm._numeric_frame(X))

    def predict_proba(self, X):
        return self.estimator.predict_proba(self._t(X))


def fit_random_forest(X: pd.DataFrame, y, groups, seed: int, n_jobs: int):
    assert_no_forbidden(X.columns, "random-forest training frame")
    fm = load_frozen_model()
    model, meta = fm.fit_model(X, np.asarray(y), groups, seed=int(seed), jobs=int(n_jobs), device="cpu", estimator="random_forest",
                               selection="all", feature_set="base", task="classification", overrides=dict(RF_LEAF15))
    return model, {"estimator": "random_forest", "parameters": meta["parameters"], "seed": int(seed),
                   "selected_features": list(meta["selected_features"])}


def fit_lightgbm(X: pd.DataFrame, y, groups, seed: int, n_jobs: int):
    assert_no_forbidden(X.columns, "LightGBM training frame")
    params = lightgbm_params(seed, n_jobs)
    from lightgbm import LGBMClassifier                     # imported lazily: not installed on every machine
    fm = load_frozen_model()
    Xn = fm._numeric_frame(X)
    y = np.asarray(y)
    transform = fm.TrainingTransform("all", int(seed), int(n_jobs), 0, "classification").fit(Xn, y)
    est = LGBMClassifier(**params).fit(transform.transform(Xn), y)
    return FittedTree(transform, est, fm), {"estimator": "lightgbm", "parameters": params, "seed": int(seed),
                                            "selected_features": list(transform.features_)}


BLAS_THREADS_LINEAR = 2     # the linear model's lbfgs fit is sensitive to the BLAS thread count at ~1e-5 in log loss (see README); pinned


def _blas_limit():
    """Context manager pinning the BLAS / OpenMP thread pools to `BLAS_THREADS_LINEAR` (a no-op if threadpoolctl is missing)."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=BLAS_THREADS_LINEAR)
    except Exception:
        import contextlib
        return contextlib.nullcontext()


class PinnedLinear:
    """The harness's `LinearFitted`, with prediction under the same pinned thread pools as the fit."""

    def __init__(self, inner):
        self.inner = inner
        self.c = inner.c
        self.pre = inner.pre
        self.cv_table = inner.cv_table

    def predict_proba(self, X):
        with _blas_limit():
            return self.inner.predict_proba(X)


def fit_linear_model(X: pd.DataFrame, y, groups, folds):
    """`tfc_linear.fit_linear(add_indicators=True)` with the inner-CV folds PINNED (plan revision 4): `folds` is one integer fold id per row of `X`
    (looked up by `clump_id` from the input zip's `data/{task}_train_cv_folds.csv`).  There is no fallback: `folds=None` is an error."""
    assert_no_forbidden(X.columns, "linear training frame")          # as `fit_linear`: the forbidden-column assertion comes first
    if folds is None:
        raise ValueError("linear_l2_missing_ind needs the pinned inner-CV folds (`folds`, looked up by clump_id from the input zip); "
                         "it never recomputes GroupKFold at run time")
    folds = np.asarray(folds)
    with _blas_limit():
        model = fit_linear_pinned(X, np.asarray(y).astype(int), folds, add_indicators=True, groups=np.asarray(groups))
    return PinnedLinear(model), {"estimator": "logistic_l2", "selected_C": float(model.c),
                                 "indicator_columns": list(model.pre.indicator_cols_), "seed": None,
                                 "blas_threads": BLAS_THREADS_LINEAR, "cv_folds": "pinned",
                                 "cv_fold_rows": [int((folds == f).sum()) for f in range(int(folds.max()) + 1)] if len(folds) else [],
                                 "cv_log_loss_by_C": {f"{c:.6g}": float(v) for c, v in zip(model.cv_table["C"], model.cv_table["cv_log_loss"])}}


def fit_model(model_name: str, X: pd.DataFrame, y, groups, seed, n_jobs: int, folds=None):
    """Fit one comparator on the (train) frame `X`; returns (fitted model with `predict_proba`, metadata).  `folds` (one pinned inner-CV fold id per
    row of `X`) is used by the linear model only and is required for it; the tree models ignore it."""
    fam = MODELS[model_name]["family"]
    if fam == "lightgbm":
        return fit_lightgbm(X, y, groups, seed, n_jobs)
    if fam == "random_forest":
        return fit_random_forest(X, y, groups, seed, n_jobs)
    if fam == "logistic_l2":
        return fit_linear_model(X, y, groups, folds)
    raise KeyError(model_name)


def predict_pos(model, X: pd.DataFrame) -> np.ndarray:
    """Probability of class 1."""
    return np.asarray(model.predict_proba(X))[:, 1].astype(np.float64)


def seeds_for(model_name: str) -> tuple:
    return SEEDS if MODELS[model_name]["seeded"] else (None,)
