#!/usr/bin/env python3
"""The two round-2 catalogue mean-class models of the ablation at their frozen settings, CPU only.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.

Round 2 (`Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02_catalogue_fit.py`) fitted the frozen week-9 `model.fit_model` (a byte-identical copy
is vendored here as `maruccia_model_frozen.py`, SHA-256 checked before it is imported) with `task='regression'`, `selection='all'`,
`feature_set='base'`, seed 42, and the settings selected in the week-9 cell-D sweep (`cell_D_sweep_v1/sweep.json`):

    lgbm_regressor   LightGBM regressor, setting `shallow` (learning_rate 0.03, n_estimators 100, num_leaves 7, min_child_samples 50), on the
                     frozen z-score transform; round 2 ran it with device='cuda'.  HERE: device='cpu', which the frozen function turns into
                     device_type='cpu', deterministic=True, force_col_wise=True, fixed n_jobs.  Seeds 42, 17, 103.
    rf_regressor     the frozen scikit-learn random forest regressor, setting `leaf15` (min_samples_leaf 15, 100 trees), training-median
                     imputation after the same z-score transform; CPU in round 2 as here.  Seeds 42, 17, 103.

Both predict a value that is clipped to [1, 2] (`FittedMaruccia.predict`), as in round 2.  No hyper-parameter is re-tuned per feature set.  A GPU is
never used: `fit_model` refuses any device but 'cpu' (round 3 found that CUDA LightGBM is not bit-reproducible).  This module calls the frozen
fitting function; it does not re-implement it (the only re-statement of the parameters is `lightgbm_params`, which the plan-consistency check and
the tests compare with what the frozen function really passes to LightGBM).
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

from tfc_features import assert_no_forbidden

# SHA-256 of the frozen week-9 model.py (the hash pinned by the round-3 harness and recorded in the round-2 provenance)
FROZEN_MODEL_SHA256 = "0ecb592471936ffcaa816d88e7520089f054cedff1fa44489ab679d07a3cfb4f"

SEEDS = (42, 17, 103)
MAIN_SEED = 42
MODELS = {
    "lgbm_regressor": {"family": "lightgbm", "setting": "shallow", "seeded": True},
    "rf_regressor": {"family": "random_forest", "setting": "leaf15", "seeded": True},
}
MODEL_NAMES = tuple(MODELS)
DECISION_MODELS = MODEL_NAMES                  # both models enter the verdict; there is no descriptive-only comparator in this run

LGBM_BASE = {"learning_rate": 0.2, "n_estimators": 800, "num_leaves": 25}                         # frozen model.py PAPER_BASE['base']
LGBM_SHALLOW = {"learning_rate": 0.03, "n_estimators": 100, "num_leaves": 7, "min_child_samples": 50}
RF_LEAF15 = {"min_samples_leaf": 15}
RF_N_ESTIMATORS = 100
OVERRIDES = {"lgbm_regressor": LGBM_SHALLOW, "rf_regressor": RF_LEAF15}
ESTIMATOR = {"lgbm_regressor": "lightgbm", "rf_regressor": "random_forest"}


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
    """The keyword arguments the frozen `model.fit_model(..., device='cpu', task='regression')` passes to `lightgbm.LGBMRegressor` for the
    `shallow` setting (`tests/test_models.py` compares them with what the frozen function really passes).

    Only the CPU is accepted: with `deterministic=True` and `force_col_wise=True` LightGBM gives the same result for the same data and parameters,
    also with a different thread count; the CUDA build gives no such guarantee."""
    if device != "cpu":
        raise ValueError("this run is CPU only: LightGBM device must be 'cpu' (CUDA / GPU LightGBM is not bit-reproducible)")
    if not (isinstance(n_jobs, (int, np.integer)) and not isinstance(n_jobs, bool) and n_jobs >= 1):
        raise ValueError("n_jobs must be a positive integer")
    params = {**LGBM_BASE, **LGBM_SHALLOW}
    params.update(deterministic=True, force_col_wise=True, objective="regression", device_type="cpu", random_state=int(seed), n_jobs=int(n_jobs),
                  verbosity=-1)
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


def fit_model(model_name: str, X: pd.DataFrame, y, groups, seed, n_jobs: int, device: str = "cpu"):
    """Fit one of the two round-2 regressors on the (train) frame `X` with the frozen function; returns (fitted model, metadata).

    `fitted.predict_raw(X)` is the unclipped prediction, `fitted.predict(X)` the prediction clipped to [1, 2]."""
    if device != "cpu":
        raise ValueError("this run is CPU only: device must be 'cpu' (CUDA / GPU LightGBM is not bit-reproducible)")
    if model_name not in MODELS:
        raise KeyError(model_name)
    if not (isinstance(n_jobs, (int, np.integer)) and not isinstance(n_jobs, bool) and n_jobs >= 1):
        raise ValueError("n_jobs must be a positive integer")
    assert_no_forbidden(X.columns, f"{model_name} training frame")
    y = np.asarray(y, dtype=np.float64)
    if not (np.isfinite(y).all() and (y >= 1.0).all() and (y <= 2.0).all()):
        raise ValueError("mean-class labels must be finite and in [1, 2]")
    fm = load_frozen_model()
    model, meta = fm.fit_model(X, y, np.asarray(groups), seed=int(seed), jobs=int(n_jobs), device="cpu", estimator=ESTIMATOR[model_name],
                               selection="all", feature_set="base", task="regression", overrides=dict(OVERRIDES[model_name]))
    params = dict(meta["parameters"])
    if MODELS[model_name]["family"] == "lightgbm":
        params.update(deterministic=True, force_col_wise=True, objective="regression", device_type="cpu", random_state=int(seed), n_jobs=int(n_jobs),
                      verbosity=-1)
    return model, {"estimator": ESTIMATOR[model_name], "device": "cpu", "parameters": params, "seed": int(seed),
                   "selected_features": list(meta["selected_features"]),
                   "constant_or_unobserved_features": list(meta["constant_or_unobserved_features"])}


def predict(model, X: pd.DataFrame):
    """(prediction clipped to [1, 2], number of rows the clip changed)."""
    raw = np.asarray(model.predict_raw(X), dtype=np.float64)
    clipped = np.clip(raw, 1.0, 2.0)
    return clipped, int(np.count_nonzero(raw != clipped))


def seeds_for(model_name: str) -> tuple:
    return SEEDS if MODELS[model_name]["seeded"] else (None,)
