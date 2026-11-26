"""Shared helpers for the hand-reasoned (NOT trained) tiny-network harness.

Blinding: this module can load the TRAIN partition only (``load_train`` and
``load_train_inputs``).  The validation/test loading code lives exclusively in
``evaluate_heldout.py``, which refuses to run until ``FROZEN.json`` exists.

Running this file directly (``python scripts/common.py``) writes
``preprocessing/{task}_train_stats.json`` for both tasks.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score

RUN_DIR = Path(__file__).resolve().parents[1]
ROOT = RUN_DIR.parents[1]  # project root (contains Runs/)
DATA_PATH = ROOT / "Runs/2026-11-21_week9_maruccia/scripts/data.py"
PREPROCESSING_DIR = RUN_DIR / "preprocessing"
OUTPUTS_DIR = RUN_DIR / "outputs"
WEIGHTS_DIR = RUN_DIR / "weights"

CELL = "D"
BUFFER = 0
TASKS = ("presence", "regression")
N_HIDDEN = 4
OUTPUT_FOR_TASK = {"presence": "sigmoid", "regression": "one_plus_sigmoid"}


# --------------------------------------------------------------------------- data


@functools.lru_cache(maxsize=1)
def data_module():
    """Import the existing loader module (``week9_maruccia/scripts/data.py``)."""
    spec = importlib.util.spec_from_file_location("week9_data", DATA_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["week9_data"] = module
    spec.loader.exec_module(module)
    return module


def feature_order() -> tuple:
    return tuple(data_module().BASE_FEATURES)


def _check_task(task: str) -> None:
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")


def load_train(task: str):
    """Return (X, y, ids, stats) for the TRAIN partition, Cell D, buffer 0, base features."""
    _check_task(task)
    X, y, ids, _groups, _meta = data_module().load_split(
        ROOT, "train", CELL, BUFFER, task=task
    )
    if tuple(X.columns) != feature_order():
        raise ValueError("Unexpected feature column order from loader")
    return X, y, ids, fit_preprocessing(X)


def load_train_inputs(task: str):
    """Return (X, ids, stats) for TRAIN; the target is discarded immediately."""
    X, _y, ids, stats = load_train(task)
    return X, ids, stats


# ------------------------------------------------------------------ preprocessing


def fit_preprocessing(X: pd.DataFrame) -> dict:
    """Fit training-only stats exactly as the existing neural benchmark does."""
    median = X.median()
    filled = X.fillna(median)
    center = filled.mean()
    scale = filled.std(ddof=0).replace(0, 1)
    return {
        "feature_order": list(X.columns),
        "median": median,
        "center": center,
        "scale": scale,
        "n_rows": int(len(X)),
        "missing": {c: int(v) for c, v in X.isna().sum().items()},
    }


def preprocess_frame(X: pd.DataFrame, stats: dict) -> pd.DataFrame:
    if list(X.columns) != list(stats["feature_order"]):
        raise ValueError("X columns do not match the preprocessing feature order")
    return (X.fillna(stats["median"]) - stats["center"]) / stats["scale"]


def preprocess(X: pd.DataFrame, stats: dict) -> np.ndarray:
    """Standardized float64 array (n_rows, 14) using TRAINING stats."""
    return preprocess_frame(X, stats).to_numpy(dtype=np.float64)


def stats_to_json(stats: dict) -> dict:
    order = stats["feature_order"]
    return {
        "feature_order": list(order),
        "median": {c: float(stats["median"][c]) for c in order},
        "center": {c: float(stats["center"][c]) for c in order},
        "scale": {c: float(stats["scale"][c]) for c in order},
        "n_rows": int(stats["n_rows"]),
        "missing": {c: int(stats["missing"][c]) for c in order},
    }


def stats_path(task: str) -> Path:
    return PREPROCESSING_DIR / f"{task}_train_stats.json"


def save_preprocessing(task: str) -> Path:
    """Fit TRAIN stats for ``task`` and write ``preprocessing/{task}_train_stats.json``."""
    _check_task(task)
    X, _ids, stats = load_train_inputs(task)
    PREPROCESSING_DIR.mkdir(parents=True, exist_ok=True)
    path = stats_path(task)
    path.write_text(json.dumps(stats_to_json(stats), indent=2) + "\n")
    return path


def load_saved_stats(task: str) -> dict:
    path = stats_path(task)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python scripts/common.py` first")
    return json.loads(path.read_text())


def assert_stats_equal(stats: dict, saved: dict, rtol: float = 1e-12) -> None:
    """Assert freshly fitted TRAIN stats equal the saved JSON."""
    fresh = stats_to_json(stats)
    assert fresh["feature_order"] == saved["feature_order"], "feature_order differs"
    assert fresh["n_rows"] == saved["n_rows"], "n_rows differs"
    assert fresh["missing"] == saved["missing"], "missing counts differ"
    for key in ("median", "center", "scale"):
        a = np.array([fresh[key][c] for c in fresh["feature_order"]])
        b = np.array([saved[key][c] for c in fresh["feature_order"]])
        assert np.allclose(a, b, rtol=rtol, atol=0.0), f"{key} differs from saved stats"


# ---------------------------------------------------------------------- weights


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_weights(arg) -> Path:
    """Resolve a weights argument: as given, then under run dir, then under weights/."""
    p = Path(arg)
    candidates = [p, RUN_DIR / p, WEIGHTS_DIR / p]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"weights file not found: {arg} (tried {[str(c) for c in candidates]})")


def _matrix(name, value, shape):
    try:
        arr = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: not a rectangular numeric array ({exc})") from exc
    if arr.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: contains non-finite values")
    return arr


def load_weights(path, task: str | None = None) -> dict:
    """Load and validate a weights JSON (4x14 -> 4 -> 1; 65 parameters)."""
    path = Path(path)
    raw = json.loads(path.read_text())
    required = ("task", "version", "feature_order", "W1", "b1", "w2", "b2", "unit_names", "output")
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"{path.name}: missing keys {missing}")
    if raw["task"] not in TASKS:
        raise ValueError(f"{path.name}: task must be one of {TASKS}")
    if task is not None and raw["task"] != task:
        raise ValueError(f"{path.name}: task {raw['task']!r} != expected {task!r}")
    if raw["output"] != OUTPUT_FOR_TASK[raw["task"]]:
        raise ValueError(
            f"{path.name}: output {raw['output']!r} invalid for task {raw['task']!r} "
            f"(expected {OUTPUT_FOR_TASK[raw['task']]!r})"
        )
    order = feature_order()
    if list(raw["feature_order"]) != list(order):
        raise ValueError(f"{path.name}: feature_order does not match the X column order {list(order)}")
    n_in = len(order)
    if isinstance(raw["b2"], (list, tuple, dict)):
        raise ValueError(f"{path.name}: b2 must be a scalar")
    b2 = float(raw["b2"])
    if not math.isfinite(b2):
        raise ValueError(f"{path.name}: b2 is not finite")
    names = list(raw["unit_names"])
    if len(names) != N_HIDDEN or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{path.name}: unit_names must be {N_HIDDEN} strings")
    weights = {
        "task": raw["task"],
        "version": str(raw["version"]),
        "feature_order": list(order),
        "W1": _matrix("W1", raw["W1"], (N_HIDDEN, n_in)),
        "b1": _matrix("b1", raw["b1"], (N_HIDDEN,)),
        "w2": _matrix("w2", raw["w2"], (N_HIDDEN,)),
        "b2": b2,
        "unit_names": names,
        "output": raw["output"],
        "path": str(path),
        "sha256": sha256_file(path),
    }
    weights["n_params"] = int(
        weights["W1"].size + weights["b1"].size + weights["w2"].size + 1
    )
    assert weights["n_params"] == N_HIDDEN * n_in + N_HIDDEN + N_HIDDEN + 1 == 65
    return weights


def forward(z: np.ndarray, weights: dict):
    """Return (hidden activations h [n,4], pre-activation s [n], prediction [n])."""
    z = np.asarray(z, dtype=np.float64)
    h = np.maximum(z @ weights["W1"].T + weights["b1"], 0.0)
    s = h @ weights["w2"] + weights["b2"]
    p = expit(s)
    pred = p if weights["output"] == "sigmoid" else 1.0 + p
    return h, s, pred


# ---------------------------------------------------------------------- metrics


def log_loss(y, p, eps: float = 1e-15) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def average_precision(y, p) -> float:
    return float(average_precision_score(np.asarray(y, dtype=int), np.asarray(p, dtype=np.float64)))


def accuracy(y, p, threshold: float = 0.5) -> float:
    y = np.asarray(y, dtype=int)
    return float(np.mean((np.asarray(p) >= threshold).astype(int) == y))


def rmse(y, pred) -> float:
    d = np.asarray(y, dtype=np.float64) - np.asarray(pred, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


def mae(y, pred) -> float:
    d = np.asarray(y, dtype=np.float64) - np.asarray(pred, dtype=np.float64)
    return float(np.mean(np.abs(d)))


if __name__ == "__main__":
    for _task in TASKS:
        print(f"wrote {save_preprocessing(_task)}")
