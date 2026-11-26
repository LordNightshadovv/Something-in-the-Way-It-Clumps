"""Shared helpers for the TabPFN v2 evaluation (Cell D, buffer 0, base features).

Everything here is train/validation safe: `load` only touches the test partition when the
caller passes ``partition="test"``, and then only through ``data.load_split(allow_test=True)``.
Only `score_frozen.py` does that, and only after `FROZEN.json` exists.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*remainder.*ColumnTransformer.*", category=FutureWarning)

HERE = Path(__file__).resolve().parent
RUN_DIR = HERE.parent
DEFAULT_ROOT = RUN_DIR.parents[1]  # <root>/Runs/2026-11-26_tabpfn_v2 -> <root>
LOADER_RELATIVE = Path("Runs/2026-11-21_week9_maruccia/scripts/data.py")

CELL, BUFFER, FEATURE_SET, COMPLETE_PHYSICAL = "D", 0, "base", True
TASKS = ("classification", "regression", "presence")
SEEDS = (42, 17, 103)
N_ESTIMATORS = (4, 8, 16, 32)
PRETRAINING_ROW_LIMIT = 10_000
CLIP = (1.0, 2.0)

# v2 checkpoints that tabpfn 10.2.0 selects for `ModelVersion.V2` (its
# `ModelSource.get_classifier_v2()/get_regressor_v2().default_filename`), with their official
# SHA-256 (Hugging Face LFS object id, read from
# https://huggingface.co/api/models/Prior-Labs/TabPFN-v2-{clf,reg}/tree/main on 2026-11-26).
# The v2 classifier default is the fine-tuned zk73skhh file (byte-identical to the repo's
# `tabpfn-v2-classifier-v2_default.ckpt`), not the original Jan-2025 `tabpfn-v2-classifier.ckpt`.
CHECKPOINTS = {
    "classification": {
        "repo": "Prior-Labs/TabPFN-v2-clf",
        "file": "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt",
        "official_sha256": "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49",
        "official_size": 29009539,
    },
    "regression": {
        "repo": "Prior-Labs/TabPFN-v2-reg",
        "file": "tabpfn-v2-regressor.ckpt",
        "official_sha256": "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736",
        "official_size": 44390977,
    },
}
CHECKPOINTS["presence"] = CHECKPOINTS["classification"]


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_dir() -> Path:
    """Directory holding the checkpoints (override with TABPFN_V2_CKPT_DIR)."""
    return Path(os.environ.get("TABPFN_V2_CKPT_DIR", RUN_DIR / "checkpoints")).expanduser()


def checkpoint_path(task: str) -> Path:
    return checkpoint_dir() / CHECKPOINTS[task]["file"]


def verify_checkpoint(task: str) -> dict:
    """Return path, size and SHA-256; raise if it differs from the official hash."""
    path = checkpoint_path(task)
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {path}; run scripts/fetch_checkpoints.py")
    info = {"path": str(path), "size": path.stat().st_size, "sha256": sha256_file(path)}
    if info["sha256"] != CHECKPOINTS[task]["official_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch for {path}: {info['sha256']}")
    return info


def load_loader(root: Path):
    path = Path(root) / LOADER_RELATIVE
    spec = importlib.util.spec_from_file_location("astro_data_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(root: Path, task: str, partition: str):
    """Return (X, y, ids, meta) from the frozen loader for Cell D, buffer 0, base features."""
    loader = load_loader(root)
    X, y, ids, _groups, meta = loader.load_split(
        Path(root), partition, CELL, BUFFER,
        allow_test=(partition == "test"),
        feature_set=FEATURE_SET, complete_physical=COMPLETE_PHYSICAL, task=task,
    )
    return X, y, ids, meta


def as_matrix(X: pd.DataFrame) -> np.ndarray:
    return X.to_numpy(dtype=np.float64)


def context_rows(task: str, config: dict, n_train: int, seed: int) -> np.ndarray:
    """Indices of the training rows used as in-context examples."""
    if config["context"] == "subsample_10000":
        rng = np.random.RandomState(seed)
        return np.sort(rng.choice(n_train, size=PRETRAINING_ROW_LIMIT, replace=False))
    return np.arange(n_train)


def grid(task: str) -> list[dict]:
    """The full (small) validation grid for a task."""
    if task == "presence":
        contexts = ("all_rows_ignore_limits", "subsample_10000")
    else:
        contexts = ("all_rows",)
    rows = []
    for context in contexts:
        for n in N_ESTIMATORS:
            rows.append({
                "config": f"n{n}_{context}", "n_estimators": n, "context": context,
                "ignore_pretraining_limits": context == "all_rows_ignore_limits",
            })
    return rows


def make_model(task: str, config: dict, seed: int, device: str):
    """Official TabPFN v2 (in-context learning, no gradient training), explicit checkpoint."""
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion

    kwargs = dict(
        n_estimators=config["n_estimators"], random_state=seed, device=device,
        model_path=str(checkpoint_path(task)),
    )
    if config["ignore_pretraining_limits"]:
        kwargs["ignore_pretraining_limits"] = True
    cls = TabPFNRegressor if task == "regression" else TabPFNClassifier
    return cls.create_default_for_version(ModelVersion.V2, **kwargs)


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def fit_predict(task: str, config: dict, seed: int, Xtr, ytr, eval_sets: dict, device: str):
    """Fit on the context, predict each evaluation matrix.

    Returns (predictions, timing). For classification/presence the prediction is
    P(class 1); for regression it is the raw (unclipped) mean prediction.
    """
    import torch

    model = make_model(task, config, seed, device)
    idx = context_rows(task, config, len(Xtr), seed)
    Xc, yc = as_matrix(Xtr)[idx], np.asarray(ytr)[idx]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    _sync()
    t0 = time.perf_counter()
    model.fit(Xc, yc)
    _sync()
    timing = {"fit_s": time.perf_counter() - t0, "context_rows": int(len(idx))}
    if task != "regression" and list(model.classes_) != [0, 1]:
        raise ValueError(f"Unexpected class order {model.classes_}")
    predictions = {}
    for name, X in eval_sets.items():
        _sync()
        t0 = time.perf_counter()
        if task == "regression":
            out = np.asarray(model.predict(as_matrix(X)), dtype=np.float64)
        else:
            out = np.asarray(model.predict_proba(as_matrix(X)), dtype=np.float64)[:, 1]
        _sync()
        timing[f"predict_{name}_s"] = time.perf_counter() - t0
        predictions[name] = out
    timing["peak_gpu_mem_mb"] = (
        torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else float("nan")
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predictions, timing


# ----------------------------------------------------------------------------- metrics

def binary_metrics(y, p, prefix: str = "") -> dict:
    """Binary-probability metrics; class 1 is predicted when p > 0.5."""
    from sklearn.metrics import (
        average_precision_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
        roc_auc_score,
    )

    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    pred = (p > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)), "n_positive": int(y.sum()), "observed_rate": float(y.mean()),
        "mean_pred": float(p.mean()),
        "accuracy": float((pred == y).mean()),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
        "recall_class0": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "recall_class1": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return {prefix + k: v for k, v in out.items()}


def regression_metrics(y, raw) -> dict:
    """Metrics of the [1, 2]-clipped mean-class prediction plus derived binary scores."""
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    y = np.asarray(y, dtype=np.float64)
    raw = np.asarray(raw, dtype=np.float64)
    clipped = np.clip(raw, *CLIP)
    err = clipped - y
    yb = (y > 1.5).astype(int)
    pb = (clipped > 1.5).astype(int)
    tp = int(((pb == 1) & (yb == 1)).sum())
    tn = int(((pb == 0) & (yb == 0)).sum())
    fp = int(((pb == 1) & (yb == 0)).sum())
    fn = int(((pb == 0) & (yb == 1)).sum())
    out = {
        "n": int(len(y)), "observed_mean": float(y.mean()),
        "mean_pred": float(clipped.mean()), "mean_pred_raw": float(raw.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
        "mse": float(np.mean(err ** 2)),
        "raw_mse": float(np.mean((raw - y) ** 2)),
        "n_clipped": int(((raw < CLIP[0]) | (raw > CLIP[1])).sum()),
        "n_clipped_low": int((raw < CLIP[0]).sum()), "n_clipped_high": int((raw > CLIP[1]).sum()),
        # Derived: threshold the clipped regression output at 1.5 (class 1 iff pred > 1.5).
        "derived_binary_observed_rate": float(yb.mean()),
        "derived_binary_accuracy": float((pb == yb).mean()),
        "derived_binary_macro_f1": float(f1_score(yb, pb, average="macro", labels=[0, 1], zero_division=0)),
        "derived_binary_recall_class0": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "derived_binary_recall_class1": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "derived_binary_roc_auc": float(roc_auc_score(yb, clipped)),
        "derived_binary_average_precision": float(average_precision_score(yb, clipped)),
        "derived_tn": tn, "derived_fp": fp, "derived_fn": fn, "derived_tp": tp,
    }
    return out


def metrics_for(task: str, y, prediction) -> dict:
    return regression_metrics(y, prediction) if task == "regression" else binary_metrics(y, prediction)


def primary_metric(task: str) -> str:
    """Validation selection metric (lower is better)."""
    return "mse" if task == "regression" else "log_loss"


def constant_prediction(task: str, ytrain, n: int) -> np.ndarray:
    """Train base rate (classification/presence) or train mean (regression)."""
    return np.full(n, float(np.mean(ytrain)))


def save_json(path: Path, payload) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
