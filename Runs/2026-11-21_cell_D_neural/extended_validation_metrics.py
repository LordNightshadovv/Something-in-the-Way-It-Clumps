"""Extended VALIDATION-ONLY metrics from the saved prediction files of this run (no refit, no model weights loaded).

Reads ``{task}_validation.csv`` only.  The test-partition prediction files (``{task}_test.csv``) are deliberately never
opened here; extended test metrics are not computed pending explicit user authorisation.

Classification tasks (``presence`` = has_detected_yso, ``classification`` = binary_class): hard label = probability > 0.5
(scikit-learn convention; this is also the rule the frozen tree models used for their saved ``predicted`` column, see
README).  Reports accuracy, log_loss and AP exactly as ``evaluate.py`` does (parity) plus macro_f1 and class1_recall,
the metrics the tree baselines were selected on.  Regression: RMSE, MAE and mixed_MAE exactly as ``evaluate.py``.

Writes ``metrics_extended_validation.csv`` next to this file, refusing to overwrite an existing file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, log_loss, mean_absolute_error,
                             mean_squared_error)

HERE = Path(__file__).resolve().parent
TASKS = ("regression", "presence", "classification")
MODELS = ("linear", "neural_42", "neural_17", "neural_103", "random_forest", "lightgbm")
OUTPUT_NAME = "metrics_extended_validation.csv"


def classification_row(y, p) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    labels = (p > 0.5).astype(int)                      # sklearn convention: positive iff p > 0.5
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    return dict(accuracy=float(np.mean(labels == y)), log_loss=float(log_loss(y, p)), AP=float(average_precision_score(y, p)),
                macro_f1=float(f1_score(y, labels, average="macro", labels=[0, 1], zero_division=0)),
                class1_recall=float(tp / (tp + fn)) if tp + fn else float("nan"),
                class0_recall=float(tn / (tn + fp)) if tn + fp else float("nan"),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def regression_row(y, p) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mixed = (y > 1) & (y < 2)
    return dict(RMSE=float(mean_squared_error(y, p) ** 0.5), MAE=float(mean_absolute_error(y, p)),
                mixed_MAE=float(mean_absolute_error(y[mixed], p[mixed])))


def compute(directory: Path, tasks=TASKS) -> pd.DataFrame:
    rows = []
    for task in tasks:
        frame = pd.read_csv(Path(directory) / f"{task}_validation.csv", dtype={"clump_id": str}, float_precision="round_trip")
        y = frame["observed"].to_numpy()
        for model in MODELS:
            p = frame[model].to_numpy()
            metrics = regression_row(y, p) if task == "regression" else classification_row(y, p)
            rows.append(dict(task=task, split="validation", model=model, rows=int(len(frame)),
                             label_rule="" if task == "regression" else "p > 0.5", **metrics))
    return pd.DataFrame(rows)


def write_new(frame: pd.DataFrame, path: Path) -> None:
    """Exclusive create: never overwrites."""
    with open(path, "x", newline="") as handle:
        frame.to_csv(handle, index=False, float_format="%.17g")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--directory", type=Path, default=HERE, help="directory holding the saved {task}_validation.csv files")
    parser.add_argument("--output", type=Path, default=None, help=f"default: <directory>/{OUTPUT_NAME}; never overwritten")
    args = parser.parse_args(argv)
    output = args.output or args.directory / OUTPUT_NAME
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    frame = compute(args.directory)
    write_new(frame, output)
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
