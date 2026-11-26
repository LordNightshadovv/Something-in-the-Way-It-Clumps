"""Inspect frozen inputs, fit against validation, or score a saved model on test."""

import argparse
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from data import load_split
from model import fit_model


ROOT = Path(__file__).resolve().parents[3]
PAPER = {
    "source": "https://doi.org/10.1016/j.ascom.2025.100985",
    "sample": {"0": 3552, "1": 2523},
    "test": {"0": 1059, "1": 764},
    "table4_base_all": {"accuracy": 0.63, "macro_f1": 0.55, "class1_recall": 0.24},
    "table4_base_selected": {"accuracy": 0.63, "macro_f1": 0.53, "class1_recall": 0.20},
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


@contextmanager
def new_directory(destination):
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        yield staged
        staged.rename(destination)


def score(model, split, destination, task="classification"):
    X, y, ids, _, _ = split
    if y.empty:
        raise ValueError("No eligible evaluation rows.")
    if task == "regression":
        raw = model.predict_raw(X)
        predicted = np.clip(raw, 1.0, 2.0)
        residual = predicted - y.to_numpy()
        mse = float(np.mean(residual ** 2))
        pd.DataFrame({"clump_id": ids, "observed": y, "predicted": predicted,
                      "raw_prediction": raw}).to_csv(destination, index=False)
        return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(residual))),
                "raw_mse": float(np.mean((raw - y.to_numpy()) ** 2)),
                "clipped_count": int(np.count_nonzero(raw != predicted))}
    probability = model.predict_proba(X)[:, 1]
    predicted = model.predict(X)
    frame = pd.DataFrame({"clump_id": ids, "observed": y, "predicted": predicted,
                          "probability_class_1": probability})
    frame.to_csv(destination, index=False)
    report = classification_report(y, predicted, labels=[0, 1], output_dict=True, zero_division=0)
    return {"accuracy": float(np.mean(predicted == y)), "macro_f1": report["macro avg"]["f1-score"],
            "class1_recall": report["1"]["recall"], "classification_report": report,
            "confusion_matrix_true_by_predicted_0_1": confusion_matrix(y, predicted, labels=[0, 1]).tolist()}


def disjoint(left, right):
    for index in (2, 3):  # clump IDs and shared-entity components
        if set(left[index]).intersection(right[index]):
            raise ValueError("Spatial partitions overlap.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    actions = parser.add_subparsers(dest="action", required=True)
    inspect = actions.add_parser("inspect", help="Read train and validation counts without fitting")
    fit = actions.add_parser("fit", help="Fit on training rows and score validation")
    for action in (inspect, fit):
        action.add_argument("--task", choices=["classification", "regression"], default="classification")
        action.add_argument("--cell", choices=list("ABCD"), required=True)
        action.add_argument("--buffer", type=int, choices=[0, 1, 5], required=True)
        action.add_argument("--feature-set", choices=["base", "selected"], default="base")
    fit.add_argument("--estimator", choices=["lightgbm", "random_forest"], default="lightgbm")
    fit.add_argument("--selection", choices=["all", "boruta"], default="all")
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--jobs", type=int, default=1)
    fit.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    fit.add_argument("--output", type=Path, required=True)
    test = actions.add_parser("test", help="Score a frozen trusted local fit once per output path")
    test.add_argument("--run", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.action == "test":
        receipt = json.loads((args.run / "run.json").read_text())
        model_path = args.run / "model.joblib"
        if digest(model_path) != receipt["model_sha256"]:
            raise ValueError("Saved estimator digest mismatch.")
        task = receipt["dataset"].get("task", "classification")
        split = load_split(args.root, "test", allow_test=True, **receipt["dataset"])
        # Loader verifies the frozen split and its spatial identity screen.
        with new_directory(args.output) as staged:
            metrics = score(joblib.load(model_path), split, staged / "predictions.csv", task)
            save_json(staged / "test.json", {"model_sha256": receipt["model_sha256"],
                      "run_sha256": digest(args.run / "run.json"), "test": split[-1],
                      "metrics": metrics, **({"paper_reference": PAPER} if task == "classification" else {})})
        return

    dataset = dict(task=args.task, cell=args.cell, buffer=args.buffer, feature_set=args.feature_set)
    train = load_split(args.root, "train", **dataset)
    val = load_split(args.root, "validation", **dataset)
    disjoint(train, val)
    data_receipt = {"train": train[-1], "validation": val[-1]}
    if args.action == "inspect":
        print(json.dumps(data_receipt, indent=2))
        return
    with new_directory(args.output) as staged:
        model, details = fit_model(train[0], train[1], train[3], seed=args.seed,
                                   jobs=args.jobs, device=args.device, estimator=args.estimator,
                                   selection=args.selection, feature_set=args.feature_set, task=args.task)
        metrics = score(model, val, staged / "validation_predictions.csv", args.task)
        model_path = staged / "model.joblib"
        joblib.dump(model, model_path)
        scripts = Path(__file__).resolve().parent
        packages = ["numpy", "pandas", "scipy", "joblib", "scikit-learn"]
        if args.estimator == "lightgbm":
            packages.append("lightgbm")
        if args.selection == "boruta":
            packages.append("Boruta")
        save_json(staged / "run.json", {"dataset": dataset, **data_receipt, "model": details,
                  "metrics": metrics, "model_sha256": digest(model_path),
                  **({"paper_reference": PAPER} if args.task == "classification" else {}),
                  "python": platform.python_version(), "versions": {p: version(p) for p in packages},
                  "code_sha256": {p.name: digest(p) for p in scripts.glob("*.py")}})
    keys = ("mse", "rmse", "mae") if args.task == "regression" else ("macro_f1", "accuracy", "class1_recall")
    print(json.dumps({k: metrics[k] for k in keys}))


if __name__ == "__main__":
    main()
