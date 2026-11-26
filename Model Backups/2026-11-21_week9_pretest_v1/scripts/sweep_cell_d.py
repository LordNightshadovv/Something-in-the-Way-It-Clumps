"""Validation-only cell D sweep. Select settings by mean over matched seeds."""
import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from run import ROOT, digest, disjoint, fit_model, load_split, new_directory, save_json

SEEDS = (42, 17, 103)
GRID = {
    "lightgbm": {
        "original": {},
        "rate_005": {"learning_rate": 0.05},
        "short": {"learning_rate": 0.05, "n_estimators": 100},
        "small": {"learning_rate": 0.05, "n_estimators": 100, "num_leaves": 7},
        "shallow": {"learning_rate": 0.03, "n_estimators": 100, "num_leaves": 7, "min_child_samples": 50},
    },
    "random_forest": {
        "original": {},
        "leaf5": {"min_samples_leaf": 5},
        "leaf15": {"min_samples_leaf": 15},
        "leaf5_sqrt": {"min_samples_leaf": 5, "max_features": "sqrt"},
    },
}


def main(output, presence_only=False):
    started = perf_counter()
    records = []
    with new_directory(output) as out:
        receipt = {"seeds": SEEDS, "grid": GRID, "splits": {}, "selected": {},
                   "code_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}}
        for task in (("presence",) if presence_only else ("regression", "classification")):
            config = dict(cell="D", buffer=0, feature_set="base", task=task)
            train = load_split(ROOT, "train", **config)
            valid = load_split(ROOT, "validation", **config)
            disjoint(train, valid)
            X, y, ids, _, _ = valid
            receipt["splits"][task] = {"train": train[-1], "validation": valid[-1]}
            if task == "regression":
                receipt["constant_mse"] = float(np.mean((y - train[1].mean()) ** 2))
            for family, grid in GRID.items():
                best = None
                for setting, params in grid.items():
                    scores = []
                    for seed in SEEDS:
                        start = perf_counter()
                        model, info = fit_model(train[0], train[1], train[3], seed=seed, jobs=4,
                                                task="classification" if task == "presence" else task, estimator=family, overrides=params,
                                                device="cuda" if family == "lightgbm" else "cpu")
                        fit_seconds = perf_counter() - start
                        pred = model.predict(X)
                        frame = pd.DataFrame({"clump_id": ids, "observed": y, "predicted": pred})
                        if task == "regression":
                            err = pred - y
                            metrics = dict(mse=float(np.mean(err**2)), mae=float(np.mean(abs(err))))
                            scores.append(-metrics["mse"])
                        else:
                            frame["probability_class_1"] = model.predict_proba(X)[:, 1]
                            metrics = dict(macro_f1=f1_score(y, pred, average="macro"),
                                           accuracy=float(np.mean(y == pred)), recall=recall_score(y,pred))
                            scores.append(metrics["macro_f1"])
                        frame.to_csv(out / f"{task}_{family}_{setting}_{seed}.csv", index=False)
                        if seed == SEEDS[0]:
                            representative, details = model, info
                        records.append(dict(task=task, family=family, setting=setting, seed=seed,
                                            fit_seconds=fit_seconds, **metrics))
                    quality = float(np.mean(scores))
                    if best is None or quality > best:
                        best = quality
                        key = f"{task}_{family}"
                        joblib.dump(representative, out / f"{key}.joblib")
                        receipt["selected"][key] = {"setting": setting, "model": details}
                    print(task, family, setting, round(quality, 6), flush=True)
        pd.DataFrame(records).to_csv(out / "trials.csv", index=False)
        receipt["elapsed_seconds"] = perf_counter() - started
        save_json(out / "sweep.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--presence-only", action="store_true")
    args = parser.parse_args()
    main(args.output, args.presence_only)
