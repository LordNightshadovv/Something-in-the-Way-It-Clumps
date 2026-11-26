"""One-shot held-out evaluation (validation + test) of the first and final networks.

DO NOT RUN until the final weights are frozen.  The script refuses to run unless
``FROZEN.json`` exists in the run directory and lists the final weights files with
SHA-256 hashes that match the files given via ``--final``.

    python scripts/evaluate_heldout.py \
        --first presence_v0.json regression_v0.json \
        --final presence_vN.json regression_vN.json

FROZEN.json format::

    {"frozen_at": "<free text / ISO date>",
     "final_weights": {
        "presence":   {"file": "weights/presence_vN.json",   "sha256": "<hex>"},
        "regression": {"file": "weights/regression_vN.json", "sha256": "<hex>"}}}

Outputs (in outputs/): heldout_scores.csv/.json and predictions_{task}_{split}.csv.
Preprocessing statistics are refit from TRAINING X in-script and asserted equal to
preprocessing/{task}_train_stats.json before any held-out row is scored.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FROZEN_PATH = common.RUN_DIR / "FROZEN.json"
SPLITS = ("train", "validation", "test")


def check_frozen(final_paths: dict) -> dict:
    """Refuse to proceed unless FROZEN.json matches the supplied final weights."""
    if not FROZEN_PATH.is_file():
        sys.exit(f"REFUSING TO RUN: {FROZEN_PATH} does not exist. Freeze the final weights first "
                 "(see the module docstring for the FROZEN.json format).")
    frozen = json.loads(FROZEN_PATH.read_text())
    entries = frozen.get("final_weights", {})
    for task in common.TASKS:
        if task not in entries:
            sys.exit(f"REFUSING TO RUN: FROZEN.json has no final_weights entry for {task!r}")
        listed = (common.RUN_DIR / entries[task]["file"]).resolve()
        given = Path(final_paths[task]).resolve()
        if listed != given:
            sys.exit(f"REFUSING TO RUN: --final {task} is {given}, FROZEN.json lists {listed}")
        actual = common.sha256_file(given)
        if actual != entries[task]["sha256"]:
            sys.exit(f"REFUSING TO RUN: SHA-256 mismatch for {task}: file {actual} != "
                     f"FROZEN.json {entries[task]['sha256']}")
    return frozen


def load_partition(task: str, partition: str):
    """Load any partition (test needs explicit access).  Returns (X, y, ids)."""
    X, y, ids, _groups, _meta = common.data_module().load_split(
        common.ROOT, partition, common.CELL, common.BUFFER,
        allow_test=(partition == "test"), task=task,
    )
    if tuple(X.columns) != common.feature_order():
        raise ValueError("Unexpected feature column order from loader")
    return X, y, ids


def score_row(task: str, y: np.ndarray, pred: np.ndarray) -> dict:
    if task == "presence":
        return {"log_loss": common.log_loss(y, pred), "ap": common.average_precision(y, pred),
                "acc@0.5": common.accuracy(y, pred), "rmse": None, "mae": None}
    return {"log_loss": None, "ap": None, "acc@0.5": None,
            "rmse": common.rmse(y, pred), "mae": common.mae(y, pred)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--first", nargs=2, required=True, metavar=("PRESENCE", "REGRESSION"))
    ap.add_argument("--final", nargs=2, required=True, metavar=("PRESENCE", "REGRESSION"))
    args = ap.parse_args()

    # Guard first: nothing held-out is touched before this passes.
    first_paths = dict(zip(common.TASKS, (common.resolve_weights(p) for p in args.first)))
    final_paths = dict(zip(common.TASKS, (common.resolve_weights(p) for p in args.final)))
    frozen = check_frozen(final_paths)

    weights = {
        task: {
            "first": common.load_weights(first_paths[task], task=task),
            "final": common.load_weights(final_paths[task], task=task),
        }
        for task in common.TASKS
    }

    common.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    score_rows, n_rows = [], {}
    for task in common.TASKS:
        X_tr, y_tr, _ids_tr, stats = common.load_train(task)  # refit from TRAIN X
        common.assert_stats_equal(stats, common.load_saved_stats(task))
        const_value = float(y_tr.mean())  # presence: base rate; regression: train mean
        parts = {"train": (X_tr, y_tr, _ids_tr)}
        for split in ("validation", "test"):
            parts[split] = load_partition(task, split)

        for split in SPLITS:
            X, y_s, ids = parts[split]
            y = y_s.to_numpy(dtype=np.float64)
            z = common.preprocess(X, stats)
            preds = {v: common.forward(z, weights[task][v])[2] for v in ("first", "final")}
            n_rows[f"{task}/{split}"] = int(len(y))
            for version in ("first", "final"):
                w = weights[task][version]
                score_rows.append({
                    "task": task, "split": split, "version": version, "weights_file": w["path"],
                    "weights_sha256": w["sha256"], "n": int(len(y)),
                    **score_row(task, y, preds[version]),
                })
            score_rows.append({
                "task": task, "split": split, "version": "const_train", "weights_file": "",
                "weights_sha256": "", "n": int(len(y)),
                **score_row(task, y, np.full(len(y), const_value)),
            })
            pd.DataFrame({
                "clump_id": ids.to_numpy(), "y": y,
                "first_pred": preds["first"], "final_pred": preds["final"],
            }).to_csv(common.OUTPUTS_DIR / f"predictions_{task}_{split}.csv", index=False)

    columns = ["task", "split", "version", "n", "log_loss", "ap", "acc@0.5", "rmse", "mae",
               "weights_file", "weights_sha256"]
    scores = pd.DataFrame(score_rows)[columns]
    scores.to_csv(common.OUTPUTS_DIR / "heldout_scores.csv", index=False)

    payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "interpreter": sys.executable,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "scikit-learn": sklearn.__version__},
        "frozen_json_sha256": common.sha256_file(FROZEN_PATH),
        "frozen_json": frozen,
        "weights": {
            task: {v: {"path": w["path"], "version": w["version"], "sha256": w["sha256"]}
                   for v, w in weights[task].items()}
            for task in common.TASKS
        },
        "n_rows": n_rows,
        "scores": json.loads(scores.to_json(orient="records")),
    }
    (common.OUTPUTS_DIR / "heldout_scores.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(scores.to_string(index=False))
    print(f"\nwrote {common.OUTPUTS_DIR / 'heldout_scores.csv'} and heldout_scores.json")


if __name__ == "__main__":
    main()
