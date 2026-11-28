"""Score frozen neural models and same-row comparators on validation and test.

Edited 2026-11-28 (S3 remediation, Claude Code subagent; see README.md and FROZEN.json): a non-overwriting output guard was
added.  The scoring logic and the metrics are unchanged.  The original file (SHA-256 recorded in FROZEN.json) is
the version that produced the saved predictions and metrics.csv.  Re-running the default invocation now refuses to start
when metrics.csv or any {task}_{part}.csv exists; outputs can only go to a NEW directory (--force-new-output-dir) and
files are created exclusively, never overwritten.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, average_precision_score, mean_squared_error, mean_absolute_error

OUT = Path(__file__).resolve().parent     # frozen inputs (winner/trials) are read from here; default output directory
BENCH = OUT.parent / "2026-11-21_week9_maruccia"
sys.path.insert(0, str(BENCH / "scripts"))
from data import load_split

TASKS = ("regression", "presence", "classification")
PARTS = ("validation", "test")
OUTPUT_NAMES = ("metrics.csv",) + tuple(f"{task}_{part}.csv" for task in TASKS for part in PARTS)


def existing_outputs(directory):
    """Names among metrics.csv and {task}_{part}.csv that already exist (dangling symlinks count) in ``directory``."""
    directory = Path(directory)
    return [name for name in OUTPUT_NAMES if (directory / name).exists() or (directory / name).is_symlink()]


def resolve_output_dir(force_new_output_dir=None, default=OUT):
    """Return the directory the outputs may be written to, or raise SystemExit.  Runs before any data is loaded.

    Default: ``default`` (this directory), refused if it already holds metrics.csv or any {task}_{part}.csv.
    With ``force_new_output_dir``: that path must NOT exist yet (it is created here) and must differ from ``default``;
    nothing is ever overwritten.
    """
    if force_new_output_dir is None:
        present = existing_outputs(default)
        if present:
            raise SystemExit(
                f"refusing to run: {', '.join(present)} already exist in {default}.  These are saved results and are never "
                f"overwritten.  To score again, pass --force-new-output-dir <a directory that does not exist yet>.")
        return Path(default)
    target = Path(force_new_output_dir)
    if target.exists() or target.is_symlink():
        raise SystemExit(f"refusing to run: --force-new-output-dir {target} already exists; it must be a NEW directory")
    if target.resolve() == Path(default).resolve():
        raise SystemExit("refusing to run: --force-new-output-dir must differ from the frozen results directory")
    target.mkdir(parents=True, exist_ok=False)
    return target


def write_new_csv(frame, path):
    """Write ``frame`` to ``path`` with exclusive creation: raises FileExistsError instead of overwriting."""
    with open(path, "x", newline="") as handle:
        frame.to_csv(handle, index=False)


def evaluate(task, output_dir=OUT):
    classification = task != "regression"
    model = np.load(OUT / f"{task}_winner.npz")
    def split(part):
        x, y, ids, _, _ = load_split(OUT.parent.parent, part, "D", 0, task=task, allow_test=part=="test")
        assert list(x.columns) == list(model["columns"])
        z = np.where(x.isna(), model["median"], x.to_numpy())
        return (z - model["center"]) / model["scale"], y.to_numpy(), ids
    tx, ty, _ = split("train")
    if classification:
        linear = LogisticRegression(C=1e6, max_iter=3000).fit(tx, ty)
    else:
        design = np.column_stack([tx, np.ones(len(tx))])
        def loss(weights):
            fraction = expit(design @ weights)
            error = 1 + fraction - ty
            return np.mean(error**2), 2 * design.T @ (error * fraction * (1-fraction)) / len(ty)
        result = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                          options={"maxiter":3000, "ftol":1e-12, "gtol":1e-8})
        if not result.success:
            raise RuntimeError(result.message)
    rows = []
    for part in ["validation", "test"]:
        x, y, ids = split(part)
        predictions = {}
        tree_labels = {}
        predictions["linear"] = (linear.predict_proba(x)[:,1] if classification
                                 else 1 + expit(x @ result.x[:-1] + result.x[-1]))
        for i, seed in enumerate([42,17,103]):
            hidden = np.maximum(0, x @ model["w"][i].T + model["b"][i])
            p = expit((hidden @ model["v"][i].T + model["a"][i]).ravel())
            predictions[f"neural_{seed}"] = p if classification else 1+p
        for name in ["random_forest","lightgbm"]:
            saved = pd.read_csv(BENCH / "cell_D_frozen_test_v1" / f"{task}_{name}_{part}.csv", dtype={"clump_id":str})
            assert ids.tolist() == saved.clump_id.tolist()
            np.testing.assert_allclose(y, saved.observed)
            if classification:
                tree_labels[name] = saved.predicted.to_numpy()
            predictions[name] = saved.probability_class_1 if classification else saved.predicted
        write_new_csv(pd.DataFrame({"clump_id":ids, "observed":y, **predictions}), Path(output_dir) / f"{task}_{part}.csv")
        for name, p in predictions.items():
            if classification:
                labels = tree_labels[name] if name in tree_labels else np.asarray(p) > 0.5
                metrics = dict(accuracy=np.mean(labels == y), log_loss=log_loss(y,p), AP=average_precision_score(y,p))
            else:
                mixed = (y>1)&(y<2)
                metrics = dict(RMSE=mean_squared_error(y,p)**0.5, MAE=mean_absolute_error(y,p),
                               mixed_MAE=mean_absolute_error(y[mixed],np.asarray(p)[mixed]))
            rows.append(dict(task=task, split=part, model=name, rows=len(y), **metrics))
        if part=="validation":
            trials = pd.read_csv(OUT / f"{task}_trials.csv")
            keys = ["width","lr","decay"]
            best = trials.groupby(keys).score.mean().idxmin()
            chosen = trials.set_index(keys).loc[[best]].sort_values("seed")
            measured = {r["model"]:r.get("RMSE", r.get("log_loss")) for r in rows}
            np.testing.assert_allclose(chosen.score, [measured[f"neural_{s}"] for s in chosen.seed], atol=2e-6)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force-new-output-dir", type=Path, default=None,
                        help="write outputs to this NEW directory (must not exist); the saved results here are never overwritten")
    args = parser.parse_args(argv)
    output_dir = resolve_output_dir(args.force_new_output_dir)      # guard first: nothing is loaded or scored before this passes
    metrics = pd.DataFrame(evaluate("regression", output_dir) + evaluate("presence", output_dir) + evaluate("classification", output_dir))
    write_new_csv(metrics, output_dir / "metrics.csv")
    print(metrics.query("split == 'test'").to_string(index=False))


if __name__ == "__main__":
    main()
