#!/usr/bin/env python3
"""Read-only reader of the week-9 sweep's saved VALIDATION predictions and the selection-metric audit (audit M2).

The week-9 sweep (`sweep_cell_d.py`) picked every family's setting by the mean over seeds (42, 17, 103) of macro F1 at a
fixed 0.5 cut-off.  This module recomputes, from the saved per-clump validation predictions, every metric for every
setting and seed, and identifies the setting with the best mean validation log loss.  Only files named
`{task}_{family}_{setting}_{seed}.csv` in the two validation sweep directories are read; any name containing a
held-out marker is refused.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import tfc_common as C
from tfc_metrics import score_binary

SWEEP_DIRS = {"presence": ("cell_D_presence_v1", "presence"), "binary_class": ("cell_D_sweep_v1", "classification")}
_NAME = re.compile(r"^(?P<prefix>presence|classification)_(?P<family>lightgbm|random_forest)_(?P<setting>.+)_(?P<seed>\d+)\.csv$")


def refuse_held_out_name(path, base=None) -> None:
    """Refuse a file whose NAME (or its path below `base`) carries the held-out marker.

    Containment is `Path.resolve().is_relative_to(base.resolve())`, not a string prefix: `str(p).startswith(str(base))` also
    accepts the sibling `<base>-other` (and then `relative_to` raises).  A path outside `base` is judged by its own name; the
    name of its resolved target is checked as well, so a symlink cannot hide a held-out file name."""
    p = Path(path)
    resolved = p.resolve()
    rel = Path(p.name)
    if base is not None:
        base_resolved = Path(base).resolve()
        if resolved.is_relative_to(base_resolved):
            rel = resolved.relative_to(base_resolved)
    if any(C.HELD_OUT_NAME.search(s) for s in (str(rel), p.name, resolved.name)):
        raise PermissionError(f"refusing a path that names the held-out partition: {path}")


def sweep_files(task: str, weeks9_root=None) -> list:
    """[(family, setting, seed, path)] of the saved validation predictions of one task."""
    directory, prefix = SWEEP_DIRS[task]
    base = Path(weeks9_root or C.WEEK9) / directory
    out = []
    for path in sorted(base.glob("*.csv")):
        refuse_held_out_name(path, base)
        m = _NAME.match(path.name)
        if m and m["prefix"] == prefix:
            out.append((m["family"], m["setting"], int(m["seed"]), path))
    return out


def read_prediction_file(path) -> pd.DataFrame:
    refuse_held_out_name(path)
    d = pd.read_csv(path, dtype={"clump_id": str}, float_precision="round_trip")
    need = {"clump_id", "observed", "predicted", "probability_class_1"}
    if not need <= set(d.columns):
        raise ValueError(f"{path}: columns {list(d.columns)} lack {need - set(d.columns)}")
    return d


def sweep_metrics(task: str, weeks9_root=None) -> pd.DataFrame:
    """Per (family, setting, seed) metrics of the saved validation predictions (explicit saved labels `predicted`)."""
    rows = []
    for family, setting, seed, path in sweep_files(task, weeks9_root):
        d = read_prediction_file(path)
        s = score_binary(d.observed.to_numpy(), d.probability_class_1.to_numpy(), d.predicted.to_numpy())
        rows.append({"task": task, "family": family, "setting": setting, "seed": seed, "file": path.name,
                     "sha256": C.sha256_file(path), **s})
    return pd.DataFrame(rows)


def mean_over_seeds(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    g = df.groupby(["task", "family", "setting"])
    out = g[metric].agg(["mean", "std", "count"]).rename(columns={"mean": f"{metric}_mean3", "std": f"{metric}_sd", "count": "n_seeds"})
    first = df[df.seed == C.MAIN_SEED].set_index(["task", "family", "setting"])[metric].rename(f"{metric}_seed42")
    return out.join(first).reset_index()


def select_best(df: pd.DataFrame, family: str, metric: str, lower_is_better: bool) -> dict:
    """Setting with the best mean-over-seeds `metric` (the week-9 protocol); ties broken by the seed-42 value then name."""
    d = df[df.family == family]
    if d.empty:
        raise ValueError(f"no rows for family {family!r}")
    agg = mean_over_seeds(d, metric)
    key = agg[f"{metric}_mean3"] * (1 if lower_is_better else -1)
    order = agg.assign(_k=key, _k42=agg[f"{metric}_seed42"] * (1 if lower_is_better else -1)).sort_values(["_k", "_k42", "setting"])
    best = order.iloc[0]
    runner = order.iloc[1] if len(order) > 1 else None
    return {"family": family, "setting": best["setting"], f"{metric}_mean3": float(best[f"{metric}_mean3"]),
            f"{metric}_seed42": float(best[f"{metric}_seed42"]),
            "runner_up": None if runner is None else {"setting": runner["setting"],
                                                      f"{metric}_mean3": float(runner[f"{metric}_mean3"])},
            "n_settings": int(len(order))}
