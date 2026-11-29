#!/usr/bin/env python3
"""Cohorts: the shared train / validation rows of sample B and sample A, and the optional P1 sensitivity mode.

Shared cohort = clumps eligible for BOTH the frozen catalogue loader (task label, sky region, seven physical features) and
the image dataset (`Runs/2026-11-27_image_cutouts_v2`, sample B or A).  The membership is read verbatim (read-only) from the file
of the label version (v3.2: `Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/shared_membership_v3_2.csv`; v3.1: the catalogue
re-run's `outputs/shared_sets/membership.csv`; hash-checked against `tfc_labels`); the feature rows come from the frozen loader
(train and validation only), pointed at the assembly of the label version by `tfc_labels` (fail closed).  `01_build_bundle.py`
writes a self-contained bundle (`outputs/inputs_v3_2/`, legacy `outputs/inputs/` for v3.1) so that the fits can run on a machine
without the repository (pt10); every read of a bundle re-verifies it against the receipt of the label version.

P1 sensitivity (audit P1, optional): Cell D `has_detected_yso == 0` clumps whose evidence base is empty,
  mode `n_classified`          : y == 0 and N_classified == 0            (no source passed the quality gates)
  mode `n_eligible_non_excess` : y == 0 and N_eligible_non_excess == 0
are excluded from BOTH train and validation when the mode is on.  Columns come from the frozen Evo-Stats v1 primary clump
statistics (`cell_D_primary_clump_stats.csv`), read in chunks and filtered to train / validation clump IDs on read.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import tfc_common as C
import tfc_labels as L
from tfc_features import BASE_FEATURES, assert_no_forbidden

P1_MODES = ("none", "n_classified", "n_eligible_non_excess")
P1_COLUMNS = {"n_classified": "N_classified", "n_eligible_non_excess": "N_eligible_non_excess"}
EVO_STATS_COLUMNS = ("clump_id", "N_all_entities", "N_count_eligible", "N_classified", "N_eligible_non_excess")
BUNDLE_META_COLUMNS = ("clump_id", "y", "component")


# --- the frozen loader, train / validation only ---------------------------------------------------------------------
def load_catalogue_rows(partition: str, task: str, allow_test: bool = False, label_version=None):
    """Rows of the frozen loader (cell D, buffer 0, base features, complete_physical, sky region) for one task.

    The loader is pointed at the assembly of `label_version` (default: active) and what it returns is checked against the
    receipt (`tfc_labels.verify_loader_meta`); a loader that read other labels raises `LabelReceiptError`."""
    C.check_partition(partition, allow_test)
    version = L.resolve(label_version)
    data = C.load_frozen("data", version)
    cat_task = C.TASK_TO_CAT[task]
    X, y, ids, groups, meta = data.load_split(C.ROOT, partition, C.CELL, C.BUFFER, feature_set="base",
                                              complete_physical=True, task=cat_task)
    L.verify_loader_meta(meta, version, partition, "presence" if task == "presence" else "other")
    meta = {**meta, "label_version": version}
    assert tuple(X.columns) == BASE_FEATURES, "the frozen loader's columns changed"
    assert_no_forbidden(X.columns, "frozen loader output")
    frame = X.copy()
    frame.insert(0, "component", groups.astype(str).to_numpy())
    frame.insert(0, "y", y.to_numpy())
    frame.insert(0, "clump_id", ids.astype(str).to_numpy())
    return frame, meta


def read_membership(path=None, label_version=None) -> pd.DataFrame:
    """The shared-cohort membership.  Without `path` it is the file of the label version, checked against its receipt hash."""
    if path is None:
        path = L.membership_path(C.ROOT, label_version)
        L.verify_membership_file(path, label_version)
    path = Path(path)
    m = pd.read_csv(path, dtype={"clump_id": str})
    bad = sorted(set(m["partition"]) - set(C.PARTITIONS))
    if bad:
        raise PermissionError(f"membership file names partitions this run may not read: {bad}")
    return m


def read_evo_stats(allowed_ids, path=None) -> pd.DataFrame:
    """Evo-Stats v1 cell-D primary clump statistics, filtered to `allowed_ids` while reading (chunked)."""
    path = Path(path) if path else C.EVO_OUT / "cell_D_primary_clump_stats.csv"
    allowed = set(map(str, allowed_ids))
    parts = []
    for chunk in pd.read_csv(path, usecols=list(EVO_STATS_COLUMNS), dtype={"clump_id": str}, chunksize=4000):
        parts.append(chunk[chunk.clump_id.isin(allowed)])
    stats = pd.concat(parts, ignore_index=True)
    if stats.clump_id.duplicated().any():
        raise ValueError("duplicate clump_id in the evo-stats table")
    return stats


# --- bundle ------------------------------------------------------------------------------------------------------------
def bundle_path(task: str, partition: str, bundle_dir=None, label_version=None) -> Path:
    C.check_partition(partition)
    return Path(bundle_dir or C.inputs_dir(label_version)) / f"catalogue_{task}_{partition}.csv"


def load_bundle_frame(task: str, partition: str, bundle_dir=None, label_version=None, verify: bool = True) -> pd.DataFrame:
    """The loader rows of a task/partition from the bundle, floats read back exactly (round-trip).

    `verify` (default True) re-checks the whole bundle against the receipt of the label version first, so a bundle of the other
    version (or an edited file) cannot be read; only `01_build_bundle.py` turns it off, while it is still writing the bundle."""
    if verify:
        L.verify_bundle(bundle_dir or C.inputs_dir(label_version), label_version)
    path = bundle_path(task, partition, bundle_dir, label_version)
    frame = pd.read_csv(path, dtype={"clump_id": str, "component": str}, float_precision="round_trip")
    assert_no_forbidden(frame.columns, f"bundle {path.name}")
    return frame


def shared_frame(sample: str, task: str, partition: str, *, bundle_dir=None, membership=None,
                 p1_mode: str = "none", label_version=None, verify: bool = True) -> pd.DataFrame:
    """Rows of one (sample, task, partition) shared cohort, optionally with the P1 exclusion applied."""
    if sample not in C.SAMPLES:
        raise ValueError(sample)
    frame = load_bundle_frame(task, partition, bundle_dir, label_version, verify=verify)
    if membership is None:
        membership = pd.read_csv(Path(bundle_dir or C.inputs_dir(label_version)) / "membership.csv", dtype={"clump_id": str})
    ids = membership[(membership["sample"] == sample) & (membership["task"] == task) & (membership["partition"] == partition)]
    keep = frame.clump_id.isin(set(ids.clump_id))
    out = frame[keep].reset_index(drop=True)
    if len(out) != len(ids):
        raise ValueError(f"{sample}/{task}/{partition}: membership has {len(ids)} clumps, bundle matched {len(out)}")
    return apply_p1(out, p1_mode, task)


# --- P1 -----------------------------------------------------------------------------------------------------------------
def p1_exclusion_mask(frame: pd.DataFrame, mode: str, task: str = "presence") -> np.ndarray:
    """True for rows removed by the sensitivity mode (always False for mode 'none')."""
    if mode not in P1_MODES:
        raise ValueError(f"p1 mode must be one of {P1_MODES}")
    if mode == "none":
        return np.zeros(len(frame), dtype=bool)
    if task != "presence":
        raise ValueError("the P1 sensitivity applies to the presence task only")
    col = P1_COLUMNS[mode]
    if col not in frame.columns:
        raise KeyError(f"{col} missing from the frame; rebuild the bundle with 01_build_bundle.py")
    n = frame[col]
    if n.isna().any():
        raise ValueError(f"{col} has missing values for {int(n.isna().sum())} rows")
    return ((frame["y"].to_numpy() == 0) & (n.to_numpy() == 0))


def apply_p1(frame: pd.DataFrame, mode: str, task: str = "presence") -> pd.DataFrame:
    if mode == "none":
        return frame
    return frame[~p1_exclusion_mask(frame, mode, task)].reset_index(drop=True)


def p1_counts(frame: pd.DataFrame, label: str = "") -> dict:
    """Rows affected by each mode, and the zero-class share before / after."""
    out = {"label": label, "rows": int(len(frame)), "positives": int((frame["y"] == 1).sum()),
           "negatives": int((frame["y"] == 0).sum())}
    for mode in ("n_classified", "n_eligible_non_excess"):
        mask = p1_exclusion_mask(frame, mode)
        kept = frame[~mask]
        out[f"excluded_{mode}"] = int(mask.sum())
        out[f"excluded_{mode}_share_of_negatives"] = float(mask.sum() / max(1, (frame['y'] == 0).sum()))
        out[f"rate_after_{mode}"] = float(kept["y"].mean()) if len(kept) else float("nan")
    out["rate_before"] = float(frame["y"].mean())
    return out
