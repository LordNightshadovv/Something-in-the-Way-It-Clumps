#!/usr/bin/env python3
"""Shared helpers of the round-3 shared-train follow-up (2026-11-29; train and validation only).

Imports the FROZEN code of ``Runs/2026-11-28_image_probe_v2`` (probe fitting, heads, metrics, bootstrap) and of
``Runs/2026-11-28_tabular_fair_comparison_v1`` by path; nothing of either run is copied, edited or written to.

Held-out data: this module names only the partitions ``train`` and ``validation``.  The membership reader refuses every other partition
name, and nothing here opens a file that is not a train / validation file (``tests/test_discipline_followup.py`` scans every script).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
try:
    REPO = RUN.parents[1]
except IndexError:                                       # a shallow work directory on pt10
    REPO = RUN
PROBE_RUN = REPO / "Runs/2026-11-28_image_probe_v2"
TAB_RUN = REPO / "Runs/2026-11-28_tabular_fair_comparison_v1"
CAT_RERUN = REPO / "Runs/2026-11-27_catalogue_rerun_shared_v1"
MEMBERSHIP = REPO / "Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/shared_membership_v3_2.csv"
EXPORT_META = PROBE_RUN / "outputs/export_meta_v3_2"
PARTS = ("train", "validation")
SAMPLES = ("B", "A")
TASKS = ("presence", "binary_class", "mean_class")
LABEL_VERSION = "v3.2"
PRIMARY_VARIANT = "allsub"
# the receipt of the shared-cohort membership (tabular run's FROZEN receipt, v3.2): fail closed on any other file
MEMBERSHIP_SHA256 = "bd635f81203e5a465dbd6db8da6a4b1422085af2c96f08605997b99da51937bf"
# shared cohort sizes (sample, task) -> (train, validation), from the tabular bundle / membership (v3.2)
COHORT_SIZES = {("B", "presence"): (10302, 1809), ("B", "binary_class"): (2199, 436), ("B", "mean_class"): (2199, 436),
                ("A", "presence"): (10257, 1790), ("A", "binary_class"): (2187, 428), ("A", "mean_class"): (2187, 428)}
VARIANTS = ("allsub", "v1", "nosub")                     # the primary variant first
NETS = ("resnet18", "convnext_tiny")
FEATSETS = ("field", "field_target")
CONTROLS = ("bright_ell", "bright_field")


class CohortError(RuntimeError):
    pass


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---- the frozen code, by path -----------------------------------------------------------------------------------------------------
def frozen_scripts_dir(explicit: Optional[os.PathLike] = None) -> Path:
    """Where the frozen image-probe scripts are: ``--frozen-scripts`` / ``ST_FROZEN_SCRIPTS`` (pt10: ``~/astro-probe-20261128/scripts``)
    or the repository's ``Runs/2026-11-28_image_probe_v2/scripts``."""
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get("ST_FROZEN_SCRIPTS")
    return Path(env) if env else PROBE_RUN / "scripts"


def load_probe_modules(explicit: Optional[os.PathLike] = None):
    """Import the frozen modules (fit_probe_v2, v2_lib, v2_heads, v2_labels, v2_metrics) from the frozen scripts directory."""
    d = frozen_scripts_dir(explicit)
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    import fit_probe_v2 as FP
    import v2_heads as HD
    import v2_labels as LB
    import v2_lib as V
    import v2_metrics as M
    return FP, V, HD, LB, M


# ---- the configurations (only these) ------------------------------------------------------------------------------------------------
def build_specs(V, samples=SAMPLES, tasks=TASKS):
    """The follow-up's configurations, as ``v2_lib.Spec`` (buffer 0, label_version v3.2, grey input, ln none, area none):
    CNN, variant allsub only, {resnet18, convnext_tiny} x {field, field_target}; controls bright_ell and bright_field of allsub, v1, nosub.
    The constant needs no fit."""
    specs = []
    for S in samples:
        for task in tasks:
            for net in NETS:
                for fs in FEATSETS:
                    specs.append(V.Spec(S, 0, "cnn", PRIMARY_VARIANT, "gray", net, "none", fs, "none", task))
            for variant in VARIANTS:
                for c in CONTROLS:
                    specs.append(V.Spec(S, 0, "control", variant, "", c, "none", "", "none", task))
    return specs


def column_name(spec) -> str:
    """The column of the hook files (same names as ``make_external_predictions_v2.py``)."""
    return f"{spec.variant}__{spec.net}" if spec.family == "control" else f"{spec.variant}__{spec.net}__{spec.featset}"


# ---- the shared cohort ---------------------------------------------------------------------------------------------------------------
def read_membership(path=None, check_hash: bool = True) -> pd.DataFrame:
    path = Path(path) if path is not None else MEMBERSHIP
    if check_hash:
        got = sha256_file(path)
        if got != MEMBERSHIP_SHA256:
            raise CohortError(f"{path}: sha256 {got} is not the receipt of the v3.2 shared membership ({MEMBERSHIP_SHA256})")
    m = pd.read_csv(path, dtype={"clump_id": str})
    bad = sorted(set(m["partition"]) - set(PARTS))
    if bad:
        raise CohortError(f"membership names partitions this run may not read: {bad}")
    return m


def cohort_ids(m: pd.DataFrame, sample: str, task: str, partition: str) -> list:
    if partition not in PARTS:
        raise CohortError(f"partition {partition!r} is not available to this run")
    sel = m[(m["sample"] == sample) & (m["task"] == task) & (m["partition"] == partition)]
    return sel.clump_id.astype(str).tolist()


def make_workspace_class(FP):
    """``fit_probe_v2.Workspace`` whose train / validation rows are the SHARED cohort of the task (membership), written to its own
    ``fits`` directory.  Everything else (features, standardisation, labels, label-receipt checks) is the frozen Workspace's."""

    class SharedWorkspace(FP.Workspace):
        def __init__(self, root, fits_dir, membership: pd.DataFrame, label_version=LABEL_VERSION, primary_variant=PRIMARY_VARIANT):
            super().__init__(root, label_version, primary_variant)
            self.fits = Path(fits_dir)
            self.membership = membership
            self.cohort_log: Dict[tuple, dict] = {}

        def task_rows(self, sample: str, buffer: int, task: str):
            tr0, va0, y = super().task_rows(sample, buffer, task)         # the image probe's own rows (eligible and labelled)
            ix, _ = self.meta(sample, buffer)
            ids = ix.clump_id.to_numpy().astype(np.int64).astype(str)
            out = []
            for part, base in (("train", tr0), ("validation", va0)):
                want = cohort_ids(self.membership, sample, task, part)
                keep = base[np.isin(ids[base], want)]
                if len(keep) != len(want) or len(set(ids[keep])) != len(want):
                    raise CohortError(f"{sample}/{task}/{part}: the shared cohort has {len(want)} clumps, the image export has {len(keep)} of them "
                                      "eligible and labelled")
                exp = COHORT_SIZES.get((sample, task))
                if exp is not None and len(keep) != exp[0 if part == "train" else 1]:
                    raise CohortError(f"{sample}/{task}/{part}: {len(keep)} rows, the tabular bundle has {exp[0 if part == 'train' else 1]}")
                out.append(keep)
            self.cohort_log[(sample, task)] = {"n_train": int(len(out[0])), "n_validation": int(len(out[1])),
                                               "n_image_own_train": int(len(tr0)), "n_image_own_validation": int(len(va0))}
            return out[0], out[1], y

    return SharedWorkspace


# ---- selection of the penalty and the per-clump predictions of a fit ---------------------------------------------------------------------
def selected_prediction(V, fit: dict, npz: dict) -> Tuple[np.ndarray, int]:
    """The validation prediction of the penalty ``fit_probe_v2`` / ``aggregate_v2`` select (smallest main metric of the clipped scoring over
    the full grid, ties to the stronger penalty; mean class clipped to [1, 2]); returns (prediction, grid index)."""
    task = fit["task"]
    main = V.TASK_MAIN_METRIC[task]
    best = V.select_best([g["val"][main] for g in fit["grid"]])
    return V.finalize_prediction(task, npz["val_pred_raw"][best], clipped=True), best


def read_fit(fits_dir, key: str):
    fits_dir = Path(fits_dir)
    fit = json.loads((fits_dir / f"{key}.json").read_text())
    with np.load(fits_dir / f"{key}.npz") as z:
        npz = {k: z[k] for k in z.files}
    return fit, npz
