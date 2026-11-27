#!/usr/bin/env python3
"""Shared constants and helpers of the second (post hoc) catalogue result.

Run: Runs/2026-11-27_catalogue_rerun_shared_v1.  Everything here is validation-only: no test file is named or opened.
Importable on the Mac and on pt10 (numpy / pandas only; the probe helpers are imported by path where needed).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

# project root (the Astro x AI directory): scripts/ -> run -> Runs -> project
ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1"
FROZEN_RUN = ROOT / "Runs" / "2026-11-21_week9_maruccia"
FROZEN_SCRIPTS = FROZEN_RUN / "scripts"
SNAPSHOT = ROOT / "Model Backups" / "2026-11-21_week9_pretest_v1"
IMG_RUN = ROOT / "Runs" / "2026-11-27_image_cutouts_v2"
PROBE_RUN = ROOT / "Runs" / "2026-11-27_image_probe_v1"
ASSEMBLY_V2 = ROOT / "Runs" / "2026-11-21_model_ready_assembly_v2" / "outputs"

SAMPLES = ("B", "A")
# task name used in this run (the probe's names) -> frozen-catalogue task name
TASK_TO_CAT = {"presence": "presence", "binary_class": "classification", "mean_class": "regression"}
TASKS = tuple(TASK_TO_CAT)
PARTITIONS = ("train", "validation")        # the test partition is never named in this run
BUFFER = 0
CELL = "D"
SEED = 42
EXTRA_SEEDS = (17, 103)                     # the other seeds of the frozen sweep (supplementary)

# label / eligibility columns of cell D in the assembly y files (same names in the image dataset's catalogue inputs)
LABEL_COLS = {
    "presence": ("cell_D__has_detected_yso", "cell_D__eligible_presence"),
    "binary_class": ("cell_D__binary_class", "cell_D__eligible_binary_class"),
    "mean_class": ("cell_D__mean_class", "cell_D__eligible_mean_class_regression"),
}

SCALE_COLUMNS = ("mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass",
                 "f70_1kpc", "f160_1kpc", "f250_1kpc", "f350_1kpc", "f500_1kpc")   # positive-scale columns (combination)
COLOR_COLUMNS = ("color_70_250", "color_250_350")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=False, allow_nan=False, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
