#!/usr/bin/env python3
"""Shared constants, hashing and the partition guard of the tabular fair-comparison run.

Run: Runs/2026-11-28_tabular_fair_comparison_v1.  Train and validation only.

Test-data discipline: the ONLY place in this run's code that names the held-out partition is `check_partition`, which
refuses it.  The flag `allow_test` exists so that the refusal is explicit and testable; this run never sets it
(`tests/test_test_discipline.py` scans every script for that).  Nothing here reads, joins or counts a held-out file.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import tfc_labels as L

# --- locations --------------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
# project root: scripts/ -> run -> Runs -> project (override with TFC_ROOT on a machine without the repository)
try:
    _default_root = HERE.parents[2]
except IndexError:                                   # a shallow work directory on pt10: the repository paths are unused there
    _default_root = RUN
ROOT = Path(os.environ.get("TFC_ROOT", str(_default_root)))
OUT = RUN / "outputs"
FROZEN_DIR = RUN / "frozen"                  # optional copy of the frozen week-9 scripts (pt10); else the repository's

WEEK9 = ROOT / "Runs" / "2026-11-21_week9_maruccia"
WEEK9_SCRIPTS = WEEK9 / "scripts"
CATRERUN = ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1"
PROBE_RUN = ROOT / "Runs" / "2026-11-27_image_probe_v1"
EVO_OUT = ROOT / "Runs" / "2026-11-02_evo_stats_v1" / "outputs"


# --- label-version dependent locations (`tfc_labels` holds the switch and the receipts) -----------------------------------------
# v3.1 keeps the legacy names (outputs/inputs, audit, preds, results, smoke); v3.2 uses the same names with the suffix `_v3_2`,
# so predictions, bundles and tables of two label versions can never share a directory.
def assembly_dir(version=None) -> Path:
    """The assembly the frozen loader reads for `version` (v3.2: assembly v3; v3.1: assembly v2)."""
    return ROOT / L.receipt(version)["assembly_rel"]


def _versioned(name: str, version=None) -> Path:
    return OUT / f"{name}{L.suffix(version)}"


def inputs_dir(version=None) -> Path:        # the bundle built by 01_build_bundle.py (copied to pt10 for the GPU fits)
    return _versioned("inputs", version)


def audit_dir(version=None) -> Path:
    return _versioned("audit", version)


def preds_dir(version=None) -> Path:
    return _versioned("preds", version)


def results_dir(version=None) -> Path:
    return _versioned("results", version)

# SHA-256 of the frozen week-9 scripts this run imports (equal to Model Backups/2026-11-21_week9_pretest_v1/SHA256.json)
FROZEN_SHA256 = {
    "data.py": "0d509529f3c623f6c97f54e839cfef20e3fa0bde682766c678d2c95249212da7",
    "model.py": "0ecb592471936ffcaa816d88e7520089f054cedff1fa44489ab679d07a3cfb4f",
}

# --- experiment constants -----------------------------------------------------------------------------------------
PARTITIONS = ("train", "validation")        # the only partitions this run can read
SAMPLES = ("B", "A")                        # sample B is the main one, sample A alongside (as in the catalogue re-run)
TASKS = ("presence", "binary_class")        # tasks the M2 comparison covers (regression was selected on MSE: consistent)
TASK_TO_CAT = {"presence": "presence", "binary_class": "classification", "mean_class": "regression"}
CELL = "D"
BUFFER = 0
SEEDS = (42, 17, 103)                       # the week-9 sweep's matched seeds
MAIN_SEED = 42
THRESHOLD = 0.5


_HELD = "test"                              # the single literal in this run's code that names the held-out partition
# file / directory names that carry the held-out marker (e.g. `*_<marker>.csv`, `<marker>_buffer_*`, `frozen_<marker>_v1`)
HELD_OUT_NAME = re.compile(rf"(^|[_\-./])({_HELD}|frozen_{_HELD})([_\-./]|$)", re.IGNORECASE)


def check_partition(partition: str, allow_test: bool = False) -> str:
    """Return the partition name if it may be read; refuse anything else.  The held-out partition needs an explicit
    flag that this run never sets, and even then this run's loaders do not implement it."""
    if partition in PARTITIONS:
        return partition
    if partition == _HELD:
        if not allow_test:
            raise PermissionError("The held-out partition is not readable in this run (allow_test is False).")
        raise PermissionError("Held-out evaluation is out of scope for this run, whatever the flag says.")
    raise ValueError(f"Unknown partition {partition!r}; expected one of {PARTITIONS}")


# --- hashing and json ------------------------------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, allow_nan=False, default=_json_default) + "\n")


def new_file(path) -> Path:
    """A path that must not exist yet (outputs are never silently overwritten)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# --- the frozen week-9 code, imported read-only with a hash check ------------------------------------------------------
def frozen_path(name: str) -> Path:
    for base in (FROZEN_DIR, WEEK9_SCRIPTS):
        p = base / name
        if p.exists():
            return p
    raise FileNotFoundError(f"frozen script {name} not found in {FROZEN_DIR} or {WEEK9_SCRIPTS}")


def load_frozen(name: str, label_version=None):
    """Import the frozen `data.py` / `model.py` unchanged; refuse if its SHA-256 differs from the recorded one.

    The frozen loader hard-codes assembly v2 (label version v3.1).  Every time `data` is handed out, its two path / hash
    constants are set from the receipt of `label_version` (default: the active one) by `tfc_labels.apply_to_loader`, which also
    checks the assembly summary on disk; the module object is shared, so this is repeated on every call."""
    path = frozen_path(f"{name}.py")
    got = sha256_file(path)
    if got != FROZEN_SHA256[f"{name}.py"]:
        raise ValueError(f"{path} is not the frozen {name}.py (sha256 {got})")
    key = f"_tfc_frozen_{name}"
    if key in sys.modules:
        module = sys.modules[key]
    else:
        spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    if name == "data":
        L.apply_to_loader(module, ROOT, label_version)
    return module
