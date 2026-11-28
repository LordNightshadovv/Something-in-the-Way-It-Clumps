"""Verified ``make_model`` for the TabPFN v2 run (remediation S2; NEW module, ``scripts/common.py`` is not edited).

``Runs/2026-11-26_tabpfn_v2/FROZEN.json`` / provenance lock ``scripts/common.py`` and its callers.  In that file
``verify_checkpoint(task)`` is called by the CLI scripts, but ``make_model`` hands ``model_path`` to TabPFN without checking the
file.  This module loads the frozen ``common.py`` by path, UNMODIFIED, and exposes:

* ``make_model(task, config, seed, device)``: same signature and return value as ``common.make_model``; it first calls
  ``common.verify_checkpoint(task)`` (full SHA-256 against the official digest, size reported) and raises
  ``FileNotFoundError`` / ``ValueError`` before TabPFN is imported or constructed.
* ``verified_common()``: the frozen module with its module-level ``make_model`` replaced by the verified one, so that
  ``common.fit_predict`` (which calls ``make_model`` by global name) is verified too.  Use this as a drop-in
  ``import ... as common`` in future runs.

Limits: the check is of the file's bytes at the moment of the call; TabPFN opens the file afterwards (a time-of-check /
time-of-use gap on a writable directory).  The checkpoints are ``.ckpt`` files loaded by TabPFN itself.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                                       # patched/tabpfn_v2 -> patched -> run -> Runs -> project
FROZEN_COMMON = ROOT / "Runs" / "2026-11-26_tabpfn_v2" / "scripts" / "common.py"

_cache: dict = {}


def load_frozen_common(path: Optional[Path] = None) -> ModuleType:
    """Import the frozen ``scripts/common.py`` by path (unmodified).  Cached per path; override with TABPFN_V2_COMMON for tests."""
    path = Path(path or os.environ.get("TABPFN_V2_COMMON") or FROZEN_COMMON).resolve()
    if path not in _cache:
        spec = importlib.util.spec_from_file_location(f"tabpfn_v2_frozen_common_{abs(hash(str(path)))}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _cache[path] = module
    return _cache[path]


def make_model(task: str, config: dict, seed: int, device: str, *, common: Optional[ModuleType] = None):
    """Official TabPFN v2, constructed only after ``verify_checkpoint(task)`` succeeded."""
    common = common or load_frozen_common()
    common.verify_checkpoint(task)                           # FileNotFoundError / ValueError: nothing is constructed
    return _unverified_make_model(common)(task, config, seed, device)


def _unverified_make_model(common: ModuleType):
    return getattr(common, "_unverified_make_model", common.make_model)


def verified_common(path: Optional[Path] = None) -> ModuleType:
    """The frozen ``common`` module with ``make_model`` replaced by the verifying version (idempotent)."""
    common = load_frozen_common(path)
    if not hasattr(common, "_unverified_make_model"):
        common._unverified_make_model = common.make_model
        original = common._unverified_make_model

        def make_model_verified(task, config, seed, device):
            common.verify_checkpoint(task)
            return original(task, config, seed, device)

        make_model_verified.__doc__ = "make_model preceded by verify_checkpoint(task) (tabpfn_v2_safe)"
        common.make_model = make_model_verified
    return common
