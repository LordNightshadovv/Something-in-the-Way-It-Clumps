#!/usr/bin/env python3
"""Pinned, read-only access to the upstream code and data this run depends on (Mac side).

Nothing upstream is edited.  Every upstream file that is IMPORTED or READ FOR DATA is listed in ``PINS`` with the SHA-256
it had when this run was written; ``verify`` raises ``PinError`` if the bytes differ, so a silently changed dependency
cannot slip into a rerun.  The pins are also copied into ``provenance.json`` by ``make_provenance_probe_v2.py``.

``ASTRO_ROOT`` (environment) overrides the repository root (used by the synthetic-data tests only).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Dict, Optional

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = Path(os.environ.get("ASTRO_ROOT", str(RUN.parents[1])))
DATA_RUN_REL = "Runs/2026-11-27_image_cutouts_v2"
DATA_RUN = ROOT / DATA_RUN_REL

# relative path (from ROOT) -> SHA-256 recorded 2026-11-28 when this run was written
PINS: Dict[str, str] = {
    "Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py": "f3934cb8657e545ab435d6d9858fa3ba77530044ced44d0c57b2c4986e8be360",
    "Runs/2026-11-27_image_probe_v1/scripts/probe_torch.py": "72693d85c563db6c76f9d8693d18ee601bc05fd7f2b567961f2a34914a0b1996",
    "Runs/2026-11-27_image_probe_v1/scripts/build_export.py": "c6fe8179aca256fbf9f298feb1295a465fbeae017a7483b5c2a645a029609121",
    "Runs/2026-11-27_image_probe_v1/scripts/fit_probe.py": "26725c3a4a6ccc119f956c99b91a16226fbe1a6d9033e6cf7018d0ce767d1433",
    "Runs/2026-11-27_image_probe_v1/scripts/aggregate.py": "139b6216ac037232ee5a4efda1224b7dbec86d1316a6f57e7c5ef7356345d593",
    "Runs/2026-11-27_image_probe_v1/scripts/extract_features.py": "07bc6813afdbdc154d1d82c0b614c633bffbc902922c5ad4ae3d08b7d706e479",
    "Runs/2026-11-27_image_cutouts_v2/scripts/fit_normalization.py": "c3354a3fb65393b3512c96e5566cd59a81757a58aca10ca31a15cdd7783df0c1",
    "Runs/2026-11-27_image_cutouts_v2/scripts/model_input_v2.py": "da22f8b0e4f5e864c77d96e570384a3f5245721e1cbb365372169c70ca5fbd87",
    "Runs/2026-11-27_image_cutouts_v2/scripts/make_sheets_v2.py": "4688b628f3c28a125dfbfa57307b3b16673ca7330c24c1d91c7a6fdd2abc768b",
    "Runs/2026-11-25_image_cutout_option_b_v1/scripts/model_input.py": "9b40b2ed4d780a3b9e9ca681d420aefb2115a3da6e31ec5d3f800a029ddce6af",
    "Runs/2026-11-27_image_cutouts_v2/outputs/normalization_constants.json": "b8d4fc2553720f866fb110f9a2f3891213085dfad4e4714d5e518153c0dd3f30",
    "Runs/2026-11-27_image_cutouts_v2/outputs/arrays/index.csv": "54b2eb06dd61fd837f7c93d9050cd4ea1546147f68cdcae0b8ebff8d886af34a",
    "Runs/2026-11-27_image_cutouts_v2/outputs/arrays/arrays_manifest.json": "c9d9a9f5409d7beafe99cbe2d58dd81dceb0899efa0f755638d69c8973216074",
    "Policies/image_cutout_policy_v1.md": "33848d38bd5053d0c08d079dacbad0ffa87180a1aca06ae2728c6e3f9772554e",
    "Policies/image_probe_plan_v1.md": "f042da4caec6eec7b37367512873c7710fff689f9ae6411f2a16c5ce348f6259",
}

# arrays of the data run (large; hashes come from its own arrays_manifest.json, not re-hashed here)
ARRAY_FILES = ("raw_bands.npy", "valid.npy", "ellipse.npy", "background.npy", "background_scatter.npy")


class PinError(RuntimeError):
    """An upstream file differs from the SHA-256 recorded when this run was written."""


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify(rel: str, root: Optional[Path] = None) -> str:
    p = (root or ROOT) / rel
    got = sha256_file(p)
    if got != PINS[rel]:
        raise PinError(f"{rel}: sha256 {got} != pinned {PINS[rel]}")
    return got


def verify_all(root: Optional[Path] = None) -> Dict[str, str]:
    return {rel: verify(rel, root) for rel in PINS}


def load_module(alias: str, rel: str, check_pin: bool = True):
    """Import an upstream python file by path under ``alias`` (read-only; never writes bytecode)."""
    if check_pin and rel in PINS:
        verify(rel)
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def load_cutouts_loader():
    """The original ``model_input_v2`` module (``load_inputs``, ``normalize_stack``, ``nearest_valid_fill``)."""
    return load_module("model_input_v2_upstream", DATA_RUN_REL + "/scripts/model_input_v2.py")
