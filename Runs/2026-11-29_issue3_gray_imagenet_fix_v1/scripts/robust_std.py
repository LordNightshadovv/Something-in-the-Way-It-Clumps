#!/usr/bin/env python3
"""The minimal patch of the probe's standardisation (issue A3, 2026-11-29): bounded z-scores for ReLU-sparse features.

The flaw
--------
``probe_lib_v1.standardize`` (and ``v2_lib.standardize_with_area`` on top of it) divides every column by its TRAINING standard
deviation and protects only an exactly-zero deviation (``np.where(sd > 0, sd, 1.0)``).  A ResNet-18 column (mean-pooled post-ReLU
layer-4 activation) that is non-zero in one or two of the ~2,300 training rows of the class tasks has sd of 1e-6 to 1e-7, and a
validation clump that activates it by an ordinary 0.01 to 0.2 gets z = 1e4 to 1e5.  Three such clumps carried the whole anomalous
configuration (``v1`` / ``gray_imagenet`` / ResNet-18, sample B, buffer 0).  See README.md.

The patch
---------
``robust_standardize`` calls the ORIGINAL function and then (all optional, off = bit-identical to the original):
  * ``floor_rel``: floors the per-column deviation at ``floor_rel`` times the median training deviation of the non-constant columns
    (the z-scores of floored columns shrink by sd / floor);
  * ``clip``: winsorises the z-scores of the feature columns at +-``clip`` (training AND validation rows alike; the constant is
    declared, not fitted).  The log N column (``area``) is never touched.
Statistics come from the training rows only, as in the original.  Primary setting of this run: ``clip = 10``, no floor.

``install(clip, floor_rel)`` replaces ``v2_lib.standardize_with_area`` (the only call site of the fit, ``fit_probe_v2.run_spec``,
looks it up at call time); ``uninstall()`` restores the original.  Nothing of the frozen round-3 run is edited.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional, Tuple

sys.dont_write_bytecode = True

import numpy as np

CLIP_PRIMARY = 10.0

_ORIGINAL: Optional[Callable] = None


def column_floor(Ftr: np.ndarray, floor_rel: float) -> float:
    """``floor_rel`` x the median training deviation of the columns with a positive deviation."""
    sd = np.asarray(Ftr).std(axis=0, dtype=np.float64)
    pos = sd[sd > 0]
    return float(floor_rel * np.median(pos)) if pos.size else 0.0


def robust_standardize(orig: Callable, Ftr, Fva, Ltr, Lva, area: str, clip: Optional[float] = CLIP_PRIMARY,
                       floor_rel: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """``orig(Ftr, Fva, Ltr, Lva, area)`` (the original ``standardize_with_area``) followed by the optional floor and clip of the
    feature columns (the first ``Ftr.shape[1]`` columns; the log N column, if any, is last and unchanged)."""
    ztr, zva = orig(Ftr, Fva, Ltr, Lva, area)
    nf = 0 if Ftr is None else int(Ftr.shape[1])
    if nf == 0 or (clip is None and floor_rel is None):
        return ztr, zva
    ztr, zva = np.array(ztr, dtype=np.float64, copy=True), np.array(zva, dtype=np.float64, copy=True)
    if floor_rel is not None:
        sd = np.asarray(Ftr).std(axis=0, dtype=np.float64)
        used = np.where(sd > 0, sd, 1.0)                           # what the original divided by
        scale = np.maximum(used, column_floor(Ftr, floor_rel))
        factor = used / scale                                        # <= 1: only floored columns change
        ztr[:, :nf] *= factor
        zva[:, :nf] *= factor
    if clip is not None:
        np.clip(ztr[:, :nf], -clip, clip, out=ztr[:, :nf])
        np.clip(zva[:, :nf], -clip, clip, out=zva[:, :nf])
    return ztr, zva


def install(v2_lib_module, clip: Optional[float] = CLIP_PRIMARY, floor_rel: Optional[float] = None) -> None:
    """Replace ``v2_lib.standardize_with_area`` by the patched version (idempotent: always wraps the true original)."""
    global _ORIGINAL
    if _ORIGINAL is None:
        _ORIGINAL = v2_lib_module.standardize_with_area
    orig = _ORIGINAL

    def patched(Ftr, Fva, Ltr, Lva, area):
        return robust_standardize(orig, Ftr, Fva, Ltr, Lva, area, clip=clip, floor_rel=floor_rel)

    patched.__name__ = "standardize_with_area_robust"
    patched.robust_settings = {"clip": clip, "floor_rel": floor_rel}
    v2_lib_module.standardize_with_area = patched


def uninstall(v2_lib_module) -> None:
    global _ORIGINAL
    if _ORIGINAL is not None:
        v2_lib_module.standardize_with_area = _ORIGINAL
        _ORIGINAL = None
