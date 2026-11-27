#!/usr/bin/env python3
"""Model inputs for the full dataset: ``load_inputs(sample, buffer, partition, ...)``.

This EXTENDS ``Runs/2026-11-25_image_cutout_option_b_v1/scripts/model_input.py`` (loaded by path under the alias
``model_input_option_b``; its ``nearest_valid_fill`` and constants are re-exported unchanged).  New here: normalisation
with the constants fitted on training clumps (``outputs/normalization_constants.json``), the consolidated arrays
(``outputs/arrays``), layer selection (6 layers for sample A, 7 for B and C, per the freeze record), the cell-D label
tasks, and a guard on the test partition.

Order of operations per clump and band (all float64 internally, output float32):
  1. nearest-valid fill of invalid pixels of that band (v1.1 A.4; only sample B / C clumps have any);
  2. background subtraction at 70 and 160 um with the stored background (``background.npy``); SPIRE not subtracted;
  3. ``y = arcsinh(x / s_band)``;  4. ``z = (y - mu_band) / sigma_band``  (constants of the requested sample and buffer).
Layers (channel order): B70, B160, B250, B350, B500 (normalised), ELLIPSE (0/1), VALIDITY (0/1; B and C only).  Filled
pixels carry the value of the nearest valid pixel; the VALIDITY layer marks them (0 where any band was filled).
``drop_ellipse`` / ``drop_validity`` remove those layers (v1 s8 and v1.1 A5 ablations); ``drop_validity`` on sample A is a
no-op because A has no validity layer.

Test partition: ``partition="test"`` raises unless ``allow_test=True``.  Nothing in this run's tests or scripts passes it.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
_OB = ROOT / "Runs/2026-11-25_image_cutout_option_b_v1/scripts/model_input.py"
_spec = importlib.util.spec_from_file_location("model_input_option_b", _OB)
MI_B = importlib.util.module_from_spec(_spec)
sys.modules["model_input_option_b"] = MI_B
_spec.loader.exec_module(MI_B)

nearest_valid_fill = MI_B.nearest_valid_fill        # re-exported unchanged
BANDS: Tuple[int, ...] = MI_B.BANDS
SUBTRACT_BANDS: Tuple[int, ...] = MI_B.SUBTRACT_BANDS
SAMPLES = ("A", "B", "C")
OUT_DEFAULT = RUN / "outputs"

TASKS = {   # task -> (label column suffix, eligibility mask column suffix)
    "presence": ("has_detected_yso", "eligible_presence"),
    "binary_class": ("binary_class", "eligible_binary_class"),
    "mean_class": ("mean_class", "eligible_mean_class_regression"),
}


class TestPartitionLocked(RuntimeError):
    pass


def layer_names(sample: str, drop_ellipse: bool = False, drop_validity: bool = False) -> List[str]:
    """Channel names: five bands, then ELLIPSE (unless dropped), then VALIDITY (B and C only, unless dropped)."""
    if sample not in SAMPLES:
        raise ValueError(f"sample must be one of {SAMPLES}")
    names = [f"B{b}" for b in BANDS]
    if not drop_ellipse:
        names.append("ELLIPSE")
    if sample in ("B", "C") and not drop_validity:
        names.append("VALIDITY")
    return names


def load_constants(path: Optional[Path] = None) -> dict:
    p = Path(path) if path else OUT_DEFAULT / "normalization_constants.json"
    return json.loads(p.read_text())


def band_constants(consts: dict, sample: str, buffer: int) -> Dict[str, np.ndarray]:
    c = consts["samples"][sample][str(int(buffer))]
    return {k: np.array([c[k][str(b)] for b in BANDS], dtype=np.float64) for k in ("s_band", "mu_band", "sigma_band")}


def normalize_stack(raw: np.ndarray, valid: np.ndarray, bkg: np.ndarray, const: Dict[str, np.ndarray]
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Fill, subtract, arcsinh, standardise a stack of clumps.

    raw (n,5,50,50) float32 with NaN where invalid; valid (n,5,50,50) uint8; bkg (n,5) float32 (NaN for withheld
    estimates).  Returns (z (n,5,50,50) float32, filled (n,5,50,50) bool).  Raises ValueError if a clump has a withheld
    70 or 160 um background (it cannot be made into a model input)."""
    raw = np.asarray(raw)
    valid_b = np.asarray(valid).astype(bool)
    n = raw.shape[0]
    bk = np.asarray(bkg, dtype=np.float64)
    for b in SUBTRACT_BANDS:
        if not np.isfinite(bk[:, BANDS.index(b)]).all():
            raise ValueError(f"a clump has no usable {b} um background: it cannot be made into a model input")
    x = np.empty(raw.shape, dtype=np.float64)
    filled = ~valid_b
    for i in np.flatnonzero(filled.reshape(n, -1).any(axis=1)):          # fill only clumps that have invalid pixels
        for j in range(5):
            if filled[i, j].any():
                f, _ = nearest_valid_fill(raw[i, j], valid_b[i, j])
                x[i, j] = f
            else:
                x[i, j] = raw[i, j]
    ok_rows = ~filled.reshape(n, -1).any(axis=1)
    x[ok_rows] = raw[ok_rows]
    for b in SUBTRACT_BANDS:
        j = BANDS.index(b)
        x[:, j] -= bk[:, j][:, None, None]
    s = const["s_band"][None, :, None, None]
    y = np.arcsinh(x / s)
    z = (y - const["mu_band"][None, :, None, None]) / const["sigma_band"][None, :, None, None]
    return z.astype(np.float32), filled


@dataclass
class LoadedInputs:
    X: np.ndarray                    # (n, C, 50, 50) float32
    y: Optional[np.ndarray]          # (n,) labels of the chosen task, or None
    ids: np.ndarray                  # (n,) clump ids
    channels: List[str]
    sample: str
    buffer: int
    partition: str
    task: Optional[str]
    n_filled_pixels: int = 0
    n_rows_with_fill: int = 0
    rows: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)


def load_inputs(sample: str, buffer: int, partition: str, task: Optional[str] = "presence", cell: str = "D",
                drop_ellipse: bool = False, drop_validity: bool = False, out_dir: Optional[Path] = None,
                constants: Optional[dict] = None, allow_test: bool = False) -> LoadedInputs:
    """Normalised images, ids and labels for one sample / buffer / partition and one cell-D task.

    ``task``: "presence" (cell D ``has_detected_yso``, mask ``eligible_presence``), "binary_class", "mean_class", or None
    (all clumps of the partition, no labels).  A labelled task keeps only the clumps whose label is non-null (null is
    never treated as negative).  The rows are in the order of the catalogue-input ``ids_*.csv`` of the sample, so that
    ``ids`` / ``y`` align with ``X_*.csv`` of ``outputs/catalogue_inputs/<sample>`` after applying the same mask.
    """
    if sample not in SAMPLES:
        raise ValueError(f"sample must be one of {SAMPLES}")
    if int(buffer) not in (0, 1, 5):
        raise ValueError("buffer must be 0, 1 or 5 (arcmin)")
    if partition not in ("train", "validation", "test"):
        raise ValueError("partition must be train, validation or test")
    if partition == "test" and not allow_test:
        raise TestPartitionLocked("the test partition is locked: pass allow_test=True only for the final evaluation")
    if task is not None and task not in TASKS:
        raise ValueError(f"task must be None or one of {list(TASKS)}")
    out = Path(out_dir) if out_dir else OUT_DEFAULT
    consts = constants if constants is not None else load_constants(out / "normalization_constants.json")
    const = band_constants(consts, sample, buffer)
    stem = f"{partition}_buffer_{int(buffer)}arcmin"
    cat = out / "catalogue_inputs" / sample
    ids_df = pd.read_csv(cat / f"ids_{stem}.csv")
    ids = ids_df.clump_id.to_numpy(np.int64)
    y_arr = None
    keep = np.ones(len(ids), bool)
    if task is not None:
        col, mask_col = TASKS[task]
        ycols = [f"cell_{cell}__{col}", f"cell_{cell}__{mask_col}"]
        ydf = pd.read_csv(cat / f"y_{stem}.csv", usecols=["clump_id"] + ycols)
        if not np.array_equal(ydf.clump_id.to_numpy(np.int64), ids):
            raise ValueError("ids and y files are misaligned")
        keep = ydf[ycols[1]].astype(bool).to_numpy()
        y_arr = ydf[ycols[0]].to_numpy(float)[keep]
        ids = ids[keep]
    index = pd.read_csv(out / "arrays" / "index.csv", usecols=["clump_id", "row", "section"])
    row_of = dict(zip(index.clump_id.astype(int), index.row.astype(int)))
    sec_of = dict(zip(index.clump_id.astype(int), index.section))
    rows = np.array([row_of[int(c)] for c in ids], dtype=np.int64)
    if any(sec_of[int(c)] != partition for c in ids):
        raise ValueError("a clump of the requested partition has a different section in the index")
    arr = out / "arrays"
    raw_mm = np.load(arr / "raw_bands.npy", mmap_mode="r")
    val_mm = np.load(arr / "valid.npy", mmap_mode="r")
    ell_mm = np.load(arr / "ellipse.npy", mmap_mode="r")
    bkg = np.load(arr / "background.npy")
    names = layer_names(sample, drop_ellipse, drop_validity)
    X = np.empty((len(rows), len(names), 50, 50), dtype=np.float32)
    n_fill_px, n_fill_rows = 0, 0
    step = 512
    for s0 in range(0, len(rows), step):
        r = rows[s0:s0 + step]
        # fancy indexing of a memmap copies the selected rows
        z, filled = normalize_stack(raw_mm[r], val_mm[r], bkg[r], const)
        X[s0:s0 + len(r), :5] = z
        k = 5
        if "ELLIPSE" in names:
            X[s0:s0 + len(r), k] = np.asarray(ell_mm[r], dtype=np.float32)
            k += 1
        if "VALIDITY" in names:
            X[s0:s0 + len(r), k] = (~filled.any(axis=1)).astype(np.float32)
        n_fill_px += int(filled.sum())
        n_fill_rows += int(filled.reshape(len(r), -1).any(axis=1).sum())
    return LoadedInputs(X=X, y=y_arr, ids=ids, channels=names, sample=sample, buffer=int(buffer), partition=partition,
                        task=task, n_filled_pixels=n_fill_px, n_rows_with_fill=n_fill_rows, rows=rows,
                        meta={"cell": cell, "constants": {k: v.tolist() for k, v in const.items()},
                              "n_rows_before_label_mask": int(keep.size), "n_rows": int(len(rows))})
