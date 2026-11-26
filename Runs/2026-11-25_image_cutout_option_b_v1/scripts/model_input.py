#!/usr/bin/env python3
"""Seven-channel model input for option B (policy v1.1 A.3-A.5).

Stored cutouts keep NaN where a band is invalid.  Filling happens ONLY here.

Pipeline for one clump (all in this order):
 1. raw bands: the five stored ``B70..B500`` arrays (MJy/sr, NaN = invalid) and their masks;
 2. nearest-valid fill, per band: every invalid pixel takes the value of the nearest valid pixel of the
    SAME band in the 50 x 50 field (Euclidean distance in pixel units; ties go to the lowest row, then
    the lowest column).  Valid pixels are never touched;
 3. background subtraction at 70 and 160 um with the background stored in the FITS header (``BKGVAL``,
    measured from valid pixels only by the builder).  SPIRE bands are not subtracted;
 4. NO normalization.  This module returns the arrays *before* any asinh / mean / standard-deviation
    scaling.  **Normalization constants (s_b, mu_b, sigma_b of spec section 7) are not fitted here; they
    are fitted on training clumps only, later, by the training code.**
 5. channels: [B70, B160, B250, B350, B500, ELLIPSE, VALIDITY]; ELLIPSE = 1 inside the target FWHM
    ellipse; VALIDITY = 1 where all five bands are valid, 0 where any band was filled (spec A.5).

Filled values are lower bounds on bright emission, not measurements.  They must never be used for
background, brightness totals, peaks or normalization constants: use ``valid_only_*`` below (or the
returned ``filled`` masks) for any statistic.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
from astropy.io import fits

BANDS: Tuple[int, ...] = (70, 160, 250, 350, 500)
SUBTRACT_BANDS: Tuple[int, ...] = (70, 160)
CHANNELS = ("B70", "B160", "B250", "B350", "B500", "ELLIPSE", "VALIDITY")
NORMALIZATION_FITTED = False     # stated plainly: no normalization constants exist in this module


def nearest_valid_fill(img: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fill the invalid pixels of one band from the nearest valid pixel of the same band.

    Returns (filled image, filled mask).  ``filled mask`` is True exactly where ``valid`` is False.
    Euclidean distance between pixel indices; ties: lowest row, then lowest column.  Deterministic.
    Valid pixels are returned bit-identical.  A band without a single valid pixel cannot be filled
    (ValueError).  The result never contains NaN, provided the valid pixels are finite.
    """
    img = np.asarray(img)
    valid = np.asarray(valid, bool)
    if img.shape != valid.shape or img.ndim != 2:
        raise ValueError("img and valid must be 2-D arrays of the same shape")
    if not np.all(np.isfinite(img[valid])):
        raise ValueError("a pixel marked valid is not finite")
    filled_mask = ~valid
    out = img.copy()
    if not filled_mask.any():
        return out, filled_mask
    if not valid.any():
        raise ValueError("band has no valid pixel: cannot fill")
    vy, vx = np.nonzero(valid)            # row-major order: lowest row first, then lowest column
    iy, ix = np.nonzero(filled_mask)
    d2 = (iy[:, None].astype(np.int64) - vy[None, :]) ** 2 + (ix[:, None].astype(np.int64) - vx[None, :]) ** 2
    j = np.argmin(d2, axis=1)             # first minimum in row-major order = ties to lowest row, lowest column
    out[iy, ix] = img[vy[j], vx[j]]
    return out, filled_mask


def filled_masks(valid: Dict[int, np.ndarray]) -> np.ndarray:
    """(5, 50, 50) bool: pixels a model input would fill, in band order 70..500."""
    return np.stack([~np.asarray(valid[b], bool) for b in BANDS])


@dataclass
class ModelInput:
    x: np.ndarray                       # (7, 50, 50) float32, channels as ``CHANNELS``; NOT normalised
    filled: np.ndarray                  # (5, 50, 50) bool, True where the pixel was filled
    validity: np.ndarray                # (50, 50) uint8, 1 = all five bands valid
    background: Dict[int, Optional[float]]
    n_filled: Dict[int, int]
    channels: Tuple[str, ...] = CHANNELS
    normalized: bool = False
    note: str = ("arrays before asinh; normalization constants are not fitted; filled pixels are lower bounds, "
                 "never use them for background, totals, peaks or normalization")
    meta: dict = field(default_factory=dict)


def make_model_input(img: Dict[int, np.ndarray], valid: Dict[int, np.ndarray], ellipse: np.ndarray,
                     background: Dict[int, Optional[float]],
                     subtract_bands: Sequence[int] = SUBTRACT_BANDS) -> ModelInput:
    """Assemble the seven channels from stored arrays (see module docstring for the order of steps)."""
    ell = np.asarray(ellipse, bool)
    bands_out, filled = [], []
    for b in BANDS:
        f, fm = nearest_valid_fill(np.asarray(img[b]), np.asarray(valid[b], bool))
        f = f.astype(np.float64)
        if b in subtract_bands:
            bk = background.get(b)
            if bk is None or not np.isfinite(bk):
                raise ValueError(f"no usable background for band {b}: the model input cannot be made")
            f = f - float(bk)
        bands_out.append(f.astype(np.float32))
        filled.append(fm)
    filled_arr = np.stack(filled)
    validity = (~filled_arr.any(axis=0)).astype(np.uint8)
    x = np.stack(bands_out + [ell.astype(np.float32), validity.astype(np.float32)]).astype(np.float32)
    return ModelInput(x=x, filled=filled_arr, validity=validity, background=dict(background),
                      n_filled={b: int(filled_arr[i].sum()) for i, b in enumerate(BANDS)})


def read_stored_clump(path: Path) -> dict:
    """Read a stored cutout (pilot / option-B FITS layout) without altering anything."""
    with fits.open(path, memmap=False) as hd:
        img = {b: np.array(hd[f"B{b}"].data, dtype=np.float32) for b in BANDS}
        mask = {b: np.array(hd[f"M{b}"].data, dtype=np.uint8).astype(bool) for b in BANDS}
        ell = np.array(hd["ELLIPSE"].data, dtype=np.uint8).astype(bool)
        bkg = {b: hd[f"B{b}"].header.get("BKGVAL") for b in BANDS}
        bkg_ok = {b: bool(hd[f"B{b}"].header.get("BKGOK", False)) for b in BANDS}
        hdr = hd[0].header.copy()
    for b in BANDS:
        if not np.array_equal(mask[b], np.isfinite(img[b])):
            raise ValueError(f"{path}: mask of band {b} does not equal the finite pixels")
    return {"img": img, "valid": mask, "ellipse": ell, "background": bkg, "background_ok": bkg_ok, "header": hdr}


def filled_masks_from_fits(path: Path) -> np.ndarray:
    """(5, 50, 50) bool: the pixels ``model_input_from_fits`` fills for this stored cutout (stored mask == 0)."""
    s = read_stored_clump(Path(path))
    return filled_masks(s["valid"])


def model_input_from_fits(path: Path) -> ModelInput:
    s = read_stored_clump(Path(path))
    bg = {b: (float(s["background"][b]) if (s["background"][b] is not None and s["background_ok"][b]) else None)
          for b in BANDS}
    mi = make_model_input(s["img"], s["valid"], s["ellipse"], bg)
    mi.meta = {"clump_id": int(s["header"]["CLUMPID"]), "source": str(path)}
    return mi


# ----------------------------------------------------------------------------
# Statistics that must ignore filled pixels
# ----------------------------------------------------------------------------
def valid_only_peak(img: np.ndarray, filled_mask: np.ndarray) -> float:
    """Maximum over pixels that were NOT filled."""
    v = np.asarray(img)[~np.asarray(filled_mask, bool)]
    return float(v.max()) if v.size else float("nan")


def valid_only_total(img: np.ndarray, filled_mask: np.ndarray, region: Optional[np.ndarray] = None) -> float:
    """Sum over pixels that were NOT filled (optionally within ``region``)."""
    keep = ~np.asarray(filled_mask, bool)
    if region is not None:
        keep &= np.asarray(region, bool)
    return float(np.asarray(img, float)[keep].sum())


def valid_only_background(img: np.ndarray, filled_mask: np.ndarray, geometry: np.ndarray) -> dict:
    """Clipped-median background (pilot estimator) using only unfilled, background-eligible pixels."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import option_b_lib as O
    return O.L.background_estimate(np.asarray(img, float), ~np.asarray(filled_mask, bool), np.asarray(geometry, bool))
