#!/usr/bin/env python3
"""Normalisation variants of the image probe v2 (M1): "v1" (as built), "allsub" (BKGVAL subtracted in all five bands), and "nosub" (no band background-subtracted).

All variants use EXACTLY the definitions of ``Runs/2026-11-27_image_cutouts_v2/scripts/fit_normalization.py`` (SHA-256
c3354a3f...) and of ``normalize_stack`` of ``model_input_v2.py`` (SHA-256 da22f8b0...); the only difference is the set of
bands in which the stored background BKGVAL is subtracted before the stretch:

    v1      70, 160 um            (the dataset convention; SPIRE bands as stored; what image_probe_v1 used)
    allsub  70, 160, 250, 350, 500 um
    nosub   (none)                (all five bands left as stored without background subtraction)

For a variant with subtract set Sub, a sample S and a training buffer b, T = the training clump rows of the split export:

  1. s_band  = median over T of the header BKGSIG of the band (float64 manifest values; clumps with a NaN estimate do not
               contribute).  Identical for both variants (it does not depend on the subtraction).
  2. x = stored pixel - BKGVAL for the bands in Sub (unchanged otherwise), VALID real pixels only; a clump whose BKGVAL is
     withheld (NaN) in ANY band of Sub is not used for mu/sigma and cannot be made into an input.
  3. y = arcsinh(x / s_band);  mu_band, sigma_band = mean and population std (ddof = 0) of y pooled over T;
     z = (y - mu_band) / sigma_band.

Pure numpy; the only upstream function needed is ``nearest_valid_fill`` (passed in as ``fill_fn``), so these functions
can be tested on synthetic data.  Test-partition clumps are never an argument of any function here: callers pass row
indices of train / validation clumps only.
"""
from __future__ import annotations

import sys
from typing import Callable, Dict, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np

BANDS: Tuple[int, ...] = (70, 160, 250, 350, 500)
VARIANTS: Dict[str, Tuple[int, ...]] = {"v1": (70, 160), "allsub": BANDS, "nosub": ()}
VARIANT_ORDER = ("v1", "allsub", "nosub")
VARIANT_NOTE = {
    "v1": "BKGVAL subtracted at 70 and 160 um only (dataset convention; SPIRE unsubtracted); what image_probe_v1 used",
    "allsub": "BKGVAL subtracted at all five bands (70, 160, 250, 350, 500 um) before arcsinh and z-scoring",
    "nosub": "no band background-subtracted (all five bands as stored before arcsinh and z-scoring)",
}

DEFINITION = {
    "s_band": "median over the TRAINING clumps (split export of the sample and buffer) of the header BKGSIG of the band "
              "(float64 manifest values); clumps with a withheld (NaN) estimate do not contribute; MJy/sr; identical for "
              "both variants",
    "x": "stored pixel minus stored BKGVAL in the bands of the variant's subtract set; unchanged in the other bands; "
         "valid real pixels only (valid == 1); filled pixels never enter; clumps with a withheld BKGVAL in any band of the "
         "subtract set are not used",
    "y": "arcsinh(x / s_band)",
    "mu_band_sigma_band": "mean and population standard deviation (ddof=0) of y over all pixels pooled over the training clumps",
    "z": "(y - mu_band) / sigma_band",
    "arithmetic": "float64; stored float32 pixels and float32 background array cast to float64",
    "partitions_used": "training only (validation and test never enter the constants)",
}


def subtract_set(variant: str) -> Tuple[int, ...]:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}")
    return VARIANTS[variant]


def _sub_idx(subtract: Sequence[int]) -> list:
    return [BANDS.index(b) for b in subtract]


def fit_constants(raw, valid, bkg, scatter, rows, subtract: Sequence[int] = VARIANTS["v1"], chunk: int = 400) -> dict:
    """Fit s, mu, sigma for the clumps ``rows`` (indices into the arrays).  Mirrors ``fit_normalization.fit_one``.

    raw (N,5,50,50) float32 (NaN where invalid; may be a memmap), valid (N,5,50,50) uint8, bkg (N,5), scatter (N,5)
    float64 BKGSIG values.  Returns the same dictionary layout as ``fit_one`` plus ``subtract_bands``."""
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    sc = np.asarray(scatter, dtype=np.float64)[rows]
    bk = np.asarray(bkg, dtype=np.float64)[rows]
    sub_ok = np.isfinite(bk[:, _sub_idx(subtract)]).all(axis=1)
    use = rows[sub_ok]
    s, n_scatter = {}, {}
    for j, b in enumerate(BANDS):
        v = sc[:, j]
        v = v[np.isfinite(v)]
        s[b] = float(np.median(v))
        n_scatter[b] = int(v.size)
    out = {"subtract_bands": [int(b) for b in subtract],
           "n_clumps_in_training_set": int(rows.size), "n_clumps_used_for_mu_sigma": int(use.size),
           "n_clumps_background_withheld_in_subtract_set": int((~sub_ok).sum()),
           "s_band": {str(b): s[b] for b in BANDS}, "n_clumps_for_s_band": {str(b): n_scatter[b] for b in BANDS},
           "mu_band": {}, "sigma_band": {}, "n_pixels": {}}
    for j, b in enumerate(BANDS):
        tot, n = 0.0, 0
        mu = 0.0
        ssd = 0.0
        for pas in (1, 2):
            if pas == 2:
                mu = tot / n
                ssd = 0.0
            for c0 in range(0, use.size, chunk):
                r = use[c0:c0 + chunk]
                x = np.asarray(raw[r, j], dtype=np.float64)
                v = np.asarray(valid[r, j]).astype(bool)
                if b in subtract:
                    x = x - np.asarray(bkg[r, j], dtype=np.float64)[:, None, None]
                y = np.arcsinh(x[v] / s[b])
                if pas == 1:
                    tot += float(y.sum())
                    n += int(y.size)
                else:
                    ssd += float(((y - mu) ** 2).sum())
        out["mu_band"][str(b)] = float(mu)
        out["sigma_band"][str(b)] = float(np.sqrt(ssd / n))
        out["n_pixels"][str(b)] = int(n)
    return out


def band_arrays(c: dict) -> Dict[str, np.ndarray]:
    """{"s_band", "mu_band", "sigma_band"} as float64 arrays in band order, from one fitted-constants dict."""
    return {k: np.array([c[k][str(b)] for b in BANDS], dtype=np.float64) for k in ("s_band", "mu_band", "sigma_band")}


def normalize_stack(raw, valid, bkg, const: Dict[str, np.ndarray], subtract: Sequence[int],
                    fill_fn: Callable) -> Tuple[np.ndarray, np.ndarray]:
    """Fill, subtract, arcsinh, standardise a stack of clumps (mirrors ``model_input_v2.normalize_stack``).

    raw (n,5,50,50) float32 with NaN where invalid; valid (n,5,50,50) uint8; bkg (n,5) (NaN for withheld estimates).
    ``fill_fn`` = ``nearest_valid_fill(img, valid) -> (filled image, filled mask)``.  Returns (z float32, filled bool).
    Raises ValueError if a clump has a withheld BKGVAL in any band of ``subtract``."""
    raw = np.asarray(raw)
    valid_b = np.asarray(valid).astype(bool)
    n = raw.shape[0]
    bk = np.asarray(bkg, dtype=np.float64)
    for b in subtract:
        if not np.isfinite(bk[:, BANDS.index(b)]).all():
            raise ValueError(f"a clump has no usable {b} um background: it cannot be made into a model input")
    x = np.empty(raw.shape, dtype=np.float64)
    filled = ~valid_b
    for i in np.flatnonzero(filled.reshape(n, -1).any(axis=1)):
        for j in range(5):
            if filled[i, j].any():
                f, _ = fill_fn(raw[i, j], valid_b[i, j])
                x[i, j] = f
            else:
                x[i, j] = raw[i, j]
    ok_rows = ~filled.reshape(n, -1).any(axis=1)
    x[ok_rows] = raw[ok_rows]
    for b in subtract:
        j = BANDS.index(b)
        x[:, j] -= bk[:, j][:, None, None]
    y = np.arcsinh(x / const["s_band"][None, :, None, None])
    z = (y - const["mu_band"][None, :, None, None]) / const["sigma_band"][None, :, None, None]
    return z.astype(np.float32), filled


def z_background(bkg, const: Dict[str, np.ndarray], subtract: Sequence[int]) -> np.ndarray:
    """z_bkg (n, 5): the z-value of each clump's own background level, i.e. of x_bkg = BKGVAL (band not in ``subtract``)
    or BKGVAL - BKGVAL = 0 (band in ``subtract``):  z_bkg = (arcsinh(x_bkg / s) - mu) / sigma.

    This is the quantity tabulated in the 2026-11-28 audit (M1).  For a subtracted band it is the constant -mu/sigma for
    every clump, so its mean cannot differ between splits; for an unsubtracted band it carries the regional offset."""
    bk = np.asarray(bkg, dtype=np.float64)
    xb = np.where(np.isin(np.array(BANDS), np.array(list(subtract), dtype=int))[None, :], 0.0, bk)
    return (np.arcsinh(xb / const["s_band"][None, :]) - const["mu_band"][None, :]) / const["sigma_band"][None, :]


def field_mean_z(raw, valid, bkg, const: Dict[str, np.ndarray], subtract: Sequence[int], rows,
                 chunk: int = 512) -> np.ndarray:
    """(n, 5): mean of z over the VALID real pixels of each clump's 50 x 50 field, per band (filled pixels excluded)."""
    rows = np.asarray(rows, dtype=np.int64)
    out = np.empty((rows.size, len(BANDS)), dtype=np.float64)
    sub_mask = np.isin(np.array(BANDS), np.array(list(subtract), dtype=int))
    for c0 in range(0, rows.size, chunk):
        r = rows[c0:c0 + chunk]
        x = np.asarray(raw[r], dtype=np.float64)
        v = np.asarray(valid[r]).astype(bool)
        bk = np.asarray(bkg[r], dtype=np.float64)
        x = x - np.where(sub_mask[None, :], bk, 0.0)[:, :, None, None]
        z = (np.arcsinh(x / const["s_band"][None, :, None, None]) - const["mu_band"][None, :, None, None]) \
            / const["sigma_band"][None, :, None, None]
        cnt = v.sum(axis=(2, 3))
        out[c0:c0 + len(r)] = np.where(v, z, 0.0).sum(axis=(2, 3)) / np.maximum(cnt, 1)
    return out


def describe(v: np.ndarray) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std(ddof=0)), "median": float(np.median(v)),
            "p05": float(np.quantile(v, 0.05)), "p95": float(np.quantile(v, 0.95))}


def split_comparison(values_by_split: Dict[str, np.ndarray]) -> dict:
    """Per band summary of a per-clump quantity (n, 5) for the splits {"train": ..., "validation": ...}."""
    out = {}
    for j, b in enumerate(BANDS):
        d = {sp: describe(v[:, j]) for sp, v in values_by_split.items()}
        tr, va = d["train"], d["validation"]
        d["shift_validation_minus_train"] = va["mean"] - tr["mean"]
        d["shift_in_train_std"] = (va["mean"] - tr["mean"]) / tr["std"] if tr["std"] > 1e-9 else None   # None: constant
        out[str(b)] = d
    return out
