#!/usr/bin/env python3
"""Step 5a: fit the normalization constants (spec v1 s7, v1.1 A4) on TRAINING clumps only.

Definitions (exact; also written into ``outputs/normalization_constants.json``)
-----------------------------------------------------------------------------
For a sample S in {A, B, C} and a training buffer b in {0, 1, 5} arcmin, T = the training clump IDs of
``outputs/splits/S/train_buffer_{b}arcmin.csv`` (training partition only; validation and test pixels, labels and
statistics are never read).

1. ``s_band``  = median over the clumps of T of the header ``BKGSIG`` of that band: the robust scatter
   (1.4826 x MAD) of the 3-sigma-clipped background pixels (valid pixels outside the 1.5x target ellipse and outside
   the 1.5x ellipse of every other parent).  Clumps whose background estimate is withheld (fewer than 500 eligible
   pixels, NaN) do not contribute.  One value per band, in MJy/sr.
2. For every clump of T and band, x = stored pixel (MJy/sr) minus the stored background ``BKGVAL`` for bands 70 and 160
   (spec s6) and unchanged for 250, 350 and 500.  Only VALID real pixels enter (``valid == 1``): filled pixels do not exist
   in the stored arrays and are excluded by construction; pixels of a clump whose 70 or 160 um background is withheld are
   not used (that clump cannot be made into a model input).
3. ``y = arcsinh(x / s_band)``; ``mu_band`` and ``sigma_band`` = mean and (population, ddof = 0) standard deviation of y
   over all those pixels pooled over the clumps of T.  Model input z = (y - mu_band) / sigma_band.  Ellipse and validity
   layers are not normalised.
Arithmetic: float64; the stored float32 pixels and float32 ``background`` array are cast to float64 first.

No upper clipping, no per-image scaling.  The sample-C constants are an addition (the brief asks for A and B).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import cutouts_v2_lib as C

BANDS = C.BANDS
SUBTRACT = C.L.SUBTRACT_BANDS
DEFINITION = {
    "s_band": "median over the TRAINING clumps (split export of the sample and buffer) of the header BKGSIG (robust scatter, "
              "1.4826*MAD, of the 3-sigma-clipped 1.5x-mask background pixels) of that band; clumps with a withheld (NaN) "
              "estimate do not contribute; MJy/sr",
    "x": "stored pixel minus stored BKGVAL for 70 and 160 um; unchanged (not background-subtracted) for 250, 350, 500 um; "
         "valid real pixels only (valid == 1); filled pixels never enter; clumps with a withheld 70 or 160 um background "
         "are not used",
    "y": "arcsinh(x / s_band)",
    "mu_band_sigma_band": "mean and population standard deviation (ddof=0) of y over all pixels pooled over the training clumps",
    "z": "(y - mu_band) / sigma_band; ellipse and validity layers are not normalised",
    "arithmetic": "float64; stored float32 pixels and float32 background array cast to float64",
    "partitions_used": "training only (validation, test never read)",
}


def sha256_file(p: Path) -> str:
    return C.sha256_file(Path(p))


def fit_one(raw: np.ndarray, valid: np.ndarray, bkg: np.ndarray, scatter: np.ndarray, rows: np.ndarray,
            chunk: int = 400) -> dict:
    """Fit s, mu, sigma for the clumps ``rows`` (indices into the arrays).  Pure function of its arguments."""
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    sc = np.asarray(scatter, dtype=np.float64)[rows]
    bk = np.asarray(bkg, dtype=np.float64)[rows]
    sub_ok = np.isfinite(bk[:, [BANDS.index(b) for b in SUBTRACT]]).all(axis=1)
    use = rows[sub_ok]
    s = {}
    n_scatter = {}
    for j, b in enumerate(BANDS):
        v = sc[:, j]
        v = v[np.isfinite(v)]
        s[b] = float(np.median(v))
        n_scatter[b] = int(v.size)
    out = {"n_clumps_in_training_set": int(rows.size), "n_clumps_used_for_mu_sigma": int(use.size),
           "n_clumps_background_withheld_70_or_160": int((~sub_ok).sum()),
           "s_band": {str(b): s[b] for b in BANDS}, "n_clumps_for_s_band": {str(b): n_scatter[b] for b in BANDS},
           "mu_band": {}, "sigma_band": {}, "n_pixels": {}}
    for j, b in enumerate(BANDS):
        tot, n = 0.0, 0
        for pas in (1, 2):
            if pas == 2:
                mu = tot / n
                ssd = 0.0
            for c0 in range(0, use.size, chunk):
                r = use[c0:c0 + chunk]
                x = np.asarray(raw[r, j], dtype=np.float64)           # (k, 50, 50)
                v = np.asarray(valid[r, j]).astype(bool)
                if b in SUBTRACT:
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs")
    args = ap.parse_args()
    out = args.out_dir
    t0 = time.time()
    arr = out / "arrays"
    raw = np.load(arr / "raw_bands.npy", mmap_mode="r")
    valid = np.load(arr / "valid.npy", mmap_mode="r")
    bkg = np.load(arr / "background.npy")
    sig = np.load(arr / "background_scatter.npy")
    index = pd.read_csv(arr / "index.csv")
    row_of = dict(zip(index.clump_id.astype(int), index.row.astype(int)))
    man = pd.read_csv(out / "cutout_manifest.csv", float_precision="round_trip")   # exact float64 header values
    # s_band from the float64 manifest values (identical to the header; the float32 array is only for model use)
    sig64 = np.stack([man[f"bkg_sig_{b}"].to_numpy(float) for b in BANDS], axis=1)
    res = {"definition": DEFINITION, "bands": list(BANDS), "partitions_used": "train only",
           "inputs": {"arrays_index_csv_sha256": sha256_file(arr / "index.csv"),
                      "arrays_manifest_sha256": sha256_file(arr / "arrays_manifest.json"),
                      "script_sha256": sha256_file(Path(__file__)), "build_id": C.code_fingerprint()},
           "samples": {}}
    for S in C.SAMPLES:
        res["samples"][S] = {}
        for b in C.BUFFERS:
            tr = pd.read_csv(out / "splits" / S / f"train_buffer_{b}arcmin.csv")
            assert (tr.spatial_section == "train").all()
            rows = np.array([row_of[int(c)] for c in tr.clump_id])
            assert (index.section.to_numpy()[rows] == "train").all()
            fit = fit_one(raw, valid, bkg, sig64.astype(np.float64), rows)
            fit["train_split_export_sha256"] = sha256_file(out / "splits" / S / f"train_buffer_{b}arcmin.csv")
            res["samples"][S][str(b)] = fit
            print(f"[{time.strftime('%H:%M:%S')}] {S} buffer {b}: {fit['n_clumps_used_for_mu_sigma']}/{fit['n_clumps_in_training_set']} "
                  f"clumps; s={ {k: round(v, 4) for k, v in fit['s_band'].items()} }", flush=True)
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    C.atomic_write_json(out / "normalization_constants.json", res)


if __name__ == "__main__":
    main()
