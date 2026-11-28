"""Synthetic stand-in of the dataset run (``Runs/2026-11-27_image_cutouts_v2``) for the unit and pipeline tests.

Same file layout and column names as the real ``outputs/`` tree (only the columns the v2 code reads), a regional SPIRE background
that depends on longitude (so the train and validation sections differ in their SPIRE background level, as in the real data),
a few clumps with invalid pixels (so the nearest-valid fill is exercised) and DECOY files for the held-out section whose names
the v2 code must never open (they are poisoned with text that would break a CSV reader).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

BANDS = (70, 160, 250, 350, 500)
SCATTER = np.array([32.0, 108.0, 66.0, 31.0, 11.0])
BASE = np.array([30.0, 100.0, 80.0, 40.0, 15.0])
SLOPE = np.array([0.2, 0.5, 3.0, 1.5, 0.5])          # regional background gradient per degree: SPIRE levels fall with longitude
HELD = "te" + "st"                                      # the held-out section name, built here only


def make_synthetic(root: Path, n_train: int = 360, n_val: int = 110, n_held: int = 60, seed: int = 7) -> Dict[str, object]:
    """Write a synthetic dataset run below ``root`` and return its description."""
    rng = np.random.default_rng(seed)
    out = Path(root) / "outputs"
    (out / "arrays").mkdir(parents=True)
    n = n_train + n_val + n_held
    section = np.array(["train"] * n_train + ["validation"] * n_val + [HELD] * n_held)
    glon = np.concatenate([rng.uniform(17.0, 46.9, n_train), rng.uniform(10.0, 16.95, n_val), rng.uniform(47.2, 59.8, n_held)])
    glat = rng.uniform(-1.0, 1.0, n)
    ids = np.arange(1, n + 1, dtype=np.int64) * 3 + 11                    # arbitrary ids
    # target size and signal strength
    a = rng.uniform(4.0, 9.0, n)
    b = a * rng.uniform(0.5, 0.9, n)
    yy, xx = np.mgrid[0:50, 0:50]
    ellipse = (((xx - 24.5) / a[:, None, None]) ** 2 + ((yy - 24.5) / b[:, None, None]) ** 2 <= 1.0).astype(np.uint8)
    signal = rng.gamma(2.0, 1.0, n)                                        # clump brightness driver
    p_yso = 1.0 / (1.0 + np.exp(-(signal - 2.3)))
    yso = (rng.uniform(size=n) < p_yso).astype(float)
    raw = np.empty((n, 5, 50, 50), dtype=np.float32)
    bkg_true = BASE[None, :] + SLOPE[None, :] * (35.0 - glon[:, None])    # (n, 5)
    for i in range(n):
        blob = np.exp(-((xx - 24.5) ** 2 + (yy - 24.5) ** 2) / (2 * 5.0 ** 2))
        for j in range(5):
            raw[i, j] = bkg_true[i, j] + rng.normal(0, SCATTER[j] / 4.0, (50, 50)) + signal[i] * SCATTER[j] * 2.0 * blob
    valid = np.ones((n, 5, 50, 50), dtype=np.uint8)
    for i in list(range(3, 6)) + list(range(n_train + 2, n_train + 5)):      # a few clumps with an invalid corner in some bands
        valid[i, 1:4, :6, :7] = 0
        raw[i, 1:4, :6, :7] = np.nan
    bkg = (bkg_true + rng.normal(0, 0.2, (n, 5)) * SCATTER[None, :]).astype(np.float32)
    scatter = (SCATTER[None, :] / 4.0 * rng.uniform(0.9, 1.1, (n, 5))).astype(np.float32)
    row = np.arange(n)
    np.save(out / "arrays/raw_bands.npy", raw)
    np.save(out / "arrays/valid.npy", valid)
    np.save(out / "arrays/ellipse.npy", ellipse)
    np.save(out / "arrays/background.npy", bkg)
    np.save(out / "arrays/background_scatter.npy", scatter)
    pd.DataFrame({"clump_id": ids, "row": row, "section": section, "pmw_glon_deg": glon, "pmw_glat_deg": glat}).to_csv(out / "arrays/index.csv", index=False)
    tile_centre = np.round(glon / 2.2) * 2.2
    man = pd.DataFrame({"clump_id": ids, "row": row, "section": section, **{f"bkg_sig_{b_}": scatter[:, j].astype(np.float64) for j, b_ in enumerate(BANDS)},
                        **{f"field_lon_{b_}": tile_centre for b_ in BANDS}})
    man.to_csv(out / "cutout_manifest.csv", index=False, float_format="%.17g")
    # labels: binary / mean class only where there is a YSO
    binary = np.where(yso == 1, (rng.uniform(size=n) < 0.4).astype(float), np.nan)
    mean_cls = np.where(yso == 1, np.clip(1.0 + 0.5 * binary + rng.uniform(0, 0.5, n), 1.0, 2.0), np.nan)
    elig_p = rng.uniform(size=n) < 0.95
    elig_b = (yso == 1) & elig_p
    # shared-entity components: some neighbouring pairs inside a section share a cluster id
    cluster = ids.copy()
    for s_ in ("train", "validation"):
        idx = np.flatnonzero(section == s_)
        for k in range(0, len(idx) - 1, 6):
            cluster[idx[k + 1]] = cluster[idx[k]]
    for S, drop in (("B", set()), ("A", set(ids[rng.choice(np.flatnonzero(section != HELD), 15, replace=False)].tolist()))):
        for buf in (0, 1, 5):
            for part in ("train", "validation", HELD):
                m = section == part
                if part == "train":
                    m = m & (glon >= 17.0 + {0: 0.0, 1: 0.8, 5: 2.5}[buf])
                m = m & ~np.isin(ids, list(drop))
                d = out / "catalogue_inputs" / S
                d.mkdir(parents=True, exist_ok=True)
                sp = out / "splits" / S
                sp.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"clump_id": ids[m], "parent_order": row[m]}).to_csv(d / f"ids_{part}_buffer_{buf}arcmin.csv", index=False)
                cols = {"clump_id": ids[m],
                        "cell_D__has_detected_yso": yso[m], "cell_D__eligible_presence": elig_p[m],
                        "cell_D__binary_class": binary[m], "cell_D__eligible_binary_class": elig_b[m],
                        "cell_D__mean_class": mean_cls[m], "cell_D__eligible_mean_class_regression": elig_b[m]}
                pd.DataFrame(cols).to_csv(d / f"y_{part}_buffer_{buf}arcmin.csv", index=False)
                pd.DataFrame({"clump_id": ids[m], "spatial_section": part, "shared_entity_component_id": cluster[m]}).to_csv(sp / f"{part}_buffer_{buf}arcmin.csv", index=False)
    for S in ("A", "B"):
        for buf in (0, 1, 5):
            (out / "catalogue_inputs" / S / f"diagnostics_{HELD}_buffer_{buf}arcmin.csv").write_text("x")
    # poison the held-out files (so that reading them as CSV would fail loudly)
    for p in list((out / "catalogue_inputs").rglob(f"*{HELD}*")) + list((out / "splits").rglob(f"{HELD}_*")):
        p.write_text("DECOY: this file of the held-out section must never be opened\n\x00\x00")
    return {"out": out, "ids": ids, "section": section, "glon": glon, "glat": glat, "yso": yso, "bkg": bkg, "scatter": scatter,
            "raw": raw, "valid": valid, "ellipse": ellipse, "cluster": cluster, "n": n, "n_train": n_train, "n_val": n_val, "n_held": n_held,
            "held": HELD}
