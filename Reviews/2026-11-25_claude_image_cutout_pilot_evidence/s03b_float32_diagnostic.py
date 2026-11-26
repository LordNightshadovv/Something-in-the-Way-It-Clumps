"""Step 3b: why do 15 pixels in 11 images exceed 1e-5 under the strict per-pixel relative error?

Hypothesis: the stored cutouts were built from float32 source arrays (or float32 arithmetic).  Test:
repeat my interpolation with the source map cast to float32 after the unit conversion (E1), and with
float32 arithmetic throughout (E2), and compare both against the stored pixels.
Writes float32_diagnostic.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

X.set_frame("fk5")
A = pd.read_csv(X.EVID + "/checkA_pixel_values.csv")
bad = A[A["n_px_rel_strict_gt_1e-5"] > 0][["clump_id", "band", "src_file"]]
par = pd.read_csv(X.PARENTS).set_index("clump_id")
idx = X.build_map_index()
out = []
for _, r in bad.iterrows():
    e = [m for m in idx[int(r.band)] if m["name"] == r.src_file][0]
    sm = X.SrcMap(e, int(r.band))
    l0, b0 = par.loc[r.clump_id, "pmw_glon_deg"], par.loc[r.clump_id, "pmw_glat_deg"]
    v = X.grid_eq_vectors(l0, b0).reshape(-1, 3)
    val64, wv, px, py = sm.interp(v)
    # E1: source cast to float32 after unit conversion, interpolation in float64
    sm.img = sm.img.astype(np.float32).astype(np.float64)
    val_e1, _, _, _ = sm.interp(v)
    # E2: float32 arithmetic
    px = px.reshape(-1)
    py = py.reshape(-1)
    x0 = np.floor(px).astype(int)
    y0 = np.floor(py).astype(int)
    tx = (px - x0).astype(np.float32)
    ty = (py - y0).astype(np.float32)
    im32 = sm.img.astype(np.float32)
    v00 = im32[y0, x0]
    v10 = im32[y0, x0 + 1]
    v01 = im32[y0 + 1, x0]
    v11 = im32[y0 + 1, x0 + 1]
    one = np.float32(1)
    val_e2 = (v00 * (one - tx) * (one - ty) + v10 * tx * (one - ty) + v01 * (one - tx) * ty + v11 * tx * ty)
    with fits.open(X.PILOT_OUT + "/cutouts/clump_%05d.fits" % r.clump_id) as f:
        B = np.array(f["B%d" % r.band].data, float).ravel()
    ok = np.isfinite(B)
    d64 = np.abs(B - val64)[ok]
    d1 = np.abs(B - val_e1)[ok]
    d2 = np.abs(B - val_e2.astype(float))[ok]
    den = np.abs(val64[ok])
    out.append(dict(clump_id=int(r.clump_id), band=int(r.band),
                    max_abs_err_float64=float(d64.max()), max_abs_err_E1_f32_source=float(d1.max()),
                    max_abs_err_E2_f32_arith=float(d2.max()),
                    max_strict_rel_float64=float((d64 / den).max()), max_strict_rel_E1=float((d1 / np.abs(val_e1[ok])).max()),
                    max_strict_rel_E2=float((d2 / np.abs(val_e2.astype(float)[ok])).max()),
                    frac_bitexact_E1=float(np.mean(B[ok] == val_e1[ok].astype(np.float32).astype(float))),
                    frac_bitexact_E2=float(np.mean(B[ok] == val_e2[ok].astype(float)))))
    print(out[-1], flush=True)
json.dump(out, open(X.EVID + "/float32_diagnostic.json", "w"), indent=1)
