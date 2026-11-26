"""Step 2: for each of the 100 pilot clumps and every raw map (all 26 fields x 5 bands) compute,
with my own bilinear code, the interpolated value, the valid-weight and the footprint position on
the source map, under three realisations of the Galactic frame (own Hipparcos matrix; astropy
Galactic->ICRS; astropy Galactic->FK5).  Results pickled in the scratch directory.

Run: PYTHONDONTWRITEBYTECODE=1 python -I s02_collect_pilot_interp.py
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

FRAMES = ["hip", "icrs", "fk5"]

if __name__ == "__main__":
    t0 = time.time()
    man = pd.read_csv(X.PILOT_OUT + "/pilot_manifest.csv")
    par = pd.read_csv(X.PARENTS).set_index("clump_id")
    cids = man.clump_id.tolist()
    vecs = {}
    for fr in FRAMES:
        X.set_frame(fr)
        vecs[fr] = {c: X.grid_eq_vectors(par.loc[c, "pmw_glon_deg"], par.loc[c, "pmw_glat_deg"]
                                         ).reshape(-1, 3) for c in cids}
    idx = X.build_map_index()
    res = {}
    for band in X.BANDS:
        for e in idx[band]:
            sm = X.SrcMap(e, band)
            for c in cids:
                for fr in FRAMES:
                    val, wv, px, py = sm.interp(vecs[fr][c])
                    inb = np.isfinite(px) & (px >= 0) & (px <= sm.W - 1) & (py >= 0) & (py <= sm.H - 1)
                    if not inb.any():
                        continue
                    rec = dict(val=val, wv=wv, n_inb=int(inb.sum()), den=sm.last_den)
                    if fr == "icrs":
                        # distance (source px) from each footprint position to nearest invalid
                        # source pixel or the array edge
                        x0 = int(np.floor(np.nanmin(px[inb]))) - 100
                        x1 = int(np.ceil(np.nanmax(px[inb]))) + 101
                        y0 = int(np.floor(np.nanmin(py[inb]))) - 100
                        y1 = int(np.ceil(np.nanmax(py[inb]))) + 101
                        patch = np.zeros((y1 - y0, x1 - x0), bool)
                        sx0, sx1 = max(x0, 0), min(x1, sm.W)
                        sy0, sy1 = max(y0, 0), min(y1, sm.H)
                        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = sm.valid[sy0:sy1, sx0:sx1]
                        edt = ndimage.distance_transform_edt(patch)
                        ix = np.clip(np.rint(px - x0).astype(int), 0, x1 - x0 - 1)
                        iy = np.clip(np.rint(py - y0).astype(int), 0, y1 - y0 - 1)
                        d = np.where(inb, edt[iy, ix], np.nan)
                        rec["edge_dist_px_min"] = float(np.nanmin(d))
                        rec["px"] = px
                        rec["py"] = py
                    res[(fr, c, band, e["name"])] = rec
        print("band", band, "done", round(time.time() - t0), "s", flush=True)
    with open(X.SCRATCH + "/pilot_interp.pkl", "wb") as f:
        pickle.dump(res, f, protocol=4)
    print("records", len(res), "elapsed", round(time.time() - t0), "s")
