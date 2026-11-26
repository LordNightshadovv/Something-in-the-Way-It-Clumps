"""Step 5b: how many accepted parents have a 50x50 footprint near the raw-array border of the map that
would be used (longitude-nearest complete map), and are any of those in the pilot sample?
Writes checkF_edge_exposure.json
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

W_THR = 1.0 - 1e-6
VECS = None
VCEN = None
IDX = None


def worker(task):
    band, ei = task
    e = IDX[band][ei]
    sm = X.SrcMap(e, band, need_img=False)
    px, py = sm.vec_to_pix0(VCEN)
    mar = 80
    cand = np.where(np.isfinite(px) & (px > -mar) & (px < sm.W + mar) & (py > -mar) & (py < sm.H + mar))[0]
    out = []
    for s in range(0, cand.size, 400):
        ci = cand[s:s + 400]
        _, wv, ppx, ppy = sm.interp(VECS[ci].reshape(-1, 3), with_value=False)
        ok = (wv >= W_THR).reshape(ci.size, 2500)
        ppx = ppx.reshape(ci.size, 2500)
        ppy = ppy.reshape(ci.size, 2500)
        bd = np.minimum.reduce([np.nanmin(ppx, 1), np.nanmin(sm.W - 1 - ppx, 1), np.nanmin(ppy, 1), np.nanmin(sm.H - 1 - ppy, 1)])
        for k, c in enumerate(ci):
            if ok[k].all():
                out.append((int(c), float(bd[k])))
    return band, e["lon"], out


if __name__ == "__main__":
    X.set_frame("fk5")
    par = pd.read_csv(X.PARENTS)
    N = len(par)
    l = par.pmw_glon_deg.values
    b = par.pmw_glat_deg.values
    VCEN = X.gal2eq_vec(X.lb2vec(l, b))
    VECS = np.empty((N, 2500, 3))
    XI, ETA = X.target_grid_tangent()
    for i in range(N):
        VECS[i] = X.gal2eq_vec(X.tangent_to_vec(XI, ETA, l[i], b[i])).reshape(-1, 3)
    IDX = X.build_map_index()
    tasks = [(bd, i) for bd in X.BANDS for i in range(len(IDX[bd]))]
    best = {bd: {} for bd in X.BANDS}  # band -> parent -> (dist_lon, border_dist)
    with mp.get_context("fork").Pool(8) as p:
        for bd, lon, out in p.imap_unordered(worker, tasks):
            for c, d in out:
                dl = abs(l[c] - lon)
                if c not in best[bd] or dl < best[bd][c][0]:
                    best[bd][c] = (dl, d)
    sel = pd.read_csv(X.PILOT_OUT + "/pilot_selection.csv")
    ids = par.clump_id.values
    res = {}
    for bd in X.BANDS:
        arr = np.full(N, np.nan)
        for c, (dl, d) in best[bd].items():
            arr[c] = d
        near30 = np.nan_to_num(arr, nan=1e9) < 30
        near100 = np.nan_to_num(arr, nan=1e9) < 100
        insel = np.isin(ids, sel.clump_id.values)
        res[bd] = dict(n_complete_parents=int(np.isfinite(arr).sum()), within_30_px=int(near30.sum()), within_100_px=int(near100.sum()),
                       within_30_px_in_pilot=int((near30 & insel).sum()), within_100_px_in_pilot=int((near100 & insel).sum()),
                       min_border_dist_all=float(np.nanmin(arr)), min_border_dist_pilot=float(np.nanmin(arr[insel])))
    json.dump(res, open(X.EVID + "/checkF_edge_exposure.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
