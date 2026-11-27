"""v2 check, step 2 (restartable per band): for ALL 17,596 parents and EVERY raw map whose array contains at
least one grid-pixel centre, compute with my own bilinear/stencil code:
 n_inb (grid pixels inside the array), n_valid (weight >= 1-1e-6), n_invalid_ellipse (invalid grid pixels whose
 centre is inside the FWHM ellipse, boundary inclusive 1e-12), and edge counts for the invalid grid pixels:
   edge8  : invalid pixel is outside the array, or a stencil corner with weight > 2.5e-7 is in an 8-connected exterior component
   edge4  : same with 4-connected exterior components
   edge_w0: any stencil corner with weight > 0 in an 8-connected exterior component (stricter reading)
   edge8_in_ellipse: edge8 pixels inside the ellipse
plus the union of valid pixels over the window candidates (|nominal lon - l| <= 4 deg).
Outputs: v02_candidates.csv.gz and v02_union.csv (evidence dir); per-band checkpoints in scratch.
Run: python -B -I v02_candidate_table.py  (4 workers)
"""
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

W_THR = 1.0 - 1e-6
STENCIL_THR = 2.5e-7
VECS = None
VCEN = None
ELL = None
IDX = None


def load_ext(name, conn, H, W):
    p = X.CACHE + "/" + name.replace(".fits", "") + "_ext%d.npy" % conn
    return np.unpackbits(np.load(p), axis=None)[:H * W].reshape(H, W).astype(bool)


def worker(task):
    band, ei = task
    e = IDX[band][ei]
    sm = X.SrcMap(e, band, need_img=False)
    ext8 = load_ext(e["name"], 8, sm.H, sm.W)
    ext4 = load_ext(e["name"], 4, sm.H, sm.W)
    px, py = sm.vec_to_pix0(VCEN)
    mar = 80
    cand = np.where(np.isfinite(px) & (px > -mar) & (px < sm.W + mar) & (py > -mar) & (py < sm.H + mar))[0]
    rows = []
    valids = []
    for s in range(0, cand.size, 300):
        ci = cand[s:s + 300]
        v = VECS[ci].reshape(-1, 3)
        ppx, ppy = sm.vec_to_pix0(v)
        inb = np.isfinite(ppx) & (ppx >= 0) & (ppx <= sm.W - 1) & (ppy >= 0) & (ppy <= sm.H - 1)
        pxs = np.where(inb, ppx, 0.0)
        pys = np.where(inb, ppy, 0.0)
        x0 = np.floor(pxs).astype(np.int64)
        y0 = np.floor(pys).astype(np.int64)
        tx = pxs - x0
        ty = pys - y0
        x1 = np.minimum(x0 + 1, sm.W - 1)
        y1 = np.minimum(y0 + 1, sm.H - 1)
        corners = [((1 - tx) * (1 - ty), y0, x0), (tx * (1 - ty), y0, x1), ((1 - tx) * ty, y1, x0), (tx * ty, y1, x1)]
        wv = np.zeros_like(tx)
        e8 = np.zeros(tx.shape, bool)
        e4 = np.zeros(tx.shape, bool)
        e8w0 = np.zeros(tx.shape, bool)
        for w, yy, xx in corners:
            vv = sm.valid[yy, xx]
            wv += np.where(inb & vv, w, 0.0)
            e8 |= inb & (w > STENCIL_THR) & ext8[yy, xx]
            e4 |= inb & (w > STENCIL_THR) & ext4[yy, xx]
            e8w0 |= inb & (w > 0) & ext8[yy, xx]
        invalid = wv < W_THR
        n = ci.size
        shp = (n, 2500)
        invalid = invalid.reshape(shp)
        inb2 = inb.reshape(shp)
        e8 = (invalid & (e8.reshape(shp) | ~inb2))
        e4 = (invalid & (e4.reshape(shp) | ~inb2))
        e8w0 = (invalid & (e8w0.reshape(shp) | ~inb2))
        ell = ELL[ci]
        ninb = inb2.sum(1)
        keep = ninb > 0
        for k in np.where(keep)[0]:
            rows.append((int(ci[k]), band, e["name"], e["lon"], int(ninb[k]), int((~invalid[k]).sum()),
                         int((invalid[k] & ell[k]).sum()), int(e8[k].sum()), int(e4[k].sum()), int(e8w0[k].sum()),
                         int((e8[k] & ell[k]).sum())))
            if (~invalid[k]).any():
                valids.append((int(ci[k]), np.packbits(~invalid[k])))
    return band, e["name"], e["lon"], rows, valids


if __name__ == "__main__":
    t0 = time.time()
    X.set_frame("fk5")
    par = pd.read_csv(X.PARENTS)
    N = len(par)
    l = par.pmw_glon_deg.values
    b = par.pmw_glat_deg.values
    VCEN = X.gal2eq_vec(X.lb2vec(l, b))
    VECS = np.empty((N, 2500, 3))
    ELL = np.empty((N, 2500), bool)
    XI, ETA = X.target_grid_tangent()
    U_T, V_T = X.target_uv_arcsec()
    for i in range(N):
        VECS[i] = X.gal2eq_vec(X.tangent_to_vec(XI, ETA, l[i], b[i])).reshape(-1, 3)
        _, rad = X.ellipse_inside(U_T, V_T, par.FWHMA.values[i], par.FWHMB.values[i], par.PA.values[i], 1.0)
        ELL[i] = (rad ** 2 <= 1.0 + 1e-12).ravel()
    IDX = X.build_map_index()
    allrows = []
    union = {}
    for bd in X.BANDS:
        ck = X.SCRATCH + "/v02_band%d.pkl" % bd
        if os.path.exists(ck):
            rows, uni = pickle.load(open(ck, "rb"))
        else:
            tasks = [(bd, i) for i in range(len(IDX[bd]))]
            rows = []
            uni = np.zeros((N, 2500), bool)
            with mp.get_context("fork").Pool(4) as p:
                for band, nm, lon, r, vals in p.imap_unordered(worker, tasks):
                    rows += r
                    if abs(0) == 0:
                        for c, pk in vals:
                            if abs(l[c] - lon) <= 4.0:
                                uni[c] |= np.unpackbits(pk)[:2500].astype(bool)
            pickle.dump((rows, uni), open(ck + ".tmp", "wb"), protocol=4)
            os.replace(ck + ".tmp", ck)
        allrows += rows
        union[bd] = uni
        print("band", bd, "rows", len(rows), round(time.time() - t0), "s", flush=True)
    C = pd.DataFrame(allrows, columns=["parent_idx", "band", "map", "lon", "n_inb", "n_valid", "n_invalid_ellipse",
                                       "n_edge8", "n_edge4", "n_edge_w0", "n_edge8_in_ellipse"])
    C["clump_id"] = par.clump_id.values[C.parent_idx.values]
    C["dlon"] = np.abs(l[C.parent_idx.values] - C.lon.values)
    C["in_window"] = C.dlon <= 4.0
    C.drop(columns=["parent_idx"]).to_csv(X.EVID + "/v02_candidates.csv.gz", index=False)
    U = pd.DataFrame({"clump_id": par.clump_id.values})
    for bd in X.BANDS:
        U["n_missing_union_%d" % bd] = (~union[bd]).sum(1)
    U.to_csv(X.EVID + "/v02_union.csv", index=False)
    print("candidate rows", len(C), "elapsed", round(time.time() - t0), "s")
