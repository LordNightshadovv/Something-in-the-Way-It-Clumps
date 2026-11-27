"""v2 check, step 6 (item 1c): for ALL 17,596 clumps, my own ellipse (G3 convention, FWHM/2 semi-axes, boundary inclusive) against ellipse.npy, and my
own BKGMASK (target 1.5x plus every other parent's 1.5x ellipse from all 17,596 parents; neighbour PA applied in the target-plane axes, local-frame variant reported) with the stored raw bands and validity:
clipped-median background (1.4826*MAD, 3 sigma, max 5 iterations), robust scatter and pixel counts against background.npy, background_scatter.npy
and the manifest.  3 workers, niced.   Run: python -B -I v06_geometry_background_all.py   Writes v06_geometry_background.json
"""
import json, multiprocessing as mp, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X
import xgeo as G

A = X.V2OUT + "/arrays/"
BANDS = X.BANDS
X.set_frame("fk5")
par = pd.read_csv(X.PARENTS)
man = pd.read_csv(X.V2OUT + "/cutout_manifest.csv", float_precision="round_trip")
BKN = np.column_stack([man["bkg_n_%d_1p5" % b].values for b in BANDS]); BKK = np.column_stack([man["bkg_kept_%d" % b].values for b in BANDS])


def work(rows):
    raw = np.load(A + "raw_bands.npy", mmap_mode="r"); valid = np.load(A + "valid.npy", mmap_mode="r"); ell = np.load(A + "ellipse.npy", mmap_mode="r")
    bg = np.load(A + "background.npy", mmap_mode="r"); sc = np.load(A + "background_scatter.npy", mmap_mode="r")
    o = dict(ell_bad=[], n_bad=[], kept_bad=[], val_err=[], sig_err=[], n=0, local_vs_naive=[], local_n_bad=[])
    for row in rows:
        c = int(par.clump_id.values[row]); l0, b0 = par.pmw_glon_deg.values[row], par.pmw_glat_deg.values[row]
        FA, FB, PA = par.FWHMA.values[row], par.FWHMB.values[row], par.PA.values[row]
        ins, _ = X.ellipse_inside(G.U_T, G.V_T, FA, FB, PA, 1.0)
        if not np.array_equal(ins, ell[row].astype(bool)):
            o["ell_bad"].append(c)
        ii, un, vn = G.neighbours_for(c, l0, b0)
        t15, _ = X.ellipse_inside(G.U_T, G.V_T, FA, FB, PA, 1.5)
        bk = ~(t15 | G.ellipse_mask_local(ii, un, vn, l0, b0, 1.5, False))      # neighbour PA applied in the target tangent-plane axes
        bkl = ~(t15 | G.ellipse_mask_local(ii, un, vn, l0, b0, 1.5, True))      # neighbour PA applied in its own local west/north axes
        if (bk != bkl).any():
            o["local_vs_naive"].append((c, int((bk != bkl).sum())))
            for i, b in enumerate(BANDS):
                okl = valid[row, i].astype(bool) & bkl
                if int(okl.sum()) != BKN[row, i]:
                    o["local_n_bad"].append((c, b))
        for i, b in enumerate(BANDS):
            v = np.asarray(raw[row, i], float); ok = valid[row, i].astype(bool) & bk
            med, kept, sig, _ = X.clipped_median(v[ok], 3.0, 5, "mad")
            if int(ok.sum()) != BKN[row, i]:
                o["n_bad"].append((c, b))
            if kept != BKK[row, i]:
                o["kept_bad"].append((c, b))
            o["val_err"].append(abs(med - float(bg[row, i])) / max(abs(float(bg[row, i])), 1e-30))
            o["sig_err"].append(abs(sig - float(sc[row, i])) / max(abs(float(sc[row, i])), 1e-30))
        o["n"] += 1
    return o


if __name__ == "__main__":
    t0 = time.time()
    rows = list(range(len(par)))
    chunks = [rows[i:i + 300] for i in range(0, len(rows), 300)]
    tot = dict(ell_bad=[], n_bad=[], kept_bad=[], val_err=[], sig_err=[], n=0, local_vs_naive=[], local_n_bad=[])
    with mp.get_context("fork").Pool(3) as p:
        for k, o in enumerate(p.imap_unordered(work, chunks)):
            for key in tot:
                tot[key] = tot[key] + o[key]
            if k % 10 == 0:
                print(k, "/", len(chunks), round(time.time() - t0), "s", flush=True)
    ve = np.array(tot["val_err"]); se = np.array(tot["sig_err"])
    R = dict(n_clumps=tot["n"], ellipse_mismatch_clumps=sorted(tot["ell_bad"])[:40], n_ellipse_mismatch=len(tot["ell_bad"]),
             bkg_count_mismatch=tot["n_bad"][:40], n_bkg_count_mismatch=len(tot["n_bad"]), bkg_kept_mismatch=tot["kept_bad"][:40], n_bkg_kept_mismatch=len(tot["kept_bad"]),
             n_band_estimates=int(ve.size), bkg_value_relerr_max=float(ve.max()), bkg_value_n_gt_1e5=int((ve > 1e-5).sum()), bkg_value_n_gt_1e4=int((ve > 1e-4).sum()),
             clumps_where_local_frame_and_plane_frame_neighbour_masks_differ=sorted(tot["local_vs_naive"]),
             n_local_frame_band_count_mismatches=len(tot["local_n_bad"]),
             bkg_scatter_relerr_max=float(se.max()), bkg_scatter_n_gt_1e5=int((se > 1e-5).sum()), elapsed_s=round(time.time() - t0))
    json.dump(R, open(X.EVID + "/v06_geometry_background.json", "w"), indent=1)
    print(json.dumps(R, indent=1))
