"""v2 check, step 4 (item 1b): every one of the 17,596 FITS cutouts against outputs/arrays/ (raw bands, validity, ellipse, background value
and scatter), plus header map names against MY section-B choice.  3 workers, niced.   Run: python -B -I v04_fits_vs_arrays.py
Writes v04_fits_vs_arrays.json, v04_fits_header_maps.csv
"""
import json, multiprocessing as mp, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X

A = X.V2OUT + "/arrays/"
BANDS = X.BANDS


def work(rows):
    from astropy.io import fits
    raw = np.load(A + "raw_bands.npy", mmap_mode="r"); valid = np.load(A + "valid.npy", mmap_mode="r"); ell = np.load(A + "ellipse.npy", mmap_mode="r")
    bg = np.load(A + "background.npy", mmap_mode="r"); sc = np.load(A + "background_scatter.npy", mmap_mode="r")
    o = dict(n=0, raw_bad=[], mask_bad=[], valid_vs_finite_bad=[], ell_bad=[], bkgval_bad=[], bkgsig_bad=[], zero_at_invalid=0, shape_bad=[], hdr_bad=[], maps={}, nan_total=0, nan_by_hdu_missing=0)
    for row, cid in rows:
        with fits.open("%s/cutouts/clump_%05d.fits" % (X.V2OUT, cid), memmap=False) as f:
            names = [h.name for h in f]
            if names != ["PRIMARY"] + ["B%d" % b for b in BANDS] + ["M%d" % b for b in BANDS] + ["ELLIPSE", "BKGMASK"]:
                o["shape_bad"].append(cid); continue
            if f[0].header["CLUMPID"] != cid:
                o["hdr_bad"].append(cid)
            for i, b in enumerate(BANDS):
                B = np.asarray(f["B%d" % b].data).astype("<f4"); M = np.asarray(f["M%d" % b].data)
                hb = f["B%d" % b].header
                if B.shape != (50, 50) or M.shape != (50, 50):
                    o["shape_bad"].append(cid)
                if not np.array_equal(B.view(np.uint32), np.asarray(raw[row, i]).view(np.uint32)):
                    o["raw_bad"].append((cid, b))
                if not np.array_equal(M, valid[row, i]):
                    o["mask_bad"].append((cid, b))
                if not np.array_equal(np.isfinite(B), M.astype(bool)):
                    o["valid_vs_finite_bad"].append((cid, b))
                o["zero_at_invalid"] += int(((B == 0) & (M == 0)).sum()); o["nan_total"] += int((~np.isfinite(B)).sum())
                if np.float32(hb["BKGVAL"]) != bg[row, i]:
                    o["bkgval_bad"].append((cid, b))
                if np.float32(hb["BKGSIG"]) != sc[row, i]:
                    o["bkgsig_bad"].append((cid, b))
                o["maps"][(cid, b)] = hb["SRCFILE"]
            if not np.array_equal(np.asarray(f["ELLIPSE"].data), ell[row]):
                o["ell_bad"].append(cid)
        o["n"] += 1
    return o


if __name__ == "__main__":
    t0 = time.time()
    idx = pd.read_csv(A + "index.csv", usecols=["clump_id", "row"], float_precision="round_trip")
    assert (idx.row.values == np.arange(len(idx))).all() and (np.diff(idx.clump_id.values) > 0).all()
    rows = list(zip(idx.row.tolist(), idx.clump_id.tolist()))
    chunks = [rows[i:i + 200] for i in range(0, len(rows), 200)]
    tot = dict(n=0, raw_bad=[], mask_bad=[], valid_vs_finite_bad=[], ell_bad=[], bkgval_bad=[], bkgsig_bad=[], zero_at_invalid=0, shape_bad=[], hdr_bad=[], nan_total=0)
    maps = {}
    with mp.get_context("fork").Pool(3) as p:
        for k, o in enumerate(p.imap_unordered(work, chunks)):
            for key in tot:
                tot[key] = tot[key] + o[key]
            maps.update(o["maps"])
            if k % 10 == 0:
                print(k, "/", len(chunks), round(time.time() - t0), "s", flush=True)
    M = pd.read_csv(X.EVID + "/v03_my_rule_table.csv").set_index("clump_id")
    rec = [(c, b, m, M.loc[c, "map_%d" % b]) for (c, b), m in maps.items()]
    D = pd.DataFrame(rec, columns=["clump_id", "band", "header_map", "my_map"]).sort_values(["clump_id", "band"])
    D["match"] = D.header_map == D.my_map
    D.to_csv(X.EVID + "/v04_fits_header_maps.csv", index=False)
    R = dict(n_files=tot["n"], n_band_images=int(len(D)), raw_bad=len(tot["raw_bad"]), mask_bad=len(tot["mask_bad"]), valid_vs_finite_bad=len(tot["valid_vs_finite_bad"]),
             ellipse_bad=len(tot["ell_bad"]), bkgval_bad=len(tot["bkgval_bad"]), bkgsig_bad=len(tot["bkgsig_bad"]), structure_bad=len(tot["shape_bad"]),
             clumpid_bad=len(tot["hdr_bad"]), zero_at_invalid_pixels=tot["zero_at_invalid"], nan_pixels_total=tot["nan_total"],
             header_map_matches_my_choice=int(D.match.sum()), header_map_mismatches=D[~D.match].head(40).to_dict("records"),
             examples=dict(raw=tot["raw_bad"][:10], mask=tot["mask_bad"][:10], ell=tot["ell_bad"][:10], bkgval=tot["bkgval_bad"][:10], bkgsig=tot["bkgsig_bad"][:10]),
             elapsed_s=round(time.time() - t0))
    json.dump(R, open(X.EVID + "/v04_fits_vs_arrays.json", "w"), indent=1, default=str)
    print(json.dumps(R, indent=1, default=str))
