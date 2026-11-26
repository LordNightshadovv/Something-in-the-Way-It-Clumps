"""Step 3c: extra evidence for checks A/C.
 1. NaN justification: every stored-NaN pixel has >=1 bilinear neighbour (weight>0) that is invalid in
    the raw map (SPIRE: NaN with coverage 0; PACS: finite 0.0 with coverage 0), or lies off the array.
 2. Edge proximity of the 500 clump-band footprints to the raw array border (and to invalid pixels).
 3. Sensitivity of the background estimate to the clipping sigma convention (std vs 1.4826*MAD).
Writes checkA_nan_justification.json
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
man = pd.read_csv(X.PILOT_OUT + "/pilot_manifest.csv")
par = pd.read_csv(X.PARENTS).set_index("clump_id")
idx = X.build_map_index()
byname = {e["name"]: (b, e) for b in X.BANDS for e in idx[b]}
inv = json.load(open(X.EVID + "/map_inventory.json"))
OUT = {}
OUT["raw_map_facts"] = inv["summary"]
OUT["pacs_total_nan_pixels_in_raw_maps"] = int(sum(m["n_nan"] for m in inv["maps"] if m["band"] in (70, 160)))
OUT["spire_nan_equals_zero_coverage_everywhere"] = bool(all(m["n_nan"] == m["n_cov_zero"] and m["n_nan_and_covpos"] == 0
                                                            and m["n_finite_and_cov0"] == 0 for m in inv["maps"] if m["band"] >= 250))
tot_nan = 0
n_unjust = 0
causes = dict(neighbour_nan_spire=0, neighbour_zero_cov_pacs_value0=0, neighbour_zero_cov_pacs_nonzero_value=0, off_array=0)
rows = []
border_min = []
for _, r in man.iterrows():
    cid = int(r.clump_id)
    l0, b0 = par.loc[cid, "pmw_glon_deg"], par.loc[cid, "pmw_glat_deg"]
    v = X.grid_eq_vectors(l0, b0).reshape(-1, 3)
    B = None
    for b in X.BANDS:
        src = r["src_file_%d" % b]
        bb, e = byname[src]
        sm = X.SrcMap(e, b, need_img=False)
        _, wv, px, py = sm.interp(v, with_value=False)
        inb = np.isfinite(px) & (px >= 0) & (px <= sm.W - 1) & (py >= 0) & (py <= sm.H - 1)
        border_min.append(dict(clump_id=cid, band=b, border_dist_px=float(min(np.nanmin(px), np.nanmin(sm.W - 1 - px),
                                                                              np.nanmin(py), np.nanmin(sm.H - 1 - py)))))
        with fits.open("%s/cutouts/clump_%05d.fits" % (X.PILOT_OUT, cid)) as f:
            Bst = np.array(f["B%d" % b].data, float).ravel()
        nan_idx = np.where(~np.isfinite(Bst))[0]
        if nan_idx.size == 0:
            continue
        with fits.open(e["ds9"], memmap=True) as f:
            raw = f[0].data
            for k in nan_idx:
                tot_nan += 1
                if not inb[k]:
                    causes["off_array"] += 1
                    continue
                x0, y0 = int(np.floor(px[k])), int(np.floor(py[k]))
                tx, ty = px[k] - x0, py[k] - y0
                found = False
                for dx, dy, w in ((0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)), (0, 1, (1 - tx) * ty), (1, 1, tx * ty)):
                    xx, yy = min(x0 + dx, sm.W - 1), min(y0 + dy, sm.H - 1)
                    if w > 0 and not sm.valid[yy, xx]:
                        found = True
                        val = raw[yy, xx]
                        if b >= 250:
                            assert not np.isfinite(val)
                            causes["neighbour_nan_spire"] += 1
                        elif val == 0:
                            causes["neighbour_zero_cov_pacs_value0"] += 1
                        else:
                            causes["neighbour_zero_cov_pacs_nonzero_value"] += 1
                        break
                if not found:
                    n_unjust += 1
OUT["stored_nan_pixels_total_in_100_cutouts"] = tot_nan
OUT["stored_nan_pixels_without_invalid_bilinear_neighbour"] = n_unjust
OUT["first_invalid_neighbour_cause_counts"] = causes
bm = pd.DataFrame(border_min)
OUT["array_border_distance_px_of_footprint_min"] = {"min": float(bm.border_dist_px.min()), "p5": float(bm.border_dist_px.quantile(.05)),
                                                    "median": float(bm.border_dist_px.median())}
OUT["n_clump_band_footprints_within_100_src_px_of_array_border"] = int((bm.border_dist_px < 100).sum())
OUT["n_clump_band_footprints_within_30_src_px_of_array_border"] = int((bm.border_dist_px < 30).sum())
OUT["n_clump_band_footprints_within_100_src_px_of_array_border_by_band"] = bm[bm.border_dist_px < 100].band.value_counts().to_dict()
OUT["clump_bands_within_30px_of_array_border"] = bm[bm.border_dist_px < 30][["clump_id", "band", "border_dist_px"]].to_dict("records")
# clipping convention effect
C = pd.read_csv(X.EVID + "/checkC_background.csv")
d = np.abs(C["1p5_std_val"] - C["1p5_mad_val"]) / C["1p5_mad_sig"]
OUT["std_vs_mad_clip_abs_diff_in_sigma"] = {"median": float(d.median()), "p95": float(d.quantile(.95)), "max": float(d.max()),
                                            "n_rows_gt_0p1sigma": int((d > 0.1).sum()), "n_rows": int(len(d))}
json.dump(OUT, open(X.EVID + "/checkA_nan_justification.json", "w"), indent=1)
print(json.dumps(OUT, indent=1))
