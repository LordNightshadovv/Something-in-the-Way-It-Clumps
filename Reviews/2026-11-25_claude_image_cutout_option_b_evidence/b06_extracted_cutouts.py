"""Option-B check, step 6 (item 4, first half): the 151 extracted option-B cutouts.
 * every band: pixels recomputed with my own bilinear code from the map recorded in the header (FK5 frame, PACS conversion),
   NaN/mask agreement, no stored pixel filled (NaN exactly where my validity fails, no zeros/fills there), structure, checksums;
 * recorded map == my section-B choice; header cards NINVALID/NINVELL/NEDGE/NINTER/FILLFRAC/MAPRULE/INCL_A/INCL_B vs my table;
 * ELLIPSE and BKGMASK recomputed with my geometry; BKGVAL/BKGSIG/BKGNPIX/BKGNKEEP recomputed (1.4826*MAD 3-sigma clip, max 5 iterations);
 * group membership: 131 incomplete, 10 brightest-70, 10 brightest-250 recomputed from the v1 cutout maxima.
Writes check4_extracted_pixels.csv, check4_extracted_summary.json
Run: python -B -I b06_extracted_cutouts.py
"""
import json
import multiprocessing as mp
import os
import pickle
import sys

import numpy as np
import pandas as pd
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402
import xgeo as G  # noqa: E402

X.set_frame("fk5")
W_THR = 1.0 - 1e-6
BANDS = X.BANDS
M = pd.read_csv(X.EVID + "/b03_my_rule_table.csv").set_index("clump_id")
am = pd.read_csv(X.OPTB_OUT + "/affected_manifest.csv")
par = pd.read_csv(X.PARENTS).set_index("clump_id")
idx = X.build_map_index()
byname = {e["name"]: (b, e) for b in BANDS for e in idx[b]}
R = {}
rows = []
hdr_mismatch = []
maps = {}


def get_map(name):
    if name not in maps:
        b, e = byname[name]
        maps[name] = X.SrcMap(e, b)
        if len(maps) > 12:
            maps.pop(next(iter(maps)))
    return maps[name]


struct_ok = 0
ell_bad = []
bk_bad = []
bkg_rows = []
for cid in am.clump_id.astype(int):
    path = "%s/cutouts/clump_%05d.fits" % (X.OPTB_OUT, cid)
    l0, b0 = par.loc[cid, "pmw_glon_deg"], par.loc[cid, "pmw_glat_deg"]
    FA, FB, PA = par.loc[cid, ["FWHMA", "FWHMB", "PA"]]
    with fits.open(path, checksum=True) as hd:
        names = [h.name for h in hd]
        h0 = hd[0].header
        H = {n: hd[n].header.copy() for n in names if n != "PRIMARY"}
        D = {n: np.array(hd[n].data) for n in names if n != "PRIMARY"}
        chk_ok = all(hd[n].verify_checksum() == 1 and hd[n].verify_datasum() == 1 for n in names if n != "PRIMARY")
    ok_struct = names == ["PRIMARY"] + ["B%d" % b for b in BANDS] + ["M%d" % b for b in BANDS] + ["ELLIPSE", "BKGMASK"] \
        and all(D[n].shape == (50, 50) for n in D) and chk_ok
    struct_ok += int(ok_struct)
    # geometry masks
    Ut, Vt = G.U_T, G.V_T
    ins, _ = X.ellipse_inside(Ut, Vt, FA, FB, PA, 1.0)
    if (ins != D["ELLIPSE"].astype(bool)).any():
        ell_bad.append(cid)
    ii, un, vn = G.neighbours_for(cid, l0, b0)
    t15, _ = X.ellipse_inside(Ut, Vt, FA, FB, PA, 1.5)
    bk = ~(t15 | G.ellipse_mask_local(ii, un, vn, l0, b0, 1.5, True))
    if (bk != D["BKGMASK"].astype(bool)).any():
        bk_bad.append(cid)
    v = X.grid_eq_vectors(l0, b0).reshape(-1, 3)
    for b in BANDS:
        hb = H["B%d" % b]
        src = hb["SRCFILE"]
        sm = get_map(src)
        val, wv, px, py = sm.interp(v)
        den = sm.last_den
        valid = (wv >= W_THR).reshape(50, 50)
        val = val.reshape(50, 50)
        den = den.reshape(50, 50)
        B = D["B%d" % b].astype(float)
        Mk = D["M%d" % b].astype(bool)
        fin = np.isfinite(B)
        both = fin & valid
        r = dict(clump_id=cid, band=b, group=am.set_index("clump_id").loc[cid, "group"], src=src)
        r["n_valid_mine"] = int(valid.sum())
        r["n_finite_stored"] = int(fin.sum())
        r["nan_mismatch_px"] = int((fin != valid).sum())
        r["stored_finite_where_mine_invalid"] = int((fin & ~valid).sum())
        r["stored_nan_where_mine_valid"] = int((~fin & valid).sum())
        r["stored_zero_where_mine_invalid"] = int(((B == 0) & ~valid).sum())
        r["mask_vs_isfinite_mismatch"] = int((Mk != fin).sum())
        r["mask_vs_mine_mismatch"] = int((Mk != valid).sum())
        if both.any():
            d = np.abs(B[both] - val[both])
            r["max_rel_cancel_aware"] = float((d / den[both]).max())
            r["max_rel_strict"] = float((d / np.abs(val[both])).max())
            r["max_abs_err"] = float(d.max())
            r["n_px_cancel_gt_1e-5"] = int((d / den[both] > 1e-5).sum())
        # my chosen map vs recorded
        r["map_mine"] = M.loc[cid, "map_%d" % b]
        r["map_matches_mine"] = bool(r["map_mine"] == src)
        r["map_rule_mine"] = M.loc[cid, "map_rule_%d" % b]
        # header cards
        cards = {"MAPRULE": M.loc[cid, "map_rule_%d" % b], "NINVALID": int(M.loc[cid, "n_invalid_%d" % b]),
                 "NINVELL": int(M.loc[cid, "n_invalid_ellipse_%d" % b]), "NEDGE": int(M.loc[cid, "n_edge_%d" % b]),
                 "NINTER": int(M.loc[cid, "n_interior_%d" % b]), "NVALID": int(M.loc[cid, "n_valid_%d" % b])}
        for kk, vv in cards.items():
            if hb[kk] != vv:
                hdr_mismatch.append((cid, b, kk, hb[kk], vv))
        if abs(hb["FILLFRAC"] - float(M.loc[cid, "filled_frac_%d" % b])) > 1e-9:
            hdr_mismatch.append((cid, b, "FILLFRAC", hb["FILLFRAC"], float(M.loc[cid, "filled_frac_%d" % b])))
        # NaN count equals NINVALID
        r["nan_count_equals_NINVALID"] = int((~fin).sum()) == hb["NINVALID"]
        # background recomputation (valid pixels only), MAD-clip, 1.5x mask
        elig = bk & valid
        med, kept, sig, nit = X.clipped_median(val[elig], 3.0, 5, "mad")
        r["bkg_n_mine"] = int(elig.sum())
        r["bkg_n_hdr"] = int(hb["BKGNPIX"])
        r["bkg_kept_mine"] = kept
        r["bkg_kept_hdr"] = int(hb["BKGNKEEP"])
        r["bkg_val_relerr"] = float(abs(med - hb["BKGVAL"]) / max(abs(hb["BKGVAL"]), 1e-30))
        r["bkg_sig_relerr"] = float(abs(sig - hb["BKGSIG"]) / max(abs(hb["BKGSIG"]), 1e-30))
        rows.append(r)
    # primary header
    inA = bool(M.loc[cid, "strict_A"])
    inB = bool(M.loc[cid, "B_pass"])
    if h0["INCL_A"] != inA or h0["INCL_B"] != inB or h0["NOFILL"] is not True or h0["SECTPASS"] != bool(M.loc[cid, "section_support_pass"]) \
            or h0["REASONS"] != (M.loc[cid, "reason_B"] if not inB else "none") and h0["REASONS"] not in ("included", M.loc[cid, "reason_B"]):
        hdr_mismatch.append((cid, 0, "primary INCL_A/INCL_B/NOFILL/SECTPASS/REASONS", (h0["INCL_A"], h0["INCL_B"], h0["NOFILL"], h0["REASONS"]),
                             (inA, inB, M.loc[cid, "reason_B"])))
P = pd.DataFrame(rows)
P.to_csv(X.EVID + "/check4_extracted_pixels.csv", index=False)
R["n_files"] = int(len(am))
R["n_images"] = int(len(P))
R["structure_and_checksums_ok_files"] = int(struct_ok)
R["nan_mismatch_px_total"] = int(P.nan_mismatch_px.sum())
R["stored_finite_where_mine_invalid_total"] = int(P.stored_finite_where_mine_invalid.sum())
R["stored_nan_where_mine_valid_total"] = int(P.stored_nan_where_mine_valid.sum())
R["stored_zero_where_mine_invalid_total"] = int(P.stored_zero_where_mine_invalid.sum())
R["mask_vs_isfinite_mismatch_total"] = int(P.mask_vs_isfinite_mismatch.sum())
R["mask_vs_mine_mismatch_total"] = int(P.mask_vs_mine_mismatch.sum())
R["n_images_with_nan"] = int((P.n_finite_stored < 2500).sum())
R["total_nan_pixels"] = int((2500 - P.n_finite_stored).sum())
R["total_px_compared"] = int(P.n_valid_mine.sum())
R["max_rel_cancel_aware_overall"] = float(P.max_rel_cancel_aware.max())
R["per_band_max_rel_cancel_aware"] = {str(b): float(P[P.band == b].max_rel_cancel_aware.max()) for b in BANDS}
R["per_band_max_rel_strict"] = {str(b): float(P[P.band == b].max_rel_strict.max()) for b in BANDS}
R["per_band_n_px_strict_gt_1e-5"] = None
R["n_images_cancel_gt_1e-5"] = int((P["n_px_cancel_gt_1e-5"] > 0).sum())
R["max_abs_over_all"] = float(P.max_abs_err.max())
R["map_matches_my_choice_images"] = int(P.map_matches_mine.sum())
R["map_mismatch_rows"] = P[~P.map_matches_mine][["clump_id", "band", "src", "map_mine"]].to_dict("records")
R["nan_count_equals_NINVALID_images"] = int(P.nan_count_equals_NINVALID.sum())
R["header_card_mismatches"] = [str(x) for x in hdr_mismatch[:30]]
R["n_header_card_mismatches"] = len(hdr_mismatch)
R["ellipse_mismatch_clumps"] = ell_bad
R["bkgmask_mismatch_clumps"] = bk_bad
R["bkg_n_equal_images"] = int((P.bkg_n_mine == P.bkg_n_hdr).sum())
R["bkg_kept_equal_images"] = int((P.bkg_kept_mine == P.bkg_kept_hdr).sum())
R["bkg_val_max_relerr"] = float(P.bkg_val_relerr.max())
R["bkg_sig_max_relerr"] = float(P.bkg_sig_relerr.max())
R["group_counts"] = am.group.value_counts().to_dict()
# strict reading of inclusion flags per group
g = am.merge(M[["strict_A", "B_pass", "recovered_B", "strict_coverage", "B_coverage"]], left_on="clump_id", right_index=True, suffixes=("", "_mine"))
R["incomplete_group_included_B_mine"] = int(g[g.group == "affected_incomplete"].B_pass_mine.sum())
R["incomplete_group_excluded_B_mine"] = int((~g[g.group == "affected_incomplete"].B_pass_mine).sum())
R["bright_groups_all_strict_and_B_mine"] = bool(g[g.group != "affected_incomplete"].strict_A_mine.all() and g[g.group != "affected_incomplete"].B_pass_mine.all())
R["affected_manifest_flags_agree_with_mine"] = dict(
    strict_A=int((g.strict_A == g.strict_A_mine).sum()), B_pass=int((g.B_pass == g.B_pass_mine).sum()), n=int(len(g)))

# group membership: 131 incomplete (l<47, strict coverage False)
M47 = M[M.pmw_glon_deg < 47]
inc_mine = set(M47[~M47.strict_coverage].index.astype(int))
R["incomplete_set_equal_to_mine"] = set(am[am.group == "affected_incomplete"].clump_id.astype(int)) == inc_mine
R["incomplete_n_mine"] = len(inc_mine)
R["incomplete_in_pilot_mine"] = int(len(inc_mine & set(pd.read_csv(X.PILOT_OUT + "/pilot_selection.csv").clump_id)))

# bright complete groups from v1 cutout maxima
def read_v1(cid):
    with fits.open("%s/cutouts/clump_%05d.fits" % (X.V1OUT, cid), memmap=False) as f:
        b70 = np.array(f["B70"].data, float)
        b250 = np.array(f["B250"].data, float)
    return cid, float(np.nanmax(b70)), float(np.nanmax(b250))

ck = X.SCRATCH + "/v1_max70_250.pkl"
if os.path.exists(ck):
    v1m = pickle.load(open(ck, "rb"))
else:
    with mp.get_context("fork").Pool(8) as p:
        v1m = p.map(read_v1, [int(c) for c in M47.index], chunksize=64)
    pickle.dump(v1m, open(ck, "wb"))
V = pd.DataFrame(v1m, columns=["clump_id", "m70", "m250"]).set_index("clump_id")
pil = set(pd.read_csv(X.PILOT_OUT + "/pilot_selection.csv").clump_id)
pool = M47[(M47.in_zero_buffer_set) & (M47.strict_coverage) & (M47.section_support_pass)]
pool = pool[~pool.index.isin(pil)].join(V)
b70 = list(pool.sort_values("m70", ascending=False).head(10).index.astype(int))
pool2 = pool[~pool.index.isin(b70)]
b250 = list(pool2.sort_values("m250", ascending=False).head(10).index.astype(int))
R["bright70_mine"] = b70
R["bright250_mine"] = b250
R["bright70_equal_to_run"] = set(b70) == set(am[am.group == "bright70"].clump_id.astype(int))
R["bright250_equal_to_run"] = set(b250) == set(am[am.group == "bright250"].clump_id.astype(int))
R["bright70_values_vs_manifest_max_relerr"] = float(np.max(np.abs(V.loc[am[am.group == "bright70"].clump_id.astype(int), "m70"].values - am[am.group == "bright70"].v1_max70.values) / am[am.group == "bright70"].v1_max70.values))
R["bright_tie_margin"] = dict(
    b70_10th=float(pool.loc[b70[-1], "m70"]), b70_11th=float(pool.sort_values("m70", ascending=False).iloc[10].m70),
    b250_10th=float(pool2.loc[b250[-1], "m250"]), b250_11th=float(pool2.sort_values("m250", ascending=False).iloc[10].m250))
json.dump(R, open(X.EVID + "/check4_extracted_summary.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:7000])
