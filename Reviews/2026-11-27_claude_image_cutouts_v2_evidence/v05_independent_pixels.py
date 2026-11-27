"""v2 check, step 5 (item 1a): independent recomputation of pixels for 300 random clumps (seed 20261128; all sections including test)
plus EVERY clump with a filled band under B or a partial band (all 138 strict-incomplete parents).  Own bilinear code (FK5 Galactic frame, PACS
conversion from the WCS determinant), validity = finite & coverage>0, map = my section-B choice (v03 table).  Compared with the FITS:
values (cancellation-aware and strict relative error), NaN/mask agreement, recorded map, ELLIPSE, BKGMASK (my neighbour geometry), background
value / scatter / counts (1.4826*MAD 3-sigma clip), header cards, A/B/C flags, checksums.  Serial, niced.
Only errors and counts are computed; no brightness or label statistic of any clump (test included) is formed.
Run: python -B -I v05_independent_pixels.py     Writes v05_pixels.csv, v05_summary.json
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from astropy.io import fits
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X
import xgeo as G

X.set_frame("fk5")
W_THR = 1 - 1e-6
BANDS = X.BANDS
M = pd.read_csv(X.EVID + "/v03_my_rule_table.csv").set_index("clump_id")
par = pd.read_csv(X.PARENTS).set_index("clump_id")
rng = np.random.default_rng(20261128)
allids = par.index.values
rand300 = sorted(rng.choice(allids, 300, replace=False).tolist())
inc = [int(c) for c in M[~M.strict_coverage].index]
filledB = [int(c) for c in M[M.B_pass & ~M.strict_coverage].index]
sample = sorted(set(rand300) | set(inc))
sec = M.loc[sample, "section"].value_counts().to_dict()
idx = X.build_map_index()
byname = {e["name"]: (b, e) for b in BANDS for e in idx[b]}
t0 = time.time()
# group (clump, band) by my chosen map
grp = {}
for c in sample:
    for b in BANDS:
        grp.setdefault(M.loc[c, "map_%d" % b], []).append((c, b))
vec = {c: X.grid_eq_vectors(par.loc[c, "pmw_glon_deg"], par.loc[c, "pmw_glat_deg"]).reshape(-1, 3) for c in sample}
fitsd = {}
chk_bad = []
hdr_bad = []
rows = []
geo = {}
for c in sample:
    with fits.open("%s/cutouts/clump_%05d.fits" % (X.V2OUT, c), checksum=True) as f:
        ok = all(f[n].verify_checksum() == 1 and f[n].verify_datasum() == 1 for n in [h.name for h in f] if n != "PRIMARY")
        if not ok:
            chk_bad.append(c)
        fitsd[c] = dict(h0=f[0].header.copy(), B={b: np.array(f["B%d" % b].data).astype("<f4") for b in BANDS}, M={b: np.array(f["M%d" % b].data) for b in BANDS},
                        H={b: f["B%d" % b].header.copy() for b in BANDS}, ELL=np.array(f["ELLIPSE"].data), BK=np.array(f["BKGMASK"].data))
    l0, b0 = par.loc[c, "pmw_glon_deg"], par.loc[c, "pmw_glat_deg"]
    FA, FB, PA = par.loc[c, ["FWHMA", "FWHMB", "PA"]]
    ins, _ = X.ellipse_inside(G.U_T, G.V_T, FA, FB, PA, 1.0)
    ii, un, vn = G.neighbours_for(c, l0, b0)
    t15, _ = X.ellipse_inside(G.U_T, G.V_T, FA, FB, PA, 1.5)
    geo[c] = dict(ell=ins, bk=~(t15 | G.ellipse_mask_local(ii, un, vn, l0, b0, 1.5, True)))
res = {}
for name, pairs in grp.items():
    b0_, e = byname[name]
    sm = X.SrcMap(e, b0_)
    for c, b in pairs:
        val, wv, px, py = sm.interp(vec[c])
        res[(c, b)] = (val.reshape(50, 50), wv.reshape(50, 50), sm.last_den.reshape(50, 50), sm.conv)
print("interpolated", len(res), "band images", round(time.time() - t0), "s", flush=True)
ell_bad, bk_bad, card_bad, flag_bad = [], [], [], []
for c in sample:
    fd = fitsd[c]
    if (geo[c]["ell"] != fd["ELL"].astype(bool)).any():
        ell_bad.append(c)
    if (geo[c]["bk"] != fd["BK"].astype(bool)).any():
        bk_bad.append(c)
    h0 = fd["h0"]
    exp = dict(INCL_A=bool(M.loc[c, "strict_A"]), INCL_B=bool(M.loc[c, "B_pass"]), INCL_C=bool(M.loc[c, "C_pass_fillable"]), SECTPASS=bool(M.loc[c, "section_support_pass"]))
    for k, v in exp.items():
        if h0.get(k) != v:
            flag_bad.append((c, k, h0.get(k), v))
    smp = "A" if M.loc[c, "strict_A"] else ("B" if M.loc[c, "B_pass"] else ("C" if M.loc[c, "C_pass_fillable"] else "none"))
    if h0.get("SAMPLE") != smp:
        flag_bad.append((c, "SAMPLE", h0.get("SAMPLE"), smp))
    for b in BANDS:
        val, wv, den, conv = res[(c, b)]
        valid = wv >= W_THR
        B = fd["B"][b].astype(float)
        Mk = fd["M"][b].astype(bool)
        fin = np.isfinite(B)
        both = fin & valid
        hb = fd["H"][b]
        r = dict(clump_id=c, band=b, section=M.loc[c, "section"], in_random300=c in rand300, in_incomplete=c in inc, filled_under_B=c in filledB,
                 map_header=hb["SRCFILE"], map_mine=M.loc[c, "map_%d" % b])
        r["map_match"] = r["map_header"] == r["map_mine"]
        r["n_valid_mine"] = int(valid.sum()); r["n_finite_fits"] = int(fin.sum())
        r["nan_mismatch_px"] = int((fin != valid).sum()); r["mask_mismatch_px"] = int((Mk != valid).sum()); r["mask_vs_isfinite_mismatch_px"] = int((Mk != fin).sum())
        r["zero_at_mine_invalid"] = int(((B == 0) & ~valid).sum())
        if both.any():
            d = np.abs(B[both] - val[both])
            r["max_rel_cancel"] = float((d / den[both]).max()); r["max_rel_strict"] = float((d / np.abs(val[both])).max()); r["max_abs"] = float(d.max())
            r["n_px_cancel_gt_1e-5"] = int((d / den[both] > 1e-5).sum())
        # background recompute
        elig = geo[c]["bk"] & valid
        med, kept, sig, _ = X.clipped_median(val[elig], 3.0, 5, "mad")
        r["bkg_n_mine"] = int(elig.sum()); r["bkg_n_hdr"] = int(hb["BKGNPIX"]); r["bkg_kept_mine"] = kept; r["bkg_kept_hdr"] = int(hb["BKGNKEEP"])
        r["bkg_val_relerr"] = float(abs(med - hb["BKGVAL"]) / max(abs(hb["BKGVAL"]), 1e-30)); r["bkg_sig_relerr"] = float(abs(sig - hb["BKGSIG"]) / max(abs(hb["BKGSIG"]), 1e-30))
        # header cards vs my table
        for k, mk in (("NINVALID", "n_invalid"), ("NINVELL", "n_invalid_ellipse"), ("NEDGE", "n_edge"), ("NINTER", "n_interior"), ("NVALID", "n_valid")):
            if hb[k] != int(M.loc[c, "%s_%d" % (mk, b)]):
                card_bad.append((c, b, k, hb[k], int(M.loc[c, "%s_%d" % (mk, b)])))
        if hb["MAPRULE"] != M.loc[c, "map_rule_%d" % b]:
            card_bad.append((c, b, "MAPRULE", hb["MAPRULE"], M.loc[c, "map_rule_%d" % b]))
        if b in (70, 160):
            r["convfac_hdr"] = hb["CONVFAC"]; r["convfac_mine"] = conv
        rows.append(r)
P = pd.DataFrame(rows)
P.to_csv(X.EVID + "/v05_pixels.csv", index=False)
R = dict(n_clumps=len(sample), n_random300=len(rand300), n_incomplete_all=len(inc), n_filled_under_B=len(filledB), n_overlap_random_incomplete=len(set(rand300) & set(inc)),
         sections=sec, n_band_images=int(len(P)), n_valid_px_compared=int(P.n_valid_mine.sum()),
         nan_mismatch_px_total=int(P.nan_mismatch_px.sum()), mask_mismatch_px_total=int(P.mask_mismatch_px.sum()), mask_vs_isfinite_total=int(P.mask_vs_isfinite_mismatch_px.sum()),
         zero_at_invalid_total=int(P.zero_at_mine_invalid.sum()), n_nan_px_total=int((2500 - P.n_finite_fits).sum()),
         map_match_images=int(P.map_match.sum()), map_mismatch=P[~P.map_match][["clump_id", "band", "map_header", "map_mine"]].to_dict("records"),
         max_rel_cancel_by_band={str(b): float(P[P.band == b].max_rel_cancel.max()) for b in BANDS},
         max_rel_strict_by_band={str(b): float(P[P.band == b].max_rel_strict.max()) for b in BANDS},
         max_abs_by_band={str(b): float(P[P.band == b].max_abs.max()) for b in BANDS},
         images_cancel_gt_1e5=int((P["n_px_cancel_gt_1e-5"] > 0).sum()), images_strict_gt_1e5=int((P.max_rel_strict > 1e-5).sum()),
         images_strict_gt_1e5_list=P[P.max_rel_strict > 1e-5][["clump_id", "band", "max_rel_strict", "max_rel_cancel"]].to_dict("records")[:30],
         ellipse_bad=ell_bad, bkgmask_bad=bk_bad, checksum_bad=chk_bad, n_card_mismatches=len(card_bad), card_mismatches=[str(x) for x in card_bad[:20]],
         n_flag_mismatches=len(flag_bad), flag_mismatches=[str(x) for x in flag_bad[:20]],
         bkg_n_equal=int((P.bkg_n_mine == P.bkg_n_hdr).sum()), bkg_kept_equal=int((P.bkg_kept_mine == P.bkg_kept_hdr).sum()),
         bkg_val_max_relerr=float(P.bkg_val_relerr.max()), bkg_sig_max_relerr=float(P.bkg_sig_relerr.max()),
         convfac_max_rel_diff=float((np.abs(P.convfac_hdr - P.convfac_mine) / P.convfac_mine).max()), elapsed_s=round(time.time() - t0))
json.dump(R, open(X.EVID + "/v05_summary.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:6000])
