"""Step 3: checks A (pixel values), B (geometry, ellipse, background mask), C (background values)
and D (source-map choice) for all 100 pilot cutouts, using only the policy, raw maps, the parent
table and the pilot output files.

Outputs (evidence dir): checkA_pixel_values.csv, checkB_geometry.csv, checkC_background.csv,
checkD_map_choice.csv, results_abcd.json
Run: PYTHONDONTWRITEBYTECODE=1 python -I s03_checks_abcd.py
"""
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

warnings.filterwarnings("ignore")
PRIMARY_FRAME = "fk5"
THR = 1e-5
W_THR = 1.0 - 1e-6

man = pd.read_csv(X.PILOT_OUT + "/pilot_manifest.csv")
par = pd.read_csv(X.PARENTS)
parx = par.set_index("clump_id")
res = pickle.load(open(X.SCRATCH + "/pilot_interp.pkl", "rb"))

import xgeo as G  # noqa: E402
from xgeo import PL, PB, PA_A, PB_B, PPA, PID, U_T, V_T, neighbours_for, ellipse_mask_local, local_axes  # noqa: E402

X.set_frame(PRIMARY_FRAME)


WCS_KEYS = ["WCSAXES", "CRPIX1", "CRPIX2", "CDELT1", "CDELT2", "CUNIT1", "CUNIT2", "CTYPE1", "CTYPE2",
            "CRVAL1", "CRVAL2", "LONPOLE", "LATPOLE"]
IMG_HDUS = ["B%d" % b for b in X.BANDS] + ["M%d" % b for b in X.BANDS] + ["ELLIPSE", "BKGMASK"]

rowsA, rowsB, rowsC, rowsD = [], [], [], []
variant_tally = {k: 0 for k in ["spec", "pa_neg", "swap_ab", "pa_from_east", "semi_is_full_fwhm",
                                "pa_from_north_ccw", "pa_cw_from_west"]}
alt_frame_summary = {fr: dict(n_img=0, n_gt_thr=0, maxrel=0.0, mask_mism=0) for fr in ["hip", "icrs", "fk5"]}

for k, r in man.iterrows():
    cid = int(r.clump_id)
    l0, b0 = parx.loc[cid, "pmw_glon_deg"], parx.loc[cid, "pmw_glat_deg"]
    FA, FB, PA = parx.loc[cid, "FWHMA"], parx.loc[cid, "FWHMB"], parx.loc[cid, "PA"]
    path = X.PILOT_OUT + "/cutouts/clump_%05d.fits" % cid
    with fits.open(path, checksum=True) as hd:
        names = [h.name for h in hd]
        hdr0 = hd[0].header
        H = {n: hd[n].header.copy() for n in names if n != "PRIMARY"}
        D = {n: np.array(hd[n].data) for n in names if n != "PRIMARY"}
        # fits.open(checksum=True) warns on mismatch; verify explicitly
        chk_ok = all(hd[n].verify_checksum() == 1 and hd[n].verify_datasum() == 1
                     for n in names if n != "PRIMARY")
    # ------------------------------------------------------------------ B: structure + WCS
    rb = dict(clump_id=cid, group=r.group, glon=l0, glat=b0)
    rb["hdu_list_ok"] = (names == ["PRIMARY"] + ["B%d" % b for b in X.BANDS] +
                         ["M%d" % b for b in X.BANDS] + ["ELLIPSE", "BKGMASK"])
    rb["shapes_ok"] = all(D[n].shape == (50, 50) for n in IMG_HDUS)
    rb["dtypes"] = ",".join(sorted({str(D[n].dtype) for n in IMG_HDUS}))
    rb["checksum_ok"] = bool(chk_ok)
    wcs_ref = {kk: H["B70"].get(kk) for kk in WCS_KEYS}
    rb["wcs_identical_all12"] = all(all(H[n].get(kk) == wcs_ref[kk] for kk in WCS_KEYS) for n in IMG_HDUS)
    rb["pix_scale_arcsec"] = abs(wcs_ref["CDELT1"]) * 3600
    rb["cdelt_ok"] = bool(np.isclose(wcs_ref["CDELT1"], -3.0 / 3600, rtol=0, atol=1e-12) and
                          np.isclose(wcs_ref["CDELT2"], +3.0 / 3600, rtol=0, atol=1e-12))
    rb["crpix_ok"] = bool(wcs_ref["CRPIX1"] == 25.5 and wcs_ref["CRPIX2"] == 25.5)
    rb["ctype_ok"] = bool(wcs_ref["CTYPE1"] == "GLON-TAN" and wcs_ref["CTYPE2"] == "GLAT-TAN"
                          and wcs_ref["LONPOLE"] == 180.0)
    dl = (wcs_ref["CRVAL1"] - l0) * np.cos(np.radians(b0)) * 3600
    db = (wcs_ref["CRVAL2"] - b0) * 3600
    rb["centre_offset_arcsec"] = float(np.hypot(dl, db))
    rb["primary_glon_glat_match_parent"] = bool(abs(hdr0["GLON"] - l0) < 1e-6 and abs(hdr0["GLAT"] - b0) < 1e-6)
    # astropy WCS cross-check of header vs my own tangent-plane grid
    from astropy.wcs import WCS
    w = WCS(H["B70"])
    xs, ys = np.meshgrid(np.arange(50), np.arange(50))
    lw, bw = w.all_pix2world(xs.ravel(), ys.ravel(), 0)
    vg = X.tangent_to_vec(*[a for a in X.target_grid_tangent()], l0, b0)
    lm, bm = X.vec2lb(vg.reshape(-1, 3))
    dlon = ((lw - lm + 180) % 360 - 180) * np.cos(np.radians(bm))
    sep = np.hypot(dlon, bw - bm) * 3600
    rb["header_wcs_vs_my_grid_max_arcsec"] = float(sep.max())
    L = lw.reshape(50, 50)
    Bb = bw.reshape(50, 50)
    rb["l_decreases_with_x"] = bool(np.all(np.diff(L, axis=1) < 0))
    rb["b_increases_with_y"] = bool(np.all(np.diff(Bb, axis=0) > 0))
    # grid centre (between the 4 central pixels) equals catalogue position
    cl, cb = w.all_pix2world(24.5, 24.5, 0)
    rb["grid_centre_offset_arcsec"] = float(np.hypot((cl - l0) * np.cos(np.radians(b0)), cb - b0) * 3600)
    # primary header consistency with parent table
    rb["header_fwhm_pa_match_parent"] = bool(np.isclose(hdr0["FWHMA"], FA) and np.isclose(hdr0["FWHMB"], FB)
                                             and np.isclose(hdr0["PA"], PA))
    rb["fov_npix_ok"] = bool(hdr0["FOV"] == 150.0 and hdr0["NPIX"] == 50 and hdr0["PIXSCALE"] == 3.0)

    # ------------------------------------------------------------------ B: ELLIPSE
    ins, rad = X.ellipse_inside(U_T, V_T, FA, FB, PA, 1.0)
    st = D["ELLIPSE"].astype(bool)
    rb["ellipse_mismatch_px"] = int((ins != st).sum())
    rb["ellipse_n_inside_mine"] = int(ins.sum())
    rb["ellipse_n_inside_stored"] = int(st.sum())
    rb["ellipse_min_abs_r_minus_1"] = float(np.abs(rad - 1.0).min())
    rb["ellipse_mismatch_min_abs_r_minus_1"] = (float(np.abs(rad - 1.0)[ins != st].min())
                                                if (ins != st).any() else None)
    variants = {
        "spec": (U_T, V_T, FA, FB, PA, 1.0),
        "pa_neg": (U_T, V_T, FA, FB, -PA, 1.0),
        "swap_ab": (U_T, V_T, FB, FA, PA, 1.0),
        "pa_from_east": (-U_T, V_T, FA, FB, PA, 1.0),
        "semi_is_full_fwhm": (U_T, V_T, FA, FB, PA, 2.0),
        "pa_from_north_ccw": (V_T, -U_T, FA, FB, PA, 1.0),
        "pa_cw_from_west": (U_T, -V_T, FA, FB, PA, 1.0),
    }
    for vn_, args in variants.items():
        m_, _ = X.ellipse_inside(*args)
        if (m_ == st).all():
            variant_tally[vn_] += 1
    # the stored ellipse axis ratio vs expected: orientation sanity (second moments)
    yy, xx = np.nonzero(st)
    rb["ellipse_ok"] = rb["ellipse_mismatch_px"] == 0

    # ------------------------------------------------------------------ B: BKGMASK
    ii, un, vn = neighbours_for(cid, l0, b0)
    tgt15, _ = X.ellipse_inside(U_T, V_T, FA, FB, PA, 1.5)
    tgt20, _ = X.ellipse_inside(U_T, V_T, FA, FB, PA, 2.0)
    nb15 = ellipse_mask_local(ii, un, vn, l0, b0, 1.5, True)
    nb15_naive = ellipse_mask_local(ii, un, vn, l0, b0, 1.5, False)
    nb20 = ellipse_mask_local(ii, un, vn, l0, b0, 2.0, True)
    # neighbour set selected by a 1.5x box test (|du|,|dv| <= 75" + 1.5*semi-major), then drawn at 2.0x
    mxf = np.maximum(PA_A[ii], PB_B[ii])
    box = (np.abs(un) <= 75 + 0.75 * mxf) & (np.abs(vn) <= 75 + 0.75 * mxf)
    nb20_box = ellipse_mask_local(ii[box], un[box], vn[box], l0, b0, 2.0, True)
    nb15_box = ellipse_mask_local(ii[box], un[box], vn[box], l0, b0, 1.5, True)
    bk15 = ~(tgt15 | nb15)
    bk15_naive = ~(tgt15 | nb15_naive)
    bk20 = ~(tgt20 | nb20)
    bknb = ~tgt15
    bk_st = D["BKGMASK"].astype(bool)
    rb["bkgmask_mismatch_px"] = int((bk15 != bk_st).sum())
    rb["bkgmask_mismatch_naive_frame_px"] = int((bk15_naive != bk_st).sum())
    rb["bkgmask_n_eligible_geom_mine"] = int(bk15.sum())
    rb["bkgmask_n_eligible_geom_stored"] = int(bk_st.sum())
    rb["bkgmask_mismatch_no_neighbours_px"] = int((bknb != bk_st).sum())
    # neighbour bookkeeping vs manifest
    in_sq = (np.abs(un) <= 75) & (np.abs(vn) <= 75)
    rb["n_other_centres_in_square_mine"] = int(in_sq.sum())
    rb["n_other_centres_in_field_manifest"] = int(r.n_other_centres_in_field)
    # neighbours whose 1.5x ellipse touches >=1 target pixel
    reach = 0
    for kk, i in enumerate(ii):
        if ellipse_mask_local([i], [un[kk]], [vn[kk]], l0, b0, 1.5, True).any():
            reach += 1
    rb["n_other_reaching_1p5_mine"] = reach
    reach1 = 0
    for kk, i in enumerate(ii):
        if ellipse_mask_local([i], [un[kk]], [vn[kk]], l0, b0, 1.0, True).any():
            reach1 += 1
    rb["n_other_reaching_1p0_mine"] = reach1
    rb["n_other_reaching_field_manifest"] = int(r.n_other_reaching_field)
    rb["n_neighbour_pixels_masked_1p5"] = int((nb15 & ~tgt15).sum())
    rb["box_neighbour_set_gives_same_1p5_mask"] = bool(((~(tgt15 | nb15_box)) == bk15).all())
    rb["n_px_2p0_full_vs_box_neighbour_set"] = int(((~(tgt20 | nb20)) != (~(tgt20 | nb20_box))).sum())

    # ------------------------------------------------------------------ per-band A, C, D
    for b in X.BANDS:
        src = r["src_file_%d" % b]
        rec = res[(PRIMARY_FRAME, cid, b, src)]
        rec_i = res[("icrs", cid, b, src)]
        wv = rec["wv"].reshape(50, 50)
        val = rec["val"].reshape(50, 50)
        den = rec["den"].reshape(50, 50)
        mine_valid = wv >= W_THR
        Bst = D["B%d" % b].astype(np.float64)
        Mst = D["M%d" % b].astype(bool)
        fin = np.isfinite(Bst)
        ra = dict(clump_id=cid, band=b, group=r.group, src_file=src, status=r["band_status_%d" % b])
        ra["n_valid_mine"] = int(mine_valid.sum())
        ra["n_finite_stored"] = int(fin.sum())
        ra["n_mask_ones_stored"] = int(Mst.sum())
        ra["nan_mismatch_px"] = int((fin != mine_valid).sum())
        ra["stored_finite_but_mine_invalid"] = int((fin & ~mine_valid).sum())
        ra["stored_nan_but_mine_valid"] = int((~fin & mine_valid).sum())
        ra["mask_vs_isfinite_mismatch_px"] = int((Mst != fin).sum())
        both = fin & mine_valid
        ra["n_compared"] = int(both.sum())
        if both.any():
            d = np.abs(Bst[both] - val[both])
            strict = d / np.abs(val[both])
            canc = d / den[both]
            ra["max_rel_strict"] = float(strict.max())
            ra["n_px_rel_strict_gt_1e-5"] = int((strict > THR).sum())
            ra["max_rel_cancel_aware"] = float(canc.max())
            ra["n_px_rel_cancel_gt_1e-5"] = int((canc > THR).sum())
            ra["max_abs_err"] = float(d.max())
            ra["max_abs_over_image_maxabs"] = float(d.max() / np.abs(val[both]).max())
            ra["median_rel_strict"] = float(np.median(strict))
            ra["frac_bitexact_f32"] = float(np.mean(Bst[both] == val[both].astype(np.float32).astype(np.float64)))
            j = np.argmax(strict)
            ra["worst_value_mine"] = float(val[both][j])
            ra["worst_value_stored"] = float(Bst[both][j])
            ra["image_min"] = float(val[both].min())
            ra["image_max"] = float(val[both].max())
        else:
            for kk in ["max_rel_strict", "max_rel_cancel_aware", "max_abs_err", "max_abs_over_image_maxabs"]:
                ra[kk] = None
            ra["n_px_rel_strict_gt_1e-5"] = 0
            ra["n_px_rel_cancel_gt_1e-5"] = 0
        # PACS conversion factor
        h = H["B%d" % b]
        ra["bunit"] = h.get("BUNIT")
        if b in (70, 160):
            sm_hdr = None
        ra["convfac_header"] = h.get("CONVFAC")
        ra["edge_dist_px_min"] = rec_i.get("edge_dist_px_min")
        # other frames (sensitivity)
        for fr in ("hip", "icrs", "fk5"):
            rr = res[(fr, cid, b, src)]
            v2 = rr["wv"].reshape(50, 50) >= W_THR
            bt = fin & v2
            if bt.any():
                rel = np.abs(Bst[bt] - rr["val"].reshape(50, 50)[bt]) / np.abs(rr["val"].reshape(50, 50)[bt])
                rel_ca = np.abs(Bst[bt] - rr["val"].reshape(50, 50)[bt]) / rr["den"].reshape(50, 50)[bt]
                alt_frame_summary[fr]["maxrel"] = max(alt_frame_summary[fr]["maxrel"], float(rel.max()))
                alt_frame_summary[fr].setdefault("maxrel_ca", 0.0)
                alt_frame_summary[fr]["maxrel_ca"] = max(alt_frame_summary[fr]["maxrel_ca"], float(rel_ca.max()))
                alt_frame_summary[fr]["n_gt_thr"] += int((rel > THR).sum() > 0)
                alt_frame_summary[fr].setdefault("n_img_ca_gt_thr", 0)
                alt_frame_summary[fr]["n_img_ca_gt_thr"] += int((rel_ca > THR).sum() > 0)
            alt_frame_summary[fr]["n_img"] += 1
            alt_frame_summary[fr]["mask_mism"] += int((fin != v2).sum())
        rowsA.append(ra)

        # ------------------------------------------------------------ C: background
        rc = dict(clump_id=cid, band=b, group=r.group, band_status=r["band_status_%d" % b])
        for tag, bkgm in (("1p5", bk15), ("2p0", bk20), ("nonb", bknb),
                          ("alt_t20_n15", ~(tgt20 | nb15)), ("alt_t15_n20", ~(tgt15 | nb20)),
                          ("alt_t20_nonb", ~tgt20), ("alt_t20_nbbox", ~(tgt20 | nb20_box))):
            elig_m = bkgm & mine_valid
            vals_m = val[elig_m]
            elig_s = bkgm & fin
            vals_s = Bst[elig_s]
            for sk in ("std", "mad"):
                med, kept, sig, nit = X.clipped_median(vals_m, 3.0, 5, sk)
                rc["%s_%s_val" % (tag, sk)] = med
                rc["%s_%s_kept" % (tag, sk)] = kept
                rc["%s_%s_sig" % (tag, sk)] = sig
                rc["%s_%s_iters" % (tag, sk)] = nit
            rc["%s_n_elig_mine" % tag] = int(elig_m.sum())
            rc["%s_n_elig_stored_geom" % tag] = int(elig_s.sum())
            if tag == "1p5":
                for sk in ("std", "mad"):
                    med, kept, sig, nit = X.clipped_median(vals_s, 3.0, 5, sk)
                    rc["1p5_%s_val_from_stored" % sk] = med
                    rc["1p5_%s_kept_from_stored" % sk] = kept
        rc["rec_val_1p5"] = r["bkg_%d_1p5" % b]
        rc["rec_sig"] = r["bkg_sig_%d" % b]
        rc["rec_n_1p5"] = r["bkg_n_%d_1p5" % b]
        rc["rec_kept"] = r["bkg_kept_%d" % b]
        rc["rec_val_2p0"] = r["bkg_%d_2p0" % b]
        rc["rec_n_2p0"] = r["bkg_n_%d_2p0" % b]
        rc["rec_val_nonb"] = r["bkg_%d_nonb" % b]
        rc["rec_n_nonb"] = r["bkg_n_%d_nonb" % b]
        rc["hdr_BKGVAL"] = h.get("BKGVAL")
        rc["hdr_BKGSIG"] = h.get("BKGSIG")
        rc["hdr_BKGNPIX"] = h.get("BKGNPIX")
        rc["hdr_BKGNKEEP"] = h.get("BKGNKEEP")
        rc["hdr_BKGOK"] = h.get("BKGOK")
        rc["bkg_insufficient_mine"] = bool(rc["1p5_n_elig_mine"] < 500)
        for alt in ("alt_t20_n15", "alt_t15_n20", "alt_t20_nonb", "alt_t20_nbbox"):
            rc["%s_relerr_val_vs_rec2p0" % alt] = float(abs(rc["%s_mad_val" % alt] - rc["rec_val_2p0"]) /
                                                          max(abs(rc["rec_val_2p0"]), 1e-30))
            rc["%s_n_diff_vs_rec2p0" % alt] = int(rc["%s_n_elig_mine" % alt] - rc["rec_n_2p0"])
        rowsC.append(rc)

    # ------------------------------------------------------------------ D: map choice
    for b in X.BANDS:
        recs = {key[3]: v for key, v in res.items() if key[0] == PRIMARY_FRAME and key[1] == cid and key[2] == b}
        info = []
        nmaps_lon = {e["name"]: e["lon"] for e in []}
        for nm, v in recs.items():
            nv = int((v["wv"] >= W_THR).sum())
            lon_map = float(nm.split("_l")[1].split("_")[0])
            info.append((nm, lon_map, nv, v["n_inb"]))
        any_valid = [i for i in info if i[2] > 0]
        complete = [i for i in info if i[2] == 2500]
        src = r["src_file_%d" % b]
        rd = dict(clump_id=cid, band=b, group=r.group, recorded=src, clump_glon=l0,
                  n_maps_with_any_valid_px=len(any_valid), n_maps_touching=len(info),
                  n_complete_mine=len(complete),
                  n_complete_manifest=int(r["n_complete_maps_%d" % b]),
                  n_candidates_manifest=int(r["n_candidate_maps_%d" % b]))
        # union over all maps
        un_valid = np.zeros(2500, bool)
        for nm, v in recs.items():
            un_valid |= (v["wv"] >= W_THR)
        rd["union_complete_mine"] = bool(un_valid.all())
        rd["n_missing_everywhere_mine"] = int((~un_valid).sum())
        rd["union_complete_manifest"] = bool(r["union_complete_%d" % b])
        rd["n_missing_everywhere_manifest"] = int(r["n_missing_everywhere_%d" % b])
        if complete:
            best = min(complete, key=lambda i: (abs(i[1] - l0), i[1]))
            ds = sorted(abs(i[1] - l0) for i in complete)
            rd["rule"] = "longitude-nearest among complete"
            rd["tie_in_distance"] = bool(len(ds) > 1 and abs(ds[0] - ds[1]) < 1e-9)
            rd["mine_choice"] = best[0]
            rd["mine_choice_lonDist"] = abs(best[1] - l0)
            rd["other_complete"] = ";".join(i[0] for i in complete if i[0] != best[0])
            rd["lon_dist_other_complete"] = ";".join("%.3f" % abs(i[1] - l0) for i in complete if i[0] != best[0])
            rd["match"] = bool(best[0] == src)
        else:
            rd["rule"] = "fallback (no complete map)"
            if any_valid:
                h1 = min(any_valid, key=lambda i: (abs(i[1] - l0), i[1]))
                h2 = max(any_valid, key=lambda i: (i[2], -abs(i[1] - l0)))
                rd["fallback_h1_nearest_lon_among_any_valid"] = h1[0]
                rd["fallback_h2_max_nvalid"] = h2[0]
                rd["match_h1"] = bool(h1[0] == src)
                rd["match_h2"] = bool(h2[0] == src)
                rd["mine_choice"] = h2[0] if h1[0] != src else h1[0]
                rd["match"] = bool(src in (h1[0], h2[0]))
                rd["nvalid_by_map"] = ";".join("%s:%d" % (i[0], i[2]) for i in any_valid)
        rd["nvalid_recorded_mine"] = int((recs[src]["wv"] >= W_THR).sum()) if src in recs else None
        rd["valid_fraction_manifest"] = float(r["valid_fraction_%d" % b])
        rd["nvalid_recorded_mine_frac"] = rd["nvalid_recorded_mine"] / 2500.0 if rd["nvalid_recorded_mine"] is not None else None
        # any stored pixel better explained by a non-recorded map?
        Bst = D["B%d" % b].astype(np.float64).ravel()
        fin = np.isfinite(Bst)
        amb = 0
        for nm, v in recs.items():
            if nm == src:
                continue
            ok2 = (v["wv"] >= W_THR) & fin
            if ok2.any():
                rr = np.abs(Bst[ok2] - v["val"][ok2]) / v["den"][ok2]
                amb += int((rr < THR).sum())
        rd["pixels_also_consistent_with_other_map"] = amb
        meds = []
        for nm, v in recs.items():
            if nm == src:
                continue
            both2 = (v["wv"] >= W_THR) & (recs[src]["wv"] >= W_THR)
            if both2.any():
                meds.append(float(np.median(np.abs(v["val"][both2] - recs[src]["val"][both2]) /
                                            recs[src]["den"][both2])))
        rd["median_rel_diff_recorded_vs_other_complete_or_partial_map"] = max(meds) if meds else None
        rd["n_px_valid_in_both_recorded_and_other"] = int(sum(
            int(((v["wv"] >= W_THR) & (recs[src]["wv"] >= W_THR)).sum()) for nm, v in recs.items() if nm != src))
        # header consistency
        hh = H["B%d" % b]
        rd["hdr_NSRCMAP"] = hh.get("NSRCMAP")
        rd["hdr_SRCFILE"] = hh.get("SRCFILE")
        rd["hdr_srcfile_matches_manifest"] = bool(hh.get("SRCFILE") == src)
        rowsD.append(rd)
    rowsB.append(rb)

dfA = pd.DataFrame(rowsA)
dfB = pd.DataFrame(rowsB)
dfC = pd.DataFrame(rowsC)
dfD = pd.DataFrame(rowsD)

# ---- comparisons for C
def rel(a, b_):
    a = np.asarray(a, float)
    b_ = np.asarray(b_, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(a - b_) / np.maximum(np.abs(b_), 1e-30)


for sk in ("std", "mad"):
    dfC["relerr_val_1p5_%s" % sk] = rel(dfC["1p5_%s_val" % sk], dfC.rec_val_1p5)
    dfC["abs_over_sig_val_1p5_%s" % sk] = np.abs(dfC["1p5_%s_val" % sk] - dfC.rec_val_1p5) / dfC.rec_sig
    dfC["kept_diff_%s" % sk] = dfC["1p5_%s_kept" % sk] - dfC.rec_kept
    dfC["relerr_sig_%s" % sk] = rel(dfC["1p5_%s_sig" % sk], dfC.rec_sig)
    dfC["relerr_val_2p0_%s" % sk] = rel(dfC["2p0_%s_val" % sk], dfC.rec_val_2p0)
    dfC["relerr_val_nonb_%s" % sk] = rel(dfC["nonb_%s_val" % sk], dfC.rec_val_nonb)
dfC["n_diff_1p5"] = dfC["1p5_n_elig_mine"] - dfC.rec_n_1p5
dfC["n_diff_2p0"] = dfC["2p0_n_elig_mine"] - dfC.rec_n_2p0
dfC["n_diff_nonb"] = dfC["nonb_n_elig_mine"] - dfC.rec_n_nonb
dfC["hdr_matches_manifest_val"] = rel(dfC.hdr_BKGVAL, dfC.rec_val_1p5) < 1e-6
dfC["hdr_matches_manifest_sig"] = rel(dfC.hdr_BKGSIG, dfC.rec_sig) < 1e-6
dfC["hdr_matches_manifest_n"] = (dfC.hdr_BKGNPIX == dfC.rec_n_1p5) & (dfC.hdr_BKGNKEEP == dfC.rec_kept)

dfA.to_csv(X.EVID + "/checkA_pixel_values.csv", index=False)
dfB.to_csv(X.EVID + "/checkB_geometry.csv", index=False)
dfC.to_csv(X.EVID + "/checkC_background.csv", index=False)
dfD.to_csv(X.EVID + "/checkD_map_choice.csv", index=False)

# ------------------------------------------------------------------ summaries
S = {}
SA = {}
SA["n_clumps"] = int(dfB.shape[0])
SA["n_images"] = int(dfA.shape[0])
SA["primary_frame"] = PRIMARY_FRAME
SA["nan_mismatch_px_total"] = int(dfA.nan_mismatch_px.sum())
SA["stored_finite_but_mine_invalid_total"] = int(dfA.stored_finite_but_mine_invalid.sum())
SA["stored_nan_but_mine_valid_total"] = int(dfA.stored_nan_but_mine_valid.sum())
SA["mask_vs_isfinite_mismatch_px_total"] = int(dfA.mask_vs_isfinite_mismatch_px.sum())
SA["n_px_compared_total"] = int(dfA.n_compared.sum())
SA["per_band"] = {}
for b in X.BANDS:
    s = dfA[dfA.band == b]
    j = s.max_rel_strict.astype(float).idxmax()
    j2 = s.max_rel_cancel_aware.astype(float).idxmax()
    SA["per_band"][b] = dict(
        n_images=int(len(s)),
        max_rel_strict=float(s.max_rel_strict.astype(float).max()),
        worst_clump_strict=int(s.loc[j, "clump_id"]),
        n_images_strict_gt_1e5=int((s["n_px_rel_strict_gt_1e-5"] > 0).sum()),
        n_px_strict_gt_1e5=int(s["n_px_rel_strict_gt_1e-5"].sum()),
        max_rel_cancel_aware=float(s.max_rel_cancel_aware.astype(float).max()),
        worst_clump_cancel=int(s.loc[j2, "clump_id"]),
        n_px_cancel_gt_1e5=int(s["n_px_rel_cancel_gt_1e-5"].sum()),
        max_abs_over_image_maxabs=float(s.max_abs_over_image_maxabs.astype(float).max()),
        nan_mismatch_px=int(s.nan_mismatch_px.sum()),
        n_px_compared=int(s.n_compared.sum()))
SA["sensitivity_to_galactic_frame_realisation"] = alt_frame_summary
SA["worst_strict_images"] = dfA.sort_values("max_rel_strict", ascending=False).head(12)[
    ["clump_id", "band", "max_rel_strict", "max_rel_cancel_aware", "worst_value_mine", "worst_value_stored",
     "image_min", "image_max", "max_abs_err"]].to_dict("records")
SA["edge_dist_px_min_quantiles"] = {q: float(np.nanquantile(dfA.edge_dist_px_min.astype(float), q))
                                      for q in (0, 0.05, 0.25, 0.5)}
SA["n_images_footprint_within_30_src_px_of_invalid_or_edge"] = int((dfA.edge_dist_px_min.astype(float) < 30).sum())
SA["n_images_footprint_touching_invalid_or_edge"] = int((dfA.edge_dist_px_min.astype(float) < 1).sum())
sel = pd.read_csv(X.PILOT_OUT + "/pilot_selection.csv")
SA["n_clumps_l_28_to_33"] = int(((sel.pmw_glon_deg >= 28) & (sel.pmw_glon_deg <= 33)).sum())
S["A"] = SA

# conversion factor check for PACS (headers vs mine from raw WCS)
idx = X.build_map_index()
conv_chk = {}
for b in (70, 160):
    cs = set()
    for e in idx[b]:
        with fits.open(e["ds9"], memmap=True) as f:
            hh = f[0].header
            cs.add(round(1.0 / (abs(hh["CDELT1"] * hh["CDELT2"]) * X.D2R ** 2 * 1e6), 6))
    hdrs = sorted(set(round(float(x), 6) for x in dfA[dfA.band == b].convfac_header.dropna()))
    conv_chk[b] = dict(mine_over_all_maps=sorted(cs), header_values=hdrs)
S["A"]["pacs_conversion"] = conv_chk

SB = {}
for c in ["hdu_list_ok", "shapes_ok", "checksum_ok", "wcs_identical_all12", "cdelt_ok", "crpix_ok", "ctype_ok",
          "primary_glon_glat_match_parent", "l_decreases_with_x", "b_increases_with_y",
          "header_fwhm_pa_match_parent", "fov_npix_ok", "ellipse_ok"]:
    SB[c + "_n_true_of_100"] = int(dfB[c].sum())
SB["dtypes_set"] = sorted(set(dfB["dtypes"].tolist()))
SB["max_centre_offset_arcsec"] = float(dfB.centre_offset_arcsec.max())
SB["max_grid_centre_offset_arcsec"] = float(dfB.grid_centre_offset_arcsec.max())
SB["max_header_wcs_vs_my_grid_arcsec"] = float(dfB.header_wcs_vs_my_grid_max_arcsec.max())
SB["pix_scale_values"] = sorted(set(np.round(dfB.pix_scale_arcsec, 9)))
SB["ellipse_mismatch_px_total"] = int(dfB.ellipse_mismatch_px.sum())
SB["ellipse_clumps_with_mismatch"] = dfB[dfB.ellipse_mismatch_px > 0].clump_id.tolist()
SB["ellipse_min_abs_r_minus_1_over_all"] = float(dfB.ellipse_min_abs_r_minus_1.min())
SB["ellipse_variant_exact_match_counts_of_100"] = variant_tally
SB["bkgmask_mismatch_px_total"] = int(dfB.bkgmask_mismatch_px.sum())
SB["bkgmask_clumps_with_mismatch"] = dfB[dfB.bkgmask_mismatch_px > 0].clump_id.tolist()
SB["bkgmask_mismatch_naive_frame_px_total"] = int(dfB.bkgmask_mismatch_naive_frame_px.sum())
SB["bkgmask_mismatch_if_no_neighbours_px_total"] = int(dfB.bkgmask_mismatch_no_neighbours_px.sum())
SB["bkgmask_clumps_that_need_neighbours"] = int((dfB.bkgmask_mismatch_no_neighbours_px > 0).sum())
SB["n_other_centres_in_square_agree_manifest"] = int((dfB.n_other_centres_in_square_mine ==
                                                      dfB.n_other_centres_in_field_manifest).sum())
SB["n_other_reaching_1p5_agree_manifest"] = int((dfB.n_other_reaching_1p5_mine == dfB.n_other_reaching_field_manifest).sum())
SB["n_other_reaching_1p0_agree_manifest"] = int((dfB.n_other_reaching_1p0_mine == dfB.n_other_reaching_field_manifest).sum())
SB["n_other_reaching_disagree_clumps_1p5"] = dfB[dfB.n_other_reaching_1p5_mine != dfB.n_other_reaching_field_manifest][
    ["clump_id", "n_other_reaching_1p5_mine", "n_other_reaching_1p0_mine", "n_other_reaching_field_manifest"]].to_dict("records")
S["B"] = SB

SC = {}
for sk in ("std", "mad"):
    SC["clip_%s" % sk] = dict(
        max_relerr_val_1p5=float(dfC["relerr_val_1p5_%s" % sk].max()),
        n_val_1p5_relerr_gt_1e5=int((dfC["relerr_val_1p5_%s" % sk] > 1e-5).sum()),
        n_kept_mismatch=int((dfC["kept_diff_%s" % sk] != 0).sum()),
        max_relerr_sig=float(dfC["relerr_sig_%s" % sk].max()),
        n_sig_relerr_gt_1e5=int((dfC["relerr_sig_%s" % sk] > 1e-5).sum()),
        max_relerr_val_2p0=float(dfC["relerr_val_2p0_%s" % sk].max()),
        n_val_2p0_gt_1e5=int((dfC["relerr_val_2p0_%s" % sk] > 1e-5).sum()),
        max_relerr_val_nonb=float(dfC["relerr_val_nonb_%s" % sk].max()),
        n_val_nonb_gt_1e5=int((dfC["relerr_val_nonb_%s" % sk] > 1e-5).sum()),
        max_abs_over_sig_val_1p5=float(dfC["abs_over_sig_val_1p5_%s" % sk].max()))
SC["n_eligible_count_mismatch_1p5"] = int((dfC.n_diff_1p5 != 0).sum())
SC["n_eligible_count_mismatch_2p0"] = int((dfC.n_diff_2p0 != 0).sum())
SC["n_eligible_count_mismatch_nonb"] = int((dfC.n_diff_nonb != 0).sum())
SC["header_vs_manifest_val_ok"] = int(dfC.hdr_matches_manifest_val.sum())
SC["header_vs_manifest_sig_ok"] = int(dfC.hdr_matches_manifest_sig.sum())
SC["header_vs_manifest_counts_ok"] = int(dfC.hdr_matches_manifest_n.sum())
SC["n_rows"] = int(len(dfC))
SC["background_insufficient_rows_mine"] = int(dfC.bkg_insufficient_mine.sum())
SC["background_insufficient_rows_header_BKGOK_false"] = int((dfC.hdr_BKGOK == False).sum())  # noqa: E712
SC["eligible_n_min_over_rows"] = int(dfC["1p5_n_elig_mine"].min())
# variant effect size from MY estimates (std-clip)
d20 = (dfC["2p0_std_val"] - dfC["1p5_std_val"]) / dfC["1p5_std_sig"]
dnb = (dfC["nonb_std_val"] - dfC["1p5_std_val"]) / dfC["1p5_std_sig"]
SC["shift_2p0_vs_1p5_in_sigma"] = {"median_abs": float(np.nanmedian(np.abs(d20))), "p95_abs": float(np.nanquantile(np.abs(d20), 0.95)),
                                   "max_abs": float(np.nanmax(np.abs(d20)))}
SC["shift_nonb_vs_1p5_in_sigma"] = {"median_abs": float(np.nanmedian(np.abs(dnb))), "p95_abs": float(np.nanquantile(np.abs(dnb), 0.95)),
                                    "max_abs": float(np.nanmax(np.abs(dnb)))}
SC["rows_nonb_differs_from_1p5"] = int((dfC.nonb_n_elig_mine != dfC["1p5_n_elig_mine"]).sum())
SC["alt_2p0_definitions_vs_manifest_2p0"] = {}
for alt in ("alt_t20_n15", "alt_t15_n20", "alt_t20_nonb", "alt_t20_nbbox"):
    SC["alt_2p0_definitions_vs_manifest_2p0"][alt] = dict(
        rows_count_equal=int((dfC["%s_n_diff_vs_rec2p0" % alt] == 0).sum()),
        rows_val_relerr_le_1e5=int((dfC["%s_relerr_val_vs_rec2p0" % alt] <= 1e-5).sum()),
        max_relerr=float(dfC["%s_relerr_val_vs_rec2p0" % alt].max()))
dfC["absdiff_2p0_full_vs_manifest_over_sig"] = np.abs(dfC["2p0_mad_val"] - dfC.rec_val_2p0) / dfC.rec_sig
SC["max_abs_diff_full2p0_vs_manifest2p0_over_sigma"] = float(dfC["absdiff_2p0_full_vs_manifest_over_sig"].max())
SC["box_neighbour_set_gives_same_1p5_mask_clumps"] = int(dfB.box_neighbour_set_gives_same_1p5_mask.sum())
SC["clumps_where_box_vs_full_2p0_neighbour_set_differ"] = dfB[dfB.n_px_2p0_full_vs_box_neighbour_set > 0].clump_id.tolist()
SC["both_2p0_mine_(target_and_neighbours_2.0x)"] = dict(
    rows_count_equal=int((dfC.n_diff_2p0 == 0).sum()),
    rows_val_relerr_le_1e5=int((dfC["relerr_val_2p0_mad"] <= 1e-5).sum()))
S["C"] = SC

SD = {}
SD["n_rows"] = int(len(dfD))
SD["rows_with_complete_map"] = int((dfD.n_complete_mine > 0).sum())
SD["rows_no_complete_map"] = int((dfD.n_complete_mine == 0).sum())
SD["match_all"] = int(dfD.match.sum())
SD["mismatch_rows"] = dfD[~dfD.match.astype(bool)][["clump_id", "band", "recorded", "mine_choice"]].to_dict("records")
SD["n_complete_agree_manifest"] = int((dfD.n_complete_mine == dfD.n_complete_manifest).sum())
SD["n_complete_disagree_rows"] = dfD[dfD.n_complete_mine != dfD.n_complete_manifest][
    ["clump_id", "band", "n_complete_mine", "n_complete_manifest"]].to_dict("records")
SD["union_complete_agree"] = int((dfD.union_complete_mine == dfD.union_complete_manifest).sum())
SD["n_missing_everywhere_agree"] = int((dfD.n_missing_everywhere_mine == dfD.n_missing_everywhere_manifest).sum())
SD["n_missing_everywhere_disagree_rows"] = dfD[dfD.n_missing_everywhere_mine != dfD.n_missing_everywhere_manifest][
    ["clump_id", "band", "n_missing_everywhere_mine", "n_missing_everywhere_manifest"]].to_dict("records")
SD["rows_two_complete_maps"] = int((dfD.n_complete_mine >= 2).sum())
SD["rows_two_complete_maps_with_equal_distance_tie"] = int(dfD.tie_in_distance.fillna(False).astype(bool).sum())
SD["fallback_rows"] = dfD[dfD.n_complete_mine == 0][["clump_id", "band", "recorded", "fallback_h1_nearest_lon_among_any_valid",
                                                   "fallback_h2_max_nvalid", "match_h1", "match_h2", "nvalid_by_map"]].to_dict("records")
SD["pixels_also_consistent_with_other_map_total"] = int(dfD.pixels_also_consistent_with_other_map.sum())
SD["rows_with_other_map_agreeing_somewhere"] = dfD[dfD.pixels_also_consistent_with_other_map > 0][
    ["clump_id", "band", "pixels_also_consistent_with_other_map"]].to_dict("records")
SD["n_images_with_other_map_overlap"] = int((dfD.n_px_valid_in_both_recorded_and_other > 0).sum())
_m = dfD.median_rel_diff_recorded_vs_other_complete_or_partial_map.dropna().astype(float)
SD["median_rel_diff_recorded_vs_other_map_quantiles_(min,median,max)"] = [float(_m.min()), float(_m.median()), float(_m.max())]
SD["chance_coincident_px_fraction_of_overlap_px"] = float(dfD.pixels_also_consistent_with_other_map.sum() /
                                                         max(1, dfD.n_px_valid_in_both_recorded_and_other.sum()))
SD["hdr_srcfile_matches_manifest_rows"] = int(dfD.hdr_srcfile_matches_manifest.sum())
SD["valid_fraction_agree_rows"] = int((np.abs(dfD.nvalid_recorded_mine_frac - dfD.valid_fraction_manifest) < 1e-3).sum())
nsrc = dfD.hdr_NSRCMAP
SD["hdr_NSRCMAP_values"] = sorted(set(int(x) for x in nsrc.dropna()))
# fields used
used = {b: sorted(set(dfD[dfD.band == b].recorded.map(lambda s: s.split("_")[1]))) for b in X.BANDS}
SD["fields_used_by_band_counts"] = {b: len(v) for b, v in used.items()}
SD["uses_l30_map_in_any_band_clumps"] = int(dfD[dfD.recorded.str.contains("l30.000|l030")].clump_id.nunique())
S["D"] = SD

with open(X.EVID + "/results_abcd.json", "w") as f:
    json.dump(S, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:20000])
