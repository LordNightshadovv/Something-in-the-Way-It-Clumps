"""Step 6 (check G): is the 250 um incompleteness a bright-clump selection effect?

Part 1: for every parent incomplete at 250 um in single_map_coverage_all.csv, characterise the hole(s)
in the best single 250 um source map (position relative to the 350 um FWHM ellipse, interior vs map
edge, size in source pixels, surrounding brightness).
Part 2: catalogue fluxes (Elia f250, f350, mass; train+validation parents only, no test fluxes read
into any statistic) of excluded vs retained clumps; fraction of the top 1% / 5% lost.
Part 3: cell-D presence and binary-class composition of lost vs retained train+validation clumps
(train/validation y_ files only).

Outputs: checkG_holes_250.csv, checkG_bright_loss.json, checkG_flux_quantiles.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

W_THR = 1.0 - 1e-6
ASEC = 1.0 / (X.D2R * X.ARCSEC)

X.set_frame("fk5")
par = pd.read_csv(X.PARENTS)
csv = pd.read_csv(X.PILOT_OUT + "/single_map_coverage_all.csv")
rec = pd.read_csv(X.EVID + "/checkF_parent_recompute.csv")
assert (csv.clump_id.values == par.clump_id.values).all()
pidx = par.set_index("clump_id")
bad250 = csv[~csv.single_complete_250].clump_id.astype(int).tolist()
idx = X.build_map_index()
maps250 = {e["name"]: e for e in idx[250]}

rows = []
cache = {}
for cid in bad250:
    l0, b0 = pidx.loc[cid, "pmw_glon_deg"], pidx.loc[cid, "pmw_glat_deg"]
    FA, FB, PA = pidx.loc[cid, ["FWHMA", "FWHMB", "PA"]]
    v = X.grid_eq_vectors(l0, b0).reshape(-1, 3)
    best = None
    for e in idx[250]:
        sm = cache.get(e["name"])
        if sm is None:
            sm = X.SrcMap(e, 250)
            lab, nlab = ndimage.label(~sm.valid, structure=np.ones((3, 3)))
            sizes = np.bincount(lab.ravel())
            sm.lab = lab
            sm.sizes = sizes
            cache[e["name"]] = sm
            # keep memory modest: only one or two maps at a time would be ideal, but 26 maps x 40MB is fine
        val, wv, px, py = sm.interp(v, with_value=False)
        nvalid = int((wv >= W_THR).sum())
        if nvalid > 0 and (best is None or nvalid > best[0] or (nvalid == best[0] and abs(sm.lon - l0) < abs(best[1].lon - l0))):
            best = (nvalid, sm, wv, px, py)
    nvalid, sm, wv, px, py = best
    bad_t = wv < W_THR
    inb = np.isfinite(px) & (px >= 0) & (px <= sm.W - 1) & (py >= 0) & (py <= sm.H - 1)
    r = dict(clump_id=cid, glon=l0, glat=b0, map=sm.name, nvalid_target=nvalid, n_invalid_target_px=int(bad_t.sum()),
            n_target_px_off_array=int((~inb).sum()),
            in_zero_buffer_set=bool(csv.set_index("clump_id").loc[cid, "in_zero_buffer_set"]),
            section=csv.set_index("clump_id").loc[cid, "section"],
            fwhmA=FA, fwhmB=FB)
    # invalid source neighbours of invalid in-bounds target pixels
    comp_labels = set()
    src_pix = []
    ii = np.where(bad_t & inb)[0]
    for k in ii:
        x0, y0 = int(np.floor(px[k])), int(np.floor(py[k]))
        for dx in (0, 1):
            for dy in (0, 1):
                xx, yy = min(x0 + dx, sm.W - 1), min(y0 + dy, sm.H - 1)
                if not sm.valid[yy, xx]:
                    comp_labels.add(int(sm.lab[yy, xx]))
                    src_pix.append((yy, xx))
    r["n_components"] = len(comp_labels)
    r["component_areas_src_px"] = ";".join(str(int(sm.sizes[c])) for c in sorted(comp_labels))
    # classify: touches array border?
    touches = []
    info = []
    for c in sorted(comp_labels):
        sl = ndimage.find_objects((sm.lab == c).astype(np.uint8))  # small only; giant ones handled by bbox of src px
        area = int(sm.sizes[c])
        if area > 200000:
            touch = True
            info.append((c, area, None))
            touches.append(True)
            continue
        ys, xs = np.where(sm.lab[max(0, min(p[0] for p in src_pix) - 400):min(sm.H, max(p[0] for p in src_pix) + 400),
                                 max(0, min(p[1] for p in src_pix) - 400):min(sm.W, max(p[1] for p in src_pix) + 400)] == c)
        oy = max(0, min(p[0] for p in src_pix) - 400)
        ox = max(0, min(p[1] for p in src_pix) - 400)
        ys = ys + oy
        xs = xs + ox
        touch = bool((ys.min() == 0) or (xs.min() == 0) or (ys.max() == sm.H - 1) or (xs.max() == sm.W - 1))
        touches.append(touch)
        info.append((c, area, (ys, xs)))
    r["any_component_touches_array_border"] = bool(any(touches)) or bool((~inb).any())
    r["classification"] = ("interior_hole" if not r["any_component_touches_array_border"]
                           else ("edge_and_hole" if (r["n_components"] > 1 or (~inb).any()) else "edge_region"))
    # ellipse overlap of hole pixels
    min_r = np.inf
    cent_r = np.nan
    n_in = 0
    ring_med = np.nan
    ring_max = np.nan
    ring_pct = np.nan
    ring_n = 0
    tot_hole_px = 0
    for (c, area, pix), tch in zip(info, touches):
        if pix is None:
            continue
        ys, xs = pix
        tot_hole_px += len(ys)
        vv = sm.pix0_to_eqvec(xs.astype(float), ys.astype(float))
        vg = X.eq2gal_vec(vv)
        xi, eta, _ = X.vec_to_tangent(vg, l0, b0)
        u, w = -xi * ASEC, eta * ASEC
        ins, rad = X.ellipse_inside(u, w, FA, FB, PA, 1.0)
        min_r = min(min_r, float(rad.min()))
        n_in += int(ins.sum())
        cent_r = float(X.ellipse_inside(np.mean(u), np.mean(w), FA, FB, PA, 1.0)[1])
        r["hole_centroid_offset_arcsec"] = float(np.hypot(np.mean(u), np.mean(w)))
        # surrounding brightness: valid pixels within 1..6 px of the hole
        y0, y1 = max(0, ys.min() - 10), min(sm.H, ys.max() + 11)
        x0, x1 = max(0, xs.min() - 10), min(sm.W, xs.max() + 11)
        m = np.zeros((y1 - y0, x1 - x0), bool)
        m[ys - y0, xs - x0] = True
        d1 = ndimage.binary_dilation(m, iterations=1)
        d6 = ndimage.binary_dilation(m, iterations=6)
        ring = d6 & ~d1 & sm.valid[y0:y1, x0:x1]
        vals = sm.img[y0:y1, x0:x1][ring]
        if vals.size:
            ring_n += vals.size
            ring_med = float(np.median(vals))
            ring_max = float(vals.max())
            allv = sm.img[sm.valid]
            ring_pct = float(np.mean(allv < ring_med))
    # in-grid invalid target pixels inside the FWHM ellipse
    U_T, V_T = X.target_uv_arcsec()
    ins_t, rad_t = X.ellipse_inside(U_T, V_T, FA, FB, PA, 1.0)
    r["n_invalid_target_px_inside_fwhm_ellipse"] = int((bad_t.reshape(50, 50) & ins_t).sum())
    r["n_invalid_target_px_in_1p5_ellipse"] = int((bad_t.reshape(50, 50) & X.ellipse_inside(U_T, V_T, FA, FB, PA, 1.5)[0]).sum())
    r["hole_total_src_px_from_components"] = int(sum(a for _, a, _ in info))
    r["hole_min_scaled_radius_in_350_ellipse_units"] = float(min_r) if np.isfinite(min_r) else None
    r["hole_overlaps_350_fwhm_ellipse"] = bool(n_in > 0) if np.isfinite(min_r) else None
    r["hole_src_px_inside_ellipse"] = n_in
    r["hole_centroid_scaled_radius"] = cent_r
    r["hole_equiv_diameter_arcsec"] = float(2 * np.sqrt(max(a for _, a, _ in info if a < 200000) / np.pi) * abs(sm.cdelt1) * 3600) \
        if any(a < 200000 for _, a, _ in info) else None
    r["ring_n_px"] = ring_n
    r["ring_median_MJy_sr"] = ring_med
    r["ring_max_MJy_sr"] = ring_max
    r["ring_median_pctile_of_map_valid_px"] = ring_pct
    r["map_median_valid_MJy_sr"] = float(np.median(sm.img[sm.valid][::50]))
    rows.append(r)

H = pd.DataFrame(rows)
# catalogue fluxes for train+validation parents only
el = pd.read_csv(X.ELIA, usecols=["id", "f250", "f350", "mass", "f70"])
H = H.merge(par[["clump_id", "pmw_glon_deg"]], on="clump_id")
tv_mask = H.pmw_glon_deg < 47
H = H.merge(el.rename(columns={"id": "clump_id"}), on="clump_id", how="left")
for c in ("f250", "f350", "mass", "f70"):
    H.loc[~tv_mask, c] = np.nan  # test-partition fluxes are not used
H.to_csv(X.EVID + "/checkG_holes_250.csv", index=False)

G = {}
G["n_incomplete_250_all_parents"] = int(len(H))
G["n_incomplete_250_by_section"] = H.section.value_counts().to_dict()
G["classification_counts"] = H.classification.value_counts().to_dict()
G["n_with_component_touching_array_border"] = int(H.any_component_touches_array_border.sum())
G["n_components_dist"] = H.n_components.value_counts().to_dict()
G["n_hole_overlaps_350_fwhm_ellipse"] = int((H.hole_overlaps_350_fwhm_ellipse == True).sum())  # noqa: E712
G["n_hole_within_1p5_ellipse_units"] = int((H.hole_min_scaled_radius_in_350_ellipse_units <= 1.5).sum())
G["n_hole_within_2p0_ellipse_units"] = int((H.hole_min_scaled_radius_in_350_ellipse_units <= 2.0).sum())
G["n_invalid_target_px_inside_fwhm_ellipse_gt0"] = int((H.n_invalid_target_px_inside_fwhm_ellipse > 0).sum())
G["min_scaled_radius_quantiles"] = {str(q): float(H.hole_min_scaled_radius_in_350_ellipse_units.quantile(q))
                                    for q in (0, 0.25, 0.5, 0.75, 1.0)}
G["hole_area_src_px_quantiles_(largest component per parent)"] = {}
areas = H.component_areas_src_px.map(lambda s: max(int(a) for a in str(s).split(";")) if isinstance(s, str) and s else np.nan)
G["hole_area_src_px_quantiles_(largest component per parent)"] = {str(q): float(areas.quantile(q)) for q in (0, .25, .5, .75, 1.0)}
G["n_invalid_target_px_quantiles"] = {str(q): float(H.n_invalid_target_px.quantile(q)) for q in (0, .25, .5, .75, 1.0)}
G["hole_equiv_diameter_arcsec_quantiles"] = {str(q): float(H.hole_equiv_diameter_arcsec.quantile(q)) for q in (0, .25, .5, .75, 1.0)}
G["ring_median_MJy_sr_quantiles"] = {str(q): float(H.ring_median_MJy_sr.quantile(q)) for q in (0, .25, .5, .75, 1.0)}
G["ring_median_pctile_quantiles"] = {str(q): float(H.ring_median_pctile_of_map_valid_px.quantile(q)) for q in (0, .25, .5, .75, 1.0)}
G["ring_median_over_map_median_quantiles"] = {str(q): float((H.ring_median_MJy_sr / H.map_median_valid_MJy_sr).quantile(q)) for q in (0, .25, .5, .75, 1.0)}
G["fraction_ring_median_above_90th_pctile_of_map"] = float((H.ring_median_pctile_of_map_valid_px >= 0.9).mean())
G["fraction_ring_median_above_99th_pctile_of_map"] = float((H.ring_median_pctile_of_map_valid_px >= 0.99).mean())
G["fraction_where_clump_is_one_of_several_in_same_hole"] = None

# ------------------------------------------------------------------ Part 2: fluxes
sections = np.where(par.pmw_glon_deg < 17, "validation", np.where(par.pmw_glon_deg < 47, "train", "test"))
A = par[["clump_id", "pmw_glon_deg"]].copy()
A["section"] = sections
A = A.merge(csv[["clump_id", "single_complete_250", "single_all5", "main_sample_eligible", "in_zero_buffer_set",
                 "section_support_pass"]], on="clump_id")
G["counts_only_test_partition"] = dict(
    n_test_parents=int((A.section == "test").sum()),
    n_test_incomplete_250=int(((A.section == "test") & ~A.single_complete_250).sum()),
    n_test_single_incomplete_any_band=int(((A.section == "test") & ~A.single_all5).sum()),
    n_test_not_main_sample_eligible=int(((A.section == "test") & ~A.main_sample_eligible).sum()),
    n_test_top_f250_lost="not computed (test fluxes not read)")
TV = A[A.section != "test"].merge(el.rename(columns={"id": "clump_id"}), on="clump_id", how="left")
TV["mass_pos"] = TV.mass.where(TV.mass > 0)
G["n_train_validation_parents"] = int(len(TV))
G["n_negative_or_zero_mass"] = int((TV.mass <= 0).sum())
cohorts = {
    "incomplete_250_single_map": ~TV.single_complete_250,
    "incomplete_any_band_single_map": ~TV.single_all5,
    "not_main_sample_eligible_any_reason": ~TV.main_sample_eligible,
}
G["cohort_sizes_train_val"] = {k: int(v.sum()) for k, v in cohorts.items()}
G["n_retained_main_sample_eligible_train_val"] = int(TV.main_sample_eligible.sum())
qrows = []
Q = [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
G["flux_comparison"] = {}
for fl in ("f250", "f350", "mass_pos"):
    ret = TV.loc[TV.main_sample_eligible, fl].dropna()
    G["flux_comparison"][fl] = {"retained_n": int(len(ret)), "retained_quantiles": {str(q): float(ret.quantile(q)) for q in Q}}
    for cn, mask in cohorts.items():
        ex = TV.loc[mask, fl].dropna()
        mw = stats.mannwhitneyu(ex, ret, alternative="two-sided")
        # probability of superiority P(excluded > retained)
        ps = mw.statistic / (len(ex) * len(ret))
        G["flux_comparison"][fl][cn] = {"n": int(len(ex)), "quantiles": {str(q): float(ex.quantile(q)) for q in Q},
                                         "median_ratio_excluded_over_retained": float(ex.median() / ret.median()),
                                         "mannwhitney_p": float(mw.pvalue), "prob_excluded_gt_retained": float(ps),
                                         "n_nonfinite_dropped": int(mask.sum() - len(ex))}
        for q in Q:
            qrows.append(dict(flux=fl, cohort=cn, quantile=q, excluded=float(ex.quantile(q)), retained=float(ret.quantile(q)),
                              n_excluded=len(ex), n_retained=len(ret)))
pd.DataFrame(qrows).to_csv(X.EVID + "/checkG_flux_quantiles.csv", index=False)
# top 1% / 5% lost
G["top_tail_loss"] = {}
for fl in ("f250", "f350", "mass_pos", "f70"):
    s = TV[fl].dropna()
    base = {}
    for frac in (0.01, 0.05):
        thr = s.quantile(1 - frac)
        top = TV[TV[fl] >= thr]
        ent = {}
        for cn, mask in list(cohorts.items()):
            k = int(mask[top.index].sum())
            n = len(top)
            ci = stats.binomtest(k, n).proportion_ci(method="exact")
            ent[cn] = dict(k_lost=k, n_top=n, frac=k / n, ci95_exact=[ci.low, ci.high])
        overall = {cn: float(mask.mean()) for cn, mask in cohorts.items()}
        base[str(frac)] = dict(threshold=float(thr), by_cohort=ent, overall_loss_rate_train_val=overall,
                               top_k_ids_lost_250=[int(c) for c in top.loc[~top.single_complete_250, "clump_id"]])
    G["top_tail_loss"][fl] = base
# how many of the excluded-at-250 parents have the very largest f350 / mass
G["rank_of_excluded_250_in_f350_(percentile)_quantiles"] = {
    str(q): float(TV.f350.rank(pct=True)[~TV.single_complete_250].quantile(q)) for q in (0, .25, .5, .75, 1)}
G["rank_of_excluded_250_in_f250_(percentile)_quantiles"] = {
    str(q): float(TV.f250.rank(pct=True)[~TV.single_complete_250].quantile(q)) for q in (0, .25, .5, .75, 1)}
G["f250_nan_among_excluded_250"] = int(TV.loc[~TV.single_complete_250, "f250"].isna().sum())

# ------------------------------------------------------------------ Part 3: labels
lab = []
for sp in ("train", "validation"):
    y = pd.read_csv("%s/y_%s_buffer_0arcmin.csv" % (X.ASSEMBLY, sp))
    lab.append(y[["clump_id", "cell_D__has_detected_yso", "cell_D__binary_class", "cell_D__eligible_presence",
                  "cell_D__eligible_binary_class"]])
lab = pd.concat(lab)
L = TV.merge(lab, on="clump_id", how="inner")  # zero-buffer train/validation clumps with labels
G["n_train_val_with_labels"] = int(len(L))
G["n_train_val_parents_without_labels_(outside_zero_buffer_set)"] = int(len(TV) - len(L))
G["n_without_labels_by_cohort"] = {cn: int((mask & ~TV.clump_id.isin(L.clump_id)).sum()) for cn, mask in cohorts.items()}


def composition(sub):
    pres = sub[sub.cell_D__eligible_presence == True]  # noqa: E712
    b = sub[sub.cell_D__eligible_binary_class == True]  # noqa: E712
    return dict(n=int(len(sub)), n_presence_eligible=int(len(pres)), n_presence1=int((pres.cell_D__has_detected_yso == 1).sum()),
                n_presence0=int((pres.cell_D__has_detected_yso == 0).sum()),
                n_presence_null=int((sub.cell_D__eligible_presence != True).sum()),  # noqa: E712
                n_binary_eligible=int(len(b)), n_binary1=int((b.cell_D__binary_class == 1).sum()),
                n_binary0=int((b.cell_D__binary_class == 0).sum()))


def wilson(k, n):
    if n == 0:
        return [None, None]
    ci = stats.binomtest(k, n).proportion_ci(method="wilson")
    return [float(ci.low), float(ci.high)]


G["labels"] = {}
ret = L[L.main_sample_eligible]
cr = composition(ret)
cr["presence1_frac"] = cr["n_presence1"] / cr["n_presence_eligible"]
cr["presence1_wilson95"] = wilson(cr["n_presence1"], cr["n_presence_eligible"])
cr["binary1_frac_of_binary_eligible"] = cr["n_binary1"] / cr["n_binary_eligible"]
cr["binary1_wilson95"] = wilson(cr["n_binary1"], cr["n_binary_eligible"])
G["labels"]["retained"] = cr
for cn, mask in cohorts.items():
    sub = L[mask[L.index.map(lambda i: True)].values] if False else L[L.clump_id.isin(TV.loc[mask, "clump_id"])]
    c = composition(sub)
    c["presence1_frac"] = c["n_presence1"] / c["n_presence_eligible"] if c["n_presence_eligible"] else None
    c["presence1_wilson95"] = wilson(c["n_presence1"], c["n_presence_eligible"])
    c["binary1_frac_of_binary_eligible"] = c["n_binary1"] / c["n_binary_eligible"] if c["n_binary_eligible"] else None
    c["binary1_wilson95"] = wilson(c["n_binary1"], c["n_binary_eligible"])
    if c["n_presence_eligible"] and cr["n_presence_eligible"]:
        t = [[c["n_presence1"], c["n_presence0"]], [cr["n_presence1"], cr["n_presence0"]]]
        c["fisher_presence_p"] = float(stats.fisher_exact(t)[1])
    if c["n_binary_eligible"] and cr["n_binary_eligible"]:
        t = [[c["n_binary1"], c["n_binary0"]], [cr["n_binary1"], cr["n_binary0"]]]
        c["fisher_binary_p"] = float(stats.fisher_exact(t)[1])
    G["labels"][cn] = c
with open(X.EVID + "/checkG_bright_loss.json", "w") as f:
    json.dump(G, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(G, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:16000])
