"""v2 check, step 3 (restartable): my own per-parent rule table (strict A / option B / option C, chosen map per band in v1.1 section-B order,
invalid pixels in the ellipse, interior-hole vs map-edge, A/B/C membership, reasons, section support) from v02_candidates.csv.gz, compared
with the v2 cutout_manifest.csv on every shared column for all 17,596 parents.   Run: python -B -I v03_rule_table.py
Writes v03_my_rule_table.csv, v03_manifest_comparison.json
"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X

BANDS = X.BANDS
par = pd.read_csv(X.PARENTS)
N = len(par)
l = par.pmw_glon_deg.values
b_ = par.pmw_glat_deg.values
C = pd.read_csv(X.EVID + "/v02_candidates.csv.gz")
U = pd.read_csv(X.EVID + "/v02_union.csv")
theirs = pd.read_csv(X.V2OUT + "/cutout_manifest.csv", float_precision="round_trip")
assert (theirs.clump_id.values == par.clump_id.values).all()
R = {}
# ---------------------------------------------------------------- per parent-band assembly
Cw = C[C.in_window].copy()
Cw["complete"] = Cw.n_valid == 2500
Cw["band_pass"] = (Cw.n_invalid_ellipse == 0) & (Cw.n_edge8 == 0)
grp = {k: g for k, g in Cw.groupby(["clump_id", "band"])}
rows = []
for i, cid in enumerate(par.clump_id.values):
    r = dict(clump_id=int(cid))
    for bd in BANDS:
        g = grp.get((int(cid), bd))
        if g is None:
            r.update({f"map_{bd}": None, f"n_cand_{bd}": 0})
            continue
        r[f"n_cand_{bd}"] = len(g)
        comp = g[g.complete]
        r[f"n_complete_cand_{bd}"] = len(comp)
        r[f"n_cand_B_pass_{bd}"] = int(g.band_pass.sum())
        withv = g[g.n_valid > 0]
        if len(comp):
            ch = comp.sort_values(["dlon", "lon"]).iloc[0]
            rule = "complete_nearest"
            v1 = ch
        elif len(withv):
            ch = withv.sort_values(["n_invalid_ellipse", "n_valid", "dlon", "lon"], ascending=[True, False, True, True]).iloc[0]
            rule = "B_order"
            v1 = withv.sort_values(["n_valid", "dlon", "lon"], ascending=[False, True, True]).iloc[0]
        else:
            ch = None
            rule = "none"
            v1 = None
        r[f"no_valid_{bd}"] = ch is None
        if ch is None:
            continue
        r[f"map_{bd}"] = ch["map"]
        r[f"field_lon_{bd}"] = float(ch.lon)
        r[f"map_rule_{bd}"] = rule
        r[f"n_valid_{bd}"] = int(ch.n_valid)
        r[f"n_invalid_{bd}"] = 2500 - int(ch.n_valid)
        r[f"n_invalid_ellipse_{bd}"] = int(ch.n_invalid_ellipse)
        r[f"n_edge_{bd}"] = int(ch.n_edge8)
        r[f"n_interior_{bd}"] = 2500 - int(ch.n_valid) - int(ch.n_edge8)
        r[f"n_edge4_{bd}"] = int(ch.n_edge4)
        r[f"n_edge_in_ellipse_{bd}"] = int(ch.n_edge8_in_ellipse)
        r[f"filled_frac_{bd}"] = round((2500 - int(ch.n_valid)) / 2500, 4)
        r[f"fill_gt5pct_{bd}"] = (2500 - int(ch.n_valid)) / 2500 > 0.05
        r[f"v1_map_{bd}"] = v1["map"]
        r[f"map_differs_v1_{bd}"] = v1["map"] != ch["map"]
        r[f"B_pass_if_v1_map_{bd}"] = bool(v1.n_invalid_ellipse == 0 and v1.n_edge8 == 0)
        r[f"complete_{bd}"] = int(ch.n_valid) == 2500
        r[f"hole_in_ellipse_{bd}"] = int(ch.n_invalid_ellipse) > 0
        r[f"map_edge_{bd}"] = int(ch.n_edge8) > 0
        r[f"map_edge4_{bd}"] = int(ch.n_edge4) > 0
        r[f"band_B_ok_{bd}"] = (not r[f"hole_in_ellipse_{bd}"]) and (not r[f"map_edge_{bd}"])
        r[f"band_class_{bd}"] = ("complete" if r[f"complete_{bd}"] else ("edge" if r[f"map_edge_{bd}"] else "interior_holes_only"))
        r[f"n_missing_union_{bd}"] = int(U[f"n_missing_union_{bd}"].values[i])
        r[f"_any_pass_{bd}"] = bool(g.band_pass.any())
    rows.append(r)
M = pd.DataFrame(rows)
# section and support
sect = np.where(l < 17, "validation", np.where(l < 47, "train", "test"))
lo = np.where(sect == "validation", 10.0, np.where(sect == "train", 17.0, 47.0))
hi = np.where(sect == "validation", 17.0, np.where(sect == "train", 47.0, 60.0))
half = (75.0 + X.GUARD_AS) / 3600.0
M["section"] = sect
half_l = half / np.cos(np.radians(b_))  # longitude half-extent of the square+guard on the sphere (cos b widening)
M["support_glon_min"] = l - half_l
M["support_glon_max"] = l + half_l
M["support_glat_min"] = b_ - half
M["support_glat_max"] = b_ + half
M["section_support_pass"] = (M.support_glon_min >= lo) & (M.support_glon_max <= hi)
M["section_support_pass_plain_box"] = ((l - half) >= lo) & ((l + half) <= hi)
U_T, V_T = X.target_uv_arcsec()
M["n_ellipse_pixels"] = [int((X.ellipse_inside(U_T, V_T, par.FWHMA.values[i], par.FWHMB.values[i], par.PA.values[i], 1.0)[1] ** 2 <= 1 + 1e-12).sum()) for i in range(N)]
for c in ("pmw_glon_deg", "pmw_glat_deg", "FWHMA", "FWHMB", "PA"):
    M[c] = par[c].values
# zero-buffer membership from the assembly ids files (ids only)
zb = {}
for sc in ("train", "validation", "test"):
    for c in pd.read_csv("%s/ids_%s_buffer_0arcmin.csv" % (X.ASSEMBLY, sc)).clump_id.astype(int):
        zb[c] = sc
M["zero_buffer_partition"] = [zb.get(int(c)) for c in M.clump_id]
M["in_zero_buffer_set"] = M.zero_buffer_partition.notna()
v1 = pd.read_csv(X.V1OUT + "/footprint_coverage_manifest.csv", usecols=["clump_id", "status"])
M["v1_nov_incomplete"] = (v1.status.values != "complete")
# clump-level
cmp_ = lambda pre: np.column_stack([M[f"{pre}_{bd}"].values for bd in BANDS])
M["strict_coverage"] = np.all(cmp_("complete"), axis=1)
M["B_rule1_pass"] = np.all(np.column_stack([M[f"n_invalid_ellipse_{bd}"].values == 0 for bd in BANDS]), axis=1)
M["B_rule2_pass"] = np.all(np.column_stack([M[f"n_edge_{bd}"].values == 0 for bd in BANDS]), axis=1)
M["B_coverage"] = M.B_rule1_pass & M.B_rule2_pass
M["B_coverage_edge4"] = M.B_rule1_pass & np.all(np.column_stack([M[f"n_edge4_{bd}"].values == 0 for bd in BANDS]), axis=1)
M["C_fillable"] = ~np.any(cmp_("no_valid"), axis=1)
M["strict_A"] = M.strict_coverage & M.section_support_pass
M["B_pass"] = M.B_coverage & M.section_support_pass
M["C_pass"] = M.section_support_pass
M["C_pass_fillable"] = M.C_pass & M.C_fillable
M["recovered_B"] = M.B_pass & ~M.strict_A
M["B_but_not_strict_coverage"] = M.B_coverage & ~M.strict_coverage
M["any_map_differs_v1"] = np.any(cmp_("map_differs_v1"), axis=1)
M["B_coverage_if_v1_maps"] = np.all(np.column_stack([
    (M[f"B_pass_if_v1_map_{bd}"].values) for bd in BANDS]), axis=1)
M["max_filled_frac"] = np.max(np.column_stack([M[f"filled_frac_{bd}"].values for bd in BANDS]), axis=1)
M["fill_gt5pct_any"] = np.any(cmp_("fill_gt5pct"), axis=1)
M["n_bands_with_holes"] = np.sum(~cmp_("complete").astype(bool), axis=1)
M["B_rescued_by_other_map"] = (~M.B_coverage) & np.all(np.column_stack([M[f"_any_pass_{bd}"].values for bd in BANDS]), axis=1)
def reason(row, mode):
    if not row.section_support_pass:
        return "section_support_fail"
    toks = []
    for bd in BANDS:
        if mode == "strict" and not row[f"complete_{bd}"]:
            toks.append(f"incomplete:{bd}")
        if mode == "B":
            if row[f"n_invalid_ellipse_{bd}"] > 0:
                toks.append(f"hole_in_ellipse:{bd}")
            if row[f"n_edge_{bd}"] > 0:
                toks.append(f"map_edge:{bd}")
    return ";".join(toks) if toks else "included"
M["reason_strict"] = M.apply(lambda r: reason(r, "strict"), axis=1)
M["reason_B"] = M.apply(lambda r: reason(r, "B"), axis=1)
M["reason_C"] = np.where(M.section_support_pass, "included", "section_support_fail")
M.drop(columns=[c for c in M.columns if c.startswith("_any_pass")]).to_csv(X.EVID + "/v03_my_rule_table.csv", index=False)


# ---------------------------------------------------------------- comparison with the v2 manifest
ren = {}
for bd in BANDS:
    ren.update({f"n_cand_{bd}": f"n_candidate_maps_{bd}", f"n_complete_cand_{bd}": f"n_complete_maps_{bd}", f"v1_map_{bd}": f"v1_rule_map_{bd}",
                f"n_missing_union_{bd}": f"n_missing_everywhere_{bd}"})
ren.update({"strict_A": "incl_A", "B_pass": "incl_B", "C_pass_fillable": "incl_C", "reason_strict": "reason_A"})
M2 = M.rename(columns=ren)
M2["union_complete_70"] = M2.n_missing_everywhere_70 == 0
for bd in BANDS:
    M2[f"union_complete_{bd}"] = M2[f"n_missing_everywhere_{bd}"] == 0
M2["sample"] = np.where(M.strict_A, "A", np.where(M.B_pass, "B", np.where(M.C_pass_fillable, "C", "none")))
M2["status"] = np.where(M.strict_A, "included_A", np.where(M.B_pass, "included_B_not_A", np.where(M.C_pass_fillable, "included_C_only", "excluded_section_support")))
M2["n_bands_filled"] = np.sum(np.column_stack([M[f"n_invalid_{bd}"].values > 0 for bd in BANDS]), axis=1)
cols = [c for c in M2.columns if c in theirs.columns and c != "clump_id"]
mism = {}
for c in cols:
    a = M2[c].values; t = theirs[c].values
    if M2[c].dtype.kind == "f":
        bad = ~(np.isclose(a.astype(float), t.astype(float), atol=5e-7 if "support" in c else 5e-5, rtol=0) | (pd.isna(a) & pd.isna(t)))
    elif M2[c].dtype == object:
        bad = ~((pd.Series(a).fillna("NA").values == pd.Series(t).fillna("NA").values))
    else:
        bad = a != t
    if bad.any():
        mism[c] = dict(n=int(bad.sum()), clump_ids=[int(x) for x in M2.clump_id.values[bad][:40]])
R["columns_compared"] = len(cols); R["rows"] = int(len(M2)); R["cells"] = int(len(cols) * len(M2))
R["columns_with_mismatches"] = mism
R["total_mismatching_cells"] = int(sum(v["n"] for v in mism.values()))
R["columns_compared_list"] = cols
R["counts_mine"] = {sc: dict(n=int((M.section == sc).sum()), support=int(M[M.section == sc].section_support_pass.sum()), A=int(M[M.section == sc].strict_A.sum()),
                              B=int(M[M.section == sc].B_pass.sum()), C=int(M[M.section == sc].C_pass_fillable.sum())) for sc in ("validation", "train", "test")}
R["nesting_A_in_B_in_C"] = bool((~M.strict_A | M.B_pass).all() and (~M.B_pass | M.C_pass_fillable).all())
R["n_A_not_B"] = int((M.strict_A & ~M.B_pass).sum()); R["n_B_not_C"] = int((M.B_pass & ~M.C_pass_fillable).sum())
R["map_choice_differs_from_v1_rule_clumps"] = [int(x) for x in M[M.any_map_differs_v1].clump_id]
json.dump(R, open(X.EVID + "/v03_manifest_comparison.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: R[k] for k in R if k != "columns_compared_list"}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:3500])
