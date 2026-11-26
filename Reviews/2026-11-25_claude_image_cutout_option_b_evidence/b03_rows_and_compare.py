"""Option-B check, step 3 (item 1): assemble my own per-parent rule table (strict A / option B / option C, chosen
map per band in policy v1.1 section-B order, invalid pixels inside the ellipse, interior-hole vs map-edge status
with 8- and 4-connectivity, B inclusion) from b02_candidates.csv.gz, then compare EVERY row and column with
rule_b_all.csv and the candidate rows with rule_b_candidates.csv.gz.
Writes b03_my_rule_table.csv, check1_row_comparison.json, check1_mismatch_rows.csv
Run: python -B -I b03_rows_and_compare.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

BANDS = X.BANDS
par = pd.read_csv(X.PARENTS)
N = len(par)
l = par.pmw_glon_deg.values
b_ = par.pmw_glat_deg.values
C = pd.read_csv(X.EVID + "/b02_candidates.csv.gz")
U = pd.read_csv(X.EVID + "/b02_union.csv")
theirs = pd.read_csv(X.OPTB_OUT + "/rule_b_all.csv")
tc = pd.read_csv(X.OPTB_OUT + "/rule_b_candidates.csv.gz")
assert (theirs.clump_id.values == par.clump_id.values).all()

# ---------------------------------------------------------------- candidate-level comparison (166,226 rows)
tc = tc.rename(columns={"tile": "map"})
m = C.merge(tc, on=["clump_id", "band", "map"], how="outer", suffixes=("", "_t"), indicator=True)
R = {}
R["candidate_rows_mine"] = int(len(C))
R["candidate_rows_theirs"] = int(len(tc))
R["candidate_rows_only_mine"] = int((m._merge == "left_only").sum())
R["candidate_rows_only_theirs"] = int((m._merge == "right_only").sum())
both = m[m._merge == "both"]
cmpc = {}
for mine, th in (("n_valid", "n_valid_t"), ("n_invalid_ellipse", "n_invalid_ellipse_t"), ("n_edge8", "n_edge"),
                 ("n_edge4", "n_edge4_t"), ("n_edge8_in_ellipse", "n_edge_in_ellipse")):
    bad = both[both[mine] != both[th]]
    cmpc[mine] = dict(n_mismatch=int(len(bad)), clumps=sorted(set(bad.clump_id.astype(int)))[:30])
n_interior_mine = (2500 - both.n_valid) - both.n_edge8
bad = both[n_interior_mine != both.n_interior]
cmpc["n_interior(=n_invalid-n_edge8)"] = dict(n_mismatch=int(len(bad)), clumps=sorted(set(bad.clump_id.astype(int)))[:30])
R["candidate_level_columns"] = cmpc
R["candidate_level_edge_w0_vs_edge8_rows_differing"] = int((C.n_edge_w0 != C.n_edge8).sum())
R["candidate_level_edge4_vs_edge8_rows_differing_mine"] = int((C.n_edge4 != C.n_edge8).sum())
R["candidate_rows_outside_4deg_window"] = int((~C.in_window).sum())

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
M.drop(columns=[c for c in M.columns if c.startswith("_any_pass")]).to_csv(X.EVID + "/b03_my_rule_table.csv", index=False)

# ---------------------------------------------------------------- row-by-row comparison with rule_b_all.csv
cols = [c for c in M.columns if c in theirs.columns and c != "clump_id"]
mism = {}
rows_out = []
for c in cols:
    a = M[c].values
    t = theirs[c].values
    if M[c].dtype.kind == "f":
        bad = ~(np.isclose(a.astype(float), t.astype(float), atol=5e-7 if "support" in c else 5e-5, rtol=0) |
                (pd.isna(a) & pd.isna(t)))
    elif M[c].dtype == object or str(M[c].dtype) == "string":
        bad = ~((pd.Series(a).fillna("NA").values == pd.Series(t).fillna("NA").values))
    else:
        bad = a != t
    if bad.any():
        mism[c] = dict(n=int(bad.sum()), clump_ids=[int(x) for x in M.clump_id.values[bad][:40]])
        for k in np.where(bad)[0][:200]:
            rows_out.append(dict(column=c, clump_id=int(M.clump_id.values[k]), mine=str(a[k]), theirs=str(t[k])))
R["columns_compared"] = len(cols)
R["rows_compared"] = int(len(M))
R["cells_compared"] = int(len(cols) * len(M))
R["columns_with_mismatches"] = mism
R["support_box_max_abs_diff_deg"] = {c: float(np.abs(M[c].values - theirs[c].values).max()) for c in ("support_glon_min", "support_glon_max", "support_glat_min", "support_glat_max")}
R["section_support_pass_plain_box_vs_theirs_mismatch"] = int((M.section_support_pass_plain_box.values != theirs.section_support_pass.values).sum())
R["columns_not_computed_by_me"] = [c for c in theirs.columns if c not in M.columns]
R["total_mismatching_cells"] = int(sum(v["n"] for v in mism.values()))
pd.DataFrame(rows_out).to_csv(X.EVID + "/check1_mismatch_rows.csv", index=False)
# headline for 'parents incomplete in any band'
inc = M[~M.strict_coverage]
R["n_parents_incomplete_any_band_mine"] = int(len(inc))
R["n_parents_incomplete_any_band_theirs"] = int((~theirs.strict_coverage).sum())
R["same_set_incomplete"] = bool((inc.clump_id.values == theirs.clump_id.values[~theirs.strict_coverage.values]).all())
t_inc = theirs[~theirs.strict_coverage]
sub = {}
for c in cols:
    a = inc[c].values
    t = t_inc[c].values
    if inc[c].dtype.kind == "f":
        bad = ~(np.isclose(a.astype(float), t.astype(float), atol=5e-5, rtol=0) | (pd.isna(a) & pd.isna(t)))
    elif inc[c].dtype == object:
        bad = ~((pd.Series(a).fillna("NA").values == pd.Series(t).fillna("NA").values))
    else:
        bad = a != t
    if bad.any():
        sub[c] = [int(x) for x in inc.clump_id.values[bad]]
R["mismatches_restricted_to_incomplete_parents"] = sub
R["incomplete_parents_summary"] = dict(
    n=int(len(inc)), B_pass=int(inc.B_pass.sum()), B_coverage=int(inc.B_coverage.sum()),
    n_hole_in_ellipse_any_band=int((~inc.B_rule1_pass).sum()), n_map_edge_any_band=int((~inc.B_rule2_pass).sum()),
    n_with_edge4_differing=int((inc.B_coverage != inc.B_coverage_edge4).sum()),
    bands_failing_hole=int(sum((M[f"n_invalid_ellipse_{bd}"] > 0).sum() for bd in BANDS)),
    bands_failing_hole_by_band={str(bd): int((M[f"n_invalid_ellipse_{bd}"] > 0).sum()) for bd in BANDS},
    bands_with_edge_by_band={str(bd): int((M[f"n_edge_{bd}"] > 0).sum()) for bd in BANDS},
    n_map_choice_differs_from_v1_rule_parent_bands=int(sum(M[f"map_differs_v1_{bd}"].sum() for bd in BANDS)),
    clumps_with_map_differs=M[M.any_map_differs_v1].clump_id.astype(int).tolist(),
    B_rescued_by_other_map=int(M.B_rescued_by_other_map.sum()))
json.dump(R, open(X.EVID + "/check1_row_comparison.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:9000])
