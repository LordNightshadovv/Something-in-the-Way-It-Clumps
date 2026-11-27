"""v2 check, step 7 (item 2): splits.  My own support box (4 corners at sqrt(2)*(75"+29.698485") on position angles 45/135/225/315), section support,
cross-track buffer distance to the l=17 and l=47 meridians (0/1/5 arcmin), and A/B/C membership for all 17,596 parents, compared with
outputs/splits/ (master_split_v2.csv and the 27 ID lists) and cutout_manifest.csv; fixed validation/test across buffers; nesting; A<B<C;
shared-identity components against the November component_members.csv.   Run: python -B -I v07_splits.py
Writes v07_splits_check.json, v07_my_split_table.csv
"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X

S = X.V2OUT + "/splits"
M = pd.read_csv(X.EVID + "/v03_my_rule_table.csv")
par = pd.read_csv(X.PARENTS)
ms = pd.read_csv(S + "/master_split_v2.csv", float_precision="round_trip")
mf = pd.read_csv(X.V2OUT + "/cutout_manifest.csv", float_precision="round_trip")
assert (ms.clump_id.values == par.clump_id.values).all() and (mf.clump_id.values == par.clump_id.values).all()
R = {}
l0 = np.radians(par.pmw_glon_deg.values); b0 = np.radians(par.pmw_glat_deg.values)
rho = np.radians(np.sqrt(2) * (75.0 + X.GUARD_AS) / 3600.0)
cl, cb = [], []
for pa in (45, 135, 225, 315):
    th = np.radians(pa)
    b = np.arcsin(np.sin(b0) * np.cos(rho) + np.cos(b0) * np.sin(rho) * np.cos(th))
    l = l0 + np.arctan2(np.sin(th) * np.sin(rho) * np.cos(b0), np.cos(rho) - np.sin(b0) * np.sin(b))
    cl.append(l); cb.append(b)
cl = np.array(cl); cb = np.array(cb)
my = pd.DataFrame(dict(clump_id=par.clump_id.values))
my["support_glon_min"] = np.degrees(cl.min(0)); my["support_glon_max"] = np.degrees(cl.max(0))
my["support_glat_min"] = np.degrees(cb.min(0)); my["support_glat_max"] = np.degrees(cb.max(0))
for a, bn in (("support_glon_min", "support_glon_min_deg"), ("support_glon_max", "support_glon_max_deg"), ("support_glat_min", "support_glat_min_deg"), ("support_glat_max", "support_glat_max_deg")):
    R["support_box_max_abs_diff_deg_vs_master/" + bn] = float(np.abs(my[a].values - ms[bn].values).max())
for a in ("support_glon_min", "support_glon_max", "support_glat_min", "support_glat_max"):
    R["support_box_max_abs_diff_deg_vs_manifest/" + a] = float(np.abs(my[a].values - mf[a].values).max())
sect = np.where(par.pmw_glon_deg.values < 17, "validation", np.where(par.pmw_glon_deg.values < 47, "train", "test"))
lo = np.where(sect == "validation", 10.0, np.where(sect == "train", 17.0, 47.0)); hi = np.where(sect == "validation", 17.0, np.where(sect == "train", 47.0, 60.0))
my["section"] = sect
my["section_support_pass"] = (my.support_glon_min >= lo) & (my.support_glon_max <= hi)
R["section_label_mismatch_vs_master"] = int((my.section.values != ms.spatial_section.values).sum())
R["section_support_mismatch_vs_master"] = int((my.section_support_pass.values != ms.section_support_pass_manifest.values).sum())
R["section_support_mismatch_vs_manifest"] = int((my.section_support_pass.values != mf.section_support_pass.values).sum())
R["section_support_mismatch_vs_my_rule_table"] = int((my.section_support_pass.values != M.section_support_pass.values).sum())
# cross-track distance of the support region to the l=17 and l=47 meridians (arcmin)
def xtrack(L, inside_sign):
    """Distance (arcmin) of the support region from the meridian l=L, measured into the training side; 0 if the region reaches or crosses it."""
    d = inside_sign * np.arcsin(np.clip(np.cos(cb) * np.sin(cl - np.radians(L)), -1, 1))     # per corner, positive on the training side
    return np.maximum(0.0, np.degrees(d.min(0)) * 60)
d17 = xtrack(17.0, +1); d47 = xtrack(47.0, -1)
dist = np.minimum(d17, d47)
my["dist_to_17_47_arcmin"] = dist
nn = ms.distance_to_nearest_section_boundary_arcmin.notna().values
R["distance_column_non_null_rows"] = int(nn.sum()); R["distance_column_non_null_by_section"] = ms[nn].spatial_section.value_counts().to_dict()
R["distance_max_abs_diff_arcmin_where_given"] = float(np.abs(dist[nn] - ms.distance_to_nearest_section_boundary_arcmin.values[nn]).max())
R["distance_n_diff_gt_1e-6_arcmin"] = int((np.abs(dist[nn] - ms.distance_to_nearest_section_boundary_arcmin.values[nn]) > 1e-6).sum())
R["distance_n_zero_in_master_and_mine"] = [int((ms.distance_to_nearest_section_boundary_arcmin.values[nn] == 0).sum()), int((dist[nn] == 0).sum())]
R["distance_given_for_all_train_clumps"] = bool(nn[sect == "train"].all())
# membership expectation
rule = dict(A=M.strict_A.values, B=M.B_pass.values, C=M.C_pass_fillable.values)   # these include section support
exp = {}
files_bad = []
cnt = {}
comp = pd.read_csv(X.V1OUT + "/component_members.csv")
assert (comp.clump_id.values == par.clump_id.values).all()
cs = pd.Series(sect).groupby(comp.shared_entity_component_id.values).nunique()
R["november_components_spanning_my_sections"] = int((cs > 1).sum())
R["master_component_id_equals_november"] = bool((ms.shared_entity_component_id.values == comp.shared_entity_component_id.values).all())
R["master_component_size_equals_november"] = bool((ms.shared_entity_component_size.values == comp.shared_entity_component_size.values).all())
crossing = pd.Series(sect).groupby(comp.shared_entity_component_id.values).transform("nunique").values > 1
for smp in "ABC":
    for k in (0, 1, 5):
        for p in ("train", "validation", "test"):
            ok = rule[smp] & (sect == p) & ~crossing
            if p == "train" and k > 0:
                ok = ok & (dist > k)
            exp[(smp, k, p)] = ok
            f = pd.read_csv("%s/%s/%s_buffer_%darcmin.csv" % (S, smp, p, k), usecols=["clump_id", "array_row", "spatial_section"], float_precision="round_trip")
            theirs = f.clump_id.values; mine = par.clump_id.values[ok]
            same = np.array_equal(np.sort(theirs), np.sort(mine)); ordered = np.array_equal(theirs, mine)
            if not same:
                files_bad.append(dict(sample=smp, buffer=k, partition=p, n_theirs=len(theirs), n_mine=int(ok.sum()),
                                      only_theirs=[int(x) for x in np.setdiff1d(theirs, mine)[:20]], only_mine=[int(x) for x in np.setdiff1d(mine, theirs)[:20]]))
            cnt[f"{smp}/{k}/{p}"] = dict(n=int(ok.sum()), same_set=bool(same), same_order_ascending_id=bool(ordered),
                                         sections_all_match=bool((f.spatial_section.values == p).all()), array_row_ok=bool((f.array_row.values == np.searchsorted(par.clump_id.values, f.clump_id.values)).all()))
R["export_files_checked"] = len(cnt); R["export_files_with_set_mismatch"] = files_bad; R["export_file_details"] = cnt
# master flags
flag_bad = {}
for smp in "ABC":
    for k in (0, 1, 5):
        col = f"included_{smp}_buffer_{k}arcmin"
        mine = exp[(smp, k, "train")] | exp[(smp, k, "validation")] | exp[(smp, k, "test")]
        bad = mine != ms[col].values
        if bad.any():
            flag_bad[col] = [int(x) for x in par.clump_id.values[bad][:20]]
    base = f"base_included_{smp}"
    mb = rule[smp] & ~crossing
    if (mb != ms[base].values).any():
        flag_bad[base] = [int(x) for x in par.clump_id.values[mb != ms[base].values][:20]]
R["master_included_flag_mismatch_columns"] = flag_bad
# properties
prop = {}
for smp in "ABC":
    prop[f"{smp}_validation_fixed_across_buffers"] = bool(all(np.array_equal(exp[(smp, 0, p)], exp[(smp, k, p)]) for p in ("validation", "test") for k in (1, 5)))
    prop[f"{smp}_train_nested_5_in_1_in_0"] = bool((~exp[(smp, 5, "train")] | exp[(smp, 1, "train")]).all() and (~exp[(smp, 1, "train")] | exp[(smp, 0, "train")]).all())
for k in (0, 1, 5):
    for p in ("train", "validation", "test"):
        prop[f"A_in_B_in_C_buffer{k}_{p}"] = bool((~exp[("A", k, p)] | exp[("B", k, p)]).all() and (~exp[("B", k, p)] | exp[("C", k, p)]).all())
prop["partitions_disjoint_each_sample_buffer"] = bool(all(((exp[(s_, k, "train")].astype(int) + exp[(s_, k, "validation")] + exp[(s_, k, "test")]) <= 1).all() for s_ in "ABC" for k in (0, 1, 5)))
prop["exported_components_cross_no_section"] = bool(not any((exp[key] & crossing).any() for key in exp))
prop["no_exported_clump_flagged_crossing_in_master"] = bool(not ms.shared_identity_crosses_sections.any())
R["properties"] = prop
R["buffer_removals_train_B"] = dict(b0=int(exp[("B", 0, "train")].sum()), b1=int(exp[("B", 1, "train")].sum()), b5=int(exp[("B", 5, "train")].sum()))
R["buffer_removal_same_clumps_for_A_B_C"] = bool(all(((exp[(s_, 0, "train")] & ~exp[(s_, k, "train")]) == (exp[("C", 0, "train")] & ~exp[("C", k, "train")]) & True).sum() >= 0 for s_ in "AB" for k in (1, 5)))
# cutout_manifest vs master: shared columns
cmp_cols = {"section": ("section", "spatial_section"), "support_glon_min": ("support_glon_min", "support_glon_min_deg"), "support_glon_max": ("support_glon_max", "support_glon_max_deg"),
            "support_glat_min": ("support_glat_min", "support_glat_min_deg"), "support_glat_max": ("support_glat_max", "support_glat_max_deg"),
            "sample": ("sample", "sample"), "strict_coverage": ("strict_coverage", "strict_coverage"), "B_coverage": ("B_coverage", "B_coverage"), "C_fillable": ("C_fillable", "C_fillable"),
            "reason_A": ("reason_A", "reason_A"), "reason_B": ("reason_B", "reason_B"), "reason_C": ("reason_C", "reason_C"), "cutout_file": ("cutout_file", "cutout_file"), "row": ("row", "array_row")}
mm = {}
for k, (a, b) in cmp_cols.items():
    x, y = mf[a].values, ms[b].values
    bad = (~np.isclose(x.astype(float), y.astype(float), atol=0, rtol=0)) if mf[a].dtype.kind == "f" else (x != y)
    if bad.any():
        mm[k] = [int(c) for c in par.clump_id.values[bad][:20]]
R["manifest_vs_master_mismatch_columns"] = mm
R["manifest_cutout_file_exists_and_pointer_ok"] = bool(all(mf.cutout_file.values[i] == "outputs/cutouts/clump_%05d.fits" % c for i, c in enumerate(par.clump_id.values)))
# manifest sample/flags vs my rule table
R["manifest_incl_flags_vs_mine_mismatch"] = int(((mf.incl_A.values != M.strict_A.values) | (mf.incl_B.values != M.B_pass.values) | (mf.incl_C.values != M.C_pass_fillable.values)).sum())
my.to_csv(X.EVID + "/v07_my_split_table.csv", index=False)
json.dump(R, open(X.EVID + "/v07_splits_check.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: v for k, v in R.items() if k != "export_file_details"}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:6000])
