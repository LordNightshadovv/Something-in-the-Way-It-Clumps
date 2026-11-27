"""v2 check, step 8 (item 3): catalogue inputs.  For every sample (A, B, C) x buffer (0, 1, 5) x partition:
  * ids / X / X_core / y of outputs/catalogue_inputs/<S>/ against the model-ready assembly v2 rows by clump id (where present);
  * for rows NOT in assembly v2 (new rows), features rebuilt from the Elia table and labels rebuilt from the v3.1 per-cell presence files by my own join.
My feature builder is first validated on every existing X row (train/validation/test X of assembly v2; features only).
TEST DISCIPLINE: for the test partition only ids and X are opened (never y_test_* or diagnostics_test_*); the v3.1 label files are read with the test-section
rows skipped by the CSV parser; no statistic of any test row is formed.      Run: python -B -I v08_catalogue_inputs.py
Writes v08_catalogue_inputs.json, v08_new_rows.csv
"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X

A2 = X.ASSEMBLY
NEW = X.V2OUT + "/catalogue_inputs"
XCOLS = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "diam", "evol_flag", "l_bol_over_mass", "f70", "f70_tot", "f70_add_tot", "f160", "f160_add", "f250", "f350",
         "fsc350", "f500", "fsc500", "f21", "f21_tot", "f22", "f22_tot", "f24", "f24_tot", "f870", "f1100"]
XCORE = XCOLS[:9]
par = pd.read_csv(X.PARENTS)
N = len(par)
M = pd.read_csv(X.EVID + "/v03_my_rule_table.csv")
SP = pd.read_csv(X.EVID + "/v07_my_split_table.csv")
sect = M.section.values
pos = {int(c): i for i, c in enumerate(par.clump_id.values)}
R = {}
# ------------------------------------------------------------ my feature table (Elia join), all parents
el = pd.read_csv(X.ELIA, dtype=str, keep_default_na=False).set_index("id")
e = el.loc[par.clump_id.astype(str).values]
num = lambda c: pd.to_numeric(e[c].replace({"-": np.nan, "": np.nan}), errors="coerce").values
F = pd.DataFrame({c: num(c) for c in XCOLS if c != "l_bol_over_mass"})
with np.errstate(all="ignore"):
    lom = num("l_bol") / num("mass")
lom = np.where(np.isfinite(lom) & (lom != 0), lom, np.nan)
for c in ("mass", "l_bol", "lratio", "surf_dens", "diam"):
    F[c] = np.where(F[c] <= 0, np.nan, F[c])
F["f24"] = np.where(F["f24"] < 0, np.nan, F["f24"])
F["l_bol_over_mass"] = lom
F = F[XCOLS]
F.index = par.clump_id.values
R["elia_rows"] = int(len(el)); R["parent_ids_subset_of_elia_ids"] = bool(set(par.clump_id.values) <= set(el.index.astype(int)))
# validate on every existing X row of assembly v2 (features only)
val = {}
bad_all = []
for p in ("train", "validation", "test"):
    ids = pd.read_csv("%s/ids_%s_buffer_0arcmin.csv" % (A2, p), float_precision="round_trip")
    Xv = pd.read_csv("%s/X_%s_buffer_0arcmin.csv" % (A2, p), float_precision="round_trip")
    mine = F.loc[ids.clump_id.values].values
    d = ~((np.isnan(mine) & np.isnan(Xv.values)) | (mine == Xv.values) | np.isclose(mine, Xv.values, rtol=1e-12, atol=0))
    val[p] = dict(rows=int(len(Xv)), cells_mismatching=int(d.sum()), clumps=[int(i) for i in ids.clump_id.values[d.any(1)]][:20], columns=[XCOLS[j] for j in np.where(d.any(0))[0]])
R["feature_builder_vs_assembly_v2_buffer0"] = val
# ------------------------------------------------------------ my label table (train/validation parents only), v3.1 per-cell files
trainval = np.isin(sect, ["train", "validation"])
Y = pd.DataFrame(index=par.clump_id.values[trainval])
ymap = [("has_detected_yso", "has_detected_yso"), ("mean_class", "mean_class"), ("binary_class", "binary_class"), ("has_detected_yso_s0_strict_ukidss", "has_detected_yso_s0_strict_ukidss"),
        ("has_detected_yso_s1_ks12", "has_detected_yso_s1_ks12"), ("has_detected_yso_s3_no_conflict_exclusion", "has_detected_yso_s3_no_conflict_exclusion")]
for cell in "ABCD":
    f = X.P + "/Runs/2026-11-21_presence_label_v3_1/outputs/cell_%s_presence_labels.csv" % cell
    idc = pd.read_csv(f, usecols=["clump_id"])
    sec_of = dict(zip(par.clump_id.values, sect))
    skip = {i + 1 for i, c in enumerate(idc.clump_id.values) if sec_of[int(c)] == "test"}      # header is line 0
    L = pd.read_csv(f, usecols=["clump_id"] + [a for a, _ in ymap], skiprows=lambda i: i in skip, float_precision="round_trip").set_index("clump_id")
    assert len(L) == int(trainval.sum()) and set(L.index) == set(Y.index)
    L = L.loc[Y.index]
    for a, b in ymap:
        Y["cell_%s__%s" % (cell, b)] = L[a].values
    Y["cell_%s__eligible_presence" % cell] = L["has_detected_yso"].notna().values
    Y["cell_%s__eligible_mean_class_regression" % cell] = L["mean_class"].notna().values
    Y["cell_%s__eligible_binary_class" % cell] = L["binary_class"].notna().values
ycols = pd.read_csv("%s/y_train_buffer_0arcmin.csv" % A2, nrows=0).columns.tolist()[1:]
Y = Y[ycols]
# validate label builder on every existing train/validation y row of assembly v2
lv = {}
for p in ("train", "validation"):
    ids = pd.read_csv("%s/ids_%s_buffer_0arcmin.csv" % (A2, p), float_precision="round_trip")
    y2 = pd.read_csv("%s/y_%s_buffer_0arcmin.csv" % (A2, p), float_precision="round_trip")
    assert (y2.clump_id.values == ids.clump_id.values).all()
    mine = Y.loc[ids.clump_id.values]
    bad = {}
    for c in ycols:
        a = mine[c].values; t = y2[c].values
        if a.dtype == bool or t.dtype == bool:
            b = a.astype(bool) != t.astype(bool)
        else:
            b = ~((pd.isna(a) & pd.isna(t)) | (a.astype(float) == t.astype(float)))
        if b.any():
            bad[c] = [int(x) for x in ids.clump_id.values[b][:10]]
    lv[p] = dict(rows=int(len(y2)), columns_compared=len(ycols), columns_with_mismatch=bad)
R["label_builder_vs_assembly_v2_buffer0"] = lv
# ------------------------------------------------------------ expected membership
rule = dict(A=M.strict_A.values, B=M.B_pass.values, C=M.C_pass_fillable.values)
comp = pd.read_csv(X.V1OUT + "/component_members.csv")
crossing = pd.Series(sect).groupby(comp.shared_entity_component_id.values).transform("nunique").values > 1
dist = SP.dist_to_17_47_arcmin.values
cmp_out = {}
new_rows = []
n_cells = 0
problems = []
for smp in "ABC":
    for k in (0, 1, 5):
        for p in ("train", "validation", "test"):
            ok = rule[smp] & (sect == p) & ~crossing
            if p == "train" and k > 0:
                ok = ok & (dist > k)
            exp_ids = par.clump_id.values[ok]
            tag = "%s/%d/%s" % (smp, k, p)
            d = {}
            ids_n = pd.read_csv("%s/%s/ids_%s_buffer_%darcmin.csv" % (NEW, smp, p, k), float_precision="round_trip")
            d["ids_equal_expected_in_order"] = bool(np.array_equal(ids_n.clump_id.values, exp_ids))
            d["parent_order_equals_parent_table_row"] = bool(np.array_equal(ids_n.parent_order.values, np.array([pos[int(c)] for c in ids_n.clump_id.values])))
            X_n = pd.read_csv("%s/%s/X_%s_buffer_%darcmin.csv" % (NEW, smp, p, k), float_precision="round_trip")
            assert list(X_n.columns) == XCOLS and len(X_n) == len(ids_n)
            mine = F.loc[ids_n.clump_id.values].values
            dx = ~((np.isnan(mine) & np.isnan(X_n.values)) | (mine == X_n.values) | np.isclose(mine, X_n.values, rtol=1e-12, atol=0))
            d["X_vs_my_elia_rebuild_cells_mismatching"] = int(dx.sum()); d["X_vs_my_elia_rebuild_clumps"] = [int(i) for i in ids_n.clump_id.values[dx.any(1)]][:10]
            # vs assembly v2 by clump id
            ids2 = pd.read_csv("%s/ids_%s_buffer_%darcmin.csv" % (A2, p, k), float_precision="round_trip")
            X2 = pd.read_csv("%s/X_%s_buffer_%darcmin.csv" % (A2, p, k), float_precision="round_trip")
            common = np.intersect1d(ids_n.clump_id.values, ids2.clump_id.values)
            a = X_n.set_index(ids_n.clump_id.values).loc[common].values; b = X2.set_index(ids2.clump_id.values).loc[common].values
            d["X_rows_common_with_v2"] = int(len(common)); d["X_common_rows_mismatching_v2"] = int((~((np.isnan(a) & np.isnan(b)) | (a == b))).any(1).sum())
            po2 = dict(zip(ids2.clump_id.values, ids2.parent_order.values)); d["parent_order_common_mismatching_v2"] = int(sum(po2[c] != dict(zip(ids_n.clump_id.values, ids_n.parent_order.values))[c] for c in common))
            newids = np.setdiff1d(ids_n.clump_id.values, ids2.clump_id.values); gone = np.setdiff1d(ids2.clump_id.values, ids_n.clump_id.values)
            d["rows_new_vs_v2"] = [int(x) for x in newids]; d["rows_in_v2_not_in_new"] = int(len(gone))
            if p != "test":
                Xc_n = pd.read_csv("%s/%s/X_core_%s_buffer_%darcmin.csv" % (NEW, smp, p, k), float_precision="round_trip")
                assert list(Xc_n.columns) == XCORE and len(Xc_n) == len(ids_n)
                d["X_core_equals_first9_of_X"] = bool(np.array_equal(Xc_n.values, X_n[XCORE].values, equal_nan=True))
                Xc2 = pd.read_csv("%s/X_core_%s_buffer_%darcmin.csv" % (A2, p, k), float_precision="round_trip")
                a = Xc_n.set_index(ids_n.clump_id.values).loc[common].values; b = Xc2.set_index(ids2.clump_id.values).loc[common].values
                d["X_core_common_rows_mismatching_v2"] = int((~((np.isnan(a) & np.isnan(b)) | (a == b))).any(1).sum())
                yn = pd.read_csv("%s/%s/y_%s_buffer_%darcmin.csv" % (NEW, smp, p, k), float_precision="round_trip")
                d["y_clump_id_equals_ids"] = bool(np.array_equal(yn.clump_id.values, ids_n.clump_id.values)); d["y_columns_equal_v2"] = bool(list(yn.columns) == ["clump_id"] + ycols)
                y2 = pd.read_csv("%s/y_%s_buffer_%darcmin.csv" % (A2, p, k), float_precision="round_trip")
                ayn = yn.set_index("clump_id").loc[common]; ay2 = y2.set_index("clump_id").loc[common]
                bad = 0
                for c in ycols:
                    u, v = ayn[c].values, ay2[c].values
                    bad += int((~((pd.isna(u) & pd.isna(v)) | (u.astype(float) == v.astype(float)))).sum()) if u.dtype != bool else int((u != v).sum())
                d["y_common_cells_mismatching_v2"] = bad
                mine_y = Y.loc[yn.clump_id.values]
                bad2 = 0; badc = {}
                for c in ycols:
                    u = yn[c].values; v = mine_y[c].values
                    bb = (u.astype(bool) != v.astype(bool)) if (u.dtype == bool or v.dtype == bool) else ~((pd.isna(u) & pd.isna(v)) | (u.astype(float) == v.astype(float)))
                    if bb.any():
                        bad2 += int(bb.sum()); badc[c] = [int(x) for x in yn.clump_id.values[bb][:5]]
                d["y_vs_my_v31_join_cells_mismatching"] = bad2; d["y_vs_my_v31_join_columns"] = badc
                # task-count check on new rows of cell D
            for c in newids:
                new_rows.append(dict(sample=smp, buffer=k, partition=p, clump_id=int(c)))
            cmp_out[tag] = d
            n_cells += 1
R["files_compared"] = n_cells
R["per_file"] = cmp_out
flat = lambda key: sum(v.get(key, 0) for v in cmp_out.values())
R["totals"] = dict(
    ids_not_equal_expected=sum(not v["ids_equal_expected_in_order"] for v in cmp_out.values()),
    parent_order_wrong=sum(not v["parent_order_equals_parent_table_row"] for v in cmp_out.values()),
    X_cells_vs_my_elia=flat("X_vs_my_elia_rebuild_cells_mismatching"), X_common_rows_vs_v2=flat("X_common_rows_mismatching_v2"),
    X_core_common_rows_vs_v2=flat("X_core_common_rows_mismatching_v2"), y_common_cells_vs_v2=flat("y_common_cells_mismatching_v2"),
    y_cells_vs_my_v31_join=flat("y_vs_my_v31_join_cells_mismatching"), parent_order_common_vs_v2=flat("parent_order_common_mismatching_v2"),
    X_core_not_first9=sum(not v.get("X_core_equals_first9_of_X", True) for v in cmp_out.values()),
    y_id_misaligned=sum(not v.get("y_clump_id_equals_ids", True) for v in cmp_out.values()))
NR = pd.DataFrame(new_rows)
NR.to_csv(X.EVID + "/v08_new_rows.csv", index=False)
R["new_rows_by_sample_partition_buffer0"] = {f"{s}/{p}": [int(c) for c in NR[(NR["sample"] == s) & (NR.partition == p) & (NR.buffer == 0)].clump_id] for s in "ABC" for p in ("train", "validation", "test")}
# raw Elia values of the new rows (train/validation only printed; test: id only)
nr_tv = sorted(set(NR[(NR.partition != "test")].clump_id))
R["new_rows_train_validation_ids"] = [int(c) for c in nr_tv]
R["new_rows_have_positive_mass_and_lbol(rule for l_bol_over_mass unambiguous)"] = bool(((e.loc[[str(c) for c in nr_tv], "mass"].astype(float) > 0) & (e.loc[[str(c) for c in nr_tv], "l_bol"].astype(float) > 0)).all()) if nr_tv else None
nr_all = sorted(set(NR.clump_id))
em = el.loc[[str(c) for c in nr_all]]
mm = pd.to_numeric(em["mass"].replace({"-": np.nan, "": np.nan}), errors="coerce"); ll = pd.to_numeric(em["l_bol"].replace({"-": np.nan, "": np.nan}), errors="coerce")
R["new_rows_all_partitions_n"] = len(nr_all); R["new_rows_all_with_nonpositive_or_missing_mass_or_lbol"] = [int(i) for i in em.index[~((mm > 0) & (ll > 0)).values]]
json.dump(R, open(X.EVID + "/v08_catalogue_inputs.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: v for k, v in R.items() if k != "per_file"}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:7000])
