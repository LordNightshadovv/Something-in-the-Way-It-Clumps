#!/usr/bin/env python3
"""Compare end-to-end dry run 2 (after the 2026-12-01 audit fixes) with end-to-end dry run 1 (before them).  Validation-partition outputs only.

Usage:  python -I compare_end_to_end_v2.py <NEW_WORK> <OLD_WORK> [--json summary.json]
        NEW_WORK = work directory of `run_test.sh dry` run 2 (s3_image, s4_build, s4_catalogue_mac, s4_catalogue_pt10, s5_metrics, export)
        OLD_WORK = work directory of run 1 (the Mac copy kept from the previous end-to-end run)

Sections: (A) predictions: identical except the added columns (catalogue: component; round-2 forests: predicted); (B) component vs the export index'
cluster_id; (C) model metrics; (D) paired differences: point values, cluster intervals (13 own catalogue cohorts newly available, all others unchanged),
iid intervals (new iid seed 20261202 instead of 20261201)."""
import json
import os
import sys

import numpy as np
import pandas as pd

NEW, OLD = sys.argv[1], sys.argv[2]
JSON_OUT = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
SUMMARY = {}
nan_eq = lambda u, v: bool(((u == v) | (u.isna() & v.isna())).all())


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------------------------------------
say("### (A) predictions: run 2 vs run 1 (same files, same rows; added columns reported separately)")
DIRS = [("round-3 image heads", "s3_image/preds_image_r3", lambda f: "control" if "__ctrl_" in f else "cnn"),
        ("round-2 image heads", "s3_image/preds_image_r2", lambda f: "brightness_control" if "brightness" in f else "cnn"),
        ("Mac round-3 catalogue (RF + linear)", "s4_catalogue_mac/preds_catalogue_r3", lambda f: "linear" if "linear" in f else "rf"),
        ("pt10 round-3 catalogue (LightGBM)", "s4_catalogue_pt10/preds_catalogue_r3", lambda f: "lgbm"),
        ("pt10 round-2 catalogue (LightGBM + RF)", "s4_catalogue_pt10/preds_catalogue_r2", lambda f: "rf" if "random_forest" in f else "lgbm")]
inputs = {}
for rnd in ("r3", "r2"):
    for task in ("presence", "binary_class", "mean_class"):
        p = f"{NEW}/s4_build/inputs/{rnd}_{task}.csv"
        if os.path.exists(p):
            inputs[(rnd, task)] = pd.read_csv(p, dtype={"clump_id": str, "component": str}, float_precision="round_trip", usecols=["clump_id", "component"])
pred_summary = {}
for label, sub, grp in DIRS:
    fa, fb = sorted(os.listdir(f"{OLD}/{sub}")), sorted(os.listdir(f"{NEW}/{sub}"))
    assert fa == fb, (label, set(fa) ^ set(fb))
    res = {}
    for f in fa:
        x = pd.read_csv(f"{OLD}/{sub}/{f}", dtype={"clump_id": str}, float_precision="round_trip")
        y = pd.read_csv(f"{NEW}/{sub}/{f}", dtype={"clump_id": str}, float_precision="round_trip")
        removed, added = [c for c in x.columns if c not in y.columns], [c for c in y.columns if c not in x.columns]
        assert not removed, (f, removed)
        assert np.array_equal(x.clump_id.to_numpy(), y.clump_id.to_numpy()), f
        r = res.setdefault(grp(f), {"n_files": 0, "max_abs_diff": {}, "bit_identical": True, "y_equal": True, "added_columns": set(), "added_checks_ok": True})
        r["n_files"] += 1
        r["y_equal"] &= bool(np.array_equal(x.y.to_numpy(float), y.y.to_numpy(float)))
        r["added_columns"] |= set(added)
        for c in x.columns:
            if c in ("clump_id", "y"):
                continue
            xv, yv = x[c].to_numpy(float), y[c].to_numpy(float)
            r["max_abs_diff"][c] = max(r["max_abs_diff"].get(c, 0.0), float(np.max(np.abs(xv - yv))))
            r["bit_identical"] &= bool(np.array_equal(xv, yv))
        # added columns: component = the inputs' component of the same (round, task); predicted = (pred > 0.5) for classification tasks
        if "component" in added:
            rnd = "r3" if "preds_catalogue_r3" in sub else "r2"
            task = next(t for t in ("presence", "binary_class", "mean_class") if f"__{t}__" in f)
            inp = inputs[(rnd, task)]
            ok = np.array_equal(inp.clump_id.to_numpy(), y.clump_id.to_numpy()) and np.array_equal(inp.component.to_numpy(), y["component"].astype(str).to_numpy())
            r["added_checks_ok"] &= bool(ok)
        if "predicted" in added:
            ok = bool(np.array_equal(y["predicted"].to_numpy(), (y["pred"].to_numpy(float) > 0.5).astype(int))) and not any(t in f for t in ("__mean_class__",))
            r["added_checks_ok"] &= ok
    say(f"== {label}: {len(fa)} files")
    for g, r in sorted(res.items()):
        r2 = {**r, "added_columns": sorted(r["added_columns"])}
        say("  ", g, r2)
        pred_summary[f"{label} / {g}"] = r2
SUMMARY["predictions"] = pred_summary

# ---------------------------------------------------------------------------------------------------------------------------------
say("\n### (B) component (catalogue loader) vs cluster_id (export index), validation clumps of both samples")
ci = {}
for S in ("A", "B"):
    ix = pd.read_csv(f"{NEW}/export/export_v3_2/b0/{S}_index.csv", usecols=["clump_id", "cluster_id"])
    ci[S] = pd.Series(ix.cluster_id.astype(np.int64).astype(str).to_numpy(), index=ix.clump_id.astype(np.int64).astype(str).to_numpy())
comp_summary = {}
allc = {}
for (rnd, task), inp in sorted(inputs.items()):
    allc[(rnd, task)] = pd.Series(inp.component.to_numpy(), index=inp.clump_id.to_numpy())
ref = allc[("r3", "presence")]
for k, v in allc.items():                                             # one component per clump across every input file
    common = ref.index.intersection(v.index)
    assert (ref.loc[common] == v.loc[common]).all(), f"component of a clump differs between {k} and r3/presence"
say("  component of a clump is the same in every one of the 5 input files (r3 / r2 x tasks): yes")
for (rnd, task), c in sorted(allc.items()):
    for S in ("A", "B"):
        sh = c.index.intersection(ci[S].index)
        lit = bool((c.loc[sh] == ci[S].loc[sh]).all())
        cc, ii = c.loc[sh].to_numpy(), ci[S].loc[sh].to_numpy()
        pair = pd.DataFrame({"c": cc, "i": ii})
        bij = bool(pair.groupby("c").i.nunique().max() == 1 and pair.groupby("i").c.nunique().max() == 1)
        only = c.index.difference(ci[S].index)
        # catalogue-only clumps: do their components also occur among the index' cluster ids?
        only_in_idx_ns = float(np.isin(c.loc[only].to_numpy(), ci[S].to_numpy()).mean()) if len(only) else float("nan")
        key = f"{rnd}/{task}/{S}"
        comp_summary[key] = {"n_catalogue": int(len(c)), "n_shared_with_index": int(len(sh)), "n_catalogue_only": int(len(only)), "component_equals_cluster_id_literally": lit,
                             "same_partition_of_clumps (bijection)": bij, "mismatching_clumps": int((c.loc[sh] != ci[S].loc[sh]).sum()),
                             "share_of_catalogue_only_components_that_also_occur_as_index_cluster_ids": only_in_idx_ns}
        say(f"  {key}: catalogue {len(c)}, shared with the index {len(sh)}, catalogue-only {len(only)}; component == cluster_id literally: {lit} "
            f"(mismatches {int((c.loc[sh] != ci[S].loc[sh]).sum())}); same partition of the shared clumps: {bij}; "
            f"catalogue-only clumps whose component occurs among the index' cluster ids: {only_in_idx_ns:.3f}")
SUMMARY["component_vs_cluster_id"] = comp_summary

# ---------------------------------------------------------------------------------------------------------------------------------
say("\n### (C) metrics_by_model.csv: run 2 vs run 1")
a1 = pd.read_csv(f"{OLD}/s5_metrics/metrics_by_model.csv")
a2 = pd.read_csv(f"{NEW}/s5_metrics/metrics_by_model.csv")
key = ["round", "cohort", "sample", "task", "model", "metric"]
m = a1.merge(a2, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
say("rows: old", len(a1), "new", len(a2), "; merge:", m._merge.value_counts().to_dict())
b = m[m._merge == "both"]
for c in ("n", "n_seeds", "label", "source", "role"):
    say(f"  {c} equal: {nan_eq(b[c + '_old'], b[c + '_new'])}")
dv = (b.value_old.astype(float) - b.value_new.astype(float)).abs()
say(f"  point value: max |diff| {dv.max():.3e}; bit-identical in the printed 10-digit csv on {int((dv == 0).sum())} of {len(b)} rows")
SUMMARY["metrics_value_max_abs_diff"] = float(dv.max())
own_cat = b[b.cohort.str.startswith("own_cat_")]
said = own_cat.groupby(["round", "cohort", "sample", "task"]).agg(n=("n_new", "first"), n_clusters_old=("n_clusters_old", "first"), n_clusters_new=("n_clusters_new", "first")).reset_index()
say(f"  the own catalogue cohorts ({len(said)}): n_clusters old -> new")
for _, r in said.iterrows():
    say(f"    round {r['round']} {r['cohort']:<22} {r['sample']} {r['task']:<13} n {int(r.n):5d}   n_clusters {r.n_clusters_old} -> {int(r.n_clusters_new)}")
SUMMARY["own_cat_cohorts"] = [{"round": int(r["round"]), "cohort": r.cohort, "sample": r["sample"], "task": r.task, "n": int(r.n), "n_clusters_new": int(r.n_clusters_new),
                               "n_clusters_old": None if pd.isna(r.n_clusters_old) else int(r.n_clusters_old)} for _, r in said.iterrows()]
other = b[~b.cohort.str.startswith("own_cat_")]
say(f"  all other rows ({len(other)}): n_clusters equal {nan_eq(other.n_clusters_old, other.n_clusters_new)}")
for c in ("lo_cluster", "hi_cluster", "lo_iid", "hi_iid"):
    d = (other[c + "_old"].astype(float) - other[c + "_new"].astype(float)).abs()
    nan_mis = int((other[c + "_old"].isna() != other[c + "_new"].isna()).sum())
    say(f"  other cohorts, {c}: max |diff| {d.max():.3e}, mean {d.mean():.3e}, NaN mismatches {nan_mis}; exactly equal on {int((d == 0).sum())} of {len(other)} rows")
    SUMMARY[f"metrics_other_{c}_max_abs_diff"] = float(d.max())
say(f"  own catalogue cohort rows ({len(own_cat)}): cluster interval NaN old {int(own_cat.lo_cluster_old.isna().sum())} -> new {int(own_cat.lo_cluster_new.isna().sum())}; "
    f"old cluster interval present on {int(own_cat.lo_cluster_old.notna().sum())} rows (must be 0)")
d = (own_cat.lo_iid_old - own_cat.lo_iid_new).abs()
say(f"  own catalogue cohort rows, lo_iid: max |diff| {d.max():.3e} (iid seed change only)")
mm = own_cat[own_cat.metric.isin(["log_loss", "rmse"])]
ratio = ((mm.hi_cluster_new - mm.lo_cluster_new) / (mm.hi_iid_new - mm.lo_iid_new))
say(f"  own catalogue cohorts, main metric: cluster interval width / iid interval width: min {ratio.min():.2f}, median {ratio.median():.2f}, max {ratio.max():.2f}")
SUMMARY["own_cat_cluster_over_iid_width_main_metric"] = {"min": float(ratio.min()), "median": float(ratio.median()), "max": float(ratio.max())}
w_old = (other.hi_iid_old - other.lo_iid_old)
for c in ("lo_iid", "hi_iid"):
    dd = (other[c + "_old"] - other[c + "_new"]).abs()
    rel = dd / w_old.where(w_old > 0)
    say(f"  iid {c} change relative to the old iid interval width, all rows: median {rel.median():.3f}, 95th pct {rel.quantile(.95):.3f}, max {rel.max():.3f}")
    SUMMARY[f"iid_{c}_change_over_old_width"] = {"median": float(rel.median()), "p95": float(rel.quantile(.95)), "max": float(rel.max())}

# ---------------------------------------------------------------------------------------------------------------------------------
say("\n### (D) paired_differences.csv: run 2 vs run 1")
p1 = pd.read_csv(f"{OLD}/s5_metrics/paired_differences.csv")
p2 = pd.read_csv(f"{NEW}/s5_metrics/paired_differences.csv")
pkey = ["round", "cohort", "sample", "task", "comparison", "tier", "first", "second", "metric"]
pm = p1.merge(p2, on=pkey, how="outer", suffixes=("_old", "_new"), indicator=True)
say("rows: old", len(p1), "new", len(p2), "; merge:", pm._merge.value_counts().to_dict())
pb = pm[pm._merge == "both"]
for c in ("n", "n_boot"):
    say(f"  {c} equal: {nan_eq(pb[c + '_old'], pb[c + '_new'])}")
for c in ("point_first", "point_second", "diff_point"):
    d = (pb[c + "_old"].astype(float) - pb[c + "_new"].astype(float)).abs()
    say(f"  {c}: max |diff| {d.max():.3e}")
    SUMMARY[f"pairs_{c}_max_abs_diff"] = float(d.max())
pown = pb[pb.cohort.str.startswith("own_cat_")]
poth = pb[~pb.cohort.str.startswith("own_cat_")]
say(f"  pair rows: {len(pb)} (own catalogue cohorts {len(pown)}, other {len(poth)})")
say(f"  n_clusters, other rows equal: {nan_eq(poth.n_clusters_old, poth.n_clusters_new)}; own catalogue rows old NaN: {int(pown.n_clusters_old.isna().sum())} of {len(pown)}, new NaN: {int(pown.n_clusters_new.isna().sum())}")
for c in ("lo_cluster", "hi_cluster", "diff_boot_mean_cluster"):
    d = (poth[c + "_old"].astype(float) - poth[c + "_new"].astype(float)).abs()
    say(f"  other cohorts, {c}: max |diff| {d.max():.3e}; exactly equal on {int((d == 0).sum())} of {len(poth)}; NaN mismatches {int((poth[c + '_old'].isna() != poth[c + '_new'].isna()).sum())}")
    SUMMARY[f"pairs_other_{c}_max_abs_diff"] = float(d.max())
for c in ("excludes_zero_cluster",):
    say(f"  other cohorts, {c} equal: {nan_eq(poth[c + '_old'].astype(object), poth[c + '_new'].astype(object))}")
say(f"  own catalogue cohorts: cluster interval NaN old {int(pown.lo_cluster_old.isna().sum())} -> new {int(pown.lo_cluster_new.isna().sum())} of {len(pown)} rows; "
    f"n_valid_cluster old {int(pown.n_valid_cluster_old.max())} -> new min {int(pown.n_valid_cluster_new.min())} / max {int(pown.n_valid_cluster_new.max())}")
say(f"  seed columns, old: seed_cluster {sorted(p1.seed_cluster.dropna().unique())} seed_iid {sorted(p1.seed_iid.dropna().unique())}; new: seed_cluster {sorted(p2.seed_cluster.dropna().unique())} seed_iid {sorted(p2.seed_iid.dropna().unique())}")
SUMMARY["seeds_new"] = {"cluster": [int(v) for v in sorted(p2.seed_cluster.dropna().unique())], "iid": [int(v) for v in sorted(p2.seed_iid.dropna().unique())]}
for c in ("lo_iid", "hi_iid", "diff_boot_mean_iid"):
    d = (pb[c + "_old"].astype(float) - pb[c + "_new"].astype(float)).abs()
    w = (pb.hi_iid_old - pb.lo_iid_old).where((pb.hi_iid_old - pb.lo_iid_old) > 0)
    rel = d / w
    say(f"  iid {c}: max |diff| {d.max():.3e}, median {d.median():.3e}; relative to the old iid interval width: median {rel.median():.3f}, 95th pct {rel.quantile(.95):.3f}, max {rel.max():.3f}")
    SUMMARY[f"pairs_{c}_max_abs_diff"] = float(d.max())
zi = pb.excludes_zero_iid_old.astype(object) != pb.excludes_zero_iid_new.astype(object)
say(f"  excludes_zero_iid flips: {int(zi.sum())} of {len(pb)} rows")
prim = pb[(pb.tier == "primary") & pb.is_main_metric_old]
zc = prim.excludes_zero_iid_old.astype(object) != prim.excludes_zero_iid_new.astype(object)
say(f"  primary comparisons, main metric: {len(prim)} rows; excludes_zero_iid flips {int(zc.sum())}; excludes_zero_cluster flips {int((prim.excludes_zero_cluster_old.astype(object) != prim.excludes_zero_cluster_new.astype(object)).sum())}")
SUMMARY["excludes_zero_iid_flips_all_rows"] = int(zi.sum())
SUMMARY["excludes_zero_iid_flips_primary_main"] = int(zc.sum())
# the cohorts that gain a cluster interval: how often does it exclude zero
newc = pown[pown.metric.isin(["log_loss", "rmse"])]
say(f"  own catalogue cohorts, main metric pairs ({len(newc)}): excludes_zero_cluster true on {int(newc.excludes_zero_cluster_new.astype(bool).sum())}, excludes_zero_iid true on {int(newc.excludes_zero_iid_new.astype(bool).sum())}")
if JSON_OUT:
    with open(JSON_OUT, "w") as fh:
        json.dump(SUMMARY, fh, indent=1, default=str)
