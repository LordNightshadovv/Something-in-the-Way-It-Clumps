#!/usr/bin/env python3
"""Compare the outputs of `run_test.sh dry <WORK>` (one script, end to end) with the piecewise dry-run outputs in this directory's parent.
Usage:  python -I compare_end_to_end.py <WORK>        (WORK = the work directory of the end-to-end run; its predictions are not kept in the repository)
Reads only validation-partition outputs."""
import os, sys
import numpy as np, pandas as pd

E = sys.argv[1]
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # outputs/dryrun_validation


def cmp_dir(a, b, label, groupfn=lambda n: "all"):
    fa, fb = sorted(os.listdir(a)), sorted(os.listdir(b))
    assert fa == fb, (label, set(fa) ^ set(fb))
    res = {}
    for f in fa:
        x = pd.read_csv(os.path.join(a, f), dtype={"clump_id": str}, float_precision="round_trip")
        y = pd.read_csv(os.path.join(b, f), dtype={"clump_id": str}, float_precision="round_trip")
        assert list(x.columns) == list(y.columns), (f, list(x.columns), list(y.columns))
        assert np.array_equal(x.clump_id.to_numpy(), y.clump_id.to_numpy()), f
        g = groupfn(f)
        r = res.setdefault(g, {"n_files": 0, "max_abs_diff": {}, "bit_identical": True, "y_equal": True})
        r["n_files"] += 1
        r["y_equal"] &= bool(np.array_equal(x.y.to_numpy(float), y.y.to_numpy(float)))
        for c in x.columns:
            if c in ("clump_id", "y"):
                continue
            xv, yv = x[c].to_numpy(float), y[c].to_numpy(float)
            r["max_abs_diff"][c] = max(r["max_abs_diff"].get(c, 0.0), float(np.max(np.abs(xv - yv))))
            r["bit_identical"] &= bool(np.array_equal(xv, yv))
    print(f"== {label}: {len(fa)} files")
    for g, r in sorted(res.items()):
        print("  ", g, r)


print("### image heads: end to end (features freshly extracted from the validation-only export) vs piecewise 03 (stored features)")
cmp_dir(f"{E}/s3_image/preds_image_r3", f"{P}/03_score_image/preds_image_r3", "round 3 image", lambda f: "control" if "__ctrl_" in f else "cnn")
cmp_dir(f"{E}/s3_image/preds_image_r2", f"{P}/03_score_image/preds_image_r2", "round 2 image", lambda f: "brightness_control" if "brightness" in f else "cnn")
print("### catalogue: end to end vs piecewise 04")
fam = lambda f: "lgbm" if "lgbm" in f or "lightgbm" in f else "rf" if "rf_" in f or "random_forest" in f else "linear"
cmp_dir(f"{E}/s4_catalogue_mac/preds_catalogue_r3", f"{P}/04_score_catalogue/mac/preds_catalogue_r3", "Mac round 3 (RF + linear)", fam)
cmp_dir(f"{E}/s4_catalogue_pt10/preds_catalogue_r3", f"{P}/04_score_catalogue/pt10/preds_catalogue_r3", "pt10 round 3 (LightGBM)", fam)
cmp_dir(f"{E}/s4_catalogue_pt10/preds_catalogue_r2", f"{P}/04_score_catalogue/pt10/preds_catalogue_r2", "pt10 round 2 (LightGBM + RF)", fam)

print("### 05 metrics and paired bootstrap")
nan_eq = lambda u, v: bool(((u == v) | (u.isna() & v.isna())).all())
a = pd.read_csv(f"{E}/s5_metrics/metrics_by_model.csv")
b = pd.read_csv(f"{P}/05_metrics_bootstrap/metrics_by_model.csv")
key = ["round", "cohort", "sample", "task", "model", "metric"]
m = b.merge(a, on=key, how="outer", suffixes=("_pw", "_e2e"), indicator=True)
print("model rows: end to end", len(a), "piecewise", len(b), "; merge:", m._merge.value_counts().to_dict())
print("end-to-end-only rows by (round, cohort):", m[m._merge == "right_only"].groupby(["round", "cohort"]).size().to_dict())
both = m[m._merge == "both"]
for c in ("n", "n_clusters", "n_seeds"):
    print(f"  {c} equal on common rows (NaN == NaN):", nan_eq(both[c + "_pw"], both[c + "_e2e"]))
for c in ("value", "lo_cluster", "hi_cluster", "lo_iid", "hi_iid"):
    d = (both[c + "_pw"].astype(float) - both[c + "_e2e"].astype(float)).abs()
    print(f"  {c}: common rows {len(both)}, max |diff| {d.max():.3e}, NaN mismatches {int((both[c + '_pw'].isna() != both[c + '_e2e'].isna()).sum())}")
    if c == "value":
        print("  max |diff| of value by (round, cohort, source):")
        print(both.assign(_d=d).groupby(["round", "cohort", "source_pw"])._d.max().map(lambda x: f"{x:.2e}").to_string())
pa = pd.read_csv(f"{E}/s5_metrics/paired_differences.csv")
pb = pd.read_csv(f"{P}/05_metrics_bootstrap/paired_differences.csv")
pkey = ["round", "cohort", "sample", "task", "comparison", "tier", "first", "second", "metric"]
pm = pb.merge(pa, on=pkey, how="outer", suffixes=("_pw", "_e2e"), indicator=True)
print("pair rows: end to end", len(pa), "piecewise", len(pb), "; merge:", pm._merge.value_counts().to_dict())
print("end-to-end-only pair rows by (round, cohort):", pm[pm._merge == "right_only"].groupby(["round", "cohort"]).size().to_dict())
pbm = pm[pm._merge == "both"]
num = [c for c in pa.columns if c not in pkey and c + "_pw" in pbm.columns and pd.api.types.is_float_dtype(pa[c])]
print("pair columns, max |diff| on the common rows:")
for c, v in sorted(((c, float((pbm[c + "_pw"].astype(float) - pbm[c + "_e2e"].astype(float)).abs().max())) for c in num), key=lambda kv: -(kv[1] if kv[1] == kv[1] else -1)):
    print(f"   {c}: {v:.3e}")
for c in ("n", "n_clusters", "n_valid_cluster", "seed_cluster", "excludes_zero_cluster", "excludes_zero_iid", "is_main_metric"):
    if c in pa.columns:
        print(f"  {c} equal on common rows (NaN == NaN):", nan_eq(pbm[c + "_pw"], pbm[c + "_e2e"]))
