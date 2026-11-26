"""Option-B check, step 9 (item 5): cell-D presence and binary-class composition of the A- and B-excluded, recovered and
November-incomplete clump sets (l<47 only), from MY rule table.  Labels: v3.1 train/validation y_ files for zero-buffer clumps; the v1
master catalogue (v3 labels) for the rest, read in two passes so that test-section rows (l>=47) are skipped by the CSV parser and
never held in memory.  No test y_ file is opened.  Compares every number with the run's loss_by_brightness.json.
Writes check5_celld_composition.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

M = pd.read_csv(X.EVID + "/b03_my_rule_table.csv")
M = M[M.pmw_glon_deg < 47].set_index("clump_id")
# --- v3.1 labels (train/validation only)
ys = []
for sp in ("train", "validation"):
    y = pd.read_csv("%s/y_%s_buffer_0arcmin.csv" % (X.ASSEMBLY, sp), usecols=["clump_id", "cell_D__has_detected_yso", "cell_D__binary_class",
                                                                             "cell_D__eligible_presence", "cell_D__eligible_binary_class"])
    ys.append(y)
Y = pd.concat(ys).set_index("clump_id")
Y["presence"] = np.where(Y.cell_D__eligible_presence, Y.cell_D__has_detected_yso, np.nan)
Y["binary"] = np.where(Y.cell_D__eligible_binary_class, Y.cell_D__binary_class, np.nan)
# --- master (v3), two passes
pos = pd.read_csv(X.V1OUT + "/master_spatial_catalogue.csv", usecols=["clump_id", "pmw_glon_deg"])
test_rows = set((np.where(pos.pmw_glon_deg.values >= 47)[0] + 1).tolist())  # +1: header line
Z = pd.read_csv(X.V1OUT + "/master_spatial_catalogue.csv", usecols=["clump_id", "pmw_glon_deg", "cell_D__has_detected_yso", "cell_D__binary_class"],
                skiprows=lambda i: i in test_rows)
assert Z.pmw_glon_deg.max() < 47 and len(Z) == 14146
Z = Z.set_index("clump_id").rename(columns={"cell_D__has_detected_yso": "presence", "cell_D__binary_class": "binary"})
# --- combined
comb = Z[["presence", "binary"]].copy()
inY = comb.index.isin(Y.index)
comb.loc[inY, "presence"] = Y.loc[comb.index[inY], "presence"].values
comb.loc[inY, "binary"] = Y.loc[comb.index[inY], "binary"].values
R = {"n_master_rows_l_lt_47": int(len(Z)), "n_in_y_files": int(inY.sum()),
     "v3_vs_v3_1_presence_eligibility_differs_ids": [int(i) for i in Y.index[(Y.presence.isna()) & Z.loc[Y.index, "presence"].notna()]],
     "v3_vs_v3_1_presence_value_differs_where_both_eligible": int(((Y.presence != Z.loc[Y.index, "presence"]) & Y.presence.notna() & Z.loc[Y.index, "presence"].notna()).sum()),
     "v3_vs_v3_1_binary_differs": int((((Y.binary != Z.loc[Y.index, "binary"]) & Y.binary.notna() & Z.loc[Y.index, "binary"].notna()) | (Y.binary.isna() != Z.loc[Y.index, "binary"].isna())).sum())}


def ci(k, n):
    c = stats.binomtest(int(k), int(n)).proportion_ci(method="exact")
    return [float(c.low), float(c.high)]


def comp(df):
    pe = df.presence.notna()
    p1 = int((df.presence == 1).sum())
    be = df.binary.notna()
    c1 = int((df.binary == 1).sum())
    d = dict(n_clumps=int(len(df)),
             presence=dict(n_eligible=int(pe.sum()), n_null=int((~pe).sum()), n_presence1=p1, n_presence0=int((df.presence == 0).sum())),
             binary_class=dict(n_eligible=int(be.sum()), n_null=int((~be).sum()), n_class1=c1, n_class0=int((df.binary == 0).sum())))
    d["presence"]["presence1_share"] = dict(k=p1, n=int(pe.sum()), fraction=p1 / pe.sum() if pe.sum() else None, ci95_exact=ci(p1, pe.sum()) if pe.sum() else None)
    d["binary_class"]["class1_share"] = dict(k=c1, n=int(be.sum()), fraction=c1 / be.sum() if be.sum() else None, ci95_exact=ci(c1, be.sum()) if be.sum() else None)
    return d


ids = lambda m: list(M.index[m.values])
sets = {
    "all_l_lt_47": np.ones(len(M), bool),
    "retained_A": M.strict_A.values,
    "excluded_A_overall": ~M.strict_A.values,
    "excluded_A_coverage": ~M.strict_coverage.values,
    "retained_B": M.B_pass.values,
    "excluded_B_overall": ~M.B_pass.values,
    "excluded_B_coverage": ~M.B_coverage.values,
    "recovered_B_over_A": M.recovered_B.values,
    "excluded_B_coverage_AND_excluded_A": (~M.B_coverage.values) & (~M.strict_A.values),
    "nov_incomplete_l_lt_47": M.v1_nov_incomplete.values,
    "nov_incomplete_l_lt_47_returning_B": M.v1_nov_incomplete.values & M.B_pass.values,
}
T = json.load(open(X.OPTB_OUT + "/loss_by_brightness.json"))["labels"]["composition"]
out = {}
diffs = []


def cmp_tree(a, b, path):
    if isinstance(a, dict):
        for k in a:
            if k not in b:
                diffs.append(("missing_in_run_json", path + "/" + k))
            else:
                cmp_tree(a[k], b[k], path + "/" + k)
    elif a is None:
        # empty group: mine None, run JSON [nan, nan] or None -> equivalent
        if not (b is None or (isinstance(b, list) and all(x is None or (isinstance(x, float) and np.isnan(x)) for x in b))):
            diffs.append((path, a, b))
    elif isinstance(a, list):
        if b is None or not np.allclose(np.array(a, float), np.array(b, float), atol=1e-9):
            diffs.append((path, a, b))
    elif isinstance(a, float):
        if b is None or abs(a - b) > 1e-9:
            diffs.append((path, a, b))
    else:
        if a != b:
            diffs.append((path, a, b))


for nm, mask in sets.items():
    sub = M.index[mask]
    d = {}
    d["combined_source_y_v3_1_else_master_v3"] = comp(comb.loc[sub])
    iny = sub.isin(Y.index)
    d["y_v3_1_source"] = comp(Y.loc[sub[iny], ["presence", "binary"]])
    d["master_v3_source_all_clumps_in_set"] = comp(Z.loc[sub, ["presence", "binary"]])
    d["master_v3_source_clumps_not_in_zero_buffer_set"] = comp(Z.loc[sub[~iny], ["presence", "binary"]])
    out[nm] = d
    t = T[nm]
    for key in d:
        if key in t:
            cmp_tree(d[key], t[key], nm + "/" + key)
        else:
            diffs.append(("key_not_in_run_json", nm + "/" + key))
R["composition"] = out
R["n_differences_vs_run_json"] = len(diffs)
R["differences_vs_run_json"] = [str(x) for x in diffs[:40]]
# headline table
tab = []
for nm in ("all_l_lt_47", "retained_A", "excluded_A_coverage", "excluded_B_coverage", "recovered_B_over_A", "nov_incomplete_l_lt_47", "nov_incomplete_l_lt_47_returning_B"):
    c = out[nm]["combined_source_y_v3_1_else_master_v3"]
    tab.append(dict(set=nm, n=c["n_clumps"], presence_eligible=c["presence"]["n_eligible"], presence1=c["presence"]["n_presence1"],
                    presence1_pct=None if c["presence"]["presence1_share"]["fraction"] is None else round(100 * c["presence"]["presence1_share"]["fraction"], 1),
                    presence_ci=c["presence"]["presence1_share"]["ci95_exact"], binary_eligible=c["binary_class"]["n_eligible"],
                    class1=c["binary_class"]["n_class1"],
                    class1_pct=None if c["binary_class"]["class1_share"]["fraction"] is None else round(100 * c["binary_class"]["class1_share"]["fraction"], 1),
                    class1_ci=c["binary_class"]["class1_share"]["ci95_exact"]))
R["headline_table"] = tab
# Fisher tests (descriptive): excluded vs retained under the same rule
def fisher(a, b, key):
    ca, cb = out[a]["combined_source_y_v3_1_else_master_v3"], out[b]["combined_source_y_v3_1_else_master_v3"]
    if key == "presence":
        t = [[ca["presence"]["n_presence1"], ca["presence"]["n_presence0"]], [cb["presence"]["n_presence1"], cb["presence"]["n_presence0"]]]
    else:
        t = [[ca["binary_class"]["n_class1"], ca["binary_class"]["n_class0"]], [cb["binary_class"]["n_class1"], cb["binary_class"]["n_class0"]]]
    return float(stats.fisher_exact(t)[1])

R["fisher_p_descriptive_uncorrected"] = {
    "A_excluded_cov_vs_retained_A_presence": fisher("excluded_A_coverage", "retained_A", "presence"),
    "A_excluded_cov_vs_retained_A_binary": fisher("excluded_A_coverage", "retained_A", "binary"),
    "B_excluded_cov_vs_retained_B_presence": fisher("excluded_B_coverage", "retained_B", "presence"),
    "B_excluded_cov_vs_retained_B_binary": fisher("excluded_B_coverage", "retained_B", "binary"),
    "recovered_vs_retained_A_presence": fisher("recovered_B_over_A", "retained_A", "presence"),
    "recovered_vs_retained_A_binary": fisher("recovered_B_over_A", "retained_A", "binary")}
json.dump(R, open(X.EVID + "/check5_celld_composition.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("differences vs run JSON:", len(diffs)); print(diffs[:8])
for r in tab:
    print(r)
print(json.dumps({k: R[k] for k in R if k.startswith("v3_vs")}))
print(R["fisher_p_descriptive_uncorrected"])
