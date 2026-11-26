"""Option-B check, step 5 (item 3): brightness of lost clumps under A (strict), B and C for parents with l<47 (train+validation
by centre longitude; no test fluxes read), own read of the Elia table.  Exact (Clopper-Pearson) binomial intervals.
Compares every number with loss_by_brightness.json.  Writes check3_brightness_loss.json, check3_top_tail_table.csv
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
M = M[M.pmw_glon_deg < 47].reset_index(drop=True)      # test-section rows dropped before any flux is attached
el = pd.read_csv(X.ELIA, usecols=["id", "f250", "f350", "f70", "mass"])
el = el[el.id.isin(M.clump_id)]
M = M.merge(el.rename(columns={"id": "clump_id"}), on="clump_id", how="left")
M["mass_pos"] = M.mass.where(M.mass > 0)
assert len(M) == 14146
T = json.load(open(X.OPTB_OUT + "/loss_by_brightness.json"))
lost = {"A": ~M.strict_A, "B": ~M.B_pass, "C": ~M.C_pass}
lost_cov = {"A": ~M.strict_coverage, "B": ~M.B_coverage, "C": pd.Series(False, index=M.index)}


def ci(k, n):
    c = stats.binomtest(int(k), int(n)).proportion_ci(method="exact")
    return [float(c.low), float(c.high)]


R = {}
rows = []
diffs = []
for popname, mask, tname in (("all_l_lt_47", np.ones(len(M), bool), "all_l_lt_47"),
                             ("zero_buffer_train_validation", M.in_zero_buffer_set.values, "zero_buffer_train_validation")):
    P = M[mask]
    pop = {}
    pop["n"] = int(len(P))
    pop["loss_rate_overall"] = {k: dict(k=int(v[mask].sum()), n=int(len(P)), ci95_exact=ci(v[mask].sum(), len(P))) for k, v in lost.items()}
    pop["loss_rate_coverage_only"] = {k: dict(k=int(v[mask].sum()), n=int(len(P)), ci95_exact=ci(v[mask].sum(), len(P))) for k, v in lost_cov.items()}
    tt = T["populations"][tname]
    for sk in ("loss_rate_overall", "loss_rate_coverage_only"):
        for k in "ABC":
            a, t = pop[sk][k], tt[sk][k]
            if (a["k"], a["n"]) != (t["k"], t["n"]) or not np.allclose(a["ci95_exact"], t["ci95_exact"], atol=1e-9):
                diffs.append((popname, sk, k, a, t))
    pop["top_tail"] = {}
    for var in ("f250", "f70", "f350", "mass_pos"):
        vals = P[var]
        fin = vals.dropna()
        pop["top_tail"][var] = {"n_with_value": int(len(fin))}
        for frac, key in ((0.01, "top_1pct"), (0.05, "top_5pct")):
            thr = float(np.quantile(fin.values, 1 - frac))
            sel = (vals >= thr).values
            ent = {"threshold": thr, "n_top": int(sel.sum())}
            for sk, lm, lab in (("overall", lost, "A"), ("overall", lost, "B"), ("overall", lost, "C"),
                                ("coverage_only", lost_cov, "A"), ("coverage_only", lost_cov, "B")):
                k = int(lm[lab][mask].values[sel].sum())
                ent["%s_%s" % (lab, sk)] = dict(k=k, n=int(sel.sum()), fraction=k / int(sel.sum()), ci95_exact=ci(k, sel.sum()))
                rows.append(dict(population=popname, variable=var, tail=key, rule=lab, kind=sk, threshold=thr, n_top=int(sel.sum()),
                                 k_lost=k, fraction=k / sel.sum(), ci_low=ci(k, sel.sum())[0], ci_high=ci(k, sel.sum())[1]))
            pop["top_tail"][var][key] = ent
            # compare with pilot-run JSON (overall)
            tj = tt["top_tail_overall"][var if var in tt["top_tail_overall"] else var][key]
            if abs(tj["threshold"] - thr) > 1e-9 * max(1, abs(thr)) or tj["n_top"] != ent["n_top"]:
                diffs.append((popname, var, key, "threshold/n_top", thr, tj["threshold"], ent["n_top"], tj["n_top"]))
            for lab in "ABC":
                a = ent["%s_overall" % lab]
                t = tj[lab]
                if (a["k"], a["n"]) != (t["k"], t["n"]) or not np.allclose(a["ci95_exact"], t["ci95_exact"], atol=1e-9):
                    diffs.append((popname, var, key, lab, a, t))
            tcj = tt["top_tail_coverage_only"][var][key]
            for lab in "AB":
                a = ent["%s_coverage_only" % lab]
                t = tcj[lab]
                if (a["k"], a["n"]) != (t["k"], t["n"]) or not np.allclose(a["ci95_exact"], t["ci95_exact"], atol=1e-9):
                    diffs.append((popname, var, key, lab + "_cov", a, t))
    R[popname] = pop
R["n_numbers_compared_with_pilot_json_diffs"] = len(diffs)
R["diffs_vs_loss_by_brightness_json"] = [str(d) for d in diffs[:40]]
# flux comparison of excluded vs retained (coverage only; all l<47) and recovered clumps
Q = [0.05, 0.25, 0.5, 0.75, 0.95]
fq = {}
for var in ("f250", "f70"):
    for name, ex_mask, ret_mask in (("A_excluded_cov_vs_retained", ~M.strict_coverage, M.strict_coverage),
                                    ("B_excluded_cov_vs_retained", ~M.B_coverage, M.B_coverage)):
        ex = M.loc[ex_mask, var].dropna()
        rt = M.loc[ret_mask, var].dropna()
        mw = stats.mannwhitneyu(ex, rt, alternative="two-sided")
        fq["%s/%s" % (var, name)] = dict(n_ex=int(len(ex)), n_ret=int(len(rt)), ex_q={str(q): float(ex.quantile(q)) for q in Q},
                                         ret_q={str(q): float(rt.quantile(q)) for q in Q}, p=float(mw.pvalue))
rec = M[M.recovered_B]
pr = M.f250.rank(pct=True)
fq["recovered_B_f250"] = dict(n=int(len(rec)), median=float(rec.f250.median()), q25=float(rec.f250.quantile(.25)), q75=float(rec.f250.quantile(.75)),
                              median_pct_rank=float(pr[rec.index].median()), n_in_top5=int((pr[rec.index] >= 0.95).sum()),
                              n_in_top1=int((M.f250 >= np.quantile(M.f250, 0.99))[rec.index].sum()))
exB = M[~M.B_coverage]
fq["B_excluded_f250"] = dict(n=int(len(exB)), median=float(exB.f250.median()), q25=float(exB.f250.quantile(.25)), q75=float(exB.f250.quantile(.75)),
                             median_pct_rank=float(pr[exB.index].median()))
R["flux_quantiles"] = fq
json.dump(R, open(X.EVID + "/check3_brightness_loss.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
pd.DataFrame(rows).to_csv(X.EVID + "/check3_top_tail_table.csv", index=False)
print("diffs vs pilot-run JSON:", len(diffs))
for d in diffs[:10]:
    print(d)
a = R["all_l_lt_47"]["top_tail"]
for v in ("f250", "f70"):
    for t in ("top_1pct", "top_5pct"):
        e = a[v][t]
        print(v, t, "thr %.2f n_top %d" % (e["threshold"], e["n_top"]),
              " ".join("%s %d (%.1f%% [%.1f,%.1f])" % (lab, e[lab + "_overall"]["k"], 100 * e[lab + "_overall"]["fraction"], 100 * e[lab + "_overall"]["ci95_exact"][0], 100 * e[lab + "_overall"]["ci95_exact"][1]) for lab in "ABC"))
print(json.dumps(fq["recovered_B_f250"]), json.dumps(fq["B_excluded_f250"]))
