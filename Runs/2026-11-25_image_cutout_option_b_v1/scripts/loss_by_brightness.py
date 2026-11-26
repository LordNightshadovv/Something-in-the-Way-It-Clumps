#!/usr/bin/env python3
"""How bright are the clumps that strict (A), option B and option C lose?  (l < 47 only)

Scope: parents with pmw_glon < 47 (training + validation sections, 14,146) and, as a second
population, the 14,072 of them in the zero-buffer set.  Test-section parents are dropped the moment
a table is read: no Elia flux, no v1 maximum and no label of a test clump enters any statistic.

Brightness variables: Elia et al. 2021 catalogue f250, f350, f70 (Jy) and mass (> 0 only; negative
masses are unphysical fit results), by id (= clump_id, verified); and the v1 cutout maxima at 70 and
250 um computed by the pilot (``v1_max70``, ``v1_max250``; l < 47 only).

"Lost" under a rule:
 * overall   = not included under the rule (coverage rule or section support), as in the pilot;
 * coverage  = fails the rule's coverage test, ignoring section support (isolates the missing-pixel effect).
 A = strict (every band complete, single map); B = option B coverage rule; C = nothing is lost
 for coverage (only no-valid-pixel bands, none occur), so C overall = section-support failures.

Intervals are exact (Clopper-Pearson) 95 % binomial intervals.

Labels (cell D, train/validation rows only):
 * primary source: ``Runs/2026-11-21_model_ready_assembly_v2/outputs/y_{train,validation}_buffer_0arcmin.csv``
   (v3.1 presence labels; zero-buffer clumps only); the test y_ files are never opened;
 * v1 master catalogue (``Runs/2026-11-15_spatial_datasets_v1/outputs/master_spatial_catalogue.csv``,
   historical v3 labels, all parents): read in two passes so that rows with pmw_glon >= 47 are skipped by the
   CSV parser and never loaded.  Used for the clumps that are not in the zero-buffer set (the 44
   November-excluded l < 47 clumps among them).  v3 and v3.1 differ for 8 clumps with l < 47 (presence 0 -> null).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats

import option_b_lib as O

L = O.L
Q = (0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
TOPS = (0.01, 0.05)
RULES = ("A", "B", "C")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_master_labels_lt47() -> pd.DataFrame:
    """v1 master catalogue cell-D labels for parents with l < 47, two-pass (test rows never parsed)."""
    pos = pd.read_csv(O.MASTER_CSV, usecols=["clump_id", "pmw_glon_deg"])
    skip = set((pos.index[pos.pmw_glon_deg >= 47.0] + 1).tolist())   # +1: header line
    lab = pd.read_csv(O.MASTER_CSV, usecols=["clump_id", "pmw_glon_deg", "cell_D__has_detected_yso",
                                             "cell_D__presence_null_reason", "cell_D__binary_class",
                                             "cell_D__N_YSO"],
                      skiprows=lambda i: i in skip)
    assert (lab.pmw_glon_deg < 47.0).all() and len(lab) == int((pos.pmw_glon_deg < 47.0).sum())
    lab["m_presence_eligible"] = lab.cell_D__has_detected_yso.notna()
    lab["m_binary_eligible"] = lab.cell_D__binary_class.notna()
    return lab.rename(columns={"cell_D__has_detected_yso": "m_presence", "cell_D__binary_class": "m_binary",
                               "cell_D__presence_null_reason": "m_presence_null_reason"}).drop(columns=["pmw_glon_deg", "cell_D__N_YSO"])


def read_y_labels() -> pd.DataFrame:
    """v2 (v3.1) cell-D labels of the zero-buffer train and validation clumps; test y_ never opened."""
    out = []
    for sp in ("train", "validation"):
        y = pd.read_csv(L.V2_OUT / f"y_{sp}_buffer_0arcmin.csv",
                        usecols=["clump_id", "cell_D__has_detected_yso", "cell_D__binary_class",
                                 "cell_D__eligible_presence", "cell_D__eligible_binary_class"])
        y["y_split"] = sp
        out.append(y)
    y = pd.concat(out, ignore_index=True)
    y = y.rename(columns={"cell_D__has_detected_yso": "y_presence", "cell_D__binary_class": "y_binary",
                          "cell_D__eligible_presence": "y_presence_eligible",
                          "cell_D__eligible_binary_class": "y_binary_eligible"})
    y["y_presence_eligible"] = y.y_presence_eligible.astype(bool)
    y["y_binary_eligible"] = y.y_binary_eligible.astype(bool)
    return y


def frac_ci(k: int, n: int) -> dict:
    lo, hi = O.exact_ci(k, n)
    return {"k": int(k), "n": int(n), "fraction": (k / n) if n else None, "ci95_exact": [lo, hi]}


def top_tail(df: pd.DataFrame, var: str, lost: dict) -> dict:
    s = df[var].dropna()
    out = {"n_with_value": int(len(s))}
    for frac in TOPS:
        thr = float(s.quantile(1 - frac))
        top = df[df[var] >= thr]
        ent = {"threshold": thr, "n_top": int(len(top))}
        for name, col in lost.items():
            ent[name] = frac_ci(int(top[col].sum()), len(top))
        out[f"top_{int(frac * 100)}pct"] = ent
    return out


def quantile_rows(df: pd.DataFrame, var: str, lost: dict, pop_name: str) -> list:
    rows = []
    for name, col in lost.items():
        for grp, sub in (("excluded", df[df[col]]), ("retained", df[~df[col]])):
            v = sub[var].dropna()
            row = {"population": pop_name, "var": var, "rule_def": name, "group": grp, "n": int(len(v))}
            for q in Q:
                row[f"q{int(q * 100):02d}"] = float(v.quantile(q)) if len(v) else np.nan
            rows.append(row)
        ex, re_ = df.loc[df[col], var].dropna(), df.loc[~df[col], var].dropna()
        if len(ex) >= 2 and len(re_) >= 2:
            mw = stats.mannwhitneyu(ex, re_, alternative="two-sided")
            rows.append({"population": pop_name, "var": var, "rule_def": name, "group": "mannwhitney",
                         "n": int(len(ex)), "q50": float(mw.statistic / (len(ex) * len(re_))),
                         "q05": float(mw.pvalue)})   # q50 = P(excluded > retained), q05 = p-value
    return rows


def composition(sub: pd.DataFrame, pres_el, pres, bin_el, binv) -> dict:
    pe = sub[sub[pres_el].astype(bool)]
    be = sub[sub[bin_el].astype(bool)]
    p1, b1 = int((pe[pres] == 1).sum()), int((be[binv] == 1).sum())
    return {"n_clumps": int(len(sub)),
            "presence": {"n_eligible": int(len(pe)), "n_null": int(len(sub) - len(pe)), "n_presence1": p1,
                         "n_presence0": int(len(pe) - p1), "presence1_share": frac_ci(p1, len(pe))},
            "binary_class": {"n_eligible": int(len(be)), "n_null": int(len(sub) - len(be)), "n_class1": b1,
                             "n_class0": int(len(be) - b1), "class1_share": frac_ci(b1, len(be))}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=O.RUN / "outputs")
    args = ap.parse_args()
    out = args.out_dir
    t0 = time.time()
    rb = pd.read_csv(out / "rule_b_all.csv")
    df = rb[rb.pmw_glon_deg < 47.0].copy()          # test-section rows are dropped here, before anything else
    assert (df.section != "test").all() and len(df) == 14146
    ids = set(df.clump_id)
    # ---- brightness ------------------------------------------------------------------------
    el = pd.read_csv(O.ELIA_CSV, usecols=["id", "f70", "f250", "f350", "mass"])
    el = el[el.id.isin(ids)].rename(columns={"id": "clump_id"})
    assert el.clump_id.is_unique and len(el) == len(df)
    df = df.merge(el, on="clump_id", how="left")
    df["mass_pos"] = df.mass.where(df.mass > 0)
    st70 = pd.read_csv(O.PILOT_OUT / "v1_cutout_stats.csv")
    st250 = pd.read_csv(O.PILOT_OUT / "v1_cutout_stats_250um.csv")
    df = df.merge(st70, on="clump_id", how="left").merge(st250, on="clump_id", how="left")
    # ---- loss flags ------------------------------------------------------------------------
    df["lost_A"] = ~df.strict_A
    df["lost_B"] = ~df.B_pass
    df["lost_C"] = ~df.C_pass_fillable
    df["lostcov_A"] = ~df.strict_coverage
    df["lostcov_B"] = ~df.B_coverage
    df["lostcov_C"] = ~df.C_fillable
    variables = ["f250", "f350", "f70", "mass_pos", "v1_max70", "v1_max250"]
    pops = {"all_l_lt_47": df, "zero_buffer_train_validation": df[df.in_zero_buffer_set]}
    res = {"scope": "pmw_glon < 47 only; test-section rows dropped on reading",
           "elia_id_equals_clump_id": True, "variables": variables, "populations": {}}
    qrows = []
    for pname, pop in pops.items():
        e = {"n": int(len(pop))}
        lost_overall = {r: f"lost_{r}" for r in RULES}
        lost_cov = {r: f"lostcov_{r}" for r in RULES}
        e["loss_rate_overall"] = {r: frac_ci(int(pop[c].sum()), len(pop)) for r, c in lost_overall.items()}
        e["loss_rate_coverage_only"] = {r: frac_ci(int(pop[c].sum()), len(pop)) for r, c in lost_cov.items()}
        e["top_tail_overall"], e["top_tail_coverage_only"] = {}, {}
        for v in variables:
            e["top_tail_overall"][v] = top_tail(pop, v, lost_overall)
            e["top_tail_coverage_only"][v] = top_tail(pop, v, lost_cov)
            qrows += quantile_rows(pop, v, {f"{r}_overall": c for r, c in lost_overall.items()}, pname)
            qrows += quantile_rows(pop, v, {f"{r}_coverage": c for r, c in lost_cov.items()}, pname)
        res["populations"][pname] = e
    qdf = pd.DataFrame(qrows)
    O.atomic_to_csv(qdf, out / "loss_flux_quantiles.csv")
    # ---- compact top-tail table ------------------------------------------------------------
    trows = []
    for pname, e in res["populations"].items():
        for dname, key in (("overall", "top_tail_overall"), ("coverage_only", "top_tail_coverage_only")):
            for v, t in e[key].items():
                for tn in ("top_1pct", "top_5pct"):
                    ent = t[tn]
                    for r in RULES:
                        c = ent[r]
                        trows.append({"population": pname, "definition": dname, "variable": v, "tail": tn,
                                      "threshold": ent["threshold"], "n_top": ent["n_top"], "rule": r,
                                      "k_lost": c["k"], "fraction_lost": c["fraction"],
                                      "ci95_low": c["ci95_exact"][0], "ci95_high": c["ci95_exact"][1]})
    O.atomic_to_csv(pd.DataFrame(trows), out / "loss_top_tail_table.csv")
    log("brightness done")

    # ---- labels ----------------------------------------------------------------------------
    yl = read_y_labels()
    ml = read_master_labels_lt47()
    d2 = df.merge(yl, on="clump_id", how="left").merge(ml, on="clump_id", how="left")
    d2["has_y"] = d2.y_split.notna()
    # combined: v3.1 y_ label where the clump is in the zero-buffer set, else the v1 master (v3) label
    for stem in ("presence", "binary"):
        d2[f"c_{stem}_eligible"] = np.where(d2.has_y, d2[f"y_{stem}_eligible"].fillna(False).astype(bool),
                                            d2[f"m_{stem}_eligible"].astype(bool))
        d2[f"c_{stem}"] = np.where(d2.has_y, d2[f"y_{stem}"], d2[f"m_{stem}"])
    assert d2.has_y.sum() == d2.in_zero_buffer_set.sum()
    assert (d2.has_y == d2.in_zero_buffer_set).all()
    lab = {"sources": {
        "y_v2_v3_1": "Runs/2026-11-21_model_ready_assembly_v2/outputs/y_{train,validation}_buffer_0arcmin.csv (v3.1 presence labels; zero-buffer clumps only)",
        "master_v1_v3": "Runs/2026-11-15_spatial_datasets_v1/outputs/master_spatial_catalogue.csv (historical v3 labels; rows with pmw_glon >= 47 skipped by the parser)"}}
    # v3 vs v3.1 agreement on the clumps present in both
    both = d2[d2.has_y]
    agree = {"n_in_both": int(len(both)),
             "presence_eligibility_differs": int((both.y_presence_eligible != both.m_presence_eligible).sum()),
             "presence_value_differs_where_both_eligible": int(((both.y_presence != both.m_presence) &
                                                               both.y_presence_eligible & both.m_presence_eligible).sum()),
             "binary_eligibility_differs": int((both.y_binary_eligible != both.m_binary_eligible).sum()),
             "binary_value_differs_where_both_eligible": int(((both.y_binary != both.m_binary) &
                                                             both.y_binary_eligible & both.m_binary_eligible).sum()),
             "presence_differs_clump_ids": both.clump_id[both.y_presence_eligible != both.m_presence_eligible].tolist()}
    lab["v3_vs_v3_1_on_zero_buffer_train_validation"] = agree
    # sets
    sets = {
        "all_l_lt_47": d2.clump_id.notna(),
        "retained_A": d2.strict_A, "excluded_A_overall": ~d2.strict_A, "excluded_A_coverage": ~d2.strict_coverage,
        "retained_B": d2.B_pass, "excluded_B_overall": ~d2.B_pass, "excluded_B_coverage": ~d2.B_coverage,
        "recovered_B_over_A": d2.recovered_B,
        "excluded_B_coverage_AND_excluded_A": ~d2.B_coverage & ~d2.strict_coverage,
        "nov_incomplete_l_lt_47": d2.v1_nov_incomplete,
        "nov_incomplete_l_lt_47_returning_B": d2.v1_nov_incomplete & d2.B_coverage,
    }
    comp = {}
    for sname, m in sets.items():
        sub = d2[m]
        comp[sname] = {
            "n_clumps": int(len(sub)),
            "y_v3_1_source": composition(sub[sub.has_y], "y_presence_eligible", "y_presence",
                                         "y_binary_eligible", "y_binary") | {"n_clumps_with_y_labels": int(sub.has_y.sum())},
            "master_v3_source_all_clumps_in_set": composition(sub, "m_presence_eligible", "m_presence",
                                                             "m_binary_eligible", "m_binary"),
            "combined_source_y_v3_1_else_master_v3": composition(sub, "c_presence_eligible", "c_presence",
                                                                 "c_binary_eligible", "c_binary"),
        }
        no_y = sub[~sub.has_y]
        comp[sname]["master_v3_source_clumps_not_in_zero_buffer_set"] = composition(
            no_y, "m_presence_eligible", "m_presence", "m_binary_eligible", "m_binary")
    lab["composition"] = comp
    res["labels"] = lab
    # per-clump table of excluded / recovered clumps (train/validation only), for the record
    keep = ["clump_id", "pmw_glon_deg", "section", "in_zero_buffer_set", "v1_nov_incomplete", "strict_A", "B_pass",
            "recovered_B", "strict_coverage", "B_coverage", "section_support_pass", "reason_strict", "reason_B",
            "f70", "f250", "f350", "mass", "v1_max70", "v1_max250",
            "y_presence", "y_presence_eligible", "y_binary", "y_binary_eligible", "m_presence", "m_presence_eligible",
            "m_binary", "m_binary_eligible", "c_presence", "c_presence_eligible", "c_binary", "c_binary_eligible"]
    aff = d2[~d2.strict_coverage | d2.recovered_B | d2.v1_nov_incomplete][keep].sort_values("clump_id")
    O.atomic_to_csv(aff, out / "affected_clumps_l_lt_47_with_flux_and_labels.csv")
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    O.atomic_write_text(out / "loss_by_brightness.json", json.dumps(res, indent=2, default=O.json_default) + "\n")
    log("done")
    # console digest
    for pname, e in res["populations"].items():
        print(pname, "n", e["n"])
        print("  overall loss:", {r: (v["k"], round(v["fraction"], 5)) for r, v in e["loss_rate_overall"].items()})
        print("  coverage loss:", {r: (v["k"], round(v["fraction"], 5)) for r, v in e["loss_rate_coverage_only"].items()})
        for v in ("f250", "f350", "f70", "mass_pos"):
            for tn in ("top_1pct", "top_5pct"):
                t = e["top_tail_overall"][v][tn]
                print(f"  {v:9s} {tn}: n_top {t['n_top']}", {r: (t[r]["k"], round(t[r]["fraction"], 3),
                                                              [round(x, 3) for x in t[r]["ci95_exact"]]) for r in RULES})


if __name__ == "__main__":
    main()
