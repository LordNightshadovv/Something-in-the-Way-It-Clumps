"""Option-B check, step 4 (item 2): section counts A/B/C over all 17,596 parents and over the 17,505 zero-buffer clumps,
band-level losses, map-choice changes, fill-fraction flags, shared-identity components, and the 47 November-incomplete
clumps -- all from MY table (b03_my_rule_table.csv) -- compared with the numbers claimed in the option-B README.
Writes check2_section_counts.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

M = pd.read_csv(X.EVID + "/b03_my_rule_table.csv")
BANDS = X.BANDS
R = {}
checks = []


def chk(name, mine, claimed):
    ok = (mine == claimed) if not isinstance(mine, float) else bool(abs(mine - claimed) < 1e-3)
    checks.append(dict(item=name, mine=mine, claimed=claimed, agree=bool(ok)))


# ---------------------------------------------------------------- all parents by section
claim_all = {"validation": dict(n=2891, support=2858, A=2802, B=2834, C=2858, plusB=32, Bcov_excl=24, hole=21, edge=3),
             "train": dict(n=11255, support=11227, A=11152, B=11201, C=11227, plusB=49, Bcov_excl=26, hole=26, edge=0),
             "test": dict(n=3450, support=3432, A=3425, B=3429, C=3432, plusB=4, Bcov_excl=3, hole=3, edge=0)}
allp = {}
for sc, cl in claim_all.items():
    s = M[M.section == sc]
    d = dict(n=len(s), support=int(s.section_support_pass.sum()), A=int(s.strict_A.sum()), B=int(s.B_pass.sum()), C=int(s.C_pass.sum()),
             plusB=int(s.recovered_B.sum()), Bcov_excl=int((~s.B_coverage).sum()),
             hole=int(((~s.B_rule1_pass) & s.B_rule2_pass).sum()), edge=int((s.B_rule1_pass & ~s.B_rule2_pass).sum()),
             hole_and_edge=int(((~s.B_rule1_pass) & ~s.B_rule2_pass).sum()),
             section_support_fail=int((~s.section_support_pass).sum()))
    allp[sc] = d
    for k, v in cl.items():
        chk("all_parents/%s/%s" % (sc, k), d[k], v)
tot = {k: sum(allp[s][k] for s in allp) for k in ("n", "support", "A", "B", "C", "plusB", "Bcov_excl", "hole", "edge")}
for k, v in dict(n=17596, support=17517, A=17379, B=17464, C=17517, plusB=85, Bcov_excl=53).items():
    chk("all_parents/total/%s" % k, tot[k], v)
chk("all_parents/section_support_fail_by_section(33/28/18)", [allp[s]["section_support_fail"] for s in ("validation", "train", "test")], [33, 28, 18])
R["all_parents"] = allp
R["all_parents_total"] = tot

# ---------------------------------------------------------------- zero-buffer set
claim_zb = {"validation": dict(n=2855, A=2802, B=2834, C=2840, plusB=32), "train": dict(n=11217, A=11152, B=11199, C=11201, plusB=47),
            "test": dict(n=3433, A=3425, B=3429, C=3429, plusB=4)}
zb = {}
for sc, cl in claim_zb.items():
    s = M[M.zero_buffer_partition == sc]
    d = dict(n=len(s), A=int(s.strict_A.sum()), B=int(s.B_pass.sum()), C=int(s.C_pass.sum()), plusB=int(s.recovered_B.sum()),
             section_support_fail=int((~s.section_support_pass).sum()))
    zb[sc] = d
    for k, v in cl.items():
        chk("zero_buffer/%s/%s" % (sc, k), d[k], v)
ztot = {k: sum(zb[s][k] for s in zb) for k in ("n", "A", "B", "C", "plusB", "section_support_fail")}
for k, v in dict(n=17505, A=17379, B=17462, C=17470, plusB=83, section_support_fail=35).items():
    chk("zero_buffer/total/%s" % k, ztot[k], v)
R["zero_buffer"] = zb
R["zero_buffer_total"] = ztot
R["zero_buffer_membership_total"] = int(M.in_zero_buffer_set.sum())

# ---------------------------------------------------------------- band-level losses
claim_band = {70: (6, 0, 1, 5), 160: (16, 2, 3, 11), 250: (127, 49, 0, 78), 350: (7, 4, 0, 3), 500: (6, 0, 0, 6)}
bl = {}
for bd, cl in claim_band.items():
    inc = ~M[f"complete_{bd}"]
    d = (int(inc.sum()), int((M[f"n_invalid_ellipse_{bd}"] > 0).sum()), int((M[f"n_edge_{bd}"] > 0).sum()),
         int((inc & M[f"band_B_ok_{bd}"]).sum()))
    bl[bd] = d
    chk("band_losses/%d(strict_incomplete,hole_in_ellipse,map_edge,holes_but_pass_B)" % bd, list(d), list(cl))
R["band_losses"] = {str(k): v for k, v in bl.items()}
chk("B_excl_total_50_hole_3_edge", [int(((~M.B_rule1_pass)).sum()), int((M.B_rule1_pass & ~M.B_rule2_pass).sum())], [50, 3])
chk("band-level hole failures 55", int(sum((M[f"n_invalid_ellipse_{bd}"] > 0).sum() for bd in BANDS)), 55)

# ---------------------------------------------------------------- map choice
nB = int(sum((M[f"map_rule_{bd}"] == "B_order").sum() for bd in BANDS))
nd = int(sum(M[f"map_differs_v1_{bd}"].sum() for bd in BANDS))
chk("map_choice/B_order_parent_bands", nB, 162)
chk("map_choice/differs_from_v1_rule_parent_bands", nd, 6)
chk("map_choice/clumps_with_difference", int(M.any_map_differs_v1.sum()), 4)
chk("map_choice/inclusion_changes", int((M.B_coverage != M.B_coverage_if_v1_maps).sum()), 0)
chk("map_choice/B_rescued_by_other_map", int(M.B_rescued_by_other_map.sum()), 0)
R["map_choice_differs_clumps"] = {int(r.clump_id): [bd for bd in BANDS if r[f"map_differs_v1_{bd}"]] for _, r in M[M.any_map_differs_v1].iterrows()}
R["map_choice_differs_clump_sections"] = M[M.any_map_differs_v1].groupby("section").clump_id.apply(lambda s: [int(x) for x in s]).to_dict()

# ---------------------------------------------------------------- fill-fraction flags
ff = {}
for sc in ("validation", "train", "test"):
    s = M[(M.section == sc) & M.B_pass]
    cs = M[(M.section == sc) & M.C_pass]
    ff[sc] = dict(B_included=len(s), B_any_filled=int((s.max_filled_frac > 0).sum()), B_gt5=int(s.fill_gt5pct_any.sum()),
                  B_max_frac=float(s.max_filled_frac.max()), B_below_1pct_among_filled=int(((s.max_filled_frac > 0) & (s.max_filled_frac <= 0.01)).sum()),
                  C_gt5=int(cs.fill_gt5pct_any.sum()), C_max_frac=float(cs.max_filled_frac.max()),
                  B_gt5_ids=[int(x) for x in s[s.fill_gt5pct_any].clump_id])
R["fill_fraction"] = ff
chk("fill/B_gt5 validation,train,test", [ff[s]["B_gt5"] for s in ("validation", "train", "test")], [2, 0, 0])
chk("fill/B_any_filled", [ff[s]["B_any_filled"] for s in ("validation", "train", "test")], [32, 49, 4])
chk("fill/B_below1pct", [ff[s]["B_below_1pct_among_filled"] for s in ("validation", "train", "test")], [23, 40, 4])
chk("fill/B_max val,train,test", [round(ff[s]["B_max_frac"], 3) for s in ("validation", "train", "test")], [0.092, 0.024, 0.006])
chk("fill/C_gt5", [ff[s]["C_gt5"] for s in ("validation", "train", "test")], [6, 3, 2])
chk("fill/C_max", [round(ff[s]["C_max_frac"], 3) for s in ("validation", "train", "test")], [0.238, 0.17, 0.434])
chk("fill/B_gt5_ids_validation", ff["validation"]["B_gt5_ids"], [7831, 7848])

# ---------------------------------------------------------------- shared identity components
cm = pd.read_csv(X.V1OUT + "/component_members.csv")
cm = cm.merge(M[["clump_id", "section"]], on="clump_id")
nsec = cm.groupby("shared_entity_component_id").section.nunique()
R["shared_identity"] = dict(n_components=int(len(nsec)), n_components_spanning_sections_mine=int((nsec > 1).sum()),
                            n_flag_crosses_in_file=int(cm.shared_identity_crosses_sections.sum()),
                            max_component_size=int(cm.shared_entity_component_size.max()))
chk("shared_identity/no component spans sections (centre sections)", int((nsec > 1).sum()), 0)

# ---------------------------------------------------------------- the 47 November clumps
nov = M[M.v1_nov_incomplete]
d = dict(n=len(nov), by_section=nov.section.value_counts().to_dict(), n_B_pass=int(nov.B_pass.sum()),
         returning_ids=[int(x) for x in nov[nov.B_pass].clump_id], n_strict_A=int(nov.strict_A.sum()),
         n_section_support_pass=int(nov.section_support_pass.sum()),
         n_hole_in_ellipse=int((~nov.B_rule1_pass).sum()), n_map_edge=int((~nov.B_rule2_pass).sum()),
         n_in_zero_buffer=int(nov.in_zero_buffer_set.sum()), returning_in_zero_buffer=int(nov[nov.B_pass].in_zero_buffer_set.sum()),
         returning_sections=nov[nov.B_pass].section.tolist(),
         returning_invalid_in_ellipse_by_band={int(r.clump_id): {bd: int(r[f"n_invalid_ellipse_{bd}"]) for bd in BANDS} for _, r in nov[nov.B_pass].iterrows()},
         returning_invalid_250=[int(x) for x in nov[nov.B_pass].n_invalid_250],
         returning_support_pass=nov[nov.B_pass].section_support_pass.tolist(),
         n_November_l_lt_47=int((nov.section != "test").sum()),
         validation_return=int(nov[(nov.section == "validation")].B_pass.sum()), test_return=int(nov[(nov.section == "test")].B_pass.sum()))
R["november_47"] = d
chk("nov47/n", d["n"], 47)
chk("nov47/by_section", [d["by_section"].get(s, 0) for s in ("validation", "train", "test")], [18, 26, 3])
chk("nov47/returning_ids", sorted(d["returning_ids"]), [18975, 20682])
chk("nov47/n_return", d["n_B_pass"], 2)
chk("nov47/hole_in_ellipse_clumps", d["n_hole_in_ellipse"], 45)
chk("nov47/map_edge_clumps", d["n_map_edge"], 0)
chk("nov47/returning invalid at 250 (16,15)", sorted(d["returning_invalid_250"]), [15, 16])
chk("nov47/returning not in zero-buffer", d["returning_in_zero_buffer"], 0)
chk("nov47/strict returns none", d["n_strict_A"], 0)
R["claims_vs_mine"] = checks
R["n_claims"] = len(checks)
R["n_claims_agree"] = int(sum(c["agree"] for c in checks))
R["claims_disagreeing"] = [c for c in checks if not c["agree"]]
json.dump(R, open(X.EVID + "/check2_section_counts.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: R[k] for k in ("all_parents", "zero_buffer", "november_47", "n_claims", "n_claims_agree", "claims_disagreeing", "shared_identity", "fill_fraction")}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
