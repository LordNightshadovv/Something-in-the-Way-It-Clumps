"""Option-B check, step 10: collect headline numbers and id lists into RESULTS_SUMMARY.json."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

E = X.EVID
M = pd.read_csv(E + "/b03_my_rule_table.csv")
c1 = json.load(open(E + "/check1_row_comparison.json"))
c2 = json.load(open(E + "/check2_section_counts.json"))
c3 = json.load(open(E + "/check3_brightness_loss.json"))
c4 = json.load(open(E + "/check4_extracted_summary.json"))
c4f = json.load(open(E + "/check4_own_fill.json"))
c4i = json.load(open(E + "/check4_import_step.json"))
c5 = json.load(open(E + "/check5_celld_composition.json"))
b01 = json.load(open(E + "/b01_map_components.json"))
P4 = pd.read_csv(E + "/check4_extracted_pixels.csv")
S = {}
S["authorship"] = dict(author="Claude Code subagent", model="claude-sonnet-5-5 (Sonnet 5.5)", reasoning_effort="unknown", date="2026-11-26",
                       role="independent verifier of option B", independence=(
                           "Code written from policy v1/v1.1, raw maps, parent table, Elia table, train/validation y_ files and run outputs. "
                           "Did not open scripts/ or tests/ of either pilot run. Single labelled exception: b08 imports the run's model_input.py once "
                           "(introspection only; source not read) as instructed by the coordinator. Not independent of the delegating chat."))
S["item1"] = dict(columns_compared=c1["columns_compared"], rows=c1["rows_compared"], cells=c1["cells_compared"],
                  mismatching_cells=c1["total_mismatching_cells"], candidate_rows=c1["candidate_rows_mine"],
                  candidate_level_mismatches={k: v["n_mismatch"] for k, v in c1["candidate_level_columns"].items()},
                  incomplete_parents=c1["n_parents_incomplete_any_band_mine"], incomplete_summary=c1["incomplete_parents_summary"],
                  decisions_changed_by_4_connectivity=int((M.B_coverage != M.B_coverage_edge4).sum()),
                  candidate_rows_where_4conn_edge_count_differs_from_8conn=c1["candidate_level_edge4_vs_edge8_rows_differing_mine"],
                  candidate_rows_where_stricter_w0_edge_differs=c1["candidate_level_edge_w0_vs_edge8_rows_differing"],
                  support_box_max_abs_diff_deg=c1["support_box_max_abs_diff_deg"])
S["item1"]["B_excluded_hole_ids"] = [int(x) for x in M[(~M.B_rule1_pass)].clump_id]
S["item1"]["B_excluded_map_edge_only_ids"] = [int(x) for x in M[(M.B_rule1_pass) & (~M.B_rule2_pass)].clump_id]
S["item1"]["map_edge_bands"] = {int(r.clump_id): [bd for bd in X.BANDS if r["n_edge_%d" % bd] > 0] for _, r in M[~M.B_rule2_pass].iterrows()}
S["item1"]["recovered_B_ids_all_sections"] = [int(x) for x in M[M.recovered_B].clump_id]
S["item1"]["b01_exterior_components_8conn"] = dict(
    maps=len(b01), interior_hole_components_total=int(sum(m["conn8"]["n_interior_hole_components"] for m in b01)),
    largest_interior_hole_px=int(max(m["conn8"]["largest_interior_hole_px"] for m in b01)))
S["item2"] = dict(n_claims=c2["n_claims"], n_agree=c2["n_claims_agree"], disagreeing=c2["claims_disagreeing"], all_parents=c2["all_parents"],
                  zero_buffer=c2["zero_buffer"], november_47=c2["november_47"], shared_identity=c2["shared_identity"])
S["item3"] = dict(diffs_vs_run_json=c3["n_numbers_compared_with_pilot_json_diffs"], all_l_lt_47_f250_f70=
                  {v: {t: {k: c3["all_l_lt_47"]["top_tail"][v][t][k] for k in ("threshold", "n_top", "A_overall", "B_overall", "C_overall", "A_coverage_only", "B_coverage_only")}
                       for t in ("top_1pct", "top_5pct")} for v in ("f250", "f70")},
                  loss_rates=c3["all_l_lt_47"]["loss_rate_overall"], flux_quantiles=c3["flux_quantiles"])
S["item4"] = dict(pixels=c4, own_fill=c4f, import_step={k: v for k, v in c4i.items() if k != "public_api_signatures"},
                  images_strict_gt_1e5=int((P4.max_rel_strict > 1e-5).sum()), images_strict_gt_1e5_by_band=P4[P4.max_rel_strict > 1e-5].band.value_counts().to_dict(),
                  images_strict_gt_1e5_list=P4[P4.max_rel_strict > 1e-5][["clump_id", "band", "max_rel_strict", "max_rel_cancel_aware"]].to_dict("records"))
S["item5"] = dict(n_differences_vs_run_json=c5["n_differences_vs_run_json"], headline=c5["headline_table"], fisher_p_descriptive=c5["fisher_p_descriptive_uncorrected"],
                  v3_vs_v31=[c5["v3_vs_v3_1_presence_eligibility_differs_ids"], c5["v3_vs_v3_1_presence_value_differs_where_both_eligible"], c5["v3_vs_v3_1_binary_differs"]])
json.dump(S, open(E + "/RESULTS_SUMMARY.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: S[k] for k in ("item1",)}, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:3500])
print(S["item4"]["images_strict_gt_1e5"], S["item4"]["images_strict_gt_1e5_by_band"])
