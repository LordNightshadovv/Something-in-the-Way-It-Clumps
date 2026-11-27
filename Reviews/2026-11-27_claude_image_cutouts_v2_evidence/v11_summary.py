"""v2 check, step 11: collect headline numbers into RESULTS_SUMMARY.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X
E = X.EVID
L = lambda f: json.load(open(E + "/" + f))
S = dict(authorship=dict(author="Claude Code subagent", model="claude-sonnet-5-5 (Sonnet 5.5)", reasoning_effort="unknown", date="2026-11-27", role="independent verifier of the image-cutout v2 build",
         independence="Own code from the specs v1/v1.1/v1.2 freeze, raw maps, parent table, Elia table, assembly v2 outputs, v3.1 label files (test rows skipped by the CSV parser) and the run's outputs. Did not open scripts/ or tests/ of any run. Single labelled exception: v10 imports model_input_v2.py once to call load_inputs on train/validation. Not independent of the delegating chat."),
         v01_cache=L("v01_cache_summary.json")["summary"], v03_rule_table_vs_manifest={k: v for k, v in L("v03_manifest_comparison.json").items() if k != "columns_compared_list"},
         v04_fits_vs_arrays=L("v04_fits_vs_arrays.json"), v05_independent_pixels={k: v for k, v in L("v05_summary.json").items() if k != "images_strict_gt_1e5_list"},
         v06_geometry_background=L("v06_geometry_background.json"), v07_splits={k: v for k, v in L("v07_splits_check.json").items() if k != "export_file_details"},
         v08_catalogue={k: v for k, v in L("v08_catalogue_inputs.json").items() if k != "per_file"}, v09_normalization={k: v for k, v in L("v09_normalization.json").items() if k != "samples"},
         v10_loader={k: v for k, v in L("v10_loader_check.json").items() if k != "calls"})
calls = L("v10_loader_check.json")["calls"]
S["v10_loader_digest"] = dict(n_calls=len(calls), all_ids_equal=all(c["ids_equal_expected_order"] for c in calls.values()), all_labels_equal=all(c.get("labels_equal") in (True, None) for c in calls.values()),
                              all_channels_equal=all(c["channels_equal"] for c in calls.values()), max_abs_diff_over_all_calls=max(c["max_abs_diff_all_rows"] for c in calls.values()),
                              total_cells_over_tol=sum(c["n_cells_over_tol_all_rows"] for c in calls.values()), clumps_with_fill_compared_B=sum(c["n_clumps_with_fill_in_comparison"] for c in calls.values()))
json.dump(S, open(E + "/RESULTS_SUMMARY.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(S["v10_loader_digest"]))
