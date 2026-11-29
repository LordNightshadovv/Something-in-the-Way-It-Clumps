#!/usr/bin/env python3
"""Stage 0 (Mac, light, read-only): audits that need no model fit.  Train and validation only.

  1. hashes of the frozen week-9 scripts and of every saved validation file read
  2. all week-9 sweep settings x seeds scored with every metric (from the saved validation predictions); the macro_f1@0.5
     choice versus the log_loss-optimal choice per family and task (audit M2)
  3. the duplicate random-forest setting (leaf5 == leaf5_sqrt for classifiers)
  4. exact-0.50 ties and the `>= 0.5` versus `> 0.5` flips in the catalogue re-run's saved validation predictions (audit M6a)
  5. feature audit: no mid-IR band / evolutionary flag in any feature set, the loader's output or the bundle (audit M4)
  6. missingness of every feature by sample / task / partition (audit M6b)
  7. P1 sensitivity row counts
  8. shared-cohort row counts against the catalogue re-run's README
Writes outputs/audit_v3_2/* (label version v3.2, default) or outputs/audit/* (v3.1, the legacy 2026-11-28 audit).
Run:  python -B scripts/00_audit_inputs.py [--label-version v3.1]
Items 2 to 4 audit the week-9 sweep and the round-2 saved predictions, which do not depend on the label version; items 5 to 8 read
the bundle and the loader of the chosen version.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import tfc_common as C
import tfc_cohort as K
import tfc_features as F
import tfc_labels as LV
import tfc_models as M
import tfc_week9 as W
from tfc_metrics import tie_flip_report

# shared-cohort sizes per label version: the receipts of `tfc_labels` (v3.1: catalogue re-run README, "Shared clumps";
# v3.2: README of the v3.2 catalogue-input run, "Effect on the shared clump cohorts")
EXPECTED_BY_VERSION = {v: {tuple(k.split("/")): n for k, n in LV.RECEIPTS[v]["shared_rows"].items()} for v in LV.LABEL_VERSIONS}
REPORTED_FLIPS = {"B": 19, "A": 14}     # audit M6: exact-0.50 ties of the saved validation predictions


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label-version", choices=list(LV.LABEL_VERSIONS), default=LV.DEFAULT_LABEL_VERSION)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: outputs/audit_v3_2 (v3.2) or outputs/audit (v3.1)")
    a = ap.parse_args()
    version = LV.set_active(a.label_version)
    AUDIT = a.out_dir or C.audit_dir(version)
    AUDIT.mkdir(parents=True, exist_ok=True)
    bundle_receipt = LV.verify_bundle(C.inputs_dir(version), version)             # fail closed
    result = {"label_version": version, "label_receipt": bundle_receipt}

    # 1 + 2 ---------------------------------------------------------------------------------------------------------
    C.load_frozen("data", version), C.load_frozen("model")
    result["frozen_script_sha256_verified"] = C.FROZEN_SHA256
    metrics = pd.concat([W.sweep_metrics(t) for t in C.TASKS], ignore_index=True)
    metrics.to_csv(C.new_file(AUDIT / "week9_sweep_validation_metrics.csv"), index=False, float_format="%.10g")
    selection = {}
    for task in C.TASKS:
        d = metrics[metrics.task == task]
        sel_json = C.WEEK9 / W.SWEEP_DIRS[task][0] / "sweep.json"
        recorded = {k: v["setting"] for k, v in __import__("json").loads(sel_json.read_text())["selected"].items()}
        entry = {"n_validation_rows": int(d.n.iloc[0]), "sweep_json_sha256": C.sha256_file(sel_json),
                 "selected_in_sweep_json": recorded, "families": {}}
        for family in ("lightgbm", "random_forest"):
            fam = d[d.family == family]
            if task == "presence" and family == "random_forest":
                pass
            by_f1 = W.select_best(fam, family, "macro_f1", lower_is_better=False)
            by_ll = W.select_best(fam, family, "log_loss", lower_is_better=True)
            by_ap = W.select_best(fam, family, "average_precision", lower_is_better=False)
            entry["families"][family] = {"macro_f1_at_0.5_optimal": by_f1, "log_loss_optimal": by_ll,
                                         "average_precision_optimal": by_ap}
            rec = recorded.get(f"{W.SWEEP_DIRS[task][1]}_{family}")
            assert rec == by_f1["setting"], f"recomputed macro_f1 choice {by_f1['setting']} != sweep.json {rec}"
        selection[task] = entry
        log(task, {f: (e["macro_f1_at_0.5_optimal"]["setting"], e["log_loss_optimal"]["setting"]) for f, e in entry["families"].items()})
    result["selection"] = selection
    # the comparators this run uses must be exactly those
    for task in C.TASKS:
        for name, fam in M.COMPARATOR_FAMILY.items():
            key = "log_loss_optimal" if "logloss" in name else "macro_f1_at_0.5_optimal"
            got = selection[task]["families"][fam][key]["setting"]
            assert got == M.COMPARATOR_SETTINGS[task][name], f"{task}/{name}: sweep says {got}, comparator uses {M.COMPARATOR_SETTINGS[task][name]}"

    # compact table: the frozen (macro_f1@0.5) and the log_loss-optimal setting, every metric, seed 42 and 3-seed mean ----------
    from tfc_metrics import METRICS as METRIC_NAMES
    rows_sel = []
    for task in C.TASKS:
        for family, e in selection[task]["families"].items():
            for role, key in (("macro_f1@0.5-selected (frozen)", "macro_f1_at_0.5_optimal"), ("log_loss-optimal", "log_loss_optimal")):
                setting = e[key]["setting"]
                d = metrics[(metrics.task == task) & (metrics.family == family) & (metrics.setting == setting)]
                row = {"task": task, "family": family, "role": role, "setting": setting, "n_validation_rows": int(d.n.iloc[0])}
                for m in METRIC_NAMES:
                    row[f"{m}_seed42"] = float(d[d.seed == C.MAIN_SEED][m].iloc[0])
                    row[f"{m}_mean3"] = float(d[m].mean())
                rows_sel.append(row)
    pd.DataFrame(rows_sel).to_csv(C.new_file(AUDIT / "week9_selection_table.csv"), index=False, float_format="%.6f")

    # 3 -------------------------------------------------------------------------------------------------------------------
    dup = {"frozen_grid_classifier": M.duplicate_rf_settings("classification", M.RF_GRID_FROZEN),
           "frozen_grid_regressor": M.duplicate_rf_settings("regression", M.RF_GRID_FROZEN),
           "new_classification_grid": M.duplicate_rf_settings("classification", M.rf_grid("presence")),
           "dropped": M.RF_DROPPED_FOR_CLASSIFICATION}
    same = {}
    for task in C.TASKS:
        for seed in C.SEEDS:
            a = W.read_prediction_file(C.WEEK9 / W.SWEEP_DIRS[task][0] / f"{W.SWEEP_DIRS[task][1]}_random_forest_leaf5_{seed}.csv")
            b = W.read_prediction_file(C.WEEK9 / W.SWEEP_DIRS[task][0] / f"{W.SWEEP_DIRS[task][1]}_random_forest_leaf5_sqrt_{seed}.csv")
            diff = float(np.max(np.abs(a.probability_class_1.to_numpy() - b.probability_class_1.to_numpy())))
            same[f"{task}/seed{seed}"] = {"max_abs_probability_difference": diff,
                                          "identical_labels": bool(np.array_equal(a.predicted.to_numpy(), b.predicted.to_numpy())),
                                          "same_forest": diff < 1e-12 and a.clump_id.equals(b.clump_id)}
    dup["saved_predictions_leaf5_vs_leaf5_sqrt"] = same
    result["random_forest_duplicate"] = dup
    assert dup["frozen_grid_classifier"] == [("leaf5_sqrt", "leaf5")] and not dup["new_classification_grid"]
    assert all(v["same_forest"] and v["identical_labels"] for v in same.values()), same

    # 4 -------------------------------------------------------------------------------------------------------------------
    flips = {}
    for variant in ("own", "shared_B", "shared_A"):
        for task in C.TASKS:
            for fam in ("random_forest", "lightgbm"):
                path = C.CATRERUN / "outputs" / "cat_preds" / f"{variant}__{task}__{fam}.csv"
                W.refuse_held_out_name(path, path.parent)
                d = pd.read_csv(path, dtype={"clump_id": str}, float_precision="round_trip")
                flips[f"{variant}/{task}/{fam}"] = {**tie_flip_report(d.y.to_numpy(), d.probability_class_1.to_numpy()),
                                                    "sha256": C.sha256_file(path)}
    result["tie_flips_catalogue_rerun_validation"] = flips
    assert flips["shared_B/presence/random_forest"]["n_flipped_by_ge"] == REPORTED_FLIPS["B"], flips["shared_B/presence/random_forest"]
    assert flips["shared_A/presence/random_forest"]["n_flipped_by_ge"] == REPORTED_FLIPS["A"], flips["shared_A/presence/random_forest"]
    log("tie flips B/A:", flips["shared_B/presence/random_forest"]["n_flipped_by_ge"], flips["shared_A/presence/random_forest"]["n_flipped_by_ge"])

    # 5 -------------------------------------------------------------------------------------------------------------------
    assembly_cols = list(pd.read_csv(C.assembly_dir(version) / "X_train_buffer_0arcmin.csv", nrows=0).columns)
    data_src = (C.frozen_path("data.py")).read_text()
    audit = {
        "assembly_X_columns_header_only": assembly_cols,
        "forbidden_columns_present_in_assembly_X": sorted(set(assembly_cols) & F.FORBIDDEN_FEATURES),
        "frozen_loader_source_mentions_forbidden": sorted(c for c in F.FORBIDDEN_FEATURES
                                                         if re.search(rf"[\"']{c}[\"']", data_src)),
        "frozen_loader_feature_columns": list(C.load_frozen("data", version).BASE_FEATURES),
        "feature_sets": {k: {"columns": list(F.get_feature_set(k)), "n": len(F.get_feature_set(k)),
                             "forbidden_present": sorted(set(F.get_feature_set(k)) & F.FORBIDDEN_FEATURES),
                             "note": F.SET_NOTES[k]} for k in F.FEATURE_SETS},
        "no_midir_derived_equals_herschel_only": F.get_feature_set("no_midir_derived") == F.get_feature_set("herschel_only"),
        "dropped_by_no_midir_derived": list(F.midir_dropped("no_midir_derived")),
        "bundle_columns": {}, "loader_output_columns_subset_of_base": True,
    }
    assert audit["frozen_loader_feature_columns"] == list(F.BASE_FEATURES)
    assert not audit["frozen_loader_source_mentions_forbidden"], audit["frozen_loader_source_mentions_forbidden"]
    assert all(not v["forbidden_present"] for v in audit["feature_sets"].values())
    for task in C.TASKS:
        for part in C.PARTITIONS:
            cols = list(K.load_bundle_frame(task, part, label_version=version).columns)
            audit["bundle_columns"][f"{task}/{part}"] = cols
            F.assert_no_forbidden(cols, f"bundle {task}/{part}")
            assert set(F.BASE_FEATURES) <= set(cols)
    result["feature_audit"] = audit

    # 6 + 7 + 8 ---------------------------------------------------------------------------------------------------------------
    mem = pd.read_csv(C.inputs_dir(version) / "membership.csv", dtype={"clump_id": str})
    rows_m, rows_p1, rows_c = [], [], []
    for task in C.TASKS:
        for part in C.PARTITIONS:
            frames = {"loader (all eligible)": K.load_bundle_frame(task, part, label_version=version)}
            for s in C.SAMPLES:
                frames[f"shared {s}"] = K.shared_frame(s, task, part, membership=mem, label_version=version)
            for name, f in frames.items():
                for c in F.BASE_FEATURES:
                    rows_m.append({"cohort": name, "task": task, "partition": part, "feature": c, "n": len(f),
                                   "n_missing": int(f[c].isna().sum()), "missing_rate": float(f[c].isna().mean())})
                if task == "presence":
                    rows_p1.append(K.p1_counts(f, f"{name}/{part}") | {"cohort": name, "partition": part})
                rows_c.append({"cohort": name, "task": task, "partition": part, "rows": len(f),
                               "positives": int((f.y == 1).sum()), "rate": float(f.y.mean()),
                               "components": int(f.component.nunique())})
    for (s, task, part), n in {(k[0], k[1], k[2]): n for k, n in EXPECTED_BY_VERSION[version].items()}.items():
        got = [r for r in rows_c if r["cohort"] == f"shared {s}" and r["task"] == task and r["partition"] == part][0]["rows"]
        assert got == n, (s, task, part, got, n)
    pd.DataFrame(rows_m).to_csv(C.new_file(AUDIT / "missingness_by_split.csv"), index=False, float_format="%.6g")
    pd.DataFrame(rows_p1).to_csv(C.new_file(AUDIT / "p1_counts.csv"), index=False, float_format="%.6g")
    pd.DataFrame(rows_c).to_csv(C.new_file(AUDIT / "cohort_counts.csv"), index=False, float_format="%.6g")
    focus = pd.DataFrame(rows_m)
    focus = focus[focus.feature.isin(F.MISSINGNESS_FOCUS) & (focus.task == "presence")]
    pd.DataFrame(rows_m)[lambda x: x.feature.isin(F.MISSINGNESS_FOCUS)].to_csv(
        C.new_file(AUDIT / "missingness_focus.csv"), index=False, float_format="%.6g")
    log("missingness focus (presence):\n" + focus.pivot_table(index=["cohort", "partition"], columns="feature",
                                                               values="missing_rate").round(4).to_string())
    result["p1_counts_file"] = "p1_counts.csv"

    # cohort funnel (audit M5 cohort notes): eligible -> sky region -> complete physical features -> shared with the images ----------
    def cohort_row(cohort, task, part):
        return [r for r in rows_c if r["cohort"] == cohort and r["task"] == task and r["partition"] == part][0]

    manifest = __import__("json").loads((C.inputs_dir(version) / "bundle_manifest.json").read_text())
    funnel = []
    for task in C.TASKS:
        key = {"presence": "presence_eligible", "binary_class": "binary_eligible"}[task]
        for part in C.PARTITIONS:
            m = manifest["loader_metadata"][f"{task}/{part}"]
            row = {"task": task, "partition": part, "parent_rows_in_partition": m["partition_rows"],
                   "label_eligible": m[f"{key}_rows"], "and_in_sky_region": m[f"{key}_in_sky_region_rows"],
                   "and_complete_physical": m[f"{key}_in_sky_region_complete_physical_rows"]}
            row["dropped_by_complete_physical"] = row["and_in_sky_region"] - row["and_complete_physical"]
            row["share_dropped_by_complete_physical"] = row["dropped_by_complete_physical"] / row["and_in_sky_region"]
            row["final_loader_rows"] = m["rows"]
            assert row["final_loader_rows"] == row["and_complete_physical"] == cohort_row("loader (all eligible)", task, part)["rows"]
            row["final_positive_rate"] = cohort_row("loader (all eligible)", task, part)["rate"]
            for s_ in C.SAMPLES:
                row[f"shared_{s_}_rows"] = cohort_row(f"shared {s_}", task, part)["rows"]
                row[f"shared_{s_}_positive_rate"] = cohort_row(f"shared {s_}", task, part)["rate"]
            funnel.append(row)
    pd.DataFrame(funnel).to_csv(C.new_file(AUDIT / "cohort_funnel.csv"), index=False, float_format="%.6g")

    # hash of every saved validation file read ---------------------------------------------------------------------------
    result["week9_validation_files_read"] = {r.file: r.sha256 for r in metrics.itertuples()}
    C.write_json(C.new_file(AUDIT / "audit_summary.json"), result)
    log("wrote", AUDIT)


if __name__ == "__main__":
    main()
