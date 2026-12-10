#!/usr/bin/env python3
"""Build `catalogue_ablation_inputs.zip` (run locally on the Mac) for the catalogue feature ablation notebook.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.
Revision 4 (2026-12-09): ships the pinned inner-CV folds of the linear model (`data/{task}_train_cv_folds.csv`) and lists them in the receipt (Claude Sonnet
subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the Claude Code primary assistant,
claude-opus-5-5).
Revision 5 (2026-12-10; Claude Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the
Claude Code primary assistant, claude-opus-5-5): the PLAN.md check of the revision history uses each revision's own date (revision 5 is dated 2026-12-10);
the shipped code changed (see PLAN.md section 12), so the zip, its receipt and `plan.json` have new hashes; data, pinned folds and references are unchanged.

What goes into the zip (train and validation rows of the sample B shared cohort only; no held-out file is read):
    receipt.json                          SHA-256 of every file below and of every upstream source, cohort counts, library versions
    plan.json                             the pre-registered plan (copy; its SHA-256 is in the receipt)
    data/{presence,binary_class}_{train,validation}.csv
                                          clump_id, partition, y, component, the 14 BASE_FEATURES, pmw_glon_deg, pmw_glat_deg
    data/{presence,binary_class}_train_cv_folds.csv
                                          clump_id, cv_fold: the inner 5-fold GroupKFold split of the TRAIN rows that `tfc_linear.fit_linear` uses to
                                          choose C (groups = component), computed here in the matched round-3 library environment and pinned
                                          (plan revision 4); the notebook looks the folds up by clump_id and never recomputes them
    reference/round3_reference.json       round-3 validation log loss of the full set (from aggregated_metrics.csv) and the selected C
    reference/round3_full_validation_predictions.csv
                                          round-3 full-set validation probabilities (diagnostic, not gating)
    code/*.py                             the vendored harness modules (byte-identical copies, hashes in the receipt) and this run's modules

Sources, all read-only and hash-checked:
  * the round-3 bundle `Runs/2026-11-28_tabular_fair_comparison_v1/outputs/inputs_v3_2/` (each file against `bundle_manifest.json`)
    restricted to the sample B rows of its `membership.csv`;
  * positions `pmw_glon_deg`, `pmw_glat_deg` (the 250 micron PMW position used by image probe v2's `aggregate_v2.group_meta`) from the
    spatial-dataset files of the TRAIN and VALIDATION sections (hash checked against the bundle manifest; every row of a file carries
    its own `spatial_section`); every sample B clump must get a position or the build fails;
  * the round-3 results `results_v3_2/aggregated_metrics.csv` and the saved full-set validation predictions `preds_v3_2/`.

Usage:  python3 build_inputs.py [--out catalogue_ablation_inputs.zip] [--force]
The zip is byte-reproducible (sorted members, fixed timestamps).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT_DEFAULT = HERE.parents[1]
sys.path.insert(0, str(HERE / "code"))

import abl_features as F   # noqa: E402
import abl_linear as AL    # noqa: E402
from tfc_features import BASE_FEATURES, assert_no_forbidden   # noqa: E402  (vendored, byte-identical to the harness)

SAMPLE = "B"
TASKS = ("presence", "binary_class")
PARTITIONS = ("train", "validation")            # the only partitions this build can name
HARNESS = "Runs/2026-11-28_tabular_fair_comparison_v1"
BUNDLE_REL = f"{HARNESS}/outputs/inputs_v3_2"
RESULTS_REL = f"{HARNESS}/outputs/results_v3_2/aggregated_metrics.csv"
PREDS_REL = f"{HARNESS}/outputs/preds_v3_2"
SPATIAL_REL = "Runs/2026-11-15_spatial_datasets_v1/outputs"
BUNDLE_FILES = ("catalogue_presence_train.csv", "catalogue_presence_validation.csv", "catalogue_binary_class_train.csv",
                "catalogue_binary_class_validation.csv", "membership.csv")
VENDORED = {                                      # run copy -> upstream original
    "tfc_features.py": f"{HARNESS}/scripts/tfc_features.py",
    "tfc_preprocess.py": f"{HARNESS}/scripts/tfc_preprocess.py",
    "tfc_linear.py": f"{HARNESS}/scripts/tfc_linear.py",
    "tfc_metrics.py": f"{HARNESS}/scripts/tfc_metrics.py",
    "maruccia_model_frozen.py": "Runs/2026-11-21_week9_maruccia/scripts/model.py",
}
COPIED_FROM = {                                   # functions copied (not byte-copied) from image probe v2
    "sky_blocks": "Runs/2026-11-28_image_probe_v2/scripts/v2_gate.py",
    "group_bootstrap_counts, interval": "Runs/2026-11-28_image_probe_v2/scripts/v2_lib.py",
    "group_meta (position columns)": "Runs/2026-11-28_image_probe_v2/scripts/aggregate_v2.py",
}
ZIP_DATE = (2026, 12, 9, 0, 0, 0)
FOLD_FILE = "data/{task}_train_cv_folds.csv"
FOLD_FILES = tuple(FOLD_FILE.format(task=t) for t in TASKS)
FOLD_METHOD = ("sklearn.model_selection.GroupKFold(n_splits=5).split(X, y, groups) exactly as tfc_linear.fit_linear calls it: X = the 14-column frame of the "
               "TRAIN rows in file order, y = int labels, groups = `component` read as str (as abl_pipeline.load_inputs reads it); fold f = the test set of "
               "the f-th split; computed once in the matched round-3 library environment")
DATA_COLUMNS = ("clump_id", "partition", "y", "component") + tuple(BASE_FEATURES) + ("pmw_glon_deg", "pmw_glat_deg")
# round-3 aggregated_metrics.csv names of the comparators (binary class: `*_logloss_optimal` is an alias of `*_frozen` there)
ROUND3_ROWS = {"presence": {"lgbm_logloss_optimal": "lgbm_logloss_optimal", "linear_l2_missing_ind": "linear_l2_missing_ind",
                            "rf_logloss_optimal": "rf_logloss_optimal"},
               "binary_class": {"lgbm_logloss_optimal": "lgbm_frozen", "linear_l2_missing_ind": "linear_l2_missing_ind",
                                "rf_logloss_optimal": "rf_frozen"}}
LINEAR_STEM = "linear_l2_missing_ind__log_indicator_median_standardise__sNA"
TREE_STEM = {"lgbm_logloss_optimal": "native", "rf_logloss_optimal": "native"}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False, float_format="%.17g", lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


# --------------------------------------------------------------------------------------------------------------------------------
def verify_plan(run_dir: Path) -> dict:
    plan_path, md_path = run_dir / "plan.json", run_dir / "PLAN.md"
    plan = json.loads(plan_path.read_text())
    got = sha256_file(md_path)
    if plan.get("plan_md_sha256") != got:
        raise SystemExit(f"PLAN.md (sha256 {got}) differs from the hash recorded in plan.json ({plan.get('plan_md_sha256')}): "
                         "the pre-registered plan was changed after plan.json was written; declare it as a revision first")
    return plan


def _tol_text(v: float) -> str:
    """0.001 -> '1e-3', 5e-4 -> '5e-4' (the way PLAN.md writes tolerances)."""
    return f"{v:.0e}".replace("e-0", "e-")


def plan_vs_code_problems(plan: dict) -> list:
    """Disagreements between plan.json and the constants the code (code/*.py) uses: feature sets, groups, models, seeds, hyper-parameters,
    decision models, gate scope, bootstrap and permutation settings, compute settings."""
    import abl_boot as B
    import abl_features as F
    import abl_models as M
    import abl_pipeline as P
    out = []

    def same(what, a, b):
        if a != b:
            out.append(f"{what}: plan.json has {a!r}, the code uses {b!r}")
    rt = lambda o: json.loads(json.dumps(o))                      # tuples -> lists, as in JSON
    same("groups", plan["groups"], {g: list(c) for g, c in F.GROUPS.items()})
    same("feature set names", sorted(plan["feature_sets"]), sorted(F.FEATURE_SETS))
    same("number of feature sets", plan["n_feature_sets"], F.N_FEATURE_SETS)
    for n, spec in F.FEATURE_SETS.items():
        if n in plan["feature_sets"]:
            same(f"feature set {n}", plan["feature_sets"][n], {"kind": spec["kind"], "columns": list(spec["columns"])})
    same("models", plan["models"], rt({n: dict(sp) for n, sp in M.MODELS.items()}))
    same("seeds", plan["seeds"], list(M.SEEDS))
    same("main seed", plan["main_seed"], M.MAIN_SEED)
    same("decision models", plan["decision_rule"]["models"], list(M.DECISION_MODELS))
    same("decision candidates", plan["decision_rule"]["candidates"], [f"drop_group_{g}" for g in F.GROUP_NAMES])
    gate = plan["reproduction_gate"]
    same("hard-stop models of the gate", gate["hard_stop_models"], list(P.HARD_GATE_MODELS))
    same("warn-only models of the gate", gate["warn_only_models"], [m for m in M.MODEL_NAMES if m not in P.HARD_GATE_MODELS])
    for key in ("tolerance_abs", "tolerance_abs_matched_environment", "matched_environment"):
        same(f"models of {key}", sorted(gate[key]), sorted(M.MODEL_NAMES))
    for m in M.MODEL_NAMES:
        if gate["tolerance_abs_matched_environment"][m] > gate["tolerance_abs"][m]:
            out.append(f"tolerance of {m}: the matched-environment tolerance exceeds the general one")
    hp = plan["model_hyperparameters"]
    code_lgbm = M.lightgbm_params(M.MAIN_SEED, 1)
    for k in ("learning_rate", "n_estimators", "num_leaves", "min_child_samples", "objective", "device_type", "deterministic", "force_col_wise", "verbosity"):
        same(f"LightGBM parameter {k}", hp["lgbm_logloss_optimal"].get(k), code_lgbm[k])
    for k, v in M.RF_LEAF15.items():
        same(f"random forest parameter {k}", hp["rf_logloss_optimal"].get(k), v)
    same("random forest n_estimators", hp["rf_logloss_optimal"].get("n_estimators"), M.RF_N_ESTIMATORS)
    c0 = P.Config()
    bs = plan["bootstrap"]
    same("bootstrap replicates", bs["n_boot"], c0.n_boot)
    same("bootstrap base seed", bs["base_seed"], c0.base_seed)
    same("bootstrap schemes", list(bs["schemes"]), list(B.SCHEMES))
    same("sky block size (degrees)", bs["schemes"]["block"]["block_deg"], B.BLOCK_DEG)
    same("decision-rule block size (degrees)", plan["decision_rule"]["block_deg"], B.BLOCK_DEG)
    same("permutation repeats", plan["permutation_importance"]["repeats"], c0.repeats)
    same("permutation models", plan["permutation_importance"]["models"], list(M.MODEL_NAMES))
    same("scope tasks", plan["scope"]["tasks"], list(P.TASKS))
    cvp = plan.get("cv_folds", {})
    same("pinned CV folds: n_splits", cvp.get("n_splits"), AL.N_SPLITS)
    same("pinned CV folds: n_splits of the pipeline", cvp.get("n_splits"), P.CV_FOLD_N_SPLITS)
    same("pinned CV folds: files", cvp.get("files"), list(FOLD_FILES))
    same("pinned CV folds: method", cvp.get("method"), FOLD_METHOD)
    same("pinned CV folds: computed in the matched environment", cvp.get("computed_in"), plan["reproduction_gate"]["matched_environment"]["linear_l2_missing_ind"])
    same("LightGBM device", plan["compute"]["lightgbm_device_type"], code_lgbm["device_type"])
    try:
        cfg = P.config_from_plan(plan, 1)
        same("config seeds", list(cfg.seeds), list(M.SEEDS))
        same("config feature sets (count)", len(cfg.feature_sets), plan["n_feature_sets"])
    except Exception as e:                                          # noqa: BLE001
        out.append(f"config_from_plan failed on plan.json: {e}")
    return out


def plan_vs_markdown_problems(plan: dict, md: str) -> list:
    """Numbers and names of plan.json that PLAN.md must quote identically (as far as they are quoted there)."""
    out = []

    def need(what, text):
        if text not in md:
            out.append(f"PLAN.md does not contain {what}: {text!r}")
    for g, cols in plan["groups"].items():
        need(f"group {g}", g)
        for c in cols:
            need(f"feature {c} of {g}", c)
    need("the number of feature sets", f"## 3. Feature sets ({plan['n_feature_sets']})")
    for m in plan["models"]:
        need(f"model {m}", f"`{m}`")
    need("the hard-stop models", " or ".join(f"`{m}`" for m in plan["reproduction_gate"]["hard_stop_models"]))
    need("the seeds", "Seeds " + ", ".join(str(x) for x in plan["seeds"]))
    need("the number of bootstrap replicates", f"{plan['bootstrap']['n_boot']:,} replicates")
    need("the sky block size", f"{plan['bootstrap']['schemes']['block']['block_deg']} degree")
    need("the number of permutation repeats", f"{plan['permutation_importance']['repeats']} repeats")
    gate = plan["reproduction_gate"]
    tol, mt = gate["tolerance_abs"], gate["tolerance_abs_matched_environment"]
    need("the general tolerances", f"lgbm {_tol_text(tol['lgbm_logloss_optimal'])}, linear {_tol_text(tol['linear_l2_missing_ind'])}, rf {_tol_text(tol['rf_logloss_optimal'])}")
    if mt["rf_logloss_optimal"] != mt["lgbm_logloss_optimal"]:
        out.append("matched-environment tolerances of the forest and LightGBM differ, but PLAN.md states one value for both")
    need("the matched-environment tolerances", f"the tolerance is {_tol_text(mt['rf_logloss_optimal'])} for the forest and LightGBM and {_tol_text(mt['linear_l2_missing_ind'])} for the linear model")
    for k, v in gate["matched_environment"]["linear_l2_missing_ind"].items():
        need(f"matched version {k}", f"{k} {v}")
    need("the matched LightGBM version", f"LightGBM {gate['matched_environment']['lgbm_logloss_optimal']['lightgbm']}")
    need("the pinned LightGBM version", f"lightgbm=={gate['matched_environment']['lgbm_logloss_optimal']['lightgbm']}")
    for task, per_model in gate["reference"].items():
        for model, ref in per_model.items():
            need(f"the round-3 reference of {task}/{model}", f"{ref['log_loss_mean3']:.6f}")
    for task, parts in plan["scope"]["cohort_rows"].items():
        for part, n in parts.items():
            need(f"the {task} {part} row count", f"{n:,}")
    for r in plan["revisions"]:
        need(f"revision {r['revision']}", f"({r['revision']}) {r['date']}")
    for f in plan.get("cv_folds", {}).get("files", []):
        need("the pinned CV fold file", f"`{f}`")
    return out


def check_plan_consistency(plan: dict, md_text: str) -> None:
    problems = plan_vs_code_problems(plan) + plan_vs_markdown_problems(plan, md_text)
    if problems:
        raise SystemExit("plan.json, PLAN.md and the code disagree; nothing was built:\n  " + "\n  ".join(problems))


def versions_for_folds() -> dict:
    import scipy
    import sklearn
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__}


def check_matched_environment(plan: dict) -> dict:
    """The folds must be computed in the round-3 library environment (the plan's matched environment of the linear model); refuse otherwise."""
    want = plan["reproduction_gate"]["matched_environment"]["linear_l2_missing_ind"]
    have = versions_for_folds()
    bad = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
    if bad:
        raise SystemExit("the pinned CV folds must be computed in the matched round-3 environment (plan revision 4); this environment differs: "
                         + ", ".join(f"{k} {h} (need {w})" for k, (h, w) in bad.items()))
    return have


def build_cv_folds(tables: dict, plan: dict) -> tuple:
    """({member name: csv bytes}, receipt section) of the pinned inner-CV folds of the linear model, one file per task (TRAIN rows only).

    The folds are `GroupKFold(n_splits=5).split(X, y, groups)` called exactly as `tfc_linear.fit_linear` calls it (same row order, y as int, groups =
    `component` as str); they depend only on the groups (the splitter ignores X's values and y; see tests/test_pinned_cv_folds.py)."""
    env = check_matched_environment(plan)
    members, section = {}, {"purpose": "inner-CV folds of the linear model, pinned to the round-3 split (plan revision 4)", "n_splits": AL.N_SPLITS,
                            "method": FOLD_METHOD, "computed_with": env, "lookup": "by clump_id; a train row without a fold is an error (no fallback to GroupKFold)",
                            "tasks": {}}
    for task in TASKS:
        tr = tables[(task, "train")]
        X = F.build_frame(tr, "full")
        groups = tr["component"].to_numpy()
        fold = AL.groupkfold_fold_ids(X, tr["y"].to_numpy().astype(int), groups, AL.N_SPLITS)
        AL.validate_fold_ids(fold, AL.N_SPLITS, groups=groups)
        df = pd.DataFrame({"clump_id": tr["clump_id"].to_numpy(), "cv_fold": fold})
        name = FOLD_FILE.format(task=task)
        members[name] = csv_bytes(df)
        section["tasks"][task] = {"file": name, "sha256": sha256_bytes(members[name]), "rows": int(len(df)),
                                  "fold_rows": [int((fold == f).sum()) for f in range(AL.N_SPLITS)],
                                  "components_per_fold": [int(pd.Series(groups[fold == f]).nunique()) for f in range(AL.N_SPLITS)]}
    return members, section


def read_bundle(root: Path) -> tuple:
    bdir = root / BUNDLE_REL
    man = json.loads((bdir / "bundle_manifest.json").read_text())
    if man.get("label_version") != "v3.2":
        raise SystemExit(f"bundle label_version is {man.get('label_version')!r}, expected 'v3.2'")
    hashes = {}
    for name in BUNDLE_FILES:
        got = sha256_file(bdir / name)
        listed = man["files"][name]["sha256"]
        if got != listed:
            raise SystemExit(f"{name}: sha256 {got} differs from bundle_manifest.json ({listed})")
        pin = man["label_receipt"]["membership_sha256"] if name == "membership.csv" else None
        if pin is not None and got != pin:
            raise SystemExit("membership.csv differs from the receipt of label version v3.2")
        hashes[name] = got
    return man, hashes


def read_positions(root: Path, man: dict) -> tuple:
    """Positions and component ids of the TRAIN and VALIDATION spatial files, hash-checked against the bundle manifest."""
    out, hashes = {}, {}
    cols = ["clump_id", "pmw_glon_deg", "pmw_glat_deg", "shared_entity_component_id", "spatial_section"]
    recorded = man["loader_metadata"]["presence/train"]["input_sha256"] | man["loader_metadata"]["presence/validation"]["input_sha256"]
    for part in PARTITIONS:
        rel = f"{SPATIAL_REL}/{part}_buffer_0arcmin.csv"
        path = root / rel
        got = sha256_file(path)
        if got != recorded[rel]:
            raise SystemExit(f"{rel}: sha256 {got} differs from the hash recorded in the bundle manifest ({recorded[rel]})")
        hashes[rel] = got
        d = pd.read_csv(path, usecols=cols, dtype={"clump_id": str, "shared_entity_component_id": str})
        if not d["spatial_section"].eq(part).all():
            raise SystemExit(f"{rel} contains rows of another spatial section than {part!r}")
        if d["clump_id"].duplicated().any():
            raise SystemExit(f"{rel}: duplicate clump_id")
        out[part] = d.drop(columns="spatial_section")
    return out, hashes


def build_tables(root: Path, plan: dict, man: dict, positions: dict) -> tuple:
    bdir = root / BUNDLE_REL
    membership = pd.read_csv(bdir / "membership.csv", dtype={"clump_id": str})
    bad = sorted(set(membership["partition"]) - set(PARTITIONS))
    if bad:
        raise SystemExit(f"membership.csv names partitions this build may not read: {bad}")
    tables, cohort = {}, {}
    for task in TASKS:
        for part in PARTITIONS:
            frame = pd.read_csv(bdir / f"catalogue_{task}_{part}.csv", dtype={"clump_id": str, "component": str},
                                float_precision="round_trip")
            assert_no_forbidden(frame.columns, f"bundle {task}/{part}")
            ids = membership[(membership["sample"] == SAMPLE) & (membership["task"] == task) & (membership["partition"] == part)]
            keep = frame["clump_id"].isin(set(ids["clump_id"]))
            sub = frame[keep].reset_index(drop=True)
            want = plan["scope"]["cohort_rows"][task][part]
            if not (len(sub) == len(ids) == want == man["shared_cohort_rows"][f"{SAMPLE}/{task}/{part}"]):
                raise SystemExit(f"{SAMPLE}/{task}/{part}: membership {len(ids)}, bundle match {len(sub)}, plan {want}, "
                                 f"manifest {man['shared_cohort_rows'][f'{SAMPLE}/{task}/{part}']}")
            pos = positions[part].set_index("clump_id")
            missing = sorted(set(sub["clump_id"]) - set(pos.index))
            if missing:
                raise SystemExit(f"{task}/{part}: {len(missing)} sample B clumps have no position (first: {missing[:5]})")
            p = pos.loc[sub["clump_id"]]
            if not np.isfinite(p[["pmw_glon_deg", "pmw_glat_deg"]].to_numpy()).all():
                raise SystemExit(f"{task}/{part}: non-finite position for a sample B clump")
            if not (p["shared_entity_component_id"].to_numpy() == sub["component"].to_numpy()).all():
                raise SystemExit(f"{task}/{part}: the bundle's component differs from the spatial file's shared_entity_component_id")
            out = sub[["clump_id", "y", "component"] + list(BASE_FEATURES)].copy()
            out.insert(1, "partition", part)
            out["pmw_glon_deg"] = p["pmw_glon_deg"].to_numpy()
            out["pmw_glat_deg"] = p["pmw_glat_deg"].to_numpy()
            out = out[list(DATA_COLUMNS)]
            tables[(task, part)] = out
            cohort[f"{task}/{part}"] = {"rows": int(len(out)), "positives": int((out["y"] == 1).sum()), "components": int(out["component"].nunique()),
                                        "positions_found": int(len(out)),
                                        "glon_range_deg": [float(out["pmw_glon_deg"].min()), float(out["pmw_glon_deg"].max())],
                                        "glat_range_deg": [float(out["pmw_glat_deg"].min()), float(out["pmw_glat_deg"].max())]}
    for task in TASKS:
        tr, va = tables[(task, "train")], tables[(task, "validation")]
        if set(tr["clump_id"]) & set(va["clump_id"]) or set(tr["component"]) & set(va["component"]):
            raise SystemExit(f"{task}: train and validation share a clump or a component")
    return tables, cohort


def build_reference(root: Path, plan: dict, tables: dict) -> tuple:
    """round-3 reference numbers (cross-checked against plan.json) and full-set validation probabilities."""
    agg_path = root / RESULTS_REL
    agg = pd.read_csv(agg_path)
    b = agg[(agg["sample"] == SAMPLE) & (agg.feature_set == "full") & (agg.p1_mode == "none")]
    sources = {RESULTS_REL: sha256_file(agg_path)}
    ref = {"source": RESULTS_REL, "source_sha256": sources[RESULTS_REL], "versions_round3": None, "tasks": {}}
    preds = {}
    for task in TASKS:
        ref["tasks"][task] = {}
        va = tables[(task, "validation")]
        pred = pd.DataFrame({"clump_id": va["clump_id"].to_numpy(), "y": va["y"].to_numpy()})
        for model, row in ROUND3_ROWS[task].items():
            vals = {}
            for aggregation in ("seed42", "mean3"):
                r = b[(b.task == task) & (b.comparator == row) & (b.aggregation == aggregation)]
                if len(r) != 1:
                    raise SystemExit(f"aggregated_metrics.csv: {len(r)} rows for {task}/{row}/{aggregation}")
                vals[aggregation] = {"log_loss": float(r["log_loss"].iloc[0]), "average_precision": float(r["average_precision"].iloc[0]),
                                     "roc_auc": float(r["roc_auc"].iloc[0])}
                planned = plan["reproduction_gate"]["reference"][task][model][f"log_loss_{aggregation}"]
                if abs(planned - vals[aggregation]["log_loss"]) > 1e-12:
                    raise SystemExit(f"plan.json reference {task}/{model}/{aggregation} = {planned} differs from aggregated_metrics.csv")
            entry = {"round3_comparator_row": row, **vals}
            files = []
            if model == "linear_l2_missing_ind":
                stems = [(None, f"{SAMPLE}__{task}__full__p1-none__{row}__log_indicator_median_standardise__sNA")]
            else:
                stems = [(s, f"{SAMPLE}__{task}__full__p1-none__{row}__native__s{s}") for s in (42, 17, 103)]
            for seed, stem in stems:
                cpath, jpath = root / PREDS_REL / f"{stem}.csv", root / PREDS_REL / f"{stem}.json"
                d = pd.read_csv(cpath, dtype={"clump_id": str}, float_precision="round_trip")
                if not np.array_equal(d["clump_id"].to_numpy(), va["clump_id"].to_numpy()) or not np.array_equal(d["y"].to_numpy(), va["y"].to_numpy()):
                    raise SystemExit(f"{stem}: clumps or labels differ from the cohort's validation rows")
                col = f"{model}__s{seed}" if seed is not None else f"{model}__seedless"
                pred[col] = d["probability_class_1"].to_numpy()
                sources[f"{PREDS_REL}/{stem}.csv"] = sha256_file(cpath)
                sources[f"{PREDS_REL}/{stem}.json"] = sha256_file(jpath)
                meta = json.loads(jpath.read_text())
                if model == "linear_l2_missing_ind":
                    entry["selected_C"] = float(meta["selected_C"])
                ref["versions_round3"] = meta["versions"]
                files.append(stem)
            entry["prediction_columns"] = [c for c in pred.columns if c.startswith(model)]
            ref["tasks"][task][model] = entry
        preds[task] = pred
    long = []
    for task in TASKS:
        p = preds[task].copy()
        p.insert(0, "task", task)
        long.append(p)
    pred_all = pd.concat(long, ignore_index=True, sort=False)
    return ref, pred_all, sources


def code_files(run_dir: Path) -> dict:
    files = {}
    for p in sorted((run_dir / "code").glob("*.py")):
        files[f"code/{p.name}"] = p.read_bytes()
    return files


def build(root: Path, run_dir: Path, out_zip: Path, force: bool = False) -> dict:
    root, run_dir, out_zip = Path(root), Path(run_dir), Path(out_zip)
    if out_zip.exists() and not force:
        raise SystemExit(f"{out_zip} exists; use --force to rebuild it")
    plan = verify_plan(run_dir)
    check_plan_consistency(plan, (run_dir / "PLAN.md").read_text())
    man, bundle_hashes = read_bundle(root)
    positions, spatial_hashes = read_positions(root, man)
    tables, cohort = build_tables(root, plan, man, positions)
    ref, pred_all, ref_sources = build_reference(root, plan, tables)

    members = {}
    for (task, part), df in tables.items():
        members[f"data/{task}_{part}.csv"] = csv_bytes(df)
    fold_members, fold_section = build_cv_folds(tables, plan)
    members.update(fold_members)
    members["reference/round3_reference.json"] = _json_bytes(ref)
    members["reference/round3_full_validation_predictions.csv"] = csv_bytes(pred_all)
    members["plan.json"] = (run_dir / "plan.json").read_bytes()
    code = code_files(run_dir)
    members.update(code)

    upstream = {}
    for rel, h in bundle_hashes.items():
        upstream[f"{BUNDLE_REL}/{rel}"] = {"sha256": h, "role": "round-3 bundle file (verified against bundle_manifest.json)"}
    upstream[f"{BUNDLE_REL}/bundle_manifest.json"] = {"sha256": sha256_file(root / BUNDLE_REL / "bundle_manifest.json"), "role": "bundle manifest"}
    for rel, h in spatial_hashes.items():
        upstream[rel] = {"sha256": h, "role": "positions (pmw_glon_deg, pmw_glat_deg), component cross-check; verified against the bundle manifest"}
    for rel, h in ref_sources.items():
        upstream[rel] = {"sha256": h, "role": "round-3 reference result / saved full-set validation prediction"}
    vendored = {}
    for name, rel in VENDORED.items():
        orig = sha256_file(root / rel)
        copy = sha256_bytes(code[f"code/{name}"])
        if orig != copy:
            raise SystemExit(f"code/{name} is not byte-identical to {rel}")
        vendored[f"code/{name}"] = {"upstream": rel, "sha256": orig}
        upstream[rel] = {"sha256": orig, "role": "vendored byte-identically as code/" + name}
    for what, rel in COPIED_FROM.items():
        upstream[rel] = {"sha256": sha256_file(root / rel), "role": f"source of copied function(s): {what}"}

    receipt = {
        "receipt_version": 1,
        "purpose": "inputs of Catalogue_Ablation.ipynb (catalogue feature ablation, sample B, v3.2 labels; train and validation rows only)",
        "label_version": "v3.2", "sample": SAMPLE, "cell": "D", "buffer_arcmin": 0,
        "partitions_present": list(PARTITIONS),
        "plan_json_sha256": sha256_bytes(members["plan.json"]), "plan_md_sha256": plan["plan_md_sha256"],
        "cohort": cohort,
        "cv_folds": fold_section,
        "files": {name: {"sha256": sha256_bytes(b), "bytes": len(b)} for name, b in sorted(members.items())},
        "vendored_code": vendored,
        "upstream_sources": dict(sorted(upstream.items())),
        "build_environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    members["receipt.json"] = _json_bytes(receipt)

    tmp = out_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, members[name])
    tmp.replace(out_zip)
    receipt["zip_sha256"] = sha256_file(out_zip)
    receipt["zip_bytes"] = out_zip.stat().st_size
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT, help="project root (default: two levels above this file)")
    ap.add_argument("--out", type=Path, default=HERE / "catalogue_ablation_inputs.zip")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    receipt = build(a.root, HERE, a.out, a.force)
    print(f"wrote {a.out} ({receipt['zip_bytes']} bytes, sha256 {receipt['zip_sha256']})")
    for k, v in receipt["cohort"].items():
        print(f"  {k}: {v['rows']} rows, {v['positives']} positives, {v['components']} components, positions {v['positions_found']}/{v['rows']}")
    for k, v in receipt["cv_folds"]["tasks"].items():
        print(f"  pinned CV folds {k}: {v['rows']} train rows, fold sizes {v['fold_rows']}, computed with scikit-learn {receipt['cv_folds']['computed_with']['scikit-learn']}, "
              f"numpy {receipt['cv_folds']['computed_with']['numpy']}")
    print(f"  plan.json sha256 {receipt['plan_json_sha256']}")


if __name__ == "__main__":
    main()
