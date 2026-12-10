#!/usr/bin/env python3
"""Build `catalogue_mean_class_ablation_inputs.zip` (run locally on the Mac) for the mean-class catalogue feature ablation notebook.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.
Revision 2 (2026-12-10; Claude Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the
Claude Code primary assistant, claude-opus-5-5): the PLAN.md check of the revision history uses each revision's own date (revision 2 is dated 2026-12-10);
the shipped code changed (see PLAN.md section 13), so the zip, its receipt and `plan.json` have new hashes; data and references are unchanged.

What goes into the zip (train and validation rows of the sample B shared cohort only; no held-out file is named or read):
    receipt.json                          SHA-256 of every file below and of every upstream source, cohort counts, library versions
    plan.json                             the pre-registered plan (copy; its SHA-256 is in the receipt)
    data/mean_class_{train,validation}.csv
                                          clump_id, partition, y, component, the 14 BASE_FEATURES, pmw_glon_deg, pmw_glat_deg
    reference/round2_reference.json       round-2 validation RMSE / MAE of the two mean-class models, constant baseline, round-2 environment
    reference/round2_full_validation_predictions.csv
                                          the saved round-2 validation predictions (diagnostic, not gating)
    code/*.py                             the vendored harness modules (byte-identical copies, hashes in the receipt) and this run's modules

Sources, all read-only and hash-checked:
  * the round-2 mean-class inputs `Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/pt10_inputs/catalogue_mean_class_{train,validation}.csv`
    (SHA-256 against that run's `provenance.json`) restricted to the sample B rows of its `membership.csv`;
  * cross-checks: the features equal those of the round-3 v3.2 bundle (binary-class files, verified against its `bundle_manifest.json`) value for
    value, the binary label equals `y > 1.5`, and the mean-class labels equal `cell_D__mean_class` of the v3.1 (assembly v2) and v3.2 (assembly v3)
    `y_{train,validation}_buffer_0arcmin.csv`;
  * positions `pmw_glon_deg`, `pmw_glat_deg` (the 250 micron PMW position used by image probe v2's `aggregate_v2.group_meta`) from the
    spatial-dataset files of the TRAIN and VALIDATION sections (SHA-256 against round 2's `verification/input_hashes.json`; every row of a file carries
    its own `spatial_section`); every sample B clump must get a position and its component must agree, or the build fails;
  * the saved round-2 validation predictions `cat_preds/shared_B__mean_class__{lightgbm,random_forest}.csv`.

Usage:  python3 build_inputs.py [--out catalogue_mean_class_ablation_inputs.zip] [--force]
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

from tfc_features import BASE_FEATURES, assert_no_forbidden   # noqa: E402  (vendored, byte-identical to the harness)

SAMPLE = "B"
TASK = "mean_class"
PARTITIONS = ("train", "validation")            # the only partitions this build can name
R2 = "Runs/2026-11-27_catalogue_rerun_shared_v1/outputs"
PT10_REL = f"{R2}/pt10_inputs"
PROVENANCE_REL = f"{R2}/provenance.json"
INPUT_HASHES_REL = f"{R2}/verification/input_hashes.json"
ENV_REL = f"{R2}/env_catalogue.json"
RESULTS_REL = f"{R2}/results_metrics.csv"
PRED_REL = {"lgbm_regressor": f"{R2}/cat_preds/shared_B__mean_class__lightgbm.csv",
            "rf_regressor": f"{R2}/cat_preds/shared_B__mean_class__random_forest.csv"}
PRED_JSON_REL = {"lgbm_regressor": f"{R2}/cat_preds/shared_B__mean_class__lightgbm.json",
                 "rf_regressor": f"{R2}/cat_preds/shared_B__mean_class__random_forest.json"}
HARNESS = "Runs/2026-11-28_tabular_fair_comparison_v1"
BUNDLE_REL = f"{HARNESS}/outputs/inputs_v3_2"
SPATIAL_REL = "Runs/2026-11-15_spatial_datasets_v1/outputs"
ASSEMBLY_V2 = "Runs/2026-11-21_model_ready_assembly_v2/outputs"
ASSEMBLY_V3 = "Runs/2026-11-29_model_ready_assembly_v3/outputs"
VENDORED = {                                      # run copy -> upstream original (byte-identical)
    "tfc_features.py": f"{HARNESS}/scripts/tfc_features.py",
    "maruccia_model_frozen.py": "Runs/2026-11-21_week9_maruccia/scripts/model.py",
}
SIBLING = "Runs/2026-12-09_catalogue_ablation_colab/code"
COPIED_FROM_SIBLING = {                           # this run's copy -> pinned SHA-256 (byte-identical copies of the finished sibling run's modules)
    "abl_features.py": "336d0fe8609a8428ad022fcaae1c17e5372649f0a9a017935e55d32534831e0e",
    "abl_boot.py": "570f505cc057358759731461225a39b7820ef16b5c77ab6f3aa092a1089b5692",
}
COPIED_FROM = {                                   # functions copied (not byte-copied) from image probe v2, via the sibling's abl_boot.py
    "sky_blocks": "Runs/2026-11-28_image_probe_v2/scripts/v2_gate.py",
    "group_bootstrap_counts, interval": "Runs/2026-11-28_image_probe_v2/scripts/v2_lib.py",
    "group_meta (position columns)": "Runs/2026-11-28_image_probe_v2/scripts/aggregate_v2.py",
}
ZIP_DATE = (2026, 12, 9, 0, 0, 0)
DATA_COLUMNS = ("clump_id", "partition", "y", "component") + tuple(BASE_FEATURES) + ("pmw_glon_deg", "pmw_glat_deg")
MODEL_COL = {"lgbm_regressor": "lgbm_regressor__round2_cuda", "rf_regressor": "rf_regressor__round2"}
ROUND2_METHOD = {"lgbm_regressor": "cat_lgbm", "rf_regressor": "cat_rf"}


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


def _need_hash(what: str, path: Path, expected: str) -> str:
    got = sha256_file(path)
    if got != expected:
        raise SystemExit(f"{what}: sha256 {got} differs from the recorded {expected}")
    return got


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
    """0.003 -> '3e-3', 1e-06 -> '1e-6' (the way PLAN.md writes tolerances)."""
    return f"{v:.0e}".replace("e-0", "e-")


def plan_vs_code_problems(plan: dict) -> list:
    """Disagreements between plan.json and the constants the code (code/*.py) uses: feature sets, groups, models, seeds, hyper-parameters,
    decision models, gate scope, bootstrap and permutation settings, compute settings."""
    import abl_boot as B
    import abl_features as F
    import abl_models_mc as M
    import abl_pipeline_mc as P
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
    same("decision metric", plan["decision_rule"]["metric"], "rmse")
    gate = plan["reproduction_gate"]
    same("hard-stop models of the gate", gate["hard_stop_models"], list(P.HARD_GATE_MODELS))
    same("warn-only models of the gate", gate["warn_only_models"], [m for m in M.MODEL_NAMES if m not in P.HARD_GATE_MODELS])
    same("gate reference models", sorted(gate["reference"]), sorted(M.MODEL_NAMES))
    for key in ("tolerance_abs", "tolerance_abs_matched_environment", "matched_environment"):
        same(f"models of {key}", sorted(gate[key]), sorted(M.MODEL_NAMES))
    for m in M.MODEL_NAMES:
        if gate["tolerance_abs_matched_environment"][m] > gate["tolerance_abs"][m]:
            out.append(f"tolerance of {m}: the matched-environment tolerance exceeds the general one")
    hp = plan["model_hyperparameters"]
    code_lgbm = M.lightgbm_params(M.MAIN_SEED, 1)
    for k in ("learning_rate", "n_estimators", "num_leaves", "min_child_samples", "objective", "device_type", "deterministic", "force_col_wise", "verbosity"):
        same(f"LightGBM parameter {k}", hp["lgbm_regressor"].get(k), code_lgbm[k])
    for k, v in M.RF_LEAF15.items():
        same(f"random forest parameter {k}", hp["rf_regressor"].get(k), v)
    same("random forest n_estimators", hp["rf_regressor"].get("n_estimators"), M.RF_N_ESTIMATORS)
    same("frozen function hash", hp["frozen_function"].split()[-1], M.FROZEN_MODEL_SHA256)
    same("prediction clip", hp["prediction_clip"], [1.0, 2.0])
    c0 = P.Config()
    bs = plan["bootstrap"]
    same("bootstrap replicates", bs["n_boot"], c0.n_boot)
    same("bootstrap base seed", bs["base_seed"], c0.base_seed)
    same("bootstrap schemes", list(bs["schemes"]), list(B.SCHEMES))
    same("bootstrap statistics", bs["statistics"], list(P.R.METRICS))
    same("sky block size (degrees)", bs["schemes"]["block"]["block_deg"], B.BLOCK_DEG)
    same("decision-rule block size (degrees)", plan["decision_rule"]["block_deg"], B.BLOCK_DEG)
    same("permutation repeats", plan["permutation_importance"]["repeats"], c0.repeats)
    same("permutation models", plan["permutation_importance"]["models"], list(M.MODEL_NAMES))
    same("scope tasks", plan["scope"]["tasks"], [P.TASK])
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
    need("the number of feature sets", f"## 4. Feature sets ({plan['n_feature_sets']})")
    for m in plan["models"]:
        need(f"model {m}", f"`{m}`")
    need("the seeds", "Seeds " + ", ".join(str(x) for x in plan["seeds"]))
    need("the number of bootstrap replicates", f"{plan['bootstrap']['n_boot']:,} replicates")
    need("the sky block size", f"{plan['bootstrap']['schemes']['block']['block_deg']} degree")
    need("the number of permutation repeats", f"{plan['permutation_importance']['repeats']} repeats")
    gate = plan["reproduction_gate"]
    tol, mt = gate["tolerance_abs"], gate["tolerance_abs_matched_environment"]
    if mt["lgbm_regressor"] != tol["lgbm_regressor"]:
        out.append("LightGBM matched-environment tolerance differs from the general one, but PLAN.md states one value")
    need("the LightGBM tolerance", f"`lgbm_regressor` {_tol_text(tol['lgbm_regressor'])} in every environment")
    need("the forest tolerances", f"`rf_regressor` {_tol_text(mt['rf_regressor'])} when the library versions equal round 2's")
    need("the forest tolerance in another environment", f"{_tol_text(tol['rf_regressor'])} otherwise")
    for k, v in gate["matched_environment"]["rf_regressor"].items():
        need(f"matched version {k}", f"{k} {v}")
    need("the matched LightGBM version", f"LightGBM {gate['matched_environment']['lgbm_regressor']['lightgbm']}")
    need("the pinned LightGBM version", f"lightgbm=={gate['matched_environment']['lgbm_regressor']['lightgbm']}")
    for model, ref in gate["reference"].items():
        need(f"the round-2 RMSE of {model}", f"{ref['rmse']:.6f}")
        need(f"the round-2 MAE of {model}", f"{ref['mae']:.6f}")
    for part, n in plan["scope"]["cohort_rows"][next(iter(plan["scope"]["cohort_rows"]))].items():
        need(f"the {part} row count", f"{n:,}")
    cc = plan["scope"]["cohort_checks"]
    need("the train mean of y", repr(cc["train_mean_y"]))
    need("the constant RMSE", f"{cc['validation_constant_rmse_round2']:.6f}")
    need("the constant MAE", f"{cc['validation_constant_mae_round2']:.6f}")
    need("the number of validation sky blocks", f"{cc['validation_sky_blocks_0p5deg']} sky blocks")
    need("the number of validation components", f"{cc['validation_components']} components")
    need("the frozen model hash", plan["model_hyperparameters"]["frozen_function"].split()[-1])
    for r in plan["revisions"]:
        need(f"revision {r['revision']}", f"({r['revision']}) {r['date']}")
    return out


def check_plan_consistency(plan: dict, md_text: str) -> None:
    problems = plan_vs_code_problems(plan) + plan_vs_markdown_problems(plan, md_text)
    if problems:
        raise SystemExit("plan.json, PLAN.md and the code disagree; nothing was built:\n  " + "\n  ".join(problems))


# --------------------------------------------------------------------------------------------------------------------------------
def read_provenance(root: Path) -> dict:
    prov = json.loads((root / PROVENANCE_REL).read_text())
    return prov


def read_round2_inputs(root: Path, plan: dict, prov: dict) -> tuple:
    """The round-2 mean-class train / validation files (hash-checked against round 2's provenance) restricted to the sample B rows of its
    membership file."""
    pdir = root / PT10_REL
    recorded = prov["pt10_files_sha256"]
    hashes = {}
    for name in (f"catalogue_{TASK}_train.csv", f"catalogue_{TASK}_validation.csv", "membership.csv"):
        hashes[f"{PT10_REL}/{name}"] = _need_hash(name, pdir / name, recorded[f"inputs/{name}"])
    membership = pd.read_csv(pdir / "membership.csv", dtype=str)
    bad = sorted(set(membership["partition"]) - set(PARTITIONS))
    if bad:
        raise SystemExit(f"membership.csv names partitions this build may not read: {bad}")
    frames = {}
    for part in PARTITIONS:
        full = pd.read_csv(pdir / f"catalogue_{TASK}_{part}.csv", dtype={"clump_id": str, "component": str}, float_precision="round_trip")
        assert_no_forbidden(full.columns, f"round-2 inputs {TASK}/{part}")
        ids = membership[(membership["sample"] == SAMPLE) & (membership["task"] == TASK) & (membership["partition"] == part)]
        keep = full["clump_id"].isin(set(ids["clump_id"]))
        sub = full[keep].reset_index(drop=True)
        want = plan["scope"]["cohort_rows"][TASK][part]
        if not (len(sub) == len(ids) == want):
            raise SystemExit(f"{SAMPLE}/{TASK}/{part}: membership {len(ids)}, file match {len(sub)}, plan {want}")
        frames[part] = sub
    return frames, hashes


def cross_check_with_round3_bundle(root: Path, frames: dict) -> tuple:
    """Features and components equal, value for value, those of the round-3 v3.2 binary-class files on the same rows; the binary label equals y > 1.5."""
    bdir = root / BUNDLE_REL
    man = json.loads((bdir / "bundle_manifest.json").read_text())
    if man.get("label_version") != "v3.2":
        raise SystemExit(f"bundle label_version is {man.get('label_version')!r}, expected 'v3.2'")
    hashes = {f"{BUNDLE_REL}/bundle_manifest.json": sha256_file(bdir / "bundle_manifest.json")}
    report = {}
    for part in PARTITIONS:
        name = f"catalogue_binary_class_{part}.csv"
        hashes[f"{BUNDLE_REL}/{name}"] = _need_hash(name, bdir / name, man["files"][name]["sha256"])
        b = pd.read_csv(bdir / name, dtype={"clump_id": str, "component": str}, float_precision="round_trip").set_index("clump_id")
        a = frames[part].set_index("clump_id")
        missing = sorted(set(a.index) - set(b.index))
        if missing:
            raise SystemExit(f"{part}: {len(missing)} sample B clumps are not in the round-3 binary-class bundle (first: {missing[:5]})")
        bb = b.loc[a.index]
        for c in BASE_FEATURES:
            same = (a[c].to_numpy() == bb[c].to_numpy()) | (a[c].isna().to_numpy() & bb[c].isna().to_numpy())
            if not same.all():
                raise SystemExit(f"{part}: feature {c} differs from the round-3 bundle in {int((~same).sum())} rows")
        if not (a["component"].to_numpy() == bb["component"].to_numpy()).all():
            raise SystemExit(f"{part}: components differ from the round-3 bundle")
        if not ((a["y"].to_numpy() > 1.5).astype(int) == bb["y"].to_numpy().astype(int)).all():
            raise SystemExit(f"{part}: the round-3 binary label is not (mean class > 1.5)")
        report[part] = {"rows": int(len(a)), "features_equal": True, "components_equal": True, "binary_label_equals_y_gt_1p5": True,
                        "rows_with_y_exactly_1p5": int((a["y"] == 1.5).sum())}
    return report, hashes


def cross_check_assembly_labels(root: Path, frames: dict, prov: dict, man_loader: dict) -> tuple:
    """The mean-class labels equal `cell_D__mean_class` of the v3.1 (assembly v2) and v3.2 (assembly v3) y files."""
    recorded_v2 = prov["inputs"]["catalogue_loader_inputs_sha256 (train and validation; verified by the frozen loader)"]
    report, hashes = {}, {}
    for part in PARTITIONS:
        a = frames[part].set_index("clump_id")
        for label, base in (("v3.1", ASSEMBLY_V2), ("v3.2", ASSEMBLY_V3)):
            rel = f"{base}/y_{part}_buffer_0arcmin.csv"
            if label == "v3.1":
                expected = recorded_v2[rel]
            else:
                expected = man_loader[f"binary_class/{part}"]["input_sha256"][rel]
            hashes[rel] = _need_hash(rel, root / rel, expected)
            y = pd.read_csv(root / rel, usecols=["clump_id", "cell_D__mean_class", "cell_D__eligible_mean_class_regression"],
                            dtype={"clump_id": str}, float_precision="round_trip").set_index("clump_id")
            missing = sorted(set(a.index) - set(y.index))
            if missing:
                raise SystemExit(f"{rel}: {len(missing)} sample B clumps missing")
            yy = y.loc[a.index]
            if not yy["cell_D__eligible_mean_class_regression"].astype(str).eq("True").all():
                raise SystemExit(f"{rel}: a sample B clump is not mean-class eligible")
            if not np.array_equal(yy["cell_D__mean_class"].to_numpy(dtype=np.float64), a["y"].to_numpy(dtype=np.float64)):
                raise SystemExit(f"{rel}: cell_D__mean_class differs from the round-2 label")
            report[f"{label}/{part}"] = {"file": rel, "rows": int(len(a)), "labels_equal": True}
    return report, hashes


def read_positions(root: Path) -> tuple:
    """Positions and component ids of the TRAIN and VALIDATION spatial files, hash-checked against round 2's input_hashes.json."""
    recorded = json.loads((root / INPUT_HASHES_REL).read_text())["catalogue"]
    out, hashes = {}, {}
    cols = ["clump_id", "pmw_glon_deg", "pmw_glat_deg", "shared_entity_component_id", "spatial_section"]
    for part in PARTITIONS:
        rel = f"{SPATIAL_REL}/{part}_buffer_0arcmin.csv"
        hashes[rel] = _need_hash(rel, root / rel, recorded[rel])
        d = pd.read_csv(root / rel, usecols=cols, dtype={"clump_id": str, "shared_entity_component_id": str})
        if not d["spatial_section"].eq(part).all():
            raise SystemExit(f"{rel} contains rows of another spatial section than {part!r}")
        if d["clump_id"].duplicated().any():
            raise SystemExit(f"{rel}: duplicate clump_id")
        out[part] = d.drop(columns="spatial_section")
    return out, hashes


def build_tables(plan: dict, frames: dict, positions: dict) -> tuple:
    import abl_boot as B
    tables, cohort = {}, {}
    for part in PARTITIONS:
        sub = frames[part]
        pos = positions[part].set_index("clump_id")
        missing = sorted(set(sub["clump_id"]) - set(pos.index))
        if missing:
            raise SystemExit(f"{part}: {len(missing)} sample B clumps have no position (first: {missing[:5]})")
        p = pos.loc[sub["clump_id"]]
        if not np.isfinite(p[["pmw_glon_deg", "pmw_glat_deg"]].to_numpy()).all():
            raise SystemExit(f"{part}: non-finite position for a sample B clump")
        if not (p["shared_entity_component_id"].to_numpy() == sub["component"].to_numpy()).all():
            raise SystemExit(f"{part}: the round-2 component differs from the spatial file's shared_entity_component_id")
        out = sub[["clump_id", "y", "component"] + list(BASE_FEATURES)].copy()
        out.insert(1, "partition", part)
        out["pmw_glon_deg"] = p["pmw_glon_deg"].to_numpy()
        out["pmw_glat_deg"] = p["pmw_glat_deg"].to_numpy()
        out = out[list(DATA_COLUMNS)]
        y = out["y"].to_numpy(dtype=np.float64)
        if not (np.isfinite(y).all() and (y >= 1).all() and (y <= 2).all()):
            raise SystemExit(f"{part}: labels are not finite values in [1, 2]")
        tables[part] = out
        cohort[f"{TASK}/{part}"] = {"rows": int(len(out)), "components": int(out["component"].nunique()), "positions_found": int(len(out)),
                                    "y_mean": float(out["y"].mean()), "y_min": float(out["y"].min()), "y_max": float(out["y"].max()),
                                    "missing_by_feature": {c: int(out[c].isna().sum()) for c in BASE_FEATURES},
                                    "glon_range_deg": [float(out["pmw_glon_deg"].min()), float(out["pmw_glon_deg"].max())],
                                    "glat_range_deg": [float(out["pmw_glat_deg"].min()), float(out["pmw_glat_deg"].max())]}
    tr, va = tables["train"], tables["validation"]
    if set(tr["clump_id"]) & set(va["clump_id"]) or set(tr["component"]) & set(va["component"]):
        raise SystemExit("train and validation share a clump or a component")
    cc = plan["scope"]["cohort_checks"]
    if abs(float(tr["y"].mean()) - cc["train_mean_y"]) > 1e-12:
        raise SystemExit(f"train mean of y is {tr['y'].mean()!r}, the plan says {cc['train_mean_y']!r}")
    blocks = B.sky_blocks(va["pmw_glon_deg"].to_numpy(), va["pmw_glat_deg"].to_numpy(), B.BLOCK_DEG, B.BLOCK_DEG)
    n_blocks, n_comp = int(len(np.unique(blocks))), int(va["component"].nunique())
    cohort[f"{TASK}/validation"]["sky_blocks_0p5deg"] = n_blocks
    if n_blocks != cc["validation_sky_blocks_0p5deg"] or n_comp != cc["validation_components"]:
        raise SystemExit(f"validation sky blocks / components are {n_blocks} / {n_comp}, the plan says "
                         f"{cc['validation_sky_blocks_0p5deg']} / {cc['validation_components']}")
    return tables, cohort


def build_reference(root: Path, plan: dict, tables: dict) -> tuple:
    """Round-2 reference numbers (cross-checked against plan.json) and the saved full-set validation predictions."""
    va = tables["validation"]
    y = va["y"].to_numpy(dtype=np.float64)
    c = float(tables["train"]["y"].mean())
    env = json.loads((root / ENV_REL).read_text())
    sources = {ENV_REL: sha256_file(root / ENV_REL), RESULTS_REL: sha256_file(root / RESULTS_REL)}
    pred = pd.DataFrame({"clump_id": va["clump_id"].to_numpy(), "y": y})
    ref = {"source": PRED_REL, "statistic": "validation RMSE / MAE of the saved round-2 predictions (column `predicted`, already clipped to [1, 2])",
           "round2_environment": {k: env[k] for k in ("python", "numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib", "lib_lightgbm_so_sha256", "nvidia_smi")},
           "round2_devices": {"lgbm_regressor": "cuda", "rf_regressor": "cpu"}, "models": {}}
    for model, rel in PRED_REL.items():
        d = pd.read_csv(root / rel, dtype={"clump_id": str}, float_precision="round_trip")
        if not np.array_equal(d["clump_id"].to_numpy(), va["clump_id"].to_numpy()) or not np.array_equal(d["y"].to_numpy(), y):
            raise SystemExit(f"{rel}: clumps or labels differ from the cohort's validation rows")
        e = d["predicted"].to_numpy(dtype=np.float64) - y
        rmse, mae = float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))
        planned = plan["reproduction_gate"]["reference"][model]
        if abs(planned["rmse"] - rmse) > 1e-12 or abs(planned["mae"] - mae) > 1e-12:
            raise SystemExit(f"plan.json reference of {model} ({planned['rmse']}, {planned['mae']}) differs from the saved predictions ({rmse}, {mae})")
        meta = json.loads((root / PRED_JSON_REL[model]).read_text())
        if meta["n_train"] != len(tables["train"]) or meta["n_predict"] != len(va) or meta["seed"] != 42:
            raise SystemExit(f"{PRED_JSON_REL[model]}: unexpected n_train / n_predict / seed")
        if list(meta["selected_features"]) != list(BASE_FEATURES):
            raise SystemExit(f"{PRED_JSON_REL[model]}: selected features differ from BASE_FEATURES in order or content")
        pred[MODEL_COL[model]] = d["predicted"].to_numpy(dtype=np.float64)
        sources[rel] = sha256_file(root / rel)
        sources[PRED_JSON_REL[model]] = sha256_file(root / PRED_JSON_REL[model])
        ref["models"][model] = {"rmse": rmse, "mae": mae, "n": int(len(d)), "device": meta["device"], "jobs": meta["jobs"], "seed": meta["seed"],
                                "parameters": meta["parameters"], "prediction_column": MODEL_COL[model], "round2_method": ROUND2_METHOD[model]}
    ref["constant"] = {"train_mean": c, "rmse": float(np.sqrt(np.mean((y - c) ** 2))), "mae": float(np.mean(np.abs(y - c)))}
    return ref, pred, sources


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
    prov = read_provenance(root)
    frames, input_hashes = read_round2_inputs(root, plan, prov)
    bundle_report, bundle_hashes = cross_check_with_round3_bundle(root, frames)
    man_loader = json.loads((root / BUNDLE_REL / "bundle_manifest.json").read_text())["loader_metadata"]
    assembly_report, assembly_hashes = cross_check_assembly_labels(root, frames, prov, man_loader)
    positions, spatial_hashes = read_positions(root)
    tables, cohort = build_tables(plan, frames, positions)
    ref, pred, ref_sources = build_reference(root, plan, tables)

    members = {}
    for part, df in tables.items():
        members[f"data/{TASK}_{part}.csv"] = csv_bytes(df)
    members["reference/round2_reference.json"] = _json_bytes(ref)
    members["reference/round2_full_validation_predictions.csv"] = csv_bytes(pred)
    members["plan.json"] = (run_dir / "plan.json").read_bytes()
    code = code_files(run_dir)
    members.update(code)

    upstream = {}
    for rel, h in input_hashes.items():
        upstream[rel] = {"sha256": h, "role": "round-2 mean-class input (verified against round 2's provenance.json)"}
    upstream[PROVENANCE_REL] = {"sha256": sha256_file(root / PROVENANCE_REL), "role": "round-2 provenance (source of the input hashes)"}
    for rel, h in bundle_hashes.items():
        upstream[rel] = {"sha256": h, "role": "round-3 v3.2 bundle file (cross-check; verified against bundle_manifest.json)"}
    for rel, h in assembly_hashes.items():
        upstream[rel] = {"sha256": h, "role": "label cross-check (y file of the assembly; train / validation only)"}
    for rel, h in spatial_hashes.items():
        upstream[rel] = {"sha256": h, "role": "positions (pmw_glon_deg, pmw_glat_deg), component cross-check; verified against round 2's input_hashes.json"}
    upstream[INPUT_HASHES_REL] = {"sha256": sha256_file(root / INPUT_HASHES_REL), "role": "round-2 recorded input hashes"}
    for rel, h in ref_sources.items():
        upstream[rel] = {"sha256": h, "role": "round-2 reference result / saved validation prediction"}
    vendored = {}
    for name, rel in VENDORED.items():
        orig = sha256_file(root / rel)
        copy = sha256_bytes(code[f"code/{name}"])
        if orig != copy:
            raise SystemExit(f"code/{name} is not byte-identical to {rel}")
        vendored[f"code/{name}"] = {"upstream": rel, "sha256": orig}
        upstream[rel] = {"sha256": orig, "role": "vendored byte-identically as code/" + name}
    for name, pinned in COPIED_FROM_SIBLING.items():
        copy = sha256_bytes(code[f"code/{name}"])
        if copy != pinned:
            raise SystemExit(f"code/{name} (sha256 {copy}) is not the pinned byte-identical copy of the sibling run's module ({pinned})")
        sib = root / SIBLING / name
        vendored[f"code/{name}"] = {"upstream": f"{SIBLING}/{name}", "sha256": pinned,
                                    "sibling_unchanged_at_build": bool(sib.exists() and sha256_file(sib) == pinned)}
    for what, rel in COPIED_FROM.items():
        upstream[rel] = {"sha256": sha256_file(root / rel), "role": f"source of copied function(s): {what}"}

    receipt = {
        "receipt_version": 1,
        "purpose": "inputs of Catalogue_MeanClass_Ablation.ipynb (round-2 catalogue mean-class feature ablation, sample B; train and validation rows only)",
        "label_version": plan["scope"]["label_version"], "sample": SAMPLE, "cell": "D", "buffer_arcmin": 0, "task": TASK,
        "partitions_present": list(PARTITIONS),
        "plan_json_sha256": sha256_bytes(members["plan.json"]), "plan_md_sha256": plan["plan_md_sha256"],
        "cohort": cohort,
        "cross_checks": {"round3_bundle": bundle_report, "assembly_labels": assembly_report},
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
    receipt["receipt_sha256"] = sha256_bytes(members["receipt.json"])
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT, help="project root (default: two levels above this file)")
    ap.add_argument("--out", type=Path, default=HERE / "catalogue_mean_class_ablation_inputs.zip")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    receipt = build(a.root, HERE, a.out, a.force)
    print(f"wrote {a.out} ({receipt['zip_bytes']} bytes, sha256 {receipt['zip_sha256']})")
    for k, v in receipt["cohort"].items():
        print(f"  {k}: {v['rows']} rows, {v['components']} components, positions {v['positions_found']}/{v['rows']}")
    print(f"  validation sky blocks (0.5 deg): {receipt['cohort'][f'{TASK}/validation']['sky_blocks_0p5deg']}")
    print(f"  plan.json sha256 {receipt['plan_json_sha256']}")
    print(f"  receipt.json sha256 {receipt['receipt_sha256']}")


if __name__ == "__main__":
    main()
