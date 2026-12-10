#!/usr/bin/env python3
"""Write plan.json (the machine-readable pre-registration) of the mean-class catalogue ablation.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.
Revision 2 (2026-12-10; Claude Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the
Claude Code primary assistant, claude-opus-5-5; in response to the independent Codex audit of 2026-12-10): adds the `--force` flag (a pre-registered
plan.json is never overwritten silently: the old and the new hash are printed), the revision-2 entry, the fixed permutation model index and the
undefined-interval rule.  No scientific setting changed.

Run ONCE, after PLAN.md is final and before anything is built or fitted; it refuses to overwrite an existing plan.json (revision 2: unless `--force`).  The reference values of the
reproduction gate are read from the saved round-2 validation predictions (the file named in the plan) and are cross-checked against round 2's
`results_metrics.csv`; every other number is a constant of this run's code (`code/`) or of PLAN.md.  `build_inputs.py` later checks plan.json against
the code's constants and against the numbers PLAN.md quotes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "code"))
import abl_features as F  # noqa: E402
import abl_models_mc as M  # noqa: E402

R2 = "Runs/2026-11-27_catalogue_rerun_shared_v1/outputs"
REF_FILES = {"lgbm_regressor": f"{R2}/cat_preds/shared_B__mean_class__lightgbm.csv", "rf_regressor": f"{R2}/cat_preds/shared_B__mean_class__random_forest.csv"}
REF_METRICS_ROWS = {"lgbm_regressor": "cat_lgbm", "rf_regressor": "cat_rf"}


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reference() -> dict:
    metrics = pd.read_csv(ROOT / R2 / "results_metrics.csv")
    mm = metrics[(metrics["sample"] == "B") & (metrics["task"] == "mean_class") & (metrics["group"] == "headline_shared_train")]
    out = {}
    for model, rel in REF_FILES.items():
        d = pd.read_csv(ROOT / rel, dtype={"clump_id": str}, float_precision="round_trip")
        e = d["predicted"].to_numpy(dtype=float) - d["y"].to_numpy(dtype=float)
        rmse, mae = float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))
        published = {}
        for metric, val in (("rmse", rmse), ("mae", mae)):                 # cross-check against round 2's own (6-decimal) results table
            r = mm[(mm["method"] == REF_METRICS_ROWS[model]) & (mm["metric"] == metric)]
            if len(r) != 1 or int(r["n_val"].iloc[0]) != len(d) or abs(float(r["value"].iloc[0]) - val) > 6e-7:
                raise SystemExit(f"results_metrics.csv row {REF_METRICS_ROWS[model]}/{metric} does not match the saved predictions ({val})")
            published[metric] = float(r["value"].iloc[0])
        out[model] = {"source_file": rel, "source_sha256": sha256_file(ROOT / rel), "n": int(len(d)), "rmse": rmse, "mae": mae,
                      "n_clipped_in_round2": int(np.count_nonzero(d["predicted"].to_numpy() != d["raw_prediction"].to_numpy())),
                      "round2_published_6dp": published,
                      "round2_metrics_row": f"{R2}/results_metrics.csv: sample B, task mean_class, group headline_shared_train, method {REF_METRICS_ROWS[model]}"}
    const = mm[mm["method"] == "constant"].set_index("metric")["value"]
    if abs(float(const["rmse"]) - 0.451832) > 6e-7 or abs(float(const["mae"]) - 0.426661) > 6e-7:
        raise SystemExit("round-2 constant baseline in results_metrics.csv is not 0.451832 / 0.426661")
    return out


def main():
    plan_md = HERE / "PLAN.md"
    out = HERE / "plan.json"
    if out.exists():
        if "--force" not in sys.argv[1:]:
            sys.exit("plan.json exists; refusing to overwrite (pre-registered); a declared revision may rewrite it with --force")
        print("overwriting plan.json (declared revision); previous sha256", hashlib.sha256(out.read_bytes()).hexdigest())
    ref = reference()
    train_mean = 1.4515916325602547            # round-2 loader metadata: mean of y over the 2,199 train rows
    plan = {
        "plan_version": "1.0",
        "date": "2026-12-09",
        "plan_md_sha256": sha256_file(plan_md),
        "written_before_any_real_fit": True,
        "revisions": [{"revision": 1, "date": "2026-12-09", "change": "first version", "results_seen_before_revision": "none of the ablation; see PLAN.md section 12",
                       "unchanged": "n/a"},
                      {"revision": 2, "date": "2026-12-10",
                       "change": ["each notebook writes to its own output directory (/content/work/catalogue_mean_class_ablation_outputs here), created empty for every execution (a non-empty one left by an earlier execution is moved aside), and the output archive packs only files this run wrote (a file older than the run start refuses the archive)",
                                  "smoke runs write SMOKE_verdict_mean_class.csv instead of verdict_mean_class.csv; every verdict CSV has the columns run_mode (production / smoke) and n_boot",
                                  "a decision model whose block interval is undefined (non-finite or reversed bounds, or fewer finite bootstrap draws than replicates) gives the verdict not_evaluated with the reason, never a negative verdict; predictions are checked to be finite numbers in [1, 2] at fit time and when read from the cache",
                                  "the permutation-importance seed uses the model's fixed position in the plan's model list, not its position among the models run",
                                  "the Markdown tables of results.md escape vertical bars (the gate headers read 'absolute difference' and 'max absolute prediction difference')",
                                  "no change to the hyper-parameter wording: both models are tree ensembles at fixed round-2 settings; this run has no linear model and no inner selection of a regularisation constant (the shared wording of the audit's finding 2 does not apply); the seed check already required the per-clump predictions of the seeds to coincide (finding 4 does not apply)"],
                       "reason": "response to the independent Codex audit Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md (findings 1, 3, 5, 6 and 7 apply to this run; 2 and 4 do not), made after the Colab runs of 2026-12-09 had completed",
                       "results_seen_before_revision": "the complete saved Colab results of 2026-12-09 (verdict, tables, results.md) and the audit; no change is motivated by, or can alter, a saved result: the saved Colab results are not re-run and remain valid",
                       "unchanged": "decision rule, feature sets, models, hyper-parameters, seeds, bootstrap settings, permutation settings, every gate tolerance and the gate scope"}],
        "scope": {
            "sample": "B", "cell": "D", "buffer_arcmin": 0, "label_version": "v3.1 in the round-2 files; mean-class labels identical in v3.2 (checked by build_inputs.py)",
            "tasks": ["mean_class"], "primary_task": "mean_class", "partitions": ["train", "validation"], "fit_on": "train", "score_on": "validation",
            "cohort_rows": {"mean_class": {"train": 2199, "validation": 436}},
            "cohort_checks": {"train_mean_y": train_mean, "validation_constant_rmse_round2": 0.451832, "validation_constant_mae_round2": 0.426661,
                              "validation_sky_blocks_0p5deg": 44, "validation_components": 428},
            "inputs": {"train": f"{R2}/pt10_inputs/catalogue_mean_class_train.csv", "validation": f"{R2}/pt10_inputs/catalogue_mean_class_validation.csv",
                       "membership": f"{R2}/pt10_inputs/membership.csv", "sample_B_validation_drops": ["9049 (in the 437-row validation file, not in sample B)"]},
            "positions": {"source": "Runs/2026-11-15_spatial_datasets_v1/outputs/{train,validation}_buffer_0arcmin.csv", "columns": ["pmw_glon_deg", "pmw_glat_deg"],
                          "block_function": "image probe v2 sky_blocks (copied), 0.5 x 0.5 degrees, computed on the validation rows"},
        },
        "groups": {g: list(c) for g, c in F.GROUPS.items()},
        "feature_sets": {n: {"kind": s["kind"], "columns": list(s["columns"])} for n, s in F.FEATURE_SETS.items()},
        "n_feature_sets": F.N_FEATURE_SETS,
        "det70_definition": "1.0 if f70_1kpc is observed (finite), else 0.0; built from the raw f70_1kpc column of each row",
        "models": {n: dict(s) for n, s in M.MODELS.items()},
        "model_hyperparameters": {
            "lgbm_regressor": {**M.LGBM_BASE, **M.LGBM_SHALLOW, "objective": "regression", "device_type": "cpu", "deterministic": True, "force_col_wise": True,
                               "verbosity": -1, "n_jobs": "usable CPU count of the runtime, recorded", "random_state": "seed",
                               "round2_device": "cuda (LightGBM 4.6.0 CUDA build, RTX 3090)"},
            "rf_regressor": {"n_estimators": M.RF_N_ESTIMATORS, **M.RF_LEAF15, "imputation": "train median (frozen fit_model)", "random_state": "seed", "round2_device": "cpu"},
            "frozen_function": "week-9 model.fit_model(task='regression', selection='all', feature_set='base'), sha256 " + M.FROZEN_MODEL_SHA256,
            "frozen_settings_source": "Runs/2026-11-21_week9_maruccia/cell_D_sweep_v1/sweep.json (receipt sha256 af77ec4440186d3228c12a688957cf096588062bd0c62ef0ccac39e028bebaf5)",
            "prediction_clip": [1.0, 2.0],
        },
        "seeds": list(M.SEEDS), "main_seed": M.MAIN_SEED,
        "no_retuning_per_feature_set": True,
        "metrics": {"rmse": "sqrt(mean((p - y)^2)) of the clipped predictions, primary", "mae": "mean |p - y|", "r2_vs_constant": "1 - SSE(model) / SSE(constant); constant = train mean of y",
                    "constant_baseline": "the train mean predicted for every validation clump; reported in every output"},
        "reproduction_gate": {
            "statistic": "validation RMSE of the clipped predictions, full feature set, seed 42, sample B (436 clumps)",
            "reference_file": "Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/cat_preds/shared_B__mean_class__{lightgbm,random_forest}.csv",
            "reference": ref,
            "tolerance_abs": {"lgbm_regressor": 3e-3, "rf_regressor": 4e-3},
            "tolerance_abs_matched_environment": {"lgbm_regressor": 3e-3, "rf_regressor": 1e-6},
            "matched_environment": {"rf_regressor": {"scikit-learn": "1.3.0", "numpy": "1.26.3", "pandas": "2.1.4", "scipy": "1.11.4"},
                                    "lgbm_regressor": {"lightgbm": "4.6.0"}},
            "tolerance_justification": "PLAN.md section 6 (CPU-vs-CUDA binary-class analogue 1.35e-3 RMSE-scale on the same cohort; random-forest seed range 2.8e-3)",
            "determinism_check": "two identical full-set LightGBM fits (seed 42) must give bit-identical predictions; also compared with a 4-thread fit (recorded)",
            "hard_stop_models": list(M.DECISION_MODELS), "warn_only_models": [],
            "on_failure": "either model, or the determinism check, or the LightGBM seed check: stop the run with a clear message, no ablation result is produced",
        },
        "bootstrap": {
            "n_boot": 2000, "level": 0.95, "interval": "percentile 2.5 / 97.5 of the finite replicates",
            "schemes": {"block": {"role": "primary", "block_deg": 0.5, "grouping": "0.5 x 0.5 degree sky blocks of the validation clumps"},
                        "component": {"role": "secondary", "grouping": "component ids (shared-entity components)"}},
            "pairing": "one weight matrix per scheme, shared by all feature sets and both models; Delta = set - full formed replicate by replicate",
            "base_seed": 20261209,
            "seed_formula": "base_seed + 100 * scheme_index (task index 0); scheme_index block 0, component 1",
            "statistics": ["rmse", "mae", "r2_vs_constant"], "aggregations": ["seed42", "mean3"],
            "replicate_rmse": "sqrt(sum(w_i e_i^2) / sum(w_i)), w_i the draw count of the clump's group",
            "weight_generator": "numpy default_rng(seed).multinomial(K, uniform, n_boot), K = number of groups (copy of v2_lib.group_bootstrap_counts)",
            "interval_excludes_variability_of_training_set": True,
        },
        "permutation_importance": {
            "models": list(M.MODEL_NAMES), "fit": "full feature set, seed 42, train rows", "scored_on": "validation", "repeats": 20,
            "units": ["the four groups", "each of the 14 single features"],
            "permutation": "rows permuted jointly within a unit (one row permutation applied to all columns of the unit)",
            "seed": "numpy default_rng([20261209, 0, model_index, unit_index]); model_index = the position of the model in `models` (the plan's full model list, fixed whether or not every model is run: omitting one does not shift the other; revision 2), unit_index in the order of the units (the four groups, then the 14 features in BASE_FEATURES order)",
            "statistic": "increase in validation RMSE over the unpermuted model (mean and sd over repeats)", "descriptive_only": True,
        },
        "decision_rule": {
            "task": "mean_class", "partition": "validation", "metric": "rmse", "statistic": "mean3 (3-seed mean of the per-replicate RMSE)",
            "models": list(M.DECISION_MODELS), "candidates": [f"drop_group_{g}" for g in F.GROUP_NAMES],
            "delta": "RMSE of drop_group_<G> minus RMSE of full (positive = removing the group hurts)",
            "primary_scheme": "block", "block_deg": 0.5, "level": 0.95, "secondary_scheme": "component (reported, not in the verdict)",
            "important": "the block-scheme interval lies above 0 (lo > 0) for BOTH models",
            "removal_improves": "the block-scheme interval lies below 0 (hi < 0) for BOTH models",
            "not_important": "every other outcome", "not_evaluated": "a decision model was not run, or its block interval is undefined (non-finite or reversed bounds, or fewer finite bootstrap draws than replicates; revision 2)",
            "descriptive_only": ["leave-one-feature-out", "group-only sets", "70 micron controls", "permutation importance", "MAE and R^2"],
        },
        "compute": {
            "device": "cpu only (never CUDA / GPU, whatever the Colab runtime offers)", "lightgbm_device_type": "cpu", "lightgbm_deterministic": True,
            "lightgbm_force_col_wise": True,
            "n_jobs": "usable CPU count of the runtime (affinity-aware), recorded in run_record.json; round 2 used 4",
            "reason": "round 3 found CUDA LightGBM not bit-reproducible (up to 0.124 in a probability across identical seed-42 fits)",
            "lightgbm_version_pin": "on Colab, if the installed LightGBM is not 4.6.0 the notebook installs lightgbm==4.6.0 before LightGBM is first imported in the session (restart the runtime if it was already imported) and records the version in use; if the install fails it continues with the installed version",
        },
    }
    out.write_text(json.dumps(plan, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(hashlib.sha256(out.read_bytes()).hexdigest(), plan["n_feature_sets"])
    print(json.dumps(ref, indent=1))


if __name__ == "__main__":
    main()
