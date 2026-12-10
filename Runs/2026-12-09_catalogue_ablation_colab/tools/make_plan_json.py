# Writes plan.json (the machine-readable pre-registered plan; it carries the SHA-256 of PLAN.md).
# Revision 4 (2026-12-09, Claude Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the
# Claude Code primary assistant, claude-opus-5-5): adds the `cv_folds` section and the revision-4 entry, and the `--force` flag (a pre-registered plan.json
# is never overwritten silently: the old and the new hash are printed).
# Revision 5 (2026-12-10, Claude Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the
# Claude Code primary assistant, claude-opus-5-5; in response to the independent Codex audit of 2026-12-10): adds the revision-5 entry, replaces the key
# `no_retuning_per_feature_set` by `hyperparameter_policy` (the linear model's C is re-selected per feature set), states what the gate reports, the
# seed check, the undefined-interval rule and the fixed permutation model index.  No scientific setting changed.
import sys, json, hashlib
from pathlib import Path
import pandas as pd
ROOT = Path("/Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI")
RUN = ROOT / "Runs/2026-12-09_catalogue_ablation_colab"
sys.path.insert(0, str(RUN / "code"))
import abl_features as F, abl_models as M

agg = pd.read_csv(ROOT / "Runs/2026-11-28_tabular_fair_comparison_v1/outputs/results_v3_2/aggregated_metrics.csv")
b = agg[(agg["sample"] == "B") & (agg.feature_set == "full") & (agg.p1_mode == "none")]
def ref(task, comparator_in_agg, aggregation, col="log_loss"):
    r = b[(b.task == task) & (b.comparator == comparator_in_agg) & (b.aggregation == aggregation)]
    assert len(r) == 1
    return float(r[col].iloc[0])
# binary class: *_logloss_optimal is an alias of *_frozen in round 3 (same setting, not refitted)
agg_name = {"presence": {"lgbm_logloss_optimal": "lgbm_logloss_optimal", "linear_l2_missing_ind": "linear_l2_missing_ind", "rf_logloss_optimal": "rf_logloss_optimal"},
            "binary_class": {"lgbm_logloss_optimal": "lgbm_frozen", "linear_l2_missing_ind": "linear_l2_missing_ind", "rf_logloss_optimal": "rf_frozen"}}
reference = {}
for task in ("presence", "binary_class"):
    reference[task] = {}
    for m in M.MODEL_NAMES:
        reference[task][m] = {"round3_comparator_row": agg_name[task][m],
                              "log_loss_seed42": ref(task, agg_name[task][m], "seed42"),
                              "log_loss_mean3": ref(task, agg_name[task][m], "mean3"),
                              "gated_statistic": "mean3"}
plan_md = RUN / "PLAN.md"
plan = {
 "plan_version": "1.0",
 "date": "2026-12-09",
 "plan_md_sha256": hashlib.sha256(plan_md.read_bytes()).hexdigest(),
 "written_before_any_real_fit": True,
 "revisions": [{"revision": 2, "date": "2026-12-09",
                "change": "matched-environment gate tolerance of linear_l2_missing_ind 1e-6 -> 1e-4; linear fit and prediction run with BLAS/OpenMP thread pools pinned to 2 threads",
                "reason": "the first real fit (full-set linear, presence) gave 0.490380 vs round 3 0.490365 in the same library environment; traced to the BLAS thread count (2 threads reproduce the saved round-3 predictions exactly)",
                "results_seen_before_revision": "that single fit only; no ablation, bootstrap or permutation result existed",
                "unchanged": "decision rule, feature sets, models, seeds, bootstrap, permutation"},
               {"revision": 3, "date": "2026-12-09",
                "change": ["reproduction gate hard-stops only for the decision models (lgbm_logloss_optimal, linear_l2_missing_ind; both tasks); a random-forest gate failure is a loud warning and the forest's rows are flagged 'not reproduced in this environment' in every table and in results.md; tolerances unchanged",
                           "on Colab the notebook installs lightgbm==4.6.0 (the round-3 version) before LightGBM is first imported when another version is installed, so that the matched-environment tolerance of LightGBM can apply; if the install fails it continues with the installed version and the unmatched tolerance",
                           "the run-time assertion that the seed-42 and 3-seed-mean statistics coincide for the two decision models (promised in the first version) is implemented; the measured outcome is recorded in run_record.json and reported in results.md",
                           "the notebook pins the expected SHA-256 of receipt.json and plan.json, purges stale modules before importing the code and asserts where they were imported from; build_inputs.py checks plan.json against the code's constants and against the numbers quoted in PLAN.md",
                           "the CPU determinism check covers both tasks (it was written for presence only)"],
                "reason": "environment robustness (the forest is descriptive only and its reproduction depends on library details that differ between Colab runtimes) and verification requests from an independent verifier; independent of any ablation result",
                "results_seen_before_revision": "the Mac local check (no LightGBM installed) had already produced complete linear and random-forest ablation, bootstrap and permutation results (200 fits, 2000 replicates) and this subagent had seen their leave-one-group-out numbers and reported them to the supervisor; LightGBM results have never been computed; the forest passed the gate on the Mac (matching library versions), so the gate-scope change was not motivated by any observed result",
                "unchanged": "decision rule, feature sets, models, seeds, bootstrap settings, permutation settings, gate tolerances"},
               {"revision": 4, "date": "2026-12-09",
                "change": ["the inner 5-fold GroupKFold cross-validation by which the linear model chooses C is no longer re-derived at run time: its folds are computed once in the matched round-3 environment (scikit-learn 1.3.0, numpy 1.26.3) on the Mac, shipped in the input zip as data/{presence,binary_class}_train_cv_folds.csv (clump_id, cv_fold), listed and hashed in receipt.json, validated by load_inputs and looked up by clump_id (a train row without a fold is an error; no fallback to GroupKFold)",
                           "the linear fit (code/abl_linear.py) reproduces tfc_linear.fit_linear (same preprocessing, C_GRID, LogisticRegression settings, selection rule, final refit; the vendored tfc_*.py are not edited) and iterates over the pinned folds; bit-identical to fit_linear given the folds GroupKFold produces (tested on synthetic data); it serves all 25 feature sets, the permutation-importance refit and the compatibility check (a 900-row subset: folds of those rows by clump_id, all five folds must occur)",
                           "a linear gate failure message names the selected C and the round-3 C"],
                "reason": "the first Colab run stopped at the reproduction gate: binary_class/linear_l2_missing_ind full-set validation log loss 0.563914 vs round 3 0.562823 (|diff| 1.09e-03 > tolerance 5e-04); LightGBM and the presence linear model passed. On the binary-class full set C = 0.1 (round 3) and C = 0.0316 are nearly tied in the inner CV (about 4e-4 apart) and GroupKFold's assignment of equal-sized groups depends on the tie-break of np.unique / np.argsort (label order, numpy / scikit-learn version, plausibly the CPU). On the Mac, component read as str gives C = 0.1 and 0.562823, read as int gives other folds, C = 0.0316 and 0.563909 (about the Colab value)",
                "results_seen_before_revision": "only the Colab gate failure message above (the run stopped at the gate; no Colab ablation fit ran); the earlier Mac local check (revision 3 disclosure) is unaffected: it used the folds GroupKFold gives on the Mac, which are the pinned folds",
                "unchanged": "every gate tolerance, gate scope, decision rule, feature sets, models, hyper-parameters, C grid, seeds, bootstrap settings, permutation settings"},
               {"revision": 5, "date": "2026-12-10",
                "change": ["each notebook writes to its own output directory (/content/work/catalogue_ablation_outputs here), created empty for every execution (a non-empty one left by an earlier execution is moved aside), and the output archive packs only files this run wrote (a file older than the run start refuses the archive)",
                           "wording: the tree models (LightGBM, random forest) use fixed round-3 settings; the linear model's PROCEDURE is fixed (C re-selected for every feature set by 5-fold group cross-validation on the train rows only, pinned round-3 folds, grid 1e-3 to 1e2), so its Delta measures the cost of removing features when C can readjust; the validation rows never select C. The gate report shows the selected full-set C next to round 3's C and the largest per-clump probability difference (reported, not gated). In the saved Colab run the presence full linear fit selected C = 31.62 against round 3's C = 10 and its largest per-clump probability difference from round 3 was 0.0573 (aggregate log-loss gate passed: 0.490424 against 0.490365)",
                           "smoke runs write SMOKE_verdict_presence.csv instead of verdict_presence.csv; every verdict CSV has the columns run_mode (production / smoke) and n_boot",
                           "the seed check requires the per-clump probabilities of the seeds to coincide (tolerance 1e-12) in addition to the aggregate statistics",
                           "a decision model whose block interval is undefined (non-finite or reversed bounds, or fewer finite bootstrap draws than replicates) gives the verdict not_evaluated with the reason, never a negative verdict; predictions are checked to be finite probabilities at fit time and when read from the cache",
                           "the permutation-importance seed uses the model's fixed position in the plan's model list, not its position among the models run",
                           "the Markdown tables of results.md escape vertical bars (the gate headers read 'absolute difference')"],
                "reason": "response to the independent Codex audit Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md (findings 1 to 7), made after the Colab runs of 2026-12-09 had completed",
                "results_seen_before_revision": "the complete saved Colab results of 2026-12-09 (verdict, tables, results.md) and the audit; no change is motivated by, or can alter, a saved result: the saved Colab results are not re-run and remain valid",
                "unchanged": "decision rule, feature sets, models, hyper-parameters, C grid, pinned inner-CV folds, seeds, bootstrap settings, permutation settings, every gate tolerance and the gate scope"}],
 "scope": {
   "sample": "B", "cell": "D", "buffer_arcmin": 0, "label_version": "v3.2",
   "tasks": ["presence", "binary_class"], "primary_task": "presence", "descriptive_only_tasks": ["binary_class"],
   "partitions": ["train", "validation"], "fit_on": "train", "score_on": "validation",
   "cohort_rows": {"presence": {"train": 10302, "validation": 1809}, "binary_class": {"train": 2199, "validation": 436}},
   "positions": {"source": "Runs/2026-11-15_spatial_datasets_v1/outputs/{train,validation}_buffer_0arcmin.csv", "columns": ["pmw_glon_deg", "pmw_glat_deg"],
                 "block_function": "v2_gate.sky_blocks (copied), 0.5 x 0.5 degrees, computed on the validation rows"},
 },
 "groups": {g: list(c) for g, c in F.GROUPS.items()},
 "feature_sets": {n: {"kind": s["kind"], "columns": list(s["columns"])} for n, s in F.FEATURE_SETS.items()},
 "n_feature_sets": F.N_FEATURE_SETS,
 "feature_set_count_note": "the task brief says 26; its own enumeration (1 + 4 + 4 + 14 + 2) is 25; no set was invented",
 "det70_definition": "1.0 if f70_1kpc is observed (finite), else 0.0; built from the raw f70_1kpc column of each row",
 "models": {n: {k: v for k, v in s.items()} for n, s in M.MODELS.items()},
 "model_hyperparameters": {
   "lgbm_logloss_optimal": {**M.LGBM_BASE, **M.LGBM_SHALLOW, "objective": "binary", "device_type": "cpu", "deterministic": True,
                            "force_col_wise": True, "verbosity": -1, "n_jobs": "os cpu count of the runtime, recorded", "random_state": "seed"},
   "rf_logloss_optimal": {"n_estimators": M.RF_N_ESTIMATORS, **M.RF_LEAF15, "imputation": "train median (frozen fit_model)", "random_state": "seed"},
   "linear_l2_missing_ind": {"penalty": "l2", "solver": "lbfgs", "max_iter": 5000, "C_grid": "logspace(-3, 2, 11)", "C_selection": "5-fold group cross-validation on train rows (groups = component) with the folds pinned to the round-3 GroupKFold split (cv_folds), minimising log loss; ties by smaller C",
                             "C_policy": "NOT fixed: the procedure is fixed, C is re-selected for every feature set on the train rows only (the validation rows never select C), so the linear Delta measures the cost of removing features when C can readjust (revision 5 wording)",
                             "preprocessing": "inf to NaN, was-missing indicators, signed log1p of the positive columns, train median, train standardise"},
 },
 "cv_folds": {
   "revision": 4, "pinned": True, "n_splits": 5, "files": ["data/presence_train_cv_folds.csv", "data/binary_class_train_cv_folds.csv"],
   "columns": ["clump_id", "cv_fold"],
   "method": ("sklearn.model_selection.GroupKFold(n_splits=5).split(X, y, groups) exactly as tfc_linear.fit_linear calls it: X = the 14-column frame of the "
              "TRAIN rows in file order, y = int labels, groups = `component` read as str (as abl_pipeline.load_inputs reads it); fold f = the test set of "
              "the f-th split; computed once in the matched round-3 library environment"),
   "computed_in": {"scikit-learn": "1.3.0", "numpy": "1.26.3", "pandas": "2.1.4", "scipy": "1.11.4"},
   "lookup": "by clump_id; a train row without a fold is an error; no fallback to GroupKFold; row subsets (compatibility check) use the folds of their own rows",
   "fold_depends_on": "the groups only (not X, not y, not the row order)",
 },
 "seeds": list(M.SEEDS), "main_seed": M.MAIN_SEED,
 "hyperparameter_policy": {"tree_models": "lgbm_logloss_optimal and rf_logloss_optimal use the fixed round-3 settings for every feature set (not re-tuned)",
                           "linear_model": "linear_l2_missing_ind: the PROCEDURE is fixed (preprocessing, C grid, pinned folds, selection rule); C is re-selected for every feature set by 5-fold group cross-validation on train rows only; the validation rows never select C",
                           "consequence": "the linear Delta measures the cost of removing features when C can readjust; a fixed-C contrast is not part of this plan"},
 "metrics": {"log_loss": "clip [1e-15, 1-1e-15], primary", "average_precision": "scikit-learn", "roc_auc": "scikit-learn", "hard_label_rule": "p > 0.5 strict"},
 "reproduction_gate": {
   "statistic": "validation log loss of the full feature set, sample B",
   "reference_file": "Runs/2026-11-28_tabular_fair_comparison_v1/outputs/results_v3_2/aggregated_metrics.csv",
   "reference": reference,
   "tolerance_abs": {"lgbm_logloss_optimal": 1e-3, "linear_l2_missing_ind": 5e-4, "rf_logloss_optimal": 3e-3},
   "tolerance_abs_matched_environment": {"lgbm_logloss_optimal": 1e-6, "linear_l2_missing_ind": 1e-4, "rf_logloss_optimal": 1e-6},
   "matched_environment": {"linear_l2_missing_ind": {"scikit-learn": "1.3.0", "numpy": "1.26.3", "pandas": "2.1.4", "scipy": "1.11.4"},
                           "rf_logloss_optimal": {"scikit-learn": "1.3.0", "numpy": "1.26.3", "pandas": "2.1.4", "scipy": "1.11.4"},
                           "lgbm_logloss_optimal": {"lightgbm": "4.6.0"}},
   "determinism_check": "two identical full-set LightGBM fits (seed 42, both tasks) must give bit-identical probabilities",
   "reported_not_gated": ["selected full-set C of the linear model next to round 3's C", "largest per-clump probability difference from the saved round-3 prediction (seed 42), every model"],
   "hard_stop_models": list(M.DECISION_MODELS),
   "warn_only_models": ["rf_logloss_optimal"],
   "on_failure": "decision model (either task) or determinism check: stop the run with a clear message, no ablation result is produced; random forest: loud warning, every forest row of every table and of results.md is flagged 'not reproduced in this environment' (revision 3)",
 },
 "bootstrap": {
   "n_boot": 2000, "level": 0.95, "interval": "percentile 2.5 / 97.5 of the finite replicates",
   "schemes": {"block": {"role": "primary", "block_deg": 0.5, "grouping": "0.5 x 0.5 degree sky blocks of the validation clumps"},
               "component": {"role": "secondary", "grouping": "component ids (shared-entity components)"}},
   "pairing": "one weight matrix per (task, scheme), shared by all feature sets and models; Delta = set - full formed replicate by replicate",
   "base_seed": 20261209,
   "seed_formula": "base_seed + 1000 * task_index + 100 * scheme_index; task_index presence 0, binary_class 1; scheme_index block 0, component 1",
   "statistics": ["log_loss", "average_precision", "roc_auc"], "aggregations": ["seed42", "mean3"],
   "weight_generator": "numpy default_rng(seed).multinomial(K, uniform, n_boot), K = number of groups (copy of v2_lib.group_bootstrap_counts)",
   "interval_excludes_variability_of_training_set": True,
 },
 "permutation_importance": {
   "models": list(M.MODEL_NAMES), "fit": "full feature set, seed 42, train rows", "scored_on": "validation", "repeats": 20,
   "units": ["the four groups", "each of the 14 single features"],
   "permutation": "rows permuted jointly within a unit (one row permutation applied to all columns of the unit)",
   "seed": "numpy default_rng([20261209, task_index, model_index, unit_index]); model_index = the position of the model in `models` (the plan's full model list, fixed whether or not every model is run: omitting LightGBM does not shift the others; revision 5), unit_index in the order of the units (the four groups, then the 14 features in BASE_FEATURES order); one generator per unit, its 20 row permutations drawn in sequence",
   "statistic": "increase in validation log loss over the unpermuted model (mean and sd over repeats)",
   "descriptive_only": True,
 },
 "decision_rule": {
   "task": "presence", "partition": "validation", "metric": "log_loss", "statistic": "mean3 (equals seed42 for the two seed-invariant decision models; asserted at run time for every feature set and both tasks, as aggregate statistics AND per-clump probabilities across seeds (tolerance 1e-12; revision 5), outcome recorded in run_record.json and reported in results.md)",
   "models": list(M.DECISION_MODELS),
   "candidates": [f"drop_group_{g}" for g in F.GROUP_NAMES],
   "delta": "log loss of drop_group_<G> minus log loss of full (positive = removing the group hurts)",
   "primary_scheme": "block", "block_deg": 0.5, "level": 0.95, "secondary_scheme": "component (reported, not in the verdict)",
   "important": "the block-scheme interval lies above 0 (lo > 0) for BOTH models",
   "removal_improves": "the block-scheme interval lies below 0 (hi < 0) for BOTH models",
   "not_important": "every other outcome",
   "not_evaluated": "a decision model was not run, or its block interval is undefined (non-finite or reversed bounds, or fewer finite bootstrap draws than replicates; revision 5)",
   "descriptive_only": ["leave-one-feature-out", "group-only sets", "70 micron controls", "permutation importance", "random forest rows", "all binary_class results"],
 },
 "compute": {
   "device": "cpu only (never CUDA / GPU, whatever the Colab runtime offers)", "lightgbm_device_type": "cpu",
   "lightgbm_deterministic": True, "lightgbm_force_col_wise": True,
   "n_jobs": "usable CPU count of the runtime (affinity-aware), recorded in run_record.json; round 3 used 4",
   "reason": "round 3 found CUDA LightGBM not bit-reproducible (up to 0.124 in a probability across identical seed-42 fits)",
   "lightgbm_version_pin": "on Colab, if the installed LightGBM is not 4.6.0 the notebook installs lightgbm==4.6.0 before LightGBM is first imported in the session (restart the runtime if it was already imported) and records the version in use; if the install fails it continues with the installed version and the unmatched tolerance",
 },
}
out = RUN / "plan.json"
if out.exists():
    if "--force" not in sys.argv:
        sys.exit("plan.json exists; refusing to overwrite (pre-registered); a declared revision may be written with --force")
    print("overwriting plan.json (declared revision); previous sha256", hashlib.sha256(out.read_bytes()).hexdigest())
out.write_text(json.dumps(plan, indent=1, sort_keys=True, allow_nan=False) + "\n")
print(hashlib.sha256(out.read_bytes()).hexdigest(), plan["n_feature_sets"])
print(json.dumps(reference, indent=1))
