# Catalogue feature ablation, round-2 mean-class models (sample B): pre-registered plan

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-12-09.
Source chat/session: unknown (the parent session identifier was not given to the subagent).
Contributors and roles: Claude Sonnet subagent wrote this plan, `plan.json` and every other file in this directory. Supervisor: Claude Code primary assistant (claude-opus-5-5), who wrote the task brief (scope, models, feature sets, decision rule, the CPU-only and no-local-run rules). The design and most modules are reused from the finished sibling run `Runs/2026-12-09_catalogue_ablation_colab/` (same Claude Sonnet author line; copied, not edited).
Independence: NOT independent. Plan, code, tests and notebook come from one agent; the supervisor has not yet reviewed them.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this task may write only inside this directory); the supervisor should add the index entry.
Revision history: (1) 2026-12-09, Claude Sonnet subagent, first version, written before any ablation fit and before the input zip or the notebook existed; what had been looked at before it was written is listed in section 12. (2) 2026-12-10, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), revision made after both Colab runs of 2026-12-09 had completed, in response to the independent Codex audit of 2026-12-10 (`Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md`, section 13). The saved Colab results are not re-run and remain valid; no scientific setting changed.

## 1. Question and scope

Which groups of the 14 catalogue features carry the signal of the round-2 catalogue **mean-class** models, and does the 70 micron information act through its flux values or through the mere fact that a 70 micron flux exists (a detection flag)? The answer is an ablation of the feature set at the FIXED round-2 hyper-parameters. It is validation-only: models are fitted on the frozen round-2 train rows of sample B and scored on its frozen validation rows. No held-out file is read; the input zip contains train and validation rows only.

This is post-test, explanatory work. Round 2 was test-scored once on 1 December 2026 (`Models/ROUNDS.md` section 5b), so the round-2 mean-class test result is already known to the people who designed this plan. The ablation cannot change round 2 and adds no model to any comparison.

Fixed by the user and the supervisor:

- Cohort: sample B shared cohort (clumps eligible for both the catalogue loader and the image dataset), cell D, buffer 0. Mean class: 2,199 train / 436 validation clumps.
- Target: mean class, the mean YSO class of the clump (Class I = 1, Class II = 2), values in [1, 2]. Mean-class labels are identical under label versions v3.1 and v3.2 (`Models/ROUNDS.md` section 1); the round-2 inputs are used exactly as round 2 used them (label version v3.1 in the round-2 files), and `build_inputs.py` checks the mean-class labels of the two assemblies for identity on this cohort.
- Models: the round-2 LightGBM regressor and random-forest regressor at their frozen hyper-parameters, NOT re-tuned per feature set (section 2). No other model (no ridge, no linear model): only the round-2 models.
- 25 feature sets in 4 groups, the decision rule of section 9, seeds 42, 17, 103.

## 2. The round-2 mean-class models: how they were identified and what they are

- `Models/ROUNDS.md` section 2 (round 2): "the six catalogue models' frozen 21 November hyperparameters and seed 42, with no new tuning"; the 18 fits are 3 cohorts x 3 tasks x 2 model families. Section 2 (round 3): "Tasks: catalogue mean class was not fitted in round 3 ... the round-2 LightGBM and random forest are the reference models."
- `Models/registry.csv`, round 2, task `mean_class`, cohort `shared_B`: `r2_catalogue_shared_B_mean_class_lightgbm` (joblib SHA-256 `184153c9...5d7c`) and `r2_catalogue_shared_B_mean_class_random_forest` (SHA-256 `73accf16...ebf8`), files under `Models/round2_shared_clumps_2026-11-27/catalogue/`. They were saved by `Runs/2026-11-29_round2_save_v1` (refit with the frozen settings and seed 42 on round 2's inputs; against round 2's saved validation predictions the maximum absolute difference is 1.89e-09 for LightGBM and 6.66e-16 for the forest). This plan refits the models from the frozen settings on the same rows; it does not load the pickled files.
- Fitting code: the frozen week-9 `model.fit_model` (`Runs/2026-11-21_week9_maruccia/scripts/model.py`, SHA-256 `0ecb592471936ffcaa816d88e7520089f054cedff1fa44489ab679d07a3cfb4f`), `task='regression'`, `selection='all'`, `feature_set='base'`; round 2's driver is `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02_catalogue_fit.py`. The frozen function is vendored byte-identically and called unchanged.
- Frozen hyper-parameters (`Runs/2026-11-21_week9_maruccia/cell_D_sweep_v1/sweep.json`, receipt SHA-256 `af77ec4440186d3228c12a688957cf096588062bd0c62ef0ccac39e028bebaf5`, selected `regression_lightgbm` and `regression_random_forest`; re-stated in `outputs/pt10_inputs/frozen_configs.json` of the round-2 re-run):
  - `lgbm_regressor`: LightGBM regressor (squared-error objective), setting `shallow`: learning_rate 0.03, n_estimators 100, num_leaves 7, min_child_samples 50; all other parameters at the library defaults; the frozen z-score transform in front of it; missing values handled natively.
  - `rf_regressor`: scikit-learn random forest regressor, setting `leaf15`: n_estimators 100, min_samples_leaf 15; training-median imputation (the frozen pipeline) after the same z-score transform.
  - Selected in week 9 on the three-seed mean validation MSE; seed 42; round 2 used 4 jobs.
- Predictions are clipped to [1, 2], exactly as in round 2 (`np.clip(raw, 1.0, 2.0)`; none of the 436 round-2 validation predictions of either model was clipped).
- **CUDA.** The round-2 mean-class LightGBM WAS fitted on CUDA: `device: cuda` in the sidecar `Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/cat_preds/shared_B__mean_class__lightgbm.json` and in `frozen_configs.json`; the library was LightGBM 4.6.0 built from source with CUDA (`lib_lightgbm.so` SHA-256 `77f732793f3b723b64d461f4458e65207f58f628d0d41f04264ce7aff4abaad9`, RTX 3090; `outputs/env_catalogue.json`). The forest ran on the CPU. This run refits LightGBM on the CPU (section 10), so its reproduction of round 2 is approximate by construction; the gate tolerance for it is set from documented evidence in section 6, before anything runs.

## 3. Data and positions

Features and labels: the round-2 inputs `Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/pt10_inputs/catalogue_mean_class_{train,validation}.csv` (SHA-256 checked against `outputs/provenance.json` of that run), restricted to the sample B rows of `membership.csv` of the same folder (task `mean_class`), with the 14 `BASE_FEATURES`, `y` and `component`. The validation file holds the 437 catalogue-eligible clumps; the one that is not in sample B (clump 9049) is dropped, leaving 436. The round-2 input files carry only the 14 features, `y` and `component`: no mid-IR band, evolutionary flag or count column is present, and none is shipped.

Checks made by `build_inputs.py`: counts 2,199 / 436; the features equal, value for value, those of the round-3 v3.2 bundle for the binary-class task on the same rows (`Runs/2026-11-28_tabular_fair_comparison_v1/outputs/inputs_v3_2/`, each file verified against its manifest), and the binary label equals `y > 1.5` (the frozen loader's own rule); the mean-class labels of this cohort in the v3.1 assembly (`Runs/2026-11-21_model_ready_assembly_v2/outputs/y_{train,validation}_buffer_0arcmin.csv`) and in the v3.2 assembly (`Runs/2026-11-29_model_ready_assembly_v3/outputs/y_{train,validation}_buffer_0arcmin.csv`) are identical and equal `y`; the feature order equals the order recorded in the round-2 sidecar. Train mean of `y`: 1.4515916325602547 (round-2 loader metadata).

Positions: the inputs have none. Galactic longitude and latitude (`pmw_glon_deg`, `pmw_glat_deg`, the 250 micron PMW position that image probe v2 uses for its 0.5 degree sky blocks) are read from `Runs/2026-11-15_spatial_datasets_v1/outputs/{train,validation}_buffer_0arcmin.csv` (train and validation files only, each checked to contain only its own `spatial_section` and its SHA-256 against the hash recorded in round 2's `outputs/verification/input_hashes.json`). Every sample B clump must get a position and its `component` must equal the file's `shared_entity_component_id`; the build fails otherwise.

## 4. Feature sets (25)

The 14 `BASE_FEATURES` are partitioned into four groups (asserted to partition them exactly); the sets and the code are those of the sibling run, copied byte-identically:

| group | features |
|---|---|
| G1_sed_bulk | mass, temp, surf_dens |
| G2_luminosity (touches mid-IR bands) | l_bol, t_bol, lratio, l_bol_over_mass |
| G3_70um | f70_1kpc, color_70_250 |
| G4_cold_dust | f160_1kpc, f250_1kpc, f350_1kpc, f500_1kpc, color_250_350 |

Sets: `full` (1); leave-one-group-out `drop_group_<G>` (4); group-only `only_group_<G>` (4); leave-one-feature-out `drop_feat_<f>` (14); 70 micron controls `det70_only` (one 0/1 column `det70` = "`f70_1kpc` is not missing") and `full_minus_G3_plus_det70` (G3 values replaced by that single column) (2). Total 25. Every column list is checked with the harness's forbidden-feature assertion (mid-IR bands f21 / f22 / f24, `evol_flag`, `_tot` variants). LightGBM sees missing values natively; the forest uses the training median, exactly as in round 2, for whatever columns a set contains.

## 5. Metrics and the constant baseline

- Primary: RMSE of the clipped predictions on the validation rows, `sqrt(mean((p - y)^2))`.
- Secondary: MAE; and R^2 against the constant baseline, `1 - SSE(model) / SSE(constant)`, where the constant predicts the TRAIN mean of `y` (1.4515916325602547) for every validation clump (R^2 may be negative).
- The constant baseline on the 436 validation clumps is reported in every output: RMSE 0.451832, MAE 0.426661 (the round-2 values for the constant, `Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/results_metrics.csv`).
- Seeds 42, 17, 103: the point metrics and the bootstrap statistic are reported for seed 42 and for the 3-seed mean (the mean of the per-seed values). The reproduction gate uses seed 42 (round 2 used seed 42 only). LightGBM with these parameters has no bagging or feature sub-sampling, so on the deterministic CPU path its three seeds are expected to give one model; the run measures this and stops if it is false (section 6).

## 6. Reproduction gate (before any ablation result is used)

The `full` set, seed 42, must reproduce the round-2 validation RMSE of sample B (436 clumps) for BOTH decision models. Both models are decision models (section 9), so a failure of either stops the run: nothing else is computed.

Reference values (RMSE of the saved round-2 predictions, column `predicted`, against `y`; file `Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/cat_preds/shared_B__mean_class__{lightgbm,random_forest}.csv`; the same numbers are in `outputs/results_metrics.csv`, rows `B / mean_class / headline_shared_train`, `cat_lgbm` and `cat_rf`, and the save-run refit reproduces them):

| model | round-2 validation RMSE | round-2 validation MAE |
|---|---|---|
| `lgbm_regressor` | 0.418622 (0.4186219009061971) | 0.380135 |
| `rf_regressor` | 0.420897 (0.42089696598713516) | 0.378367 |

Tolerances (absolute difference in validation RMSE, seed 42): `lgbm_regressor` 3e-3 in every environment; `rf_regressor` 1e-6 when the library versions equal round 2's (scikit-learn 1.3.0, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4) and 4e-3 otherwise. Reported but not gated: the 3-seed mean RMSE, MAE, the largest and the mean absolute difference of a prediction from the saved round-2 prediction, and their correlation.

Justification, written before anything runs.

- **Forest, matched environment (1e-6).** The round-2 forest reproduces to 6.7e-16 in a prediction in the same environment (save-run), so 1e-6 in RMSE is lenient and still tight.
- **Forest, another environment (4e-3).** A different scikit-learn may build different trees. The natural scale is then the seed-to-seed variation of the same forest: validation RMSE at seeds 42, 17, 103 on the week-9 cohort is 0.420986, 0.418177, 0.418649 (`cell_D_sweep_v1/regression_random_forest_leaf15_{42,17,103}.csv`, range 2.8e-3, sd 1.5e-3). 4e-3 is 1.4 times the range.
- **LightGBM (3e-3, every environment).** The reference was fitted on CUDA and a deterministic CPU refit does not reproduce a CUDA fit bit for bit, so the tolerance does not depend on the library version. Evidence on file, all train / validation:
  1. The closest analogue is the binary-class `shallow` LightGBM on the SAME 2,199 / 436 sample B rows and labels, fitted on CUDA in round 2 (`cat_preds/shared_B__binary_class__lightgbm.csv`) and on the deterministic CPU path in round 3 (`Runs/2026-11-28_tabular_fair_comparison_v1/outputs/preds_v3_2/B__binary_class__full__p1-none__lgbm_frozen__native__s42.csv`): validation log loss 0.559001 versus 0.561531 (difference 2.53e-3); the RMSE of the predicted probability against the 0/1 label (square root of the Brier score, the squared-error counterpart of the RMSE used here) 0.43237 versus 0.43372 (difference 1.35e-3); largest absolute difference of a probability 0.0625, mean 0.0108, correlation 0.9949.
  2. Round 3's own CPU-versus-CUDA check (`Runs/2026-11-28_tabular_fair_comparison_v1/tests_gpu/test_lightgbm_fits.py`, presence task on the week-9 cohort; the 8 tests passed, `outputs/tests_gpu.log`) accepts a deterministic CPU fit of the `shallow` setting within 5e-3 in validation log loss of the saved week-9 (CUDA) fit.
  3. The round-2 save-run environment check (`Runs/2026-11-29_round2_save_v1/env/check_env_output.json`): on synthetic data a deterministic CPU fit differs from a CUDA fit by up to 0.0199 in a probability, while two CUDA fits differ by 1.2e-9; for this very regressor two CUDA fits differ by at most 2.2e-9 (`cat_determinism.json`) and its three seeds give RMSEs that agree to 6.2e-11 (week-9 sweep). The CPU/CUDA gap is therefore systematic, and the reference value carries no noise of its own.
  4. No CPU fit of the mean-class regressor is on record, so 3e-3 is an extrapolation from (1): 2.2 times the analogous RMSE gap of 1.35e-3, and 9% of the 0.0332 by which the round-2 LightGBM beats the constant (0.451832 - 0.418622). The gate is a bug detector (wrong rows, target, columns, clipping), not a bit-level reproduction.
  5. If the CPU regressor differs from the CUDA one by more than 3e-3 in RMSE the gate stops the run. The gate runs on the full set first; no ablation fit, bootstrap or permutation has been computed at that point, so a later revision of this one tolerance, declared in this file with the measured difference, could not be informed by any ablation result.
- **Determinism.** Two identical full-set LightGBM fits (seed 42) on the Colab runtime must be bit-identical (also compared against a 4-thread fit, recorded); a difference stops the run. The seed check of the 25 sets (LightGBM seeds 42, 17, 103 give the same predictions) is measured and stops the run if it fails, because a seed-dependent CPU LightGBM would contradict round 2 (its three seeds agree to 6e-11); for the forest the seeds differ by design and the check is only recorded.

## 7. Uncertainty

Paired bootstrap of the difference (feature set minus `full`, same rows, same model, same weights), 2,000 replicates, fixed seeds recorded in `plan.json`, two schemes with one weight matrix per scheme shared by every model and feature set:

1. **0.5 degree sky blocks** (primary): the blocks of image probe v2 (`sky_blocks`, 0.5 x 0.5 degrees on the validation clumps' positions), resampled whole.
2. **`component` clusters** (secondary).

Statistics per replicate: RMSE = `sqrt(sum(w_i e_i^2) / sum(w_i))` with `w_i` the draw count of the clump's group and `e_i` its clipped prediction error; likewise MAE and R^2 against the constant. For the 3-seed-mean statistic the per-replicate value is the mean of the three per-seed values. The difference is formed replicate by replicate; intervals are the 2.5 and 97.5 percentiles. The intervals reflect the finite validation sample only; they do not include the variability of the training set. **With 436 validation clumps in 44 sky blocks (and 428 components), wide intervals are expected** (the notebook prints and records the two counts; the 44 was computed from the positions before this plan was written, it involves no model); many differences will not exclude zero, and "not_important" below then means "not detected", not "shown to be unimportant".

## 8. Permutation importance (descriptive)

For each of the two `full` models (seed 42) on the validation rows: each group and each single feature is permuted (rows permuted jointly within a group, one row permutation for all columns of the group), 20 repeats, fixed seed `numpy default_rng([20261209, 0, model_index, unit_index])`, where `model_index` is the model's position in the plan's full model list (`plan.json`, `permutation_importance.models`: `lgbm_regressor`, `rf_regressor`), so that omitting a model does not change the draws of the other (revision 2; the first implementation numbered the models present in the run); the statistic is the increase in validation RMSE.

## 9. Pre-registered decision rule

Computed on the validation rows, with the `lgbm_regressor` and `rf_regressor` models, using the 3-seed-mean RMSE statistic:

- For group G let Delta(G) = RMSE of `drop_group_G` minus RMSE of `full` (positive: removing G hurts), and let its 0.5 degree **sky-block** paired-bootstrap 95% interval be [lo, hi].
- G is called **important** only if the interval lies entirely above 0 (lo > 0) for BOTH models.
- If instead the interval lies entirely below 0 (hi < 0) for BOTH models, removing G improves both; G is **removal_improves**.
- Every other outcome (an interval containing 0 for either model, or opposite signs) is **not_important**.
- The component-cluster interval is reported next to it as a secondary scheme; it does not enter the verdict.
- If a decision model was not run (for example LightGBM is not installed) the verdict is **not_evaluated**. Revision 2: the same holds, with the reason stated, if the block interval of a decision model is undefined (non-finite or reversed bounds, or fewer finite bootstrap draws than replicates); an undefined interval is never read as "not important".

Descriptive only, no verdict: leave-one-feature-out, group-only sets, the 70 micron controls, permutation importance, and all secondary metrics (MAE, R^2).

## 10. Compute

CPU only, on any Colab runtime (a GPU runtime may be selected; it is not used). LightGBM runs with deterministic CPU parameters (`device_type='cpu'`, `deterministic=True`, `force_col_wise=True`, fixed `n_jobs`), never CUDA / GPU, because round 3 found CUDA LightGBM not bit-reproducible (up to 0.124 in a probability across identical fits). `n_jobs` is set from the CPU count of the runtime and recorded; with `deterministic=True` the thread count does not change the result, which the run checks on the full set. LightGBM version: on Colab, if the installed LightGBM is not 4.6.0 (the version of the round-2 library), the notebook installs `lightgbm==4.6.0` with pip before LightGBM is first imported in the session (if it was already imported it tells the user to restart the runtime) and records the version in use; if the install fails it continues with the installed version and says so (the LightGBM tolerance does not depend on the version).

Nothing is run locally: the notebook is first executed on Colab. Locally only unit tests on synthetic data, static checks, the build of the input zip and the single full-set random-forest refit that proves the forest's reproduction of round 2 were run.

## 11. Outputs

Tables (CSV): per-seed and aggregated point metrics, constant baseline, paired differences with both bootstrap schemes, permutation importance, the gate comparison, the decision table, fit metadata, the seed check, the validation predictions; `results.md` with the verdict per group; plots; `run_record.json` (environment, hashes of the input zip receipt and of `plan.json`, timings); all zipped for download (`catalogue_mean_class_ablation_outputs.zip`). Revision 2: the notebook writes to its own directory `/content/work/catalogue_mean_class_ablation_outputs`, created empty for every execution, and the archive packs only files written by the run; the verdict file is `verdict_mean_class.csv` (`SMOKE_verdict_mean_class.csv` for a smoke run) with the columns `run_mode` and `n_boot`.

## 12. Pre-registration protocol and what had been looked at

`plan.json` carries this plan in machine-readable form together with the SHA-256 of this file. `build_inputs.py` refuses to build if the two disagree and ships `plan.json` in the input zip; it also checks `plan.json` against the code's constants (feature sets, groups, models, seeds, hyper-parameters, gate tolerances, bootstrap and permutation settings) and against the numbers quoted in this file, and refuses to build on any disagreement. The notebook pins the expected SHA-256 of `receipt.json` and `plan.json`, refuses a zip whose hashes differ, verifies `plan.json` against `receipt.json`, and records its SHA-256 in the outputs. It purges stale `abl_*`, `tfc_*`, `maruccia_model_frozen` and `_abl_frozen_model` modules before importing the code from the extracted zip and asserts that each was imported from there. A later change to this file or to `plan.json` changes the hashes and must be declared as a dated revision at the top.

Written before any ablation fit, bootstrap or permutation; no feature set other than `full` has been fitted on any data by this plan's code, and no ablation quantity has been computed. What the author had looked at before writing it, none of which is an ablation result:

- the number of 0.5 degree sky blocks (44) and of components (428) among the 436 validation clumps, from the positions only;
- the saved round-2 validation predictions of the two mean-class models and their RMSE and MAE (the gate references), the constant baseline, and the round-2 re-run's published validation tables (`Runs/2026-11-27_catalogue_rerun_shared_v1/README.md`), which include the round-2 mean-class scores of the six models and of the exploratory combinations;
- the round-2 versus round-3 binary-class validation predictions (CUDA versus CPU, evidence 1 of section 6), the week-9 sweep's validation predictions of the two regressors at three seeds (RF seed spread), and the save-run and re-run determinism records;
- the in-sample gain and split importances of the full LightGBM regressor and the mean-decrease-impurity importances of the full forest stored in the week-9 sweep receipt (`cell_D_sweep_v1/sweep.json`): for the LightGBM the surface density, `f70_1kpc`, `t_bol` and the 70-250 micron colour carry the largest gain, for the forest the surface density, `t_bol` and the 250-350 micron colour the largest impurity decrease; this describes the fitted full models, not an ablation;
- the round-2 mean-class test RMSE as quoted in `Models/ROUNDS.md` section 2 (0.452 for LightGBM, 0.457 to 0.459 for the forest, 0.463 to 0.464 for the constant). The test results file itself and every test-partition file were not opened.
- directory listings of the assembly output folders (`Runs/2026-11-21_model_ready_assembly_v2/outputs`, and possibly v3) showed the NAMES of held-out files that sit next to the train and validation files; no held-out file was opened, read or copied, and the build only names `y_{train,validation}_buffer_0arcmin.csv` and the spatial train and validation files.

## 13. Revision 2 (2026-12-10): response to the independent Codex audit of the code and reports

**Timing and disclosure.** Made after both Colab runs of 2026-12-09 (this one and the presence / binary-class run) had completed and their results had been seen, in response to the independent Codex code audit `Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md` (7 findings). **No scientific setting changed** (decision rule, feature sets, models, hyper-parameters, seeds, bootstrap and permutation settings, gate tolerances as in revision 1). **The saved Colab results are not re-run and remain valid**; the saved outputs are untouched, and `outputs/colab_run_2026-12-09/CORRECTION_2026-12-10.md` records which findings applied to the saved run (none changed a number or the verdict). The input zip, `receipt.json`, `plan.json` and the notebook have new hashes because the code and this file changed; the data files and the reference files inside the zip are byte-identical to those of revision 1.

**Changes, by audit finding.**

1. *Output-directory collision.* The notebook writes to `/content/work/catalogue_mean_class_ablation_outputs` (the presence notebook to `catalogue_ablation_outputs`), created empty for every execution; a non-empty directory left by an earlier execution is renamed `<name>.previous_<stamp>` and is neither packed nor deleted. The archive packs only files written by this run; a file older than the run start refuses the archive. Both notebooks previously wrote to `/content/work/outputs`, so running one after the other in the same Colab runtime could pack the other's files; the saved archives of both runs were checked and hold only their own files.
2. *Wording on hyper-parameters: not applicable.* Both models are tree ensembles (LightGBM and random forest) at the frozen round-2 settings, re-tuned for no feature set. This run has no linear model and no inner selection of a regularisation constant, so the statements of this plan and of the saved report that the hyper-parameters are fixed are accurate. (The sibling presence run has a linear model whose C is re-selected per feature set; its wording was corrected in its revision 5.)
3. *Smoke runs.* A smoke run writes `SMOKE_verdict_mean_class.csv`, never `verdict_mean_class.csv`; both carry the columns `run_mode` (`production` or `smoke`) and `n_boot`.
4. *Seed check: not applicable.* `seed_statistics_check` already required the per-clump prediction vectors of the seeds, as well as the aggregate statistics, to coincide (tolerance 1e-12) for `coincide`; a test now pins this.
5. *Undefined interval.* A decision model whose block interval has non-finite or reversed bounds, or fewer finite draws than replicates, gives `not_evaluated` with the reason, never `not_important` (the audit reproduced the defect: NaN bounds compared False with both signs and fell into `not_important`). Predictions are also checked to be finite numbers in [1, 2] when a fit is made and when it is read back from the cache. In the saved run every interval is defined (2000 of 2000 finite draws).
6. *Permutation seeds.* The model index is the model's position in the plan's full model list.
7. *Markdown headers.* The gate table headers read "absolute difference" and "max absolute prediction difference"; table cells are escaped, and the notebook prints a warning if a generated table has unequal cell counts.

**Unchanged.** Every tolerance, the gate scope, the decision rule, the feature sets, models, hyper-parameters, seeds, bootstrap and permutation settings, the data.
