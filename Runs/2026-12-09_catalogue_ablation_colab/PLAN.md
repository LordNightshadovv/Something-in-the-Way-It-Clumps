# Catalogue feature ablation (sample B, v3.2 labels): pre-registered plan

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-12-09.
Source chat/session: unknown (the parent session identifier was not given to the subagent).
Contributors and roles: Claude Sonnet subagent wrote this plan, `plan.json` and every other file in this directory. Supervisor: Claude Code primary assistant (claude-opus-5-5), who wrote the task brief and relayed the user's later scope change (single train-to-validation evaluation, new decision rule, CPU only). The user fixed the scope: sample B, cell D, buffer 0, label version v3.2, the models, the feature sets and the decision rule below.
Independence: NOT independent. Plan, code, tests and notebook come from one agent; the supervisor has not yet reviewed them.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this task may write only inside this directory); the supervisor should add the index entry.
Revision history: (1) 2026-12-09, Claude Sonnet subagent, first version, written before any fit on the real data (see "Pre-registration protocol"). (2) 2026-12-09, Claude Sonnet subagent, revision made after the first real fit (the full-set linear model on presence, run to time it) and before any ablation result: that fit gave validation log loss 0.490380 against the round-3 0.490365 in the same library environment, and the difference was traced to the BLAS thread count (log loss minus round 3: 1.5e-5 with the default 10 threads on this Mac, 9.7e-6 with 1 thread, exactly 0.0 with 2 threads, 1.3e-5 with 4 threads; probabilities up to 5.6e-4 apart). Changes: the matched-environment gate tolerance of the linear model is 1e-4 instead of 1e-6 (forest and LightGBM keep 1e-6), and the linear model's fit and prediction run with the BLAS / OpenMP thread pools pinned to 2 threads (section 8). Decision rule, feature sets, bootstrap and every other setting are unchanged. (3) 2026-12-09, Claude Sonnet subagent, revision made on the supervisor's relayed request after an independent verifier (identity and tool not stated to this subagent) had checked the run's data, feature sets, reproduction, bootstrap, `decide()` and leakage. Changes: (a) the reproduction gate hard-stops only for the decision models (`lgbm_logloss_optimal`, `linear_l2_missing_ind`, both tasks); a random-forest gate failure becomes a loud warning and the forest's rows are flagged "not reproduced in this environment" in every table and in `results.md`; the tolerances are unchanged; reason: environment robustness (the forest is descriptive only, and its reproduction depends on library details that differ between Colab runtimes), independent of any ablation result; (b) on Colab the notebook installs `lightgbm==4.6.0` before LightGBM is first imported when another version is installed, so that the matched-environment tolerance of LightGBM can apply; (c) the run-time check that the seed-42 and 3-seed-mean statistics coincide for the two decision models, which this plan already promised, is implemented and its measured outcome is reported; (d) the notebook pins the expected SHA-256 of `receipt.json` and `plan.json`, purges stale modules before importing the code and asserts where they were imported from, and `build_inputs.py` checks `plan.json` against the code's constants and against the numbers quoted in this file; (e) the CPU determinism check covers both tasks (it was written for presence only). Disclosure: before this revision the Mac local check (no LightGBM installed) had already produced complete linear and random-forest ablation, bootstrap and permutation results (200 fits, 2,000 replicates), and this subagent had seen their leave-one-group-out numbers and reported them to the supervisor; LightGBM results have never been computed. The forest passed the gate on the Mac (matching library versions), so change (a) was not motivated by any observed result. The decision rule, feature sets, models, seeds, bootstrap and permutation settings and the gate tolerances are unchanged.

## 1. Question and scope

Which groups of the 14 catalogue features carry the signal of the round-3 catalogue models, and does the 70 micron information act through its flux values or through the mere fact that a 70 micron flux exists (a detection flag)? The answer is an ablation of the feature set at FIXED round-3 hyper-parameters. It is validation-only: models are fitted on the frozen round-3 train rows and scored on the frozen round-3 validation rows. No held-out file is read; the input zip contains train and validation rows only.

Fixed by the user and supervisor:

- Cohort: sample B shared cohort (clumps eligible for both the catalogue loader and the image dataset), cell D, buffer 0, label version v3.2. Presence: 10,302 train / 1,809 validation clumps. Binary class: 2,199 / 436.
- Tasks: presence (primary), binary class (descriptive). Not mean class.
- Models, hyper-parameters fixed at the round-3 values and NOT re-tuned per feature set: `lgbm_logloss_optimal` (setting `shallow`), `linear_l2_missing_ind` (L2 logistic regression, missingness indicators, C chosen by 5-fold group cross-validation on the train rows of each fit, groups = `component`), `rf_logloss_optimal` (setting `leaf15`). Binary class uses the same settings (`shallow`, `leaf15`), as in round 3. Seeds 42, 17, 103 for the seeded models; seed 42 and the 3-seed mean are reported. LightGBM and the linear model are seed-invariant in practice (no bagging, no randomness): the plan keeps all three seeds for LightGBM and verifies that its seeds coincide.
- Metrics: the harness definitions. Log loss with probabilities clipped to [1e-15, 1 - 1e-15] (primary), average precision and ROC AUC (scikit-learn), strict `p > 0.5` for hard labels (accuracy, macro F1, reported in the point-metric tables only).

## 2. Data and positions

Features and labels: the round-3 bundle `Runs/2026-11-28_tabular_fair_comparison_v1/outputs/inputs_v3_2/` (each file verified against `bundle_manifest.json`), restricted to the sample B rows of `membership.csv`, with the 14 `BASE_FEATURES`, `y` and `component`. The bundle's four evolutionary-statistics count columns (`N_*`) are not predictors and are not shipped.

Positions: the bundle has none. Galactic longitude and latitude (`pmw_glon_deg`, `pmw_glat_deg`, the 250 micron PMW position that `aggregate_v2.py` of image probe v2 uses for its `group_meta`) are read from `Runs/2026-11-15_spatial_datasets_v1/outputs/{train,validation}_buffer_0arcmin.csv` (train and validation files only, each checked to contain only its own `spatial_section` and its SHA-256 against the hash recorded in the bundle manifest). Every sample B clump must get a position; the build fails otherwise.

## 3. Feature sets (25)

The 14 `BASE_FEATURES` are partitioned into four groups (asserted to partition them exactly):

| group | features |
|---|---|
| G1_sed_bulk | mass, temp, surf_dens |
| G2_luminosity (touches mid-IR bands) | l_bol, t_bol, lratio, l_bol_over_mass |
| G3_70um | f70_1kpc, color_70_250 |
| G4_cold_dust | f160_1kpc, f250_1kpc, f350_1kpc, f500_1kpc, color_250_350 |

Sets: `full` (1); leave-one-group-out `drop_group_<G>` (4); group-only `only_group_<G>` (4); leave-one-feature-out `drop_feat_<f>` (14); 70 micron controls `det70_only` (one 0/1 column `det70` = "`f70_1kpc` is not missing") and `full_minus_G3_plus_det70` (G3 values replaced by that single column) (2). Total **25** (the task brief names 26; its own enumeration adds up to 25 and no set was invented to reach 26). Every column list is checked with the harness's forbidden-feature assertion (mid-IR bands f21 / f22 / f24, `evol_flag`, `_tot` variants). For the linear model the missingness indicators follow the harness rule for whatever columns a set contains.

## 4. Reproduction gate (before any ablation result is used)

The `full` set must reproduce the round-3 validation log loss of sample B (`results_v3_2/aggregated_metrics.csv`, `p1_mode` none): presence lgbm 0.488955, linear 0.490365, rf 3-seed mean 0.490329; binary class lgbm 0.561531, linear 0.562823, rf 3-seed mean 0.565642. Tolerance on the absolute difference in log loss: lgbm 1e-3, linear 5e-4, rf 3e-3 (round 3 saw seed-to-seed standard deviations of about 1.1e-3 for the presence forest and 2.0e-3 for the binary-class forest; the linear model with and without indicators differ by 1.9e-3, so 5e-4 still catches a missing-indicator bug; LightGBM is deterministic). When the library versions match round 3 exactly (scikit-learn 1.3.0, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4 for the forest and the linear model; LightGBM 4.6.0 for LightGBM) the tolerance is 1e-6 for the forest and LightGBM and 1e-4 for the linear model (its lbfgs fit with weak regularisation moves by about 1e-5 in log loss with the BLAS thread count; revision 2). The gate also requires two identical full-set LightGBM fits (seed 42, both tasks) to be bit-identical (CPU determinism). Scope of the stop (revision 3): a failure for a decision model (`lgbm_logloss_optimal` or `linear_l2_missing_ind`, either task) or of the determinism check stops the run with a message, and no ablation result is produced. A failure for the random-forest model does not stop the run: it is a loud warning, and every forest row of every table, figure and of `results.md` is flagged "not reproduced in this environment" (the forest is descriptive only and no verdict uses it). The tolerances are unchanged.

## 5. Uncertainty

Paired bootstrap of the difference (feature set minus `full`, same rows, same model), 2,000 replicates, fixed seeds recorded in `plan.json`, two schemes with one weight matrix per (task, scheme) shared by every model and feature set:

1. **0.5 degree sky blocks** (primary): the blocks of `aggregate_v2.py` (`sky_blocks`, 0.5 x 0.5 degrees on the validation clumps' positions), resampled whole.
2. **`component` clusters** (secondary).

The statistics are the 3-seed-mean metric (and the seed-42 metric): log loss, average precision and ROC AUC; intervals are 2.5 / 97.5 percentiles. The intervals reflect the finite validation sample only; they do not include the variability of the training set.

## 6. Permutation importance (descriptive)

For each of the three `full` models (seed 42) on the validation rows: each group and each single feature is permuted (rows permuted jointly within a group; the same row permutation for all columns of the group), 20 repeats, fixed seed; the statistic is the increase in validation log loss.

## 7. Pre-registered decision rule

Computed on presence, validation, with the `lgbm_logloss_optimal` and `linear_l2_missing_ind` models, using the 3-seed-mean statistic (identical to the seed-42 statistic for these two models; the run asserts this before the bootstrap for every feature set and both tasks, records the measured differences in `run_record.json` and reports them in `results.md`; if the assertion failed the run would stop, because a seed-dependent LightGBM would contradict round 3; the 3-seed mean is the statistic in any case):

- For group G let Delta(G) = log loss of `drop_group_G` minus log loss of `full` (positive: removing G hurts), and let its 0.5 degree **sky-block** paired-bootstrap 95% interval be [lo, hi].
- G is called **important** only if the interval excludes 0 for BOTH models. "Excludes 0" is operationalised as the interval lying above 0 (lo > 0) for both models, i.e. removing G significantly worsens both models.
- If instead the interval lies entirely below 0 (hi < 0) for both models, removing G significantly improves both; G is reported as **removal_improves** (not important).
- Every other outcome (an interval containing 0 for either model, or opposite signs) is **not_important**.
- The component-cluster interval is reported next to it as a secondary scheme; it does not enter the verdict.
- If a decision model was not run (for example LightGBM is not installed) the verdict is **not_evaluated**.

The single-feature leave-one-out, the group-only sets, the 70 micron controls, the permutation importance, the random-forest rows and every binary-class result are **descriptive only**: no verdict is derived from them.

## 8. Compute

CPU only, on any Colab runtime (a GPU runtime may be selected; it is not used). LightGBM runs with the round-3 deterministic CPU parameters (`device_type='cpu'`, `deterministic=True`, `force_col_wise=True`, fixed `n_jobs`), never CUDA / GPU, because round 3 found CUDA LightGBM not bit-reproducible (up to 0.124 in a probability across identical fits). `n_jobs` is set from the CPU count of the runtime and recorded (round 3 used 4; with `deterministic=True` the thread count does not change the result, which the run checks on the full set). The notebook prints the CPU count and library versions and records them. The linear model is the one place where the thread count matters numerically (BLAS in its lbfgs fit, about 1e-5 in log loss), so its fit and prediction run with the BLAS / OpenMP thread pools pinned to 2 threads (the setting that reproduces the saved round-3 linear predictions exactly on the Mac); this is separate from `n_jobs`, which does not apply to it. LightGBM version (revision 3): on Colab, if the installed LightGBM is not 4.6.0 (the round-3 version), the notebook installs `lightgbm==4.6.0` with pip before LightGBM is first imported in the session (if it was already imported it tells the user to restart the runtime) and records the version in use, so that the matched-environment tolerance of LightGBM can apply; if the install fails it continues with the installed version and the unmatched tolerance, saying so.

## 9. Outputs

Tables (CSV): per-fit and aggregated point metrics, paired differences with both bootstrap schemes, permutation importance, the gate comparison, the decision table; `results.md` with the verdict per group; plots; `run_record.json` (environment, hashes of the input zip receipt and of `plan.json`, timings); all zipped for download.

## 10. Pre-registration protocol

`plan.json` carries this plan in machine-readable form together with the SHA-256 of this file. `build_inputs.py` refuses to build if the two disagree and ships `plan.json` in the input zip; the notebook verifies the SHA-256 of `plan.json` against `receipt.json` and records it in the outputs. This plan and `plan.json` were written before any model was fitted on the real data; a later change to either would change the hashes and must be declared as a revision (revision 2: BLAS pin and linear tolerance; revision 3: gate scope, LightGBM pin, hash pins; see the header). The notebook pins the expected SHA-256 of `receipt.json` and `plan.json` and refuses to run on a zip whose hashes differ. It purges stale `abl_*`, `tfc_*`, `maruccia_model_frozen` and `_abl_frozen_model` modules before importing the code from the extracted zip and asserts that each was imported from there. `build_inputs.py` also checks `plan.json` against the code's constants (feature sets, groups, models, seeds, hyper-parameters, bootstrap and permutation settings) and against the numbers quoted in this file, and refuses to build on any disagreement.
