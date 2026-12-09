# Catalogue feature ablation (sample B, v3.2 labels): README

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-12-09.
Source chat/session: unknown (the parent session identifier was not given to the subagent).
Contributors and roles: Claude Sonnet subagent wrote this README and every other file in this directory (plan, code, tests, notebook, input builder). Supervisor: Claude Code primary assistant (claude-opus-5-5), who wrote the task brief and relayed the user's later scope change (single train-to-validation evaluation, new decision rule, CPU only). The user fixed the scope (sample B, cell D, buffer 0, label version v3.2, the models, the feature sets, the decision rule).
Independence: NOT independent. Plan, code, tests and notebook come from one agent; the supervisor has not yet reviewed them.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this task may write only inside this directory); the supervisor should add the index entry.
Revision history: (1) 2026-12-09, Claude Sonnet subagent, first version. (2) 2026-12-09, Claude Sonnet subagent, revision on the supervisor's relayed request after an independent verification: plan revision 3 (gate scope, LightGBM pin, hash pins, seed-statistics assertion), stale-module purge, plan-consistency checks in `build_inputs.py`, README figure list, status of the evidence and environment effects.

## What this is

A validation-only ablation of the 14 catalogue (tabular) features behind the round-3 catalogue models, as a Colab notebook that runs on a CPU runtime. Cohort: sample B (the shared cohort), cell D, buffer 0, label version v3.2. Every model is fitted on the frozen round-3 **train** rows and scored on the frozen **validation** rows; nothing else is evaluated. No held-out partition file is read, copied, listed or loaded anywhere in this directory.

- Tasks: presence (primary; decision rule) and binary class (descriptive). Not mean class.
- Models, at the fixed round-3 hyper-parameters (no re-tuning per feature set): `lgbm_logloss_optimal` (`shallow`), `linear_l2_missing_ind`, `rf_logloss_optimal` (`leaf15`). Seeds 42, 17, 103; seed 42 and the 3-seed mean are reported.
- 25 feature sets: `full`; leave-one-group-out (4); group-only (4); leave-one-feature-out (14); the 70 micron controls `det70_only` and `full_minus_G3_plus_det70`.
- Grouped permutation importance (validation, 20 repeats), and a paired bootstrap of the difference (set minus `full`, same rows, same model; 2,000 replicates; 0.5 degree sky blocks primary, `component` clusters secondary) for log loss, average precision and ROC AUC.
- **Pre-registered verdict** (`PLAN.md`, section 7; `plan.json`): a group is *important* only if the 0.5 degree sky-block paired-bootstrap 95% interval of the presence validation Delta log loss (leave-that-group-out minus full) lies above 0 for BOTH `lgbm_logloss_optimal` and `linear_l2_missing_ind`. Everything else is descriptive.

## How to run it in Colab

1. Open `Catalogue_Ablation.ipynb` in Colab (any runtime; a GPU, if selected, is **not** used: LightGBM runs with the round-3 deterministic CPU parameters because round 3 found CUDA LightGBM not bit-reproducible).
2. Get `catalogue_ablation_inputs.zip` (this directory) to Colab: either run the upload cell and pick the file (default, `ZIP_SOURCE = "upload"`), or put it in Google Drive and set `ZIP_SOURCE = "drive"` and `DRIVE_ZIP_PATH`. Set `KEEP_CACHE_ON_DRIVE = True` to keep the per-fit cache on Drive so that a disconnected session can resume.
3. Runtime > Run all. The only install is `lightgbm==4.6.0` (the round-3 version), done before LightGBM is first imported and only if another version (or none) is present; if LightGBM was already imported in the session the notebook tells you to restart the runtime, and if the install fails it continues with the installed version and the unmatched tolerance and says so. It prints the library versions and the CPU count, and sets `n_jobs` from the CPU count.
4. It refuses to run, with a clear message, (a) on an input zip whose `receipt.json` or `plan.json` SHA-256 differs from the one pinned in the notebook's first code cell (both hashes are printed), or that fails the receipt / train-validation-only checks; (b) if the full set does not reproduce the round-3 validation log loss of a **decision model** (`lgbm_logloss_optimal`, `linear_l2_missing_ind`; either task: the reproduction gate); (c) if two identical LightGBM fits differ (CPU determinism); (d) if the seed-42 and 3-seed-mean statistics of a decision model differ. A random-forest gate failure does **not** stop the run (plan revision 3): it is a loud warning and every forest row of every table, figure and `results.md` is flagged "not reproduced in this environment" (CSV column `reproduction_status`, forest column names `...__NOT_REPRODUCED` in the prediction files).
5. Last cell downloads `catalogue_ablation_outputs.zip` (tables, `results.md`, plots, `run_record.json`, `plan.json`, `receipt.json`).

Every fit is cached (npz, keyed by the plan hash, the receipt hash and the library versions), so re-running the notebook resumes where it stopped and refuses a cache from another plan or other library versions. Expected run time on a CPU runtime: of the order of tens of minutes (the bootstrap and the 25 x 3 x 2 fits dominate); on this Mac (10 cores) the non-LightGBM part took the time recorded in the local check below.

## What it produces

`results.md` (the verdict per group, the gate table, the measured seed-statistics check, the linear model's selected C per feature set, full-set metrics, leave-one-group-out with block and component intervals, Delta average precision and Delta ROC AUC, group-only sets, 70 micron controls, leave-one-feature-out, permutation importance, notes), CSV tables (`per_seed_metrics`, `aggregated_metrics`, `paired_differences`, `permutation_importance`, `reproduction_gate`, `verdict_presence`, `fit_metadata` (includes the selected C of every linear fit), `linear_selected_C`, `seed_statistics_check`, `constant_baseline`, `validation_predictions_*`), `run_record.json` (environment, hashes, code module paths, LightGBM install record, gate and seed-check results, timings), and nine figures: `fig1_leave_one_group_out_presence.png`, `fig2_leave_one_feature_out_presence.png`, `fig3_group_only_and_70um_controls_presence.png`, `fig3b_groups_and_70um_controls_binary_class.png`, `fig4_permutation_importance_presence.png`, `fig4_permutation_importance_binary_class.png`, `fig5_log_loss_levels_presence.png`, `fig5_log_loss_levels_binary_class.png`.

## Files

| file | role |
|---|---|
| `PLAN.md`, `plan.json` | the pre-registered plan (the JSON carries the SHA-256 of the Markdown) |
| `build_inputs.py` | builds `catalogue_ablation_inputs.zip` from the round-3 bundle and the train / validation spatial files (positions); verifies hashes; refuses to build if a clump has no position |
| `catalogue_ablation_inputs.zip` | the notebook's only input: train / validation rows of sample B, positions, `plan.json`, round-3 reference numbers, vendored code, `receipt.json` (SHA-256 of every file and of every upstream source) |
| `Catalogue_Ablation.ipynb` | the notebook |
| `code/` | `abl_features.py`, `abl_models.py`, `abl_boot.py`, `abl_pipeline.py` (new) and byte-identical copies of the round-3 harness modules and the frozen week-9 model (`tfc_*.py`, `maruccia_model_frozen.py`) |
| `run_notebook_local.py` | stdlib-only runner that executes the notebook's code cells top to bottom in one Python process (used for the local check; see "Deviations") |
| `tests/` | pytest suite (log: `outputs/tests.log`) |
| `outputs/local_check/` | what was run locally (no LightGBM) |

Hashes (SHA-256): `catalogue_ablation_inputs.zip` `ee661f89f7aa69c688f29923d80ec967dc7285b81e5a02a7b1cf3fb56881babb`; its `receipt.json` `cc06c5edb0bc786aa31cb9a38d2f05a7fce876331acd6b9e21263bcb22909d07` (pinned in the notebook as `EXPECTED_RECEIPT_SHA256`); `plan.json` `763c927df47b8ce60c38fffe5b2a1b1a7dde39721ee04001c2bc4201b0e888c8` (pinned as `EXPECTED_PLAN_JSON_SHA256`); `PLAN.md` `8338900493650c8971f37e87b0d67b0be784f3e6ba7870e10ae991945c3c8251`; `Catalogue_Ablation.ipynb` `e81e87ca8b4ccf1e6ac3584bc3cee260da05bd05827af94faec94e02e5651fca`. The zip is rebuilt byte-identically by `python3 build_inputs.py --force` (checked by a test). After any change to `code/`, `PLAN.md` or `plan.json`: rebuild the zip, then regenerate the notebook (it pins the zip's hashes); a test fails if they are out of step. `build_inputs.py` also refuses to build if `plan.json` disagrees with the code's constants or with the numbers quoted in `PLAN.md`.

## Data and positions

Features and labels come from the round-3 bundle (`Runs/2026-11-28_tabular_fair_comparison_v1/outputs/inputs_v3_2/`, each file checked against its manifest), restricted to the sample B rows of the bundle's membership file. The bundle has no sky positions, so the 250 micron PMW Galactic longitude / latitude are read from the **train and validation** spatial files of `Runs/2026-11-15_spatial_datasets_v1/` (buffer 0) only, the same position the image probe uses for its 0.5 degree sky blocks. All sample B clumps got a position: presence train 10,302 / 10,302, validation 1,809 / 1,809; binary class train 2,199 / 2,199, validation 436 / 436 (`build_inputs.py` fails loudly otherwise). The cohort: presence 10,302 train (2,227 positive) and 1,809 validation (439 positive); binary class 2,199 (917) and 436 (139).

## Status of the evidence

- The round-2 / round-3 test partition was scored once on 1 December 2026 (`Models/ROUNDS.md` section 5b). This ablation is therefore **post-test, validation-only work**: it explains the round-3 catalogue models, it cannot change rounds 2 and 3, and it adds no model to any comparison. Nothing here reads or loads the test partition.
- The linear and random-forest ablation, bootstrap and permutation results were **computed on the Mac before the Colab run** (the check described below; LightGBM was not installed there), and their leave-one-group-out numbers were seen by the author of this directory and reported to the supervisor before plan revision 3. Revision 3 does not touch the decision rule, feature sets, models, tolerances or bootstrap, and the forest passed the gate on the Mac, so it was not motivated by those results; it is disclosed in `PLAN.md` and `plan.json`.
- The LightGBM results, and therefore the pre-registered verdict (which needs both decision models), are **first seen in Colab**. The Mac check reports the verdict as `not_evaluated`.

## Known environment effects

- **Inner cross-validation of the linear model.** `fit_linear` chooses C with a 5-fold `GroupKFold` on the train rows, groups = `component`. Newer scikit-learn versions may assign singleton components to folds with a different tie-break, which can change the selected C of some feature sets, by up to about 5e-4 in validation log loss on the single-feature sets (a figure reported by the independent verifier; not reproduced in this environment). The selected C of every linear fit is recorded (`fit_metadata.csv`, `linear_selected_C.csv`, and a table in `results.md`); the reproduction gate checks the full set only (the linear tolerance outside the round-3 library versions is 5e-4).
- **BLAS threads.** The linear model's lbfgs fit depends on the BLAS thread count (about 1e-5 in log loss); its fit runs with BLAS pinned to 2 threads (plan revision 2).
- **Library versions.** Colab's scikit-learn, numpy and pandas will differ from round 3's (1.3.0, 1.26.3, 2.1.4); the gate tolerances outside the matched environment apply. LightGBM is pinned to 4.6.0 so that its matched-environment tolerance (1e-6) can apply.

## Deviations from the brief, and decisions to confirm

1. **25 feature sets, not 26.** The brief says 26; the enumeration (1 + 4 + 4 + 14 + 2) gives 25. Implemented 25, asserted in the notebook and `plan.json`. If a 26th set was intended, name it and a plan revision is needed.
2. **"Interval excludes 0" is operationalised as "the interval lies above 0" (lower bound > 0) for both models**, because a group counts as important only if removing it makes the model worse. An interval entirely below 0 for both models is reported as `removal_improves`, not as important; everything else is `not_important`; a missing decision model gives `not_evaluated`. This reading is stated in `PLAN.md` section 7.
3. **Plan revision 2 (declared in `PLAN.md` and `plan.json`, made after one timing fit and before any ablation result).** The first real linear fit differed from round 3 by 1.5e-5 in log loss because the lbfgs fit depends on the BLAS thread count. The linear model's fit and prediction now run with BLAS / OpenMP pinned to 2 threads (reproduces the saved round-3 linear predictions exactly on the Mac), and the matched-environment gate tolerance of the linear model is 1e-4 (forest and LightGBM 1e-6). Outside the round-3 library environment the looser gate tolerances apply (LightGBM 1e-3, linear 5e-4, forest 3e-3).
4. **Local runner instead of a Jupyter kernel.** No Jupyter kernel could be started in the sandbox used for the local check, so `run_notebook_local.py` executes the same code cells in one plain Python process. The `google.colab` calls (upload, Drive, download) were therefore never executed.
5. **No cross-check of the sky blocks against the image probe's blocks**: the image probe's group-metadata files may include held-out rows, so they were deliberately not opened. The blocks use the same function (`sky_blocks`, copied and tested against the originals) on the same position columns.
6. **Plan revision 3 (declared in `PLAN.md` and `plan.json`; made after the Mac check had produced linear and random-forest results, never LightGBM results).** (a) The reproduction gate hard-stops only for the decision models; a forest failure is a warning plus flags (reason: environment robustness, independent of any ablation result; tolerances unchanged). (b) LightGBM 4.6.0 is installed on Colab when another version is present. (c) The promised seed-statistics check is now an assertion with a recorded, reported outcome (it stops the run if a decision model's seed-42 and 3-seed-mean statistics differ; the plan had said the 3-seed mean would remain the statistic, so this is a stricter reading, chosen because a seed-dependent LightGBM would contradict round 3). (d) The notebook pins the zip's hashes and purges stale modules. (e) The CPU determinism check covers both tasks (the plan text said presence only).

## What was run, where, and what was not

**Executed (Mac, Python 3.9.18, scikit-learn 1.3.0, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4 = the round-3 library versions; 10 CPUs; no LightGBM installed):**

- `pytest tests` (log `outputs/tests.log`): 154 passed, 2 skipped, 0 failed. The skipped tests need LightGBM. Stand-in tests exercise the LightGBM code path with a throw-away `lightgbm` module (plumbing only; they say nothing about LightGBM's numbers). The suite also covers the pinned-hash refusal, the stale-module purge (a subprocess run of the notebook's first cells), the plan-consistency checks, the gate scope, the flags and the seed-statistics assertion.
- The whole notebook, top to bottom, on the final zip with `ABL_ALLOW_NO_LGBM=1`, through `run_notebook_local.py` (no Jupyter kernel could be started in the sandbox): `outputs/local_check/mac_no_lightgbm/` holds the executed notebook, `run.log`, and `work/` (extracted inputs, the per-fit cache, all output tables, `results.md`, the figures, `catalogue_ablation_outputs.zip`). 200 fits (2 tasks x 25 sets x (linear + 3 forest seeds)), 2,000-replicate bootstrap, 20-repeat permutation; 193 s in total. With LightGBM missing, the pre-registered verdict is **`not_evaluated`** for every group; the run is flagged `INCOMPLETE` in `results.md`.

**Reproduction gate, full set, validation log loss (3-seed mean) versus round 3** (same library versions, so the matched-environment tolerances applied):

| task | model | this run | round 3 | abs. difference | tolerance | status |
|---|---|---|---|---|---|---|
| presence | linear_l2_missing_ind | 0.490365 | 0.490365 | 4.2e-11 | 1e-04 | reproduced |
| presence | rf_logloss_optimal | 0.490329 | 0.490329 | 1.4e-11 | 1e-06 | reproduced |
| binary_class | linear_l2_missing_ind | 0.562823 | 0.562823 | 4.0e-11 | 1e-04 | reproduced |
| binary_class | rf_logloss_optimal | 0.565642 | 0.565642 | 7.2e-12 | 1e-06 | reproduced |

LightGBM (round 3: presence 0.488955, binary class 0.5615) was **not** reproduced here. The selected linear C equals round 3's (10 for presence, 0.1 for binary class). Seed-statistics check (measured): linear_l2_missing_ind (presence): max |seed-42 minus 3-seed mean| 0.0e+00 over 75 comparisons, coincide True; linear_l2_missing_ind (binary_class): max |seed-42 minus 3-seed mean| 0.0e+00 over 75 comparisons, coincide True.

**For orientation only (not the verdict; LightGBM is missing, the forest is descriptive).** Presence, validation, leave-one-group-out, Delta log loss with the 0.5 degree sky-block 95% interval (49 blocks), linear / forest: G1_sed_bulk +0.0142 [0.0048, 0.0248] / +0.0237 [0.0135, 0.0346]; G2_luminosity +0.0034 [-0.0002, 0.0075] / +0.0083 [0.0032, 0.0137]; G3_70um -0.0009 [-0.0066, 0.0040] / -0.0015 [-0.0050, 0.0019]; G4_cold_dust +0.0029 [-0.0004, 0.0061] / -0.0003 [-0.0049, 0.0041]. The full tables, the component-cluster intervals, Delta AP / AUC, the controls and the permutation importance are in `results.md`. The presence validation rows fall into only 49 sky blocks, so the primary intervals rest on few resampling units.

**Not run / not verified:**

- **LightGBM was not run anywhere.** The Mac has no LightGBM and nothing may be installed there. The pt10 runtime (`ssh pt10`, non-interactive) timed out on connection each time it was tried, so nothing was uploaded and `outputs/local_check/pt10_lightgbm/` does not exist. Hence the LightGBM reproduction, the CPU repeat-determinism check on real LightGBM, the `pip install lightgbm==4.6.0` step and the verdict itself are first run in Colab.
- **Colab library versions** (newer scikit-learn, numpy, pandas, possibly pandas 3) were not available here; the gate decides at run time (see "Known environment effects").
- The notebook's `google.colab` calls (`files.upload`, `drive.mount`, `files.download`) and the conditional `pip install` were never executed.
- The sky blocks were not cross-checked against the image probe's blocks (deviation 5).
