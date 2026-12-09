# Catalogue feature ablation, round-2 mean-class models (sample B): README

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-12-09.
Source chat/session: unknown (the parent session identifier was not given to the subagent).
Contributors and roles: Claude Sonnet subagent wrote this README and every other file in this directory (plan, code, tests, notebook, input builder). Supervisor: Claude Code primary assistant (claude-opus-5-5), who wrote the task brief (scope, models, feature sets, decision rule, CPU-only and no-local-run rules). The design and most modules are reused from the finished sibling run `Runs/2026-12-09_catalogue_ablation_colab/` (same Claude Sonnet author line), which was read and copied from, never edited.
Independence: NOT independent. Plan, code, tests and notebook come from one agent; the supervisor has not yet reviewed them.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this task may write only inside this directory); the supervisor should add the index entry.
Revision history: (1) 2026-12-09, Claude Sonnet subagent, first version, written after the plan was frozen (`PLAN.md`, section 12) and after the zip and the notebook were built, before any ablation fit was run anywhere.

## What this is

A validation-only ablation of the 14 catalogue (tabular) features behind the **round-2 catalogue mean-class models**, as a Colab notebook that runs on a CPU runtime. Cohort: sample B (the shared cohort), cell D, buffer 0. Every model is fitted on the frozen round-2 **train** rows (2,199 clumps) and scored on the frozen **validation** rows (436 clumps); nothing else is evaluated. No held-out partition file is read, copied or named by any script, test or notebook cell (a static-scan test enforces it), and the input zip holds train and validation rows only.

- Target: mean YSO class of the clump, values in [1, 2]; predictions are clipped to [1, 2] as in round 2.
- Models, at the frozen round-2 hyper-parameters (no re-tuning per feature set; no ridge or other comparator): `lgbm_regressor` (LightGBM regressor, setting `shallow`) and `rf_regressor` (random forest regressor, setting `leaf15`), both fitted by the frozen week-9 `model.fit_model` that round 2 used (vendored byte-identically, called unchanged). Seeds 42, 17, 103: seed 42 and the 3-seed mean are reported.
- 25 feature sets: `full`; leave-one-group-out (4); group-only (4); leave-one-feature-out (14); the 70 micron controls `det70_only` and `full_minus_G3_plus_det70` (2).
- Metrics: RMSE (main), MAE, R^2 against the train-mean constant; the constant baseline is reported (validation RMSE 0.451832, MAE 0.426661).
- Paired bootstrap of Delta (set minus `full`, same rows, same model, shared resampling weights): 2,000 replicates, fixed seeds, 0.5 degree sky blocks of the validation clumps' positions (primary; 44 blocks) and `component` clusters (secondary; 428 components).
- Grouped and single-feature permutation importance (validation, 20 repeats), descriptive.
- **Pre-registered verdict** (`PLAN.md`, section 9; `plan.json`): a group is *important* iff the sky-block 95% interval of Delta RMSE (3-seed-mean statistic) of dropping that group lies entirely above 0 for BOTH models; *removal_improves* if entirely below 0 for both; otherwise *not_important*; *not_evaluated* if a decision model did not run. Everything else is descriptive.
- **Reproduction gate** (before any ablation number is used): the `full` set at seed 42 must reproduce the round-2 validation RMSE of both models (hard stop for either; tolerances in `PLAN.md` section 6), plus a LightGBM CPU determinism check.

## How to run it in Colab

1. Open `Catalogue_MeanClass_Ablation.ipynb` in Colab (any runtime; a GPU, if selected, is **not** used: LightGBM runs with deterministic CPU parameters).
2. Get `catalogue_mean_class_ablation_inputs.zip` (this directory) to Colab: run the upload cell and pick the file (default, `ZIP_SOURCE = "upload"`), or put it in Google Drive and set `ZIP_SOURCE = "drive"` and `DRIVE_ZIP_PATH`. Set `KEEP_CACHE_ON_DRIVE = True` to keep the per-fit cache on Drive so a disconnected session can resume.
3. Runtime > Run all. The only install is `lightgbm==4.6.0` (the round-2 version), done before LightGBM is first imported and only if another version is present; if LightGBM was already imported in the session the notebook says to restart the runtime; if the install fails it continues with the installed version and records that. It prints the library versions, the CPU count and `n_jobs`.
4. It refuses to run, with a clear message, (a) on a zip whose `receipt.json` or `plan.json` SHA-256 differs from the pins in the first code cell (both hashes are printed) or that fails the receipt / train-validation-only checks; (b) if the `full` set does not reproduce the round-2 validation RMSE of either model, or if two identical CPU LightGBM fits differ, or if the three seeds of the CPU LightGBM do not give one model (round 2: they do) — in each case before the bootstrap and nothing is interpretable.
5. The last cell downloads `catalogue_mean_class_ablation_outputs.zip`: `results.md` (verdict, gate, constant baseline, seed-statistics check, leave-one-group-out with block and component intervals, MAE and R^2 differences, group-only sets, 70 micron controls, leave-one-feature-out, permutation importance, notes), the CSV tables, five plots, `run_record.json`, `plan.json`, `receipt.json`.

Every fit is cached (npz keyed by the plan hash, the receipt hash and the library versions), so re-running resumes where it stopped and refuses a cache from another plan or library versions. Expect tens of minutes on a CPU runtime (150 fits of 100-tree models on 2,199 rows, 2,000 bootstrap replicates, 20 permutation repeats; the synthetic end-to-end run of the same notebook with the same 150 fits took 25 s on this Mac with a stand-in LightGBM).

## Files

| file | role |
|---|---|
| `PLAN.md`, `plan.json` | the pre-registered plan, written and frozen before the code was built or run (the JSON carries the SHA-256 of the Markdown) |
| `README.md` | this file |
| `Catalogue_MeanClass_Ablation.ipynb` | the Colab notebook (CPU only, cached, resumable); generated by `tools/make_notebook.py`, pinned to the zip's `receipt.json` and `plan.json` SHA-256 |
| `catalogue_mean_class_ablation_inputs.zip` | the inputs: receipt, plan, train and validation tables with positions, round-2 reference numbers and predictions, the code |
| `build_inputs.py` | builds the zip from the repository's round-2 files (train and validation only; every source hash-checked; byte-reproducible); refuses to build if `plan.json`, `PLAN.md` and the code disagree |
| `code/` | `abl_pipeline_mc.py`, `abl_models_mc.py`, `abl_metrics_mc.py` (new); `abl_features.py`, `abl_boot.py` (byte-identical copies from the sibling run); `tfc_features.py`, `maruccia_model_frozen.py` (byte-identical copies of the harness / frozen week-9 model) |
| `tools/` | `make_plan_json.py` (wrote `plan.json`, refuses to overwrite it), `make_notebook.py` |
| `run_notebook_local.py` | runs the notebook cells top to bottom in plain Python on a SYNTHETIC zip; refuses to run any fitting cell on the real zip |
| `tests/` | unit and plumbing tests on synthetic data, the plan / zip / notebook consistency tests, the static held-out scan, the single real-data random-forest reproduction test |
| `outputs/tests.log` | the log of the final test run |

SHA-256 (frozen at the time of writing; the tests check them): zip `8418bb0fb3446d567c5ddd32b2c4905b3a1106b4d1ccc3c691ec1653d20da984`; its `receipt.json` `20f329937c1b0a5a169c45a7fb0669b492b9fdcc7e12b7f92fcb69345517e216`; `plan.json` `d882361850f149a82b40805e0ce335fb3e53bbb40663fd7d0602d4928f9ae8fe`; `PLAN.md` `c65e66eebc0248a6020e2cb941b665560a7b96ac5b6f51f1288abc346556db1e`; notebook `15997a889d0d65054721f9381f09a5b745d518b1398f117e15fb8d42b51bee5b`.

## Data and positions

Features, labels and components: the round-2 inputs `catalogue_mean_class_{train,validation}.csv` of `Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/pt10_inputs/` (SHA-256 checked against that run's `provenance.json`) restricted to the sample B rows of its `membership.csv`: 2,199 train / 436 validation clumps (the one validation clump that is not in sample B, 9049, is dropped), 2,158 / 428 components. The features equal, value for value, those of the round-3 v3.2 binary-class bundle on the same rows (each file verified against its manifest), the binary label equals `y > 1.5`, and the mean-class labels equal `cell_D__mean_class` of both the v3.1 and v3.2 assemblies; `build_inputs.py` fails otherwise.

Positions: the inputs carry none. `pmw_glon_deg`, `pmw_glat_deg` are read from the train and validation spatial-dataset files only (SHA-256 against round 2's recorded hashes; each file checked to contain only its own section); every clump must get a position and its component must agree. The 0.5 degree sky blocks are those of image probe v2 (`sky_blocks`, copied).

## Status of the evidence

The round-2 and round-3 test partitions were scored on 1 December 2026, so the round-2 mean-class test result is already known: this is **post-test, validation-only explanatory work** on the round-2 models. It cannot change round 2 and adds no model to any comparison. **No ablation result has been computed before the Colab run**: no feature set other than `full` has been fitted on real data by this code, no bootstrap or permutation has been run on real predictions, and the verdict is not known. What the author had looked at before writing `PLAN.md` (the gate references, the constant baseline, the 44 sky blocks, the in-sample importances stored in the week-9 sweep receipt) is listed in `PLAN.md` section 12; none of it is an ablation result.

With 436 validation clumps in 44 sky blocks the intervals will be wide; `not_important` means "not detected", not "shown to be unimportant". The intervals reflect the finite validation sample; they do not include the variability of the training set or the choice of the fixed hyper-parameters, and a feature set with fewer columns may be disadvantaged by hyper-parameters tuned for 14.

## Known environment effects

- **The round-2 LightGBM mean-class model was fitted on CUDA** (RTX 3090, LightGBM 4.6.0 built with CUDA, 4 jobs); this notebook refits it on the CPU, deterministically, as required. A CPU fit does not reproduce a CUDA fit bit for bit, so the LightGBM gate is the evidence-based 3e-3 in validation RMSE (the closest on-file analogue, the binary-class `shallow` LightGBM on the same rows, differs by 1.35e-3 in the RMSE of the predicted probability between CUDA and CPU; `PLAN.md` section 6). **This tolerance is an extrapolation, not a measurement**: no CPU fit of the mean-class regressor is on record. If it is too tight, the run stops at the gate and a revision of that one number must be declared in `PLAN.md` with the measured difference before anything else is read; no ablation result exists at that point.
- The forest ran on the CPU in round 2. With the round-2 library versions (scikit-learn 1.3.0, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4) the gate tolerance is 1e-6; otherwise 4e-3 (1.4 times the seed-to-seed range of the same forest). Colab will usually have newer versions, so the 4e-3 tolerance will apply there.
- LightGBM has no bagging at these settings, so its three seeds give one model on the deterministic CPU path; the notebook measures this and stops if it is false.

## Deviations from the brief, and decisions to confirm

1. **The LightGBM gate tolerance (3e-3) is a judgement** based on the binary-class CUDA-versus-CPU evidence (see above); the brief asked for a hard stop but gave no number. The forest tolerances (1e-6 matched, 4e-3 otherwise) are likewise mine.
2. **Both models are decision models and both are hard-stop**, as the brief says; there is no warn-only model in this run (unlike the sibling run, whose forest was descriptive).
3. **Positions come from the spatial-dataset files**, since the round-2 mean-class inputs have none; the build verifies completeness and component agreement.
4. **Round-2 files carry label version v3.1**; the mean-class labels are identical in v3.2 and the build checks that for this cohort.
5. The three seeds are run for both models (LightGBM's coincide by construction; the notebook asserts it) so that the "3-seed mean" statistic is defined for both and the verdict uses one statistic for both.
6. Code reuse: four modules are byte-identical copies (checked by hash in `build_inputs.py` and in the receipt); the three `*_mc.py` modules are new.
7. `Reviews/AUTHORSHIP.md` was not touched (outside the permitted write area); the index entry is the supervisor's to add.
8. `tests/synth.py` and the local runner list only temporary synthetic directories or this run's own folders; no test lists an upstream data directory (checked by a test).

## What was run, where, and what was not

Run on the Mac (Python 3.9.18, scikit-learn 1.3.0, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4 — exactly the round-2 versions; LightGBM not installed):

- the input zip was built from the repository (train and validation files only) and is byte-reproducible (tested);
- unit, plumbing and consistency tests on synthetic data, with a stand-in `lightgbm` (a scikit-learn gradient-boosting regressor) for plumbing only; **215 tests, all passed in the final run (`outputs/tests.log`, 105 s)**;
- the notebook was executed top to bottom by `run_notebook_local.py` on a synthetic zip (invented rows) in the full configuration (25 sets x 2 models x 3 seeds, 2,000 replicates, 20 repeats) and in the smoke configuration, with the stand-in LightGBM: plumbing only, none of its numbers is a result;
- **the one real-data fit: the full-feature-set random forest, seed 42**, refitted by the pipeline's own code on the real train rows: validation RMSE 0.42089696598713516 against the round-2 0.42089696598713516 (|diff| 0.0), MAE 0.3783672049530677 against 0.3783672049530677, maximum absolute difference from the saved round-2 predictions at most 6.7e-16 (4.4e-16 in an earlier run; library versions matched). A test-suite guard makes every other fit on real data raise an error.

Not run, not verified:

- **No LightGBM fit of any kind on real data** (not installed here; CUDA/GPU not used). That the CPU LightGBM reproduces round 2 within 3e-3, that it is bit-deterministic on the Colab runtime, that its seeds coincide, and that the frozen function accepts the installed LightGBM version are all checked only by the notebook on Colab (the compatibility check and the gate stop the run early if not). The pipeline's LightGBM code path was exercised only with the stand-in module; the parameters it passes were checked against the frozen function's source by test.
- No Colab run (`google.colab` upload, Drive mounting, `files.download` and the `pip install` branch are untested here; they sit behind `IN_COLAB`).
- Newer library versions (Colab's scikit-learn, numpy, pandas, matplotlib) were not available locally; code was written without removed APIs, but only the notebook's early compatibility check proves it on Colab.
- No ablation quantity on real data: feature-set effects, bootstrap intervals, permutation importance and the verdict are unknown.
- The plan, code, tests and notebook have not been independently reviewed.
