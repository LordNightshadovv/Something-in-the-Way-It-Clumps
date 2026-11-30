# Round 3 catalogue models: trained and saved (2026-11-29, validation only)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-29.
Source chat/session: 0e292da3-fc25-47b4-8541-9c6bec4d61b9 (parent session).
Contributors and roles: Claude Sonnet subagent ran the plan and wrote this file; supervisor: the Claude Code primary assistant (claude-opus-5-5), which specified the task. The user approved training on 2026-11-29; test-partition scoring was not approved. Scripts and plan: earlier Claude Sonnet subagents, see `Runs/2026-11-28_tabular_fair_comparison_v1/README.md`.
Independence: the same agent that ran the fits wrote this file; NOT an independent check.
Revision history: 2026-11-29, Claude Sonnet subagent: replaced the "not yet trained" placeholder by this description.

`Runs/2026-11-28_tabular_fair_comparison_v1` (plan `outputs/PLAN.md`) fitted the round-3 catalogue comparators with presence labels **v3.2** and saved every fitted model. Training and validation clumps only: no held-out file was read, copied or scored. The freeze record is `Runs/2026-11-28_tabular_fair_comparison_v1/FROZEN_round3.json` (SHA-256 and size of every file below, the scripts, the input bundle, the predictions and the results tables); registry rows `r3_catalogue_<stem>` in `../../registry.csv` (status `validation_only`).

## What is stored

One directory, `2026-11-28_tabular_fair_comparison_v1__label_v3_2/`: **188 models, 455 files, 1015.7 MB**. Stem = `<sample>__<task>__<feature set>__<P1 mode>__<comparator>__<preprocessing>__<seed>`, for example `B__presence__full__p1-none__lgbm_frozen__native__s42` (sample B, presence, 14-feature set, no P1 exclusion, frozen LightGBM, seed 42).

| Comparator | Family | Presence | Binary class | Files per model |
|---|---|---:|---:|---|
| `rf_frozen` (week-9 `original` forest for presence, `leaf15` for binary class) | random forest | 30 | 18 | `.joblib`, `.json` |
| `rf_logloss_optimal` (`leaf15`) | random forest | 30 | (alias of `rf_frozen`, not refitted) | `.joblib`, `.json` |
| `lgbm_frozen` (`original` for presence, `shallow` for binary class) | LightGBM | 30 | 18 | `.joblib`, `.lgbm.txt`, `.json` |
| `lgbm_logloss_optimal` (`shallow`) | LightGBM | 30 | (alias of `lgbm_frozen`) | `.joblib`, `.lgbm.txt`, `.json` |
| `linear_l2_plain`, `linear_l2_missing_ind` | L2 logistic regression (C chosen by cross-validation on the training clumps) | 10 + 10 | 6 + 6 | `.npz`, `.json` |

Trees: 3 seeds (42, 17, 103); linear models: no seed. Cells: sample B and A x feature sets `full` (14), `no_midir_derived` (10, the same columns as the audit's `herschel_only`), `herschel_photometry_only`; plus, for presence and the full feature set, the two P1 sensitivity modes `n_classified` and `n_eligible_non_excess`. File types: 156 `.joblib` (78 forests, 78 LightGBM), 78 `.lgbm.txt`, 32 `.npz`, 188 `.json` sidecars, `manifest.csv` (SHA-256 and size of every file).

Thirty files are above 5 MiB, all the frozen presence forests (22.1 to 26.6 MB each, 706.7 MB in all); they are git-ignored and travel in the private release's asset set 2026-11-29b (uploaded 2026-11-30; registry storage `release-2026-11-29b`). Everything else is below 5 MiB and tracked (`git`); the `leaf15` presence forests are 4.9 to 5.0 MB.

## How they were fitted

Forests and linear models on the Mac (Python 3.9.18, scikit-learn 1.3.0, numpy 1.26.3, pandas 2.1.4); LightGBM on pt10 (Python 3.11.18, LightGBM 4.6.0, `lib_lightgbm.so` SHA-256 `77f73279...`, numpy 1.26.3, pandas 2.1.4, scikit-learn 1.3.0) with `device_type='cpu', deterministic=True, force_col_wise=True`; every LightGBM configuration was fitted twice and the two prediction vectors were bit-identical (78 of 78). The three seeds give the same LightGBM model (no bagging or feature sub-sampling), so `lgbm_*` seeds are expected to coincide. Settings are the frozen week-9 ones (`original`, `shallow`, `leaf15`); `rf_logloss_optimal` and `lgbm_logloss_optimal` are the log-loss-optimal settings of the same week-9 sweep, chosen on validation clumps. The sidecar of each model records the configuration, seed, `label_version` (`v3.2`) and receipt, training rows, SHA-256 of the bundle files, the code and the model files, and (trees) the z-score parameters.

## Loading

- **`.joblib` files are pickles**: loading executes code. Load a file only after checking its SHA-256 against `manifest.csv`, the sidecar, `FROZEN_round3.json` or `../../registry.csv`, in an environment matching `Models/README.md` (the LightGBM ones in the pt10 runtime above). The pickles refer to the run's `tfc_models.FittedTree` and to the frozen week-9 `model.py` under the module name `_tfc_frozen_model`, so load them through the run's `scripts/tfc_modelio.py` (`sys.path` containing the run's `scripts/`; `load_tree(path, expected_sha256)` imports the frozen module first and refuses a file whose hash differs). This project's tools (`Models/tools/build_registry.py`) never load them.
- **`.lgbm.txt`**: `lightgbm.Booster(model_file=...)` (no pickle); scale the inputs with the `transform` block of the sidecar.
- **`.npz` (linear)**: `np.load(path, allow_pickle=False)`; coefficients, intercept, classes, C, penalty, preprocessing medians / centres / scales and feature names (see `scripts/tfc_modelio.py`, `load_linear`).

## Not stored here

The image-probe models of round 3 (`../image_probe_v2/`) are not trained yet. The optional CUDA-variance fits of PLAN step 2c were not run. Results tables (log loss, AP, ROC AUC and so on, with the round-2 image rows beside them) are in `Runs/2026-11-28_tabular_fair_comparison_v1/outputs/results_v3_2/`; they are validation-only and as optimistic as any validation score used for selection (the log-loss-optimal settings were chosen on validation clumps).
