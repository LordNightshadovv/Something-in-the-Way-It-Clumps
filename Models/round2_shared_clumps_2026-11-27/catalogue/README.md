# Round 2 catalogue models: refit and saved (2026-11-29)

`Runs/2026-11-27_catalogue_rerun_shared_v1` refit the frozen round-1 cell D catalogue configurations (LightGBM and random forest; presence, binary class, mean class) on three cohorts: `own` (the full original training set, a reproduction check), `shared_B` and `shared_A` (the clumps shared with the image dataset). That is 18 cohort / task / family fits. That run kept only validation predictions and metadata.

On 2026-11-29 the save-run `Runs/2026-11-29_round2_save_v1` refit all 18 with their frozen settings (labels v3.1, seed 42, no setting changed, same inputs, SHA-256 pinned and checked) and saved them here. Train and validation clumps only; no held-out file was read, copied or scored. The freeze record is `../FROZEN.json` (SHA-256 and size of every file under `../`, written after the models were saved and before any commit).

## What is stored

Per model `<cohort>__<task>__<family>` (cohort `own`, `shared_B`, `shared_A`; task `presence`, `binary_class`, `mean_class`; family `lightgbm`, `random_forest`):

| File | Content | Count | Size |
|---|---|---:|---:|
| `<stem>.joblib` | the fitted `FittedMaruccia` object of the frozen week-9 `model.py` (a pickle) | 18 | 83.3 MB |
| `<stem>.lgbm.txt` | LightGBM native text model (`booster.save_model`; safe to load) | 9 | 7.3 MB |
| `<stem>.json` | sidecar: configuration, preprocessing parameters, clump-list hashes, file hashes, checks, comparison with round 2 | 18 | 0.1 MB |

About 91 MB in all. Three files are above 5 MiB (`own__presence__random_forest.joblib` 23.2 MB, `shared_A__presence__random_forest.joblib` 23.0 MB, `shared_B__presence__random_forest.joblib` 23.1 MB): they are git-ignored and travel in the private release's asset set 2026-11-29b (uploaded 2026-11-30; registry storage `release-2026-11-29b`). Registry ids `r2_catalogue_<cohort>_<task>_<family>` in `../../registry.csv`, status `validation_only`.

## How they compare with round 2

Each refit's validation predictions were compared with round 2's saved `cat_preds/*.csv` (same clump ids and labels required):

| Models | Max abs difference vs round 2 | Reading |
|---|---:|---|
| 9 random forests | 0 to 6.7e-16 | exact (thread-order summation only) |
| 6 class-task LightGBM (CUDA) | 1.9e-9 to 4.0e-9 | same fit, CUDA atomics |
| 3 presence LightGBM (CUDA) | 0.076 (own), 0.087 (shared_B), 0.120 (shared_A) | **not reproducible bit for bit**: the CUDA build differs by up to 0.12 between identical fits, in round 2 as well |

For the presence LightGBM models the saved file is one more draw from round 2's spread, not round 2's first fit. Validation log loss of the saved models against round 2's 20 repeats (mean, sd, min to max): own 0.74355 (0.74421, 0.00029, 0.74375 to 0.74480; just below the minimum, z = -2.26); shared_B 0.75339 (0.75313, 0.00028, 0.75256 to 0.75364; inside); shared_A 0.77871 (0.77862, 0.00029, 0.77798 to 0.77915; inside). Round 3 uses CPU deterministic LightGBM, which is bit-reproducible.

Every native-text model, reloaded, reproduces the in-memory predictions, and every joblib reloads (hash checked first) to the same predictions (checked at 1e-12 by the save-run).

## Loading

- **`.joblib` files are pickles**: loading executes code. Load a file only after checking its SHA-256 against `../FROZEN.json` or `../../registry.csv`, in the environment of `Models/README.md` (Python 3.11.18, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.3.0, LightGBM 4.6.0, joblib 1.2.0), with the frozen `model.py` importable as `model` (`Models/round1_original_cellD_2026-11-21/frozen_snapshot/scripts`). This project's tools never load them.
- **`.lgbm.txt`**: `lightgbm.Booster(model_file=...)`; inputs are the usable features scaled with the `transform` block of the sidecar (`(x - scaler_mean) / scaler_scale`, NaN stays NaN).

## Provenance

The constant baselines of round 2 have no weights and are not stored. The frozen round-1 models, which these refits reproduce, are in `../../round1_original_cellD_2026-11-21/frozen_snapshot/`. Details of the save-run (environment, checks, tests) are in `Runs/2026-11-29_round2_save_v1/README.md`.

## Authorship and revision history

Original version (the "not saved" placeholder): author not recorded in the file.

- 2026-11-29, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: the models were saved by `Runs/2026-11-29_round2_save_v1`; this README rewritten to describe what is stored.
