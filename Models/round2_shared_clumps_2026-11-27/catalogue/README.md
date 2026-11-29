# Round 2 catalogue models: not saved

`Runs/2026-11-27_catalogue_rerun_shared_v1` refit the frozen round-1 cell D catalogue configurations (LightGBM and random forest; presence, binary class, mean class) on three cohorts: `own` (the full original training set, a reproduction check), `shared_B` and `shared_A` (the clumps shared with the image dataset). That is 18 cohort / task / family fits, recorded as 36 files (`outputs/cat_preds/*.csv` and `*.json`). LightGBM fits were repeated for determinism checks.

The fitted model objects were **not saved**: only validation predictions and fit metadata exist. They are to be produced by a separate save-run (pending). No weight files are stored here yet.

The registry (`../../registry.csv`) lists every one of the 18 entries with storage `not_saved`. The frozen round-1 models, which these refits reproduce, are in `../../round1_original_cellD_2026-11-21/frozen_snapshot/`.
