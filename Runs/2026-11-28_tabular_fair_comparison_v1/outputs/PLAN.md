# PLAN: the later rerun of training and validation (NOT executed yet)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant (the subagent that wrote this run's `README.md` and scripts; this file is hand-written, there is no generator).
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-28.
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session).
Contributors and roles: original author of the plan text: the Claude Sonnet subagent above. The authorship block and the fix-pass edits below the title (test count, the `log_loss_sklearn_eps` column in the expected outputs) were made by a second Claude Sonnet subagent of the same parent session (claude-sonnet-5-5 as stated in its environment; reasoning effort not stated to it: unknown) on 2026-11-28. Supervisor: the primary assistant of the parent session (model identifier not stated to the subagents: unknown); it wrote both task briefs. Specification: `Reviews/2026-11-28_antigravity_claude_fix_prompt.md` (Phase 1 item 5, Phase 3) and the audit it derives from, by an independent reviewer (Antigravity).
Independence: written by the same agent that built and tested the scripts it describes; NOT an independent check; no one has reviewed this plan.
Attribution evidence: current session and spawn briefs; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (these tasks may not edit `Reviews/`); the supervisor should add the index entry if this file is to be indexed.
Revision history: 2026-11-28, Claude Sonnet subagent: initial version. 2026-11-28, second Claude Sonnet subagent (fix pass): authorship block added; test count and expected-output columns updated for the `log_loss_sklearn_eps` column; no command changed. 2026-11-28, Antigravity (session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e): added `outputs/audit/week9_sweep_validation_metrics.csv` to pt10 rsync, `p1_sensitivity.csv` base-rate context, `03_aggregate.py` overwrite guard, and `02_fit_tabular.py` resume repeat skip. 2026-11-29, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: round-3 update: `label_version` switch (v3.2 default; bundle, audit, predictions and results in `*_v3_2` directories), model saving (section "Saved models"), the v3.2 cohort sizes, the pt10 and rsync commands, the round-2 intersection tables; stages 0 and 1 re-run for v3.2.

Status on 2026-11-29: the scripts are built and unit-tested (159 tests). Stages 0 and 1 (read-only audits, input bundle) have been run
for BOTH label versions (v3.1 on 2026-11-28, v3.2 on 2026-11-29), and a small smoke test (random forests and the linear model on sample
B presence, full feature set) has been run in both modes. **No LightGBM fit and no sweep has been run.** Everything below is for the
run the user authorises later ("rerun training and validation"). Train and validation only; no held-out file is read by any stage.

**Label version.** `--label-version v3.2` is the default of every stage script (`scripts/tfc_labels.py`, `DEFAULT_LABEL_VERSION`: the
single switch); `v3.1` reproduces round 2 and is used for comparison only.  The version selects the assembly the frozen loader reads
(v3.2: `Runs/2026-11-29_model_ready_assembly_v3`; v3.1: assembly v2), the membership file and the directories: **v3.2 uses
`outputs/inputs_v3_2`, `audit_v3_2`, `preds_v3_2`, `results_v3_2`; v3.1 keeps the legacy `outputs/inputs`, `audit`, `preds`, `results`**.
Fail closed: the loader is repointed and checked on every use, a bundle is verified against the receipt before any fit or aggregation
(also on pt10), every sidecar records the version, and the aggregation refuses a prediction of another version (see the README, section
"Round 3").  Sample B presence is 10,302 train / 1,809 validation clumps under v3.2 (10,274 / 1,806 under v3.1); sample A 10,257 / 1,790
(10,229 / 1,787); the binary-class cohorts do not change.

Conventions: `ROOT` = the Astro x AI project directory; `RUN` = `$ROOT/Runs/2026-11-28_tabular_fair_comparison_v1`;
`PY` = `/Users/vold/opt/anaconda3/bin/python3` (Mac: Python 3.9, numpy 1.26, pandas 2.1, scikit-learn 1.3, no LightGBM).

```bash
ROOT="/Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI"
RUN="$ROOT/Runs/2026-11-28_tabular_fair_comparison_v1"
PY=/Users/vold/opt/anaconda3/bin/python3
cd "$RUN" && export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
```

## What runs where

| Stage | Where | Needs | Status |
|---|---|---|---|
| 0 `scripts/00_audit_inputs.py` | Mac | repository | done (v3.2: outputs/audit_v3_2/; v3.1: outputs/audit/) |
| 1 `scripts/01_build_bundle.py` | Mac | repository (frozen loader) | done (v3.2: outputs/inputs_v3_2/; v3.1: outputs/inputs/) |
| 2a random forests and linear models | Mac | bundle only | later |
| 2b LightGBM (CPU, deterministic) | **pt10** | bundle, LightGBM 4.6.0 | later |
| 2c LightGBM CUDA variance (optional) | **pt10** (RTX 3090) | CUDA build | later, optional |
| 3 `scripts/03_aggregate.py` | Mac | the predictions of 2a, 2b | later |
| 4 tests | Mac `tests/` (counted); pt10 `tests_gpu/` (not counted) | | Mac done; pt10 later |
| 5 `scripts/05_provenance.py` | Mac | | rerun after stage 3 |
| 6 `scripts/06_model_manifest.py` | Mac | the saved models, after copying pt10's back | later |

## 0. Pre-flight (Mac, a minute)

```bash
nice -n 10 $PY -B -m pytest -p no:cacheprovider tests -q                  # 159 tests, no skips
nice -n 10 $PY -B scripts/02_fit_tabular.py --dry-run --tasks presence binary_class \
    --comparators rf_frozen rf_logloss_optimal lgbm_frozen lgbm_logloss_optimal      # job list, LightGBM parameters, label version, model directory
```

## 2a. Mac: random forests and the linear model (about 5 minutes of CPU)

```bash
# M2 (frozen vs log_loss-optimal forest) and M4 (feature-set ablation); presence and binary class; samples B and A; seeds 42/17/103
nice -n 10 $PY -B scripts/02_fit_tabular.py --tasks presence binary_class \
    --feature-sets full no_midir_derived herschel_photometry_only \
    --comparators rf_frozen rf_logloss_optimal linear_l2_plain linear_l2_missing_ind --jobs 2
# optional P1 sensitivity (presence only, full feature set)
nice -n 10 $PY -B scripts/02_fit_tabular.py --tasks presence --feature-sets full \
    --p1-modes n_classified n_eligible_non_excess \
    --comparators rf_frozen rf_logloss_optimal linear_l2_plain linear_l2_missing_ind --jobs 2
```

`herschel_only` is the audit's name for the same ten columns as `no_midir_derived`; asking for it fits `no_midir_derived` once and the
aggregator prints both names. `rf_logloss_optimal` is skipped for `binary_class`: the frozen binary-class forest is already `leaf15`
(alias recorded in `outputs/preds_v3_2/feature_set_aliases.json`). Existing files are never overwritten (`--resume` skips finished ones).
Predictions go to `outputs/preds_v3_2/` and every fitted model is saved (next section); to repeat a run with the round-2 labels add
`--label-version v3.1` (then `outputs/preds/` and `Models/.../catalogue/<run-id>` with `label_v3_1`).

## Saved models (every fit of the real run)

`02_fit_tabular.py` saves every model it fits, next to the predictions' stem (`scripts/tfc_modelio.py`): LightGBM as native text
(`.lgbm.txt`, `booster.save_model`) **and** joblib, the random forests as joblib, the linear models as an allow_pickle-free `.npz`
(coefficients, intercept, classes, C, penalty, preprocessing medians / centres / scales, feature names), each with a `.json` sidecar
(configuration, seed, `label_version` and its receipt, training rows, SHA-256 of the bundle files, the code and the model files, the
z-score parameters of the tree models), plus `manifest.csv` (SHA-256 per file).  Default directory of a real run:
`Models/round3_post_antigravity/catalogue/2026-11-28_tabular_fair_comparison_v1__label_v3_2/` (on pt10 the same relative path below
`~/astro-tfc-20261128/`).  A `--smoke` run (needs an explicit `--out-dir`) or any run with a non-default `--out-dir` writes
`<out-dir>/saved_models` instead, and `--smoke` refuses any directory named `Models`; `--no-save-models` is refused for a real run.

Estimated size of the full plan (measured on the 2026-11-29 smoke fits and the frozen week-9 files): the 30 frozen presence forests
(`original`, 100 fully grown trees, 23.3 MB each) 0.70 GB; the 30 `leaf15` presence forests 0.15 GB (4.95 MB each); the 18 binary-class
forests 0.02 GB; the 30 `original` presence LightGBM models about 0.13 GB (native text + joblib, 2.25 MB joblib each); the small
`shallow` LightGBM models and the 20 linear models a few MB: **about 1.0 GB in all**, below the 2 GB at which saving everything would
be questioned, so everything is saved (no "selected only" mode is needed here).  Files above 5 MiB are git-ignored by the convention of
`Models/README.md`.

```bash
# after the pt10 copy-back below: one manifest for the whole directory, and a check of every sidecar
nice -n 10 $PY -B scripts/06_model_manifest.py "$ROOT/Models/round3_post_antigravity/catalogue/2026-11-28_tabular_fair_comparison_v1__label_v3_2"
```

## 2b. pt10: LightGBM, CPU deterministic (the replacement for the CUDA fits)

```bash
# Mac: copy the bundles (v3.2 = default; v3.1 only for tests_gpu, which reproduces the week-9 sweep on its cohort), the audit sweep
# reference (used by tests_gpu), the scripts and the frozen model.py (its SHA-256 is checked on import)
ssh pt10 'mkdir -p ~/astro-tfc-20261128/outputs/audit ~/astro-tfc-20261128/frozen'
rsync -a "$RUN/scripts" "$RUN/tests_gpu" pt10:~/astro-tfc-20261128/
rsync -a "$RUN/outputs/inputs_v3_2" "$RUN/outputs/inputs" pt10:~/astro-tfc-20261128/outputs/
rsync -a "$RUN/outputs/audit/week9_sweep_validation_metrics.csv" pt10:~/astro-tfc-20261128/outputs/audit/
rsync -a "$ROOT/Runs/2026-11-21_week9_maruccia/scripts/model.py" pt10:~/astro-tfc-20261128/frozen/model.py
```

```bash
# pt10 (the week-9 runtime has LightGBM 4.6.0 with CUDA; used read-only, nothing is installed)
cd ~/astro-tfc-20261128 && export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
PY=~/astro-week9-pilot-20261121/runtime/bin/python
$PY -B scripts/02_fit_tabular.py --dry-run --comparators lgbm_frozen lgbm_logloss_optimal      # prints the exact parameters
$PY -B -m pytest -p no:cacheprovider tests_gpu -q 2>&1 | tee outputs/tests_gpu.log             # LightGBM fit tests, not counted
$PY -B scripts/02_fit_tabular.py --tasks presence binary_class \
    --feature-sets full no_midir_derived herschel_photometry_only \
    --comparators lgbm_frozen lgbm_logloss_optimal --device cpu --jobs 4 --cpu-repeats 2
$PY -B scripts/02_fit_tabular.py --tasks presence --feature-sets full --p1-modes n_classified n_eligible_non_excess \
    --comparators lgbm_frozen lgbm_logloss_optimal --device cpu --jobs 4 --cpu-repeats 2
```

`--cpu-repeats 2` fits every configuration twice and aborts if the two probability vectors are not bit-identical
(`outputs/preds/cpu_determinism_check.json`). The three seeds give the same model with these parameters (no bagging or feature
sub-sampling), so for LightGBM "seed 42" and "3-seed mean" are expected to coincide; the harness fits all three anyway and the
aggregator reports both.

```bash
# optional 2c, pt10 only: how much the frozen CUDA presence model moves between identical fits (separate directory)
$PY -B scripts/02_fit_tabular.py --tasks presence --feature-sets full --comparators lgbm_frozen \
    --device cuda --cuda-repeats 3 --jobs 4 --out-dir outputs/preds_cuda       # fewer than 3 repeats is refused
# copy back (Mac): predictions, and the saved models into the repository's Models/ (manifest rewritten afterwards by 06_model_manifest.py)
rsync -a --exclude feature_set_aliases.json pt10:~/astro-tfc-20261128/outputs/preds_v3_2/ "$RUN/outputs/preds_v3_2/"
rsync -a pt10:~/astro-tfc-20261128/outputs/{preds_cuda,tests_gpu.log} "$RUN/outputs/"
mkdir -p "$ROOT/Models/round3_post_antigravity/catalogue"
rsync -a --exclude manifest.csv pt10:~/astro-tfc-20261128/Models/round3_post_antigravity/catalogue/ "$ROOT/Models/round3_post_antigravity/catalogue/"
```
(On pt10 the fit also checks the bundle against the receipt of the label version before fitting: the bundle copied above is
`outputs/inputs_v3_2`, the default of `--bundle-dir` for v3.2.  The CUDA-variance fits write to `--out-dir outputs/preds_cuda`; their
models, if saved, go to `outputs/preds_cuda/saved_models` because that out-dir is not the default one.)

## 3. Mac: aggregate and compare

```bash
nice -n 10 $PY -B scripts/03_aggregate.py                          # reads outputs/preds_v3_2, writes outputs/results_v3_2
# optional: add image_probe_v2 (or any later model) per (sample, task); the csv needs clump_id and a probability column for EXACTLY the
# shared validation clumps of the label version (v3.2: B presence 1809, B binary 436, A presence 1790, A binary 428; v3.1: 1806 / 436 /
# 1787 / 428); other cohorts are refused
nice -n 10 $PY -B scripts/03_aggregate.py --out-dir outputs/results_with_v2 \
    --external "B/presence:image_probe_v2 ResNet-18=<csv>:probability_class_1" \
    --external "B/presence:image_probe_v2 ConvNeXt-Tiny=<csv>:probability_class_1"
# the CUDA-variance fits, aggregated separately
nice -n 10 $PY -B scripts/03_aggregate.py --preds-dir outputs/preds_cuda --out-dir outputs/results_cuda
$PY -B scripts/05_provenance.py                                      # add --label-version v3.1 for a round-2 run
nice -n 10 $PY -B -m pytest -p no:cacheprovider tests -v > outputs/tests.log 2>&1
```

## Expected outputs

Sanity counts for the full command set above: `per_seed_metrics.csv` has **188** rows (presence: 6 samples/feature-set cells x 14 fits
= 84, plus P1 modes 2 x 2 samples x 14 = 56; binary class: 2 samples x 3 feature sets x 8 = 48) and `aggregated_metrics.csv` has
**168** rows (84 comparator keys x {seed42, mean3}); fewer or more means a stage was skipped or doubled.

| File (`outputs/results/`) | Content | What to read from it |
|---|---|---|
| `results.md` | header with the label version and its receipt; per sample x task x {seed42, mean3}: all tabular comparators (full feature set), constant, brightness-only control, ResNet-18, ConvNeXt-Tiny; then the image probe's own-training numbers as a secondary table.  Under v3.2 the four round-2 image rows (v3.1 labels) are scored on the clumps common to both cohorts (1806 of 1809 for B presence, 1787 of 1790 for A) and say so; a second table per aggregation rescored the tabular rows on exactly those clumps (`side_by_side_*_round2_intersection.csv`) is the like-for-like comparison | the side-by-side the user wants; log_loss, AP, ROC AUC, Brier, accuracy, macro_f1, and `log_loss_sklearn_eps` (the same log loss with scikit-learn's default clip; `log_loss` itself clips at 1e-15 like the image probes and the catalogue re-run; they differ only when a wrong probability is exactly 0 or 1) |
| `side_by_side_{B,A}_{presence,binary_class}_{seed42,mean3}.csv` | the same rows as csv (+ `n_val`, `seeds` columns) | |
| `m2_logloss_optimal_vs_frozen_{seed42,mean3}.csv` | per family, sample, task: log_loss-optimal minus frozen for every metric | negative `d_log_loss` = the macro_f1@0.5 selection cost log loss; on the original week-9 validation cohort the saved sweep gives -0.257 for LightGBM (`shallow` vs `original`, seed 42) and -0.014 (seed 42) / -0.027 (3-seed mean) for the forest (`leaf15` vs `original`) |
| `m4_feature_set_ablation.csv` | comparator x feature set x sample x task x aggregation with `d_*_vs_full` columns (both audit names for the 10-column set) | how much of the tabular skill is carried by the mid-IR-derived columns (`t_bol`, `l_bol`, `lratio`, `l_bol_over_mass`) |
| `p1_sensitivity.csv` | presence metrics with the P1 exclusions on, `d_*_vs_none` | only if the P1 runs were done; rows removed per sample/partition are in `outputs/audit/p1_counts.csv` |
| `aggregated_metrics.csv`, `per_seed_metrics.csv` | every fit; `sd_*` = sd over seeds; `n_seeds`, `n_repeats`, `seed_invariant`; both log-loss columns (`log_loss`, `log_loss_sklearn_eps`) | seed-42 versus 3-seed mean for every comparator |
| `image_probe_v1_own_training_on_shared_validation_*.csv`, `image_probe_v1_recorded_own_validation_*.csv` | the probe's saved predictions (its own training set) on the shared clumps; the probe's recorded scores on its own larger validation set | secondary only: different training set or cohort |

Already available now (stage 0, `outputs/audit_v3_2/` for v3.2, `outputs/audit/` for the v3.1 audit of 2026-11-28): `week9_sweep_validation_metrics.csv`
and `week9_selection_table.csv` (all 18 setting x seed combinations per task scored with every metric; label-independent), `audit_summary.json`
(selections, tie-flip counts, feature audit, label receipt), `missingness_by_split.csv` / `missingness_focus.csv`, `p1_counts.csv`,
`cohort_counts.csv`, `cohort_funnel.csv`. Smoke test of 2026-11-28 (v3.1 labels): `outputs/smoke/`; the v3.2 smoke test of 2026-11-29 was written to
a scratch directory (numbers in the README).

## Not covered by this plan (other work)

Image-side fixes (M1, M3, M5 bootstraps, cluster / spatial-block CIs), the upstream label changes (P1 mask, P2, P3, P4) and anything
on the held-out partition. The held-out partition is not scored by any stage here; that needs its own authorisation and a different
run.
