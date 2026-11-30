# Round-2 save-run: refit the round-2 models with their frozen settings and save them (infrastructure built and smoke-tested; the full run was executed on 2026-11-29 after the user's authorisation, see "Full run, executed 2026-11-29")

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-29.
Source chat/session: 0e292da3-fc25-47b4-8541-9c6bec4d61b9 (parent session).
Contributors and roles: Claude Sonnet subagent wrote and ran every script, test and smoke run in this directory, prepared the pt10 environment and ran the image-probe-v2 GPU tests; wrote this README. Supervisor: the Claude Code primary assistant (claude-opus-5-5; specified the task, the round-2 protocol in `Models/ROUNDS.md` section 5 and the rules). The user asked for LightGBM to be installed on pt10 and for the save-run to be built. Code imported or mirrored from earlier work, attribution unchanged: the frozen week-9 loader and model (`Runs/2026-11-21_week9_maruccia/scripts/model.py`), `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/{cr_common,02_catalogue_fit,03_probe_refit}.py` and `Runs/2026-11-27_image_probe_v1/scripts/{probe_lib,fit_probe}.py` (earlier Claude Sonnet subagents).
Independence: implementation, tests and smoke checks by the same agent. NOT an independent check.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this is a run directory, not a review; the supervisor may add an index entry).
Revision history: 2026-11-29, Claude Sonnet subagent: initial version. 2026-11-29 (later), Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: executed the full run, froze it, registered the models; added the section "Full run, executed 2026-11-29" and updated the status table; one test expectation changed (`tests/test_finalize_registry.py`: the storage label of a model above 5 MiB is now `release-pending`).

## Status in one table

| Item | State |
|---|---|
| (A) pt10 environment identified, rebuilt in `~/astro-r2save-20261129/venv`, CUDA LightGBM working, CPU deterministic LightGBM working | **done** (`env/`) |
| (A) image-probe-v2 GPU tests on pt10 | **24 passed, 0 failed, 0 skipped** (`env/image_probe_v2_gpu_tests.log`) |
| (B) save-run scripts (catalogue, probes, freeze), registry flag, tests | **written; 41 tests pass on the Mac (2 skipped: LightGBM), 25 on pt10 (18 repository-only tests skipped there)** (`env/tests_*.log`) |
| (B) smoke on pt10 (own cohort, binary class + presence, both families; 9 probe models) and on the Mac (the same 9 probe models) | **done**, outputs in the scratchpad / `~/astro-r2save-20261129/smoke`; reports in `smoke/` |
| (B) the FULL round-2 refit and save | **done 2026-11-29** (see "Full run, executed 2026-11-29"): 18 catalogue models and 90 probe models saved to `Models/round2_shared_clumps_2026-11-27/`, frozen in `FROZEN.json`, registered. |
| `Models/registry.csv`, `Models/README.md`, `.gitignore`, the two round-2 `README.md` files | **updated 2026-11-29** after the full run (`Models/ROUNDS.md` and `Reviews/` not touched) |

## Full run, executed 2026-11-29

Run on 2026-11-29 after the user approved training (train and validation only; test-partition scoring not approved; no held-out file was read, copied or scored). Exactly the commands of "The full run" below: stage 1 on pt10 in `~/astro-r2save-20261129/venv` (CUDA LightGBM 4.6.0, `lib_lightgbm.so` SHA-256 `77f73279...`; 10.7 s), stage 2 on pt10 in the probe venv (scikit-learn 1.5.2, scipy 1.14.1; 71 s), models and manifests copied back, `03_finalize.py` (dry run: 126 models, no problem; then `--write-frozen`), `.gitignore` lines for the three presence forests above 5 MiB, `build_registry.py`. Outputs: `outputs/01_catalogue_save.log`, `02_probe_save.log`, `catalogue_manifest.json`, `probe_manifest.json`, `SAVE_MANIFEST.json`, `cat_preds_refit/`; freeze record `Models/round2_shared_clumps_2026-11-27/FROZEN.json` (SHA-256 `7ad3f953...ede`).

**Catalogue (18 models), refit against round 2's saved validation predictions:**

| cohort | task | family | max abs diff vs round 2 | status | metric refit | metric round 2 |
|---|---|---|---:|---|---:|---:|
| own | presence | random_forest | 0.00e+00 | ok | log_loss 0.504371 | 0.504371 |
| own | presence | lightgbm | 7.61e-02 | reported | log_loss 0.743552 | 0.744160 |
| own | binary_class | random_forest | 2.22e-16 | ok | log_loss 0.569251 | 0.569251 |
| own | binary_class | lightgbm | 3.43e-09 | ok | log_loss 0.561337 | 0.561337 |
| own | mean_class | random_forest | 6.66e-16 | ok | rmse 0.420986 | 0.420986 |
| own | mean_class | lightgbm | 1.88e-09 | ok | rmse 0.418863 | 0.418863 |
| shared_B | presence | random_forest | 0.00e+00 | ok | log_loss 0.542117 | 0.542117 |
| shared_B | presence | lightgbm | 8.68e-02 | reported | log_loss 0.753391 | 0.753144 |
| shared_B | binary_class | random_forest | 2.22e-16 | ok | log_loss 0.567733 | 0.567733 |
| shared_B | binary_class | lightgbm | 4.00e-09 | ok | log_loss 0.559001 | 0.559001 |
| shared_B | mean_class | random_forest | 6.66e-16 | ok | rmse 0.420897 | 0.420897 |
| shared_B | mean_class | lightgbm | 1.89e-09 | ok | rmse 0.418622 | 0.418622 |
| shared_A | presence | random_forest | 0.00e+00 | ok | log_loss 0.503589 | 0.503589 |
| shared_A | presence | lightgbm | 1.20e-01 | reported | log_loss 0.778714 | 0.779089 |
| shared_A | binary_class | random_forest | 3.33e-16 | ok | log_loss 0.564588 | 0.564588 |
| shared_A | binary_class | lightgbm | 3.09e-09 | ok | log_loss 0.555894 | 0.555894 |
| shared_A | mean_class | random_forest | 6.66e-16 | ok | rmse 0.417737 | 0.417737 |
| shared_A | mean_class | lightgbm | 2.28e-09 | ok | rmse 0.417965 | 0.417965 |

Random forests exact to 6.7e-16; class-task LightGBM to 4.0e-9; the three presence LightGBM (CUDA, not bit-reproducible) differ from round 2's first fit by 0.076, 0.087 and 0.120. Their log loss against round 2's 20 repeats (mean, sd, min to max): own 0.74355 (0.74421, 0.00029, 0.74375 to 0.74480: 0.0002 below the minimum, z = -2.26, flagged, not a failure under the declared "reported" policy), shared_B 0.75339 (0.75313, 0.00028, 0.75256 to 0.75364: inside), shared_A 0.77871 (0.77862, 0.00029, 0.77798 to 0.77915: inside). The saved files were not re-drawn to land inside the range.

**Probes (90 models):** maximum absolute difference against round 2's validation predictions 0.0 for all 90 (v1: 48, refit_shared: 18, combos: 24; the 18 `refit_probe_own` entries are aliases of v1 files). All converged. **Registry:** 126 rows `validation_only`, 123 `git` and 3 `release-pending` (the presence forests, 23.2, 23.0 and 23.1 MB, asset set 2026-11-29b, not uploaded); `build_registry.py --check` passes. Total saved: 96 MB under `Models/round2_shared_clumps_2026-11-27/`.

## (A) The pt10 environment

**What ran round 2's catalogue fits.** `Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/env_catalogue.json` names `/home/yons/astro-week9-pilot-20261121/runtime/bin/python`: Python 3.11.18 (a `venv` on the miniconda3 environment `logos`), numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.3.0, LightGBM 4.6.0, joblib 1.2.0, Boruta 0.4.3, `lib_lightgbm.so` SHA-256 `77f73279...`. The same binary hash is in round 1's `training_environment.txt`, so rounds 1 and 2 used one environment. (The directory's `venv/` has no LightGBM; it is not the one that ran.)

**CUDA.** The LightGBM 4.6.0 pip wheel (manylinux) has no CUDA support. The round-2 library was built from the 4.6.0 sources with `-DUSE_CUDA=ON`, one GPU architecture (`86-real`, the RTX 3090), nvcc 12.8.93, gcc 13.3.0, cmake 3.28.3 (`~/astro-week9-pilot-20261121/native-build.log`, 22.5 MB) and copied over the wheel's library. The frozen configurations ask for `device = "cuda"` for the three LightGBM models and `"cpu"` for the forests. Driver 570.124.06, CUDA 12.8, RTX 3090 24 GB.

**The new venv** `~/astro-r2save-20261129/venv` (nothing else on pt10 was changed):

| | round 2 runtime | new venv |
|---|---|---|
| Python | 3.11.18 | 3.11.18 (same base interpreter, `~/miniconda3/envs/logos`) |
| numpy / pandas / scipy / scikit-learn / joblib | 1.26.3 / 2.1.4 / 1.11.4 / 1.3.0 / 1.2.0 | the same (installed with `pip --no-index` from the wheel directory `~/astro-week9-pilot-20261121/astro-week9-linux-wheels`, read only) |
| LightGBM | 4.6.0, CUDA lib `77f73279...` | 4.6.0, CUDA lib `77f73279...` (byte-identical) |
| `pip freeze` | | identical except `pytest 8.3.4`, `iniconfig`, `packaging`, `pluggy` (for the tests; `env/pip_freeze_diff.txt`) |

How LightGBM was obtained: first the official route, `pip install --no-deps --no-binary=lightgbm --config-settings=cmake.define.USE_CUDA=ON --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=86 lightgbm==4.6.0` (PyPI sdist; built in 3 min; LightGBM's CMake overrode the architecture list, giving a 125 MB multi-architecture library, SHA-256 `6cd58a1d...`, kept at `~/astro-r2save-20261129/lightgbm_pipbuild/`). It works, and gives the same results (below), but to be byte-for-byte what rounds 1 and 2 used, the round-2 `lib_lightgbm.so` (the user's own earlier build) was then copied over it. Either route is acceptable; if the round-2 file is ever missing, re-run the pip command above (`env/lightgbm_build.json`, `env/lightgbm_build_log_excerpt.txt`).

**Checks** (`scripts/00_check_env.py` -> `env/check_env_output.json`; `scripts/00b_presence_cuda_spread.py` -> `env/presence_cuda_spread_check.json`):

- `device_type='cuda'` trains on the RTX 3090 in the new venv; two identical CUDA fits of a small model differ by 1.2e-9 (not bit-identical, as in round 2).
- `device_type='cpu', deterministic=True, force_col_wise=True` (round 3's setting; what the frozen `model.py` uses for `device="cpu"`) works in the same venv and is bit-identical across repeats and `n_jobs` 1, 4, 8. A random forest is bit-identical across `n_jobs` 1 and 4 in the checks; with `n_jobs > 1` its predictions can still differ in the last bit between runs (trees are summed in a thread-dependent order: 2e-16 to 3e-16 was seen against round 2).
- 20 repeats of the frozen own-cohort presence LightGBM in the new venv: validation log loss 0.74433 +- 0.00034, against round 2's 20 repeats 0.74421 +- 0.00029 (the means differ by 0.37 pooled standard deviations); the largest prediction difference between two fits is 0.1238 in both sets. The CUDA numerics of the new venv are the same as in round 2.
- The pip-built multi-architecture library gives the same class-task agreement (2e-9 to 4e-9) and presence difference (0.086) as the byte-identical one.

**Is `~/astro-probe-20261127/venv` suitable for the image-probe-v2 GPU tests?** Yes, nothing needed installing (Python 3.10.15, torch 2.5.0+cu124, torchvision 0.20.0, pytest 8.3.4, CUDA available). The tests build torchvision networks with random weights, so no ImageNet weights were used or downloaded (the cached ones under `~/astro-probe-20261127/torch_home` were not needed). Only `scripts/`, `configs/` and `tests_gpu/` of `Runs/2026-11-28_image_probe_v2` were copied to `~/astro-r2save-20261129/probe_v2_gputests/`; nothing was written under `~/astro-probe-20261127` or in the v2 run. Result: **24 passed, 0 failed, 0 skipped in 6.6 s**, 12 of them parametrised over cpu and cuda (`env/image_probe_v2_gpu_tests.log`, `env/probe_venv_suitability.txt`).

**A second environment matters for the probes.** The round-2 linear probes (image probe v1 and the catalogue re-run's probe refits) were fitted with scikit-learn 1.5.2, scipy 1.14.1, numpy 1.26.4 (`Runs/2026-11-27_image_probe_v1/outputs/environment.json`), the stack of `~/astro-probe-20261127/venv`, not with the catalogue runtime. L-BFGS follows a different path in scikit-learn 1.3.0 / scipy 1.11.4 (the Mac, or the catalogue venv): refitting the logistic probes there differs from round 2 by up to 5.6e-3 in a predicted probability (ridge: exact). On the probe venv the refits reproduce round 2 **bit for bit**. Stage 2 therefore runs with `~/astro-probe-20261127/venv/bin/python` (read-only use; the CNN features it needs are on pt10 too, and their SHA-256 are checked).

## (B) What the save-run does

It refits the round-2 models with **no change of any setting** (labels v3.1, frozen configurations, seed 42; the inputs are the round-2 `pt10_inputs`, whose SHA-256 are pinned and checked) and saves every one. It reads train and validation clumps only: no script names or opens a test file (`read_input_csv` refuses a file name with a `test` token, membership and index files may hold only `train` / `validation`, the partition names come from `cr_common.PARTITIONS`; `tests/test_discipline.py` scans every script and runs a pipeline with decoy test files under an `open()` hook).

| Script | Where | What |
|---|---|---|
| `scripts/r2s_common.py` | both | pinned hashes of the originals and of every input, hash-checked import of the originals (`model.py`, `cr_common.py`, `probe_lib.py`), test-partition guards, no-pickle npz helpers, comparison policy |
| `scripts/00_check_env.py`, `00b_presence_cuda_spread.py` | pt10 | environment checks above |
| `scripts/01_catalogue_save.py` | pt10, new venv | the 18 catalogue fits (cohorts `own`, `shared_B`, `shared_A` x presence, binary_class, mean_class x lightgbm, random_forest), saved |
| `scripts/02_probe_save.py` | pt10 probe venv (also runs on the Mac) | the 90 probe models, saved as numeric npz |
| `scripts/03_finalize.py` | Mac | checks every file against the manifests, writes `FROZEN.json` (only with `--write-frozen`; default is a dry run) |
| `Models/tools/build_registry.py --round2-saved` | Mac | the registry flag (default off) |

`fit_one` and `predict` of stage 1 are the round-2 functions verbatim (`tests/test_originals.py` compares their syntax trees with `02_catalogue_fit.py`, which cannot be imported because it runs on import; the classifier constructors and the catalogue preprocessing of stage 2 are compared with `03_probe_refit.py` and `fit_probe.py` in the same way).

### The 18 catalogue models (stage 1) -> `Models/round2_shared_clumps_2026-11-27/catalogue/`

Per model `<cohort>__<task>__<family>`: `.joblib` (the `FittedMaruccia` object: a pickle), for LightGBM also `.lgbm.txt` (native text, safe to load), and `.json` (sidecar: configuration, preprocessing parameters, clump-list hashes, file hashes, checks, comparison with round 2). Registry ids `r2_catalogue_<cohort>_<task>_<family>`. Validation predictions of the refit go to `outputs/cat_preds_refit/`.

Checks built in: (1) the refit's validation predictions against `cat_preds/*.csv` of round 2 (same clump ids and labels required): random forests must agree to 1e-9, class-task LightGBM to 1e-6, presence LightGBM (CUDA, not bit-reproducible) is **reported, never a failure**, with its log loss placed in the spread of round 2's 20 repeats; (2) the native LightGBM text model, loaded again, reproduces the in-memory predictions (1e-12); (3) the joblib file is hashed, reloaded once (own output, hash checked first) and reproduces them (1e-12). Existing saved files are never overwritten (`--overwrite` for a deliberate redo). Exit status 3 if any check fails (the models are still written but must not be registered).

### The 90 probe models (stage 2) -> `Models/round2_shared_clumps_2026-11-27/image_probe_v1/`

| Group | n | Subfolder | What | Registry ids |
|---|---:|---|---|---|
| v1 | 48 | `v1_selected/` | every image-probe-v1 configuration (sample x network or control x feature set x validity x task) refit on the probe's own training clumps at the penalty selected in v1 | `r2_probe_v1_<stem>` |
| shared | 18 | `catrerun_refit_shared/` | the catalogue re-run's `refit_shared` fits (ResNet-18, ConvNeXt-Tiny field+target, brightness-only; shared-train clumps; the probe's selected penalty) | `r2_catrerun_refit_shared__<S>__<task>__<net>` |
| combo | 24 | `catrerun_combos/` | the exploratory linear combinations (catalogue block alone, + brightness, + ResNet-18, + ConvNeXt-Tiny) at the penalty the re-run selected on the shared-VALIDATION clumps | `r2_catrerun_combo_<name>__<S>__<task>` |
| alias | (18) | | the re-run's `refit_probe_own` entries are the same fit as 18 of the v1 models (the re-run's own pipeline check); they are registered as aliases of those files, not stored twice | `r2_catrerun_refit_probe_own__<S>__<task>__<net>` |

Together with the 18 catalogue models that is the **126 `not_saved` round-2 rows of `Models/registry.csv`**. Constant baselines have no weights and are not saved.

npz keys (numeric only, `np.load(path, allow_pickle=False)`): `coef (p,)`, `intercept ()`, `mu (p,)`, `sd (p,)`, `penalty ()`, `sk_param ()`, `penalty_index ()`, `n_train ()`, `n_iter ()`, `is_logistic ()`, `val_pred (n_val,)`, and for combos `cat_median (14,)`. Prediction for a raw feature row `x`: `x_std = (x - mu) / sd`; logistic `p = 1 / (1 + exp(-(x_std @ coef + intercept)))`; ridge `x_std @ coef + intercept`. Combo models take `x = [14 catalogue features (non-finite -> NaN, signed log1p on the first 12, NaN -> cat_median), then the feature block]`. The `.json` sidecar holds the feature-set id, penalty, `sk_param`, n_train, SHA-256 of the clump lists, the source feature files, and the comparison with round 2. A prediction recomputed from the saved arrays alone must equal scikit-learn's (checked for every model).

Loading examples (after checking the SHA-256 in the sidecar / `registry.csv`):

```python
import numpy as np
z = np.load(".../image_probe_v1/v1_selected/B__resnet18__field_target__none__presence.npz", allow_pickle=False)
p = 1 / (1 + np.exp(-(((F - z["mu"]) / z["sd"]) @ z["coef"] + float(z["intercept"]))))     # F: (n, 5120) raw CNN features

import lightgbm as lgb                       # catalogue LightGBM, native text (no pickle)
booster = lgb.Booster(model_file=".../catalogue/own__binary_class__lightgbm.lgbm.txt")
# x_scaled = (x[usable_features] - scaler_mean) / scaler_scale, both from the sidecar's "transform" block (NaN stays NaN)

import sys, joblib                           # the pickles: only with the hash checked, in the round-2 environment,
sys.path.insert(0, "Models/round1_original_cellD_2026-11-21/frozen_snapshot/scripts")      # with the frozen model.py importable as `model`
model = joblib.load(".../catalogue/own__binary_class__random_forest.joblib")
```

## Smoke results (what was actually run on 2026-11-29; none of it is the full run)

All smoke output went to the scratchpad and `~/astro-r2save-20261129/smoke`, never to `Models/`. Reports: `smoke/*.log`, `smoke/*_manifest_*.json`.

**Catalogue, pt10, new venv, cohort `own`, binary_class and presence, both families** (comparison with `cat_preds/own__*.csv` of round 2):

| Model | Max abs diff vs round 2 | Status | Other |
|---|---:|---|---|
| binary class, random forest | 3.3e-16 | ok | log loss 0.569251 = round 2 |
| binary class, LightGBM (CUDA) | 2.8e-9 (2.8e-9 to 4.7e-9 in 4 runs) | ok | log loss 0.561337 = round 2 |
| presence, random forest | 0.0 | ok | log loss 0.504371 = round 2 |
| presence, LightGBM (CUDA) | 0.0860 (0.0860 to 0.0868 in other draws) | reported (not bit-reproducible) | log loss 0.7442 in the final smoke (0.7434 to 0.7447 over the five draws made) against round 2's first fit 0.74416 and its 20 repeats 0.74421 +- 0.00029 (min 0.74375, max 0.74480); a refit differs from each of the 20 round-2 repeats by about 0.06 to 0.10 |

Native-text and joblib-reload checks: 0.0 in the final smoke (1e-12 is required; 2.2e-16 was seen once for a forest). File sizes of the own-cohort binary-class forest (1,177,781 B) and LightGBM (97,317 B) and the presence forest (23,227,861 B) equal those of the round-1 snapshot files (the hashes differ; not investigated).

**Probes** (9 models spread over the groups, both samples; the 3 `refit_probe_own` aliases were compared too):

| Where | Stack | Max abs diff vs round 2 | Status |
|---|---|---:|---|
| pt10, probe venv | scikit-learn 1.5.2, scipy 1.14.1 (the round-2 stack) | **0.0 for all 9** (logistic and ridge, all three groups) | ok |
| Mac | scikit-learn 1.3.0, scipy 1.11.4 | logistic 3.7e-4 to 5.6e-3 (7 models); ridge 1.3e-15 and 2.9e-15 (the 2 mean-class models) | reported (another stack) |

On the Mac the logistic iteration counts differ from those of the round-2 stack (for instance 78 against 50 for `B__brightness__brightness__none__binary_class`); the script marks the stack and reports the difference instead of failing. **So the full probe run belongs on pt10 with the probe venv.**

`03_finalize.py` and `build_registry.py --round2-saved` were exercised on the smoke subset in a scratch tree (`smoke/FROZEN_smoke_partial.json`, `smoke/build_registry_round2_saved_scratch.log`): 16 registry rows became `git` / `release-2026-11-29` rows with status `validation_only` and the committed registry still verified unchanged without the flag (`Models/tools/build_registry.py --check`: OK, 160 rows).

## The full run (exact commands; do NOT run before the user authorises it)

The pt10 working directory `~/astro-r2save-20261129/` is already prepared (venv, `inputs/`, `ref/`, `orig/`, `scripts/`). Steps 0 to 2 only write under it. `R` below is the repository root.

```sh
R="/Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI"
RUN="$R/Runs/2026-11-29_round2_save_v1"
M="$R/Models/round2_shared_clumps_2026-11-27"
cd "$RUN"

# 0. (Mac) code, inputs and the saved round-2 predictions to pt10 (idempotent; train and validation files only; no test file exists in any of them)
rsync -a --exclude __pycache__ scripts/ pt10:astro-r2save-20261129/scripts/
rsync -a "$R/Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/pt10_inputs/" pt10:astro-r2save-20261129/inputs/
rsync -a --include='*.csv' --exclude='*' "$R/Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/cat_preds/" pt10:astro-r2save-20261129/ref/cat_preds/
rsync -a "$R/Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/cat_preds_repeats/" pt10:astro-r2save-20261129/ref/cat_preds_repeats/
rsync -a "$R/Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/probe_preds/" pt10:astro-r2save-20261129/ref/probe_preds/
rsync -a "$R/Runs/2026-11-27_image_probe_v1/outputs/fits/" pt10:astro-r2save-20261129/ref/probe_v1/fits/
rsync -a "$R/Runs/2026-11-27_image_probe_v1/outputs/selected_configs.csv" pt10:astro-r2save-20261129/ref/probe_v1/
rsync -a "$R/Runs/2026-11-21_week9_maruccia/scripts/model.py" "$R/Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/cr_common.py" \
         "$R/Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py" pt10:astro-r2save-20261129/orig/

# 1. (pt10, new venv, CUDA) the 18 catalogue models; about 1 minute
ssh pt10 'set -o pipefail; cd ~/astro-r2save-20261129 && mkdir -p outputs && ./venv/bin/python scripts/01_catalogue_save.py \
  --inputs inputs --orig-dir orig --ref-preds ref/cat_preds --ref-repeats ref/cat_preds_repeats \
  --out models/catalogue --pred-dir outputs/cat_preds_refit --manifest outputs/catalogue_manifest.json 2>&1 | tee outputs/01_catalogue_save.log'

# 2. (pt10, probe venv = the round-2 probe stack, read-only use) the 90 probe models; about 3 minutes
ssh pt10 'set -o pipefail; cd ~/astro-r2save-20261129 && ~/astro-probe-20261127/venv/bin/python -I scripts/02_probe_save.py \
  --export-dir ~/astro-probe-20261127/export --meta-dir ~/astro-probe-20261127/export --features-dir ~/astro-probe-20261127/features \
  --fits-dir ref/probe_v1/fits --selected-configs ref/probe_v1/selected_configs.csv --cat-inputs inputs --ref-probe-preds ref/probe_preds \
  --orig-dir orig --out models/image_probe_v1 --manifest outputs/probe_manifest.json 2>&1 | tee outputs/02_probe_save.log'

# 3. (Mac) bring the models and manifests back; this is the first write under Models/round2_...
rsync -a pt10:astro-r2save-20261129/models/catalogue/    "$M/catalogue/"
rsync -a pt10:astro-r2save-20261129/models/image_probe_v1/ "$M/image_probe_v1/"
rsync -a pt10:astro-r2save-20261129/outputs/ "$RUN/outputs/"

# 4. (Mac) verify every file against the manifests, then freeze
PY=/Users/vold/opt/anaconda3/bin/python3
$PY scripts/03_finalize.py                    # dry run; expects 18 + 48 + 18 + 24 (+ 18 aliases) models, no failed check
$PY scripts/03_finalize.py --write-frozen     # writes $M/FROZEN.json and outputs/SAVE_MANIFEST.json; prints the .gitignore lines
```

Each stage prints one line per model with the maximum absolute difference against round 2 and the status; the manifests record environment, code and input hashes. Exit status 3 means a check failed (look for `<-- CHECK FAILED`); do not freeze then. Expected: random forests 0 to ~1e-15 (ok), class-task LightGBM about 2e-9 to 5e-9 (ok), presence LightGBM about 0.06 to 0.12 (reported) with log loss inside or near round 2's spread (0.7437 to 0.7448 for `own`), all probes 0.0 (ok).

**Expected files.** Catalogue: 18 `.joblib`, 9 `.lgbm.txt`, 18 `.json` (about 90 MB in all, of which the three presence forests are about 23 MB each). Probes: 90 `.npz` and 90 `.json` (about 9 MB). `outputs/` gets both manifests, `SAVE_MANIFEST.json`, the logs and the 18 refit prediction files. Total about 100 MB; only 3 files exceed 5 MiB (the presence forests of the three cohorts).

## After the run: register the models (the protocol of `Models/ROUNDS.md` section 5: save, then freeze, then commit, all before any test file is copied to a scoring machine)

1. Add the printed `.gitignore` lines (the three `presence_random_forest.joblib` above 5 MiB; `build_registry.py` refuses a large file that is not ignored). They then travel in release asset set `release-2026-11-29` (upload and verify as for the earlier large files).
2. `python3 Models/tools/build_registry.py --round2-saved` verifies every file in `FROZEN.json` (existence, SHA-256, size) and rewrites `registry.csv`: the 126 round-2 rows become storage `git` (or `release-2026-11-29` above 5 MiB), status `validation_only`, with the comparison with round 2 in the notes. `--round2-saved --check` verifies without writing. From then on keep using the flag (without it the tool would rewrite the rows as `not_saved`; fold it into the tool's default when the user wishes).
3. Update by hand (not done here): `Models/README.md` (row counts and the "Known gaps" bullets), the two round-2 placeholder `README.md` files (they still say "not saved"), `Models/ROUNDS.md` section 2 if it is to record the save date, and `Reviews/AUTHORSHIP.md` if this run is to be indexed.
4. Commit (the user), then, and only then, copy test files to a scoring machine. `FROZEN.json` is the freeze: a later change of any listed file is a bug and `build_registry.py` will say so.

## Tests

`tests/` (pytest; synthetic and static; no project data and no test partition): `env/tests_mac.log` **41 passed, 2 skipped** (the skipped two need LightGBM, which the Mac does not have); `env/tests_pt10.log` **25 passed, 18 skipped** (the skipped 18 need the repository's `Runs/`; the two LightGBM tests passed there). Between the two machines every one of the 43 tests ran. Run: `python3 -m pytest tests -p no:cacheprovider -q` (Mac, from this directory), or on pt10 `cd ~/astro-r2save-20261129 && ./venv/bin/python -m pytest tests -p no:cacheprovider --basetemp=$HOME/astro-r2save-20261129/pytest_tmp -q`.

| File | Covers |
|---|---|
| `test_discipline.py` | no script names a test partition; guards refuse `test` paths and partitions; decoy test files are never opened (full synthetic catalogue run under an `open()` hook); default save targets are the two round-2 model directories; no write target under `Runs/` originals or `Models/round1*`; npz writer refuses pickles; no overwrite |
| `test_originals.py` | pinned hashes equal the files and the recorded provenance; `fit_one` / `predict`, the classifier constructors and `preprocess_catalogue` equal the round-2 code; the selection rule and config labels equal the probe's `aggregate.py`; the 48 selected penalties of the real probe run are reproduced from the fit jsons; the 18 aliases equal the 18 `refit_probe_own` files |
| `test_catalogue_save.py` | save, hashes, sidecar, reload, exact agreement and mismatch detection (forests); overwrite refusal; tampered `model.py` rejected; LightGBM native text and CPU determinism (pt10); comparison policy table |
| `test_probe_save.py` | all three groups on a synthetic probe world against plain scikit-learn references (exact); npz has no pickles; prediction from the saved arrays alone; the combo recipe from raw catalogue rows; other-stack handling; overwrite refusal; a test clump in the index is rejected |
| `test_finalize_registry.py` | freeze: dry run, partial refused, written once, every file hashed, stray file and failed manifest block it, missing references block it; registry flag: rows, storage by size, changed or missing files, absent `FROZEN.json`, default registry unchanged |

## Deviations, limits and what was not done

- **The saved presence LightGBM models are not round 2's first fits.** The CUDA build is not bit-reproducible (differences up to 0.12 between identical fits, in round 2 and now); each saved model is one more draw from the same spread. `FROZEN.json` and the registry notes say so, and the sidecars record the refit's log loss against round 2's repeats. Round 3 uses `device_type='cpu', deterministic=True`, which is reproducible (checked).
- **The class-task LightGBM and forest models agree with round 2 to about 1e-9 and 1e-15**, not bit for bit (CUDA atomics; thread-order summation in the forests).
- **The probes reproduce round 2 only on the probe venv's stack** (pt10). On the Mac they differ by up to 5.6e-3.
- **The CNN features, the probe export (brightness arrays, validity) and the probe fits are not in git**; stage 2 reads them from pt10 (`~/astro-probe-20261127`), verified by SHA-256 against the round-1 probe provenance (the brightness and validity files were also fetched to the Mac scratchpad for the Mac smoke and match `export_sha256_mac.txt`).
- **The combination models (24) are exploratory** and were fitted at a penalty chosen on the shared-validation clumps (as in round 2); saving them does not make them a selection.
- The `refit_probe_own` registry rows (18) alias v1 files: one file, two registry ids.
- **Not done:** the full run; any edit of `.gitignore`, `Models/registry.csv`, `Models/README.md`, `Models/ROUNDS.md`, the round-2 placeholders, `Reviews/AUTHORSHIP.md`; a comparison of the refit forests with the round-1 snapshot forests (same byte sizes; loading the round-1 pickles was not needed for this task); installing anything outside `~/astro-r2save-20261129/venv`; no commit or push.
- **The only existing file edited** is `Models/tools/build_registry.py` (the opt-in `--round2-saved` flag and `saved_round2()` / `load_round2_frozen()`; default behaviour unchanged, `--check` verified). No file under `Runs/` (other than this new directory) or `Models/round1*` was touched.
- Leftovers on pt10, all inside `~/astro-r2save-20261129/` and safe to delete after the full run: `smoke/`, `probe_v2_gputests/`, `lightgbm_pipbuild/` (the 125 MB multi-architecture library; keep until the round-2 library is considered safe), `env_*.json`, `*.log`, `build_lgbm.sh`. Temporary files I created in `/tmp` were removed.
