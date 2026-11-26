# TabPFN v2 (in-context, no gradient training) on the Cell D tasks

Code written 2026-11-26 by a Claude Code subagent (model per its system prompt; launched with model=sonnet, effort=xhigh; session ID unknown). This is tooling, not a review.

## Purpose

Score the official pretrained TabPFN v2 on three tabular tasks of the project, using the frozen spatial split, and compare it with the earlier Cell D benchmarks. Configuration for all tasks: cell D, buffer 0 arcmin, base feature set (14 features), `complete_physical=True`, loader `Runs/2026-11-21_week9_maruccia/scripts/data.py::load_split` (which verifies the SHA-256 of every input).

| task | target | rows train / validation / test |
|---|---|---|
| `classification` | binary class (mean YSO class > 1.5) | 2,199 / 437 / 649 |
| `regression` | mean class in [1, 2], prediction clipped to [1, 2] | 2,199 / 437 / 649 |
| `presence` | `has_detected_yso` 0/1 | 10,284 / 1,815 / 2,464 |

Positive rate: classification 0.417 train, 0.320 validation, 0.425 test. Presence 0.214, 0.241, 0.263. Mean class 1.452, 1.372, 1.485.

TabPFN is not fitted by gradient descent. "Fit" stores the training rows as the in-context set; the pretrained transformer does all the work at prediction time.

## What was run

- **Where:** pt10 (RTX 3090, 24 GB, driver 570.124.06). Work directory `~/astro-tabpfn-20261126/` only.
- **Model:** `tabpfn` 10.2.0 from PyPI, `ModelVersion.V2` via `TabPFNClassifier/TabPFNRegressor.create_default_for_version(ModelVersion.V2, ...)` with `model_path` pointing at the downloaded v2 files. The files are what 10.2.0 selects for V2 (`ModelSource.get_classifier_v2()/get_regressor_v2().default_filename`, asserted in `fetch_checkpoints.py`):
  - classifier (also used for `presence`): `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, SHA-256 `cf8c519c...0e49`, 29,009,539 bytes (repo `Prior-Labs/TabPFN-v2-clf`);
  - regressor: `tabpfn-v2-regressor.ckpt`, SHA-256 `2ab5a07d...0736`, 44,390,977 bytes (repo `Prior-Labs/TabPFN-v2-reg`).
  - Both hashes equal the Hugging Face LFS object ids read from the official API. Full values in `outputs/checkpoint_hashes.txt/.json`. Neither repo is gated (`gated: false` in the API), so no login, token or terms acceptance was involved. Both repos carry the custom `priorlabs-1-1` licence (`license: other`). Repo commits at 2026-11-26: clf `275f19d2add9c2c0de38f9ebaded3856599fa2e7`, reg `02a44705ff7790b50cded404bc59adb94da456a1` (read from the API; the files were fetched by file name from the mirror's `main`, and their hashes match).
- **Settings:** TabPFN v2 defaults except `n_estimators` (grid), `random_state` (seed), `device="cuda"`, the explicit `model_path`, and `ignore_pretraining_limits=True` for one presence arm. Package defaults left as they are: `softmax_temperature="auto"`, `average_before_softmax="auto"`, `inference_precision="auto"`, `fit_mode="fit_preprocessors"`, `memory_saving_mode="auto"`, `n_preprocessing_jobs=1`. Features go in as the raw `float64` matrix from `load_split`; NaNs are passed through. `outputs/input_check.json` shows no infinities and 2,373 / 392 NaN cells (classification and regression, train / validation), 16,208 / 2,474 (presence).
- **Context** = the training partition only.

## Protocol (blinded)

1. `scripts/inspect_inputs.py`: row counts and NaN/inf counts of train and validation features. No test data.
2. `scripts/select_config.py`: validation-only selection, 3 seeds (`random_state` 42, 17, 103). Grid `n_estimators` in {4, 8, 16, 32}. Presence also compares the context: all 10,284 rows with `ignore_pretraining_limits=True`, or a seeded random 10,000-row subsample (limits left at default; the subsample is `np.random.RandomState(seed).choice(10284, 10000, replace=False)` with `seed` the TabPFN `random_state`, so each seed draws its own subsample). 12 + 12 + 24 = 48 fits, 0 failures. Rule: lowest 3-seed mean log loss (classification, presence) or MSE of the [1, 2]-clipped prediction (regression); ties to the earlier grid entry.
3. `scripts/freeze.py`: wrote `FROZEN.json` at 2026-11-26T12:54:18Z (20:54 local on pt10). It refuses to run if any test-named file exists under the project root; none existed (`test_files_under_root_at_freeze: []`). It records the SHA-256 of `score_frozen.py`, `common.py`, `select_config.py`, `freeze.py`, the project loader, `selection_trials.csv` and both checkpoints.
4. Only after that, the buffer-0 test files (`X_/y_/ids_test_buffer_0arcmin.csv`, `test_buffer_0arcmin.csv`) were copied to pt10, and `scripts/score_frozen.py` ran once. It re-verifies every recorded hash, refuses to overwrite `outputs/metrics.csv`, fits on train for each seed with the frozen config, and predicts validation and test.
5. `scripts/build_comparison.py` (run locally, after step 4) built the comparison.

The local copies of all four hashed scripts were checked to be byte-identical to the versions recorded in `FROZEN.json`. Validation scores in the final run reproduce the selection-stage validation scores exactly (max absolute difference 0.0 for all three tasks, 3 seeds), so TabPFN with a fixed seed was deterministic here.

## Selected configurations (3-seed validation mean +/- sd across seeds)

| task | selected | selection metric | value | runner-up |
|---|---|---|---|---|
| classification | `n_estimators=32`, all rows | log loss | 0.5642 +/- 0.0040 | n=4: 0.5667 |
| regression | `n_estimators=32`, all rows | MSE (clipped) | 0.18054 +/- 0.00022 | n=8: 0.18065 |
| presence | `n_estimators=32`, 10,000-row subsample, default limits | log loss | 0.47963 +/- 0.00122 | n=32 all rows with `ignore_pretraining_limits=True`: 0.47986 +/- 0.00077 |

All differences inside each grid are small: classification means range 0.564-0.574 with seed sd up to 0.015, regression MSE 0.1805-0.1810, presence 0.4796-0.4839. Presence all rows (ignoring the limit) vs the 10,000-row subsample is a near-tie (0.0002 log loss, well inside seed sd 0.001), so the choice of the subsample is by the stated rule, not a meaningful difference. Full grid in `outputs/selection_trials.csv` (per seed, with timing) and `outputs/selection_summary.csv`.

## Results

Metrics: accuracy at 0.5 (class 1 iff p > 0.5), log loss, average precision (AP), ROC AUC, macro F1, class-1 recall, mean predicted probability against the observed rate. Regression: RMSE and MAE of the clipped prediction, derived accuracy / ROC AUC from thresholding the clipped prediction at 1.5. TabPFN rows are the mean of the three seeds (per-seed values and sd: `outputs/metrics.csv`, `metrics.json`). The other models were re-scored from their saved per-row predictions with the same code; all 174 metric values that the earlier runs had stored (accuracy, log loss, AP, RMSE, MAE, macro F1, class-1 recall) agree with the re-scoring to 2e-15 (`outputs/comparison.csv`, columns `stored_value`, `abs_diff`). The constant baseline is the training base rate or mean.

Validation caveat: the benchmark models used validation for early stopping or configuration choice, so their validation numbers are optimistic. TabPFN used validation only to choose `n_estimators` (and the presence context arm). Test is the fair column. Confidence intervals were added later in the "Paired bootstrap" section below; the seed sd only measures TabPFN's own ensemble randomness, not test-set sampling error.

### Test

Classification (649 rows, observed rate 0.4253)

| model | log loss | AP | ROC AUC | acc@0.5 | macro F1 | class-1 recall | mean pred |
|---|---|---|---|---|---|---|---|
| **TabPFN v2** | **0.6580** | **0.6151** | **0.6616** | 0.6389 | 0.6287 | 0.5568 | 0.4271 |
| constant (train) | 0.6821 | 0.4253 | 0.5000 | 0.5747 | 0.3650 | 0.0000 | 0.4170 |
| linear | 0.6726 | 0.5804 | 0.6388 | 0.5901 | 0.5857 | 0.5725 | 0.4542 |
| random forest | 0.6645 | 0.5640 | 0.6368 | 0.6256 | 0.6132 | 0.5254 | 0.4531 |
| LightGBM | 0.6640 | 0.5852 | 0.6444 | **0.6425** | **0.6350** | 0.5870 | 0.4560 |
| gradient NN (3-seed mean) | 0.6789 | 0.5936 | 0.6439 | 0.6076 | 0.6035 | 0.5954 | 0.4696 |

Presence (2,464 rows, observed rate 0.2634)

| model | log loss | AP | ROC AUC | acc@0.5 | macro F1 | class-1 recall | mean pred |
|---|---|---|---|---|---|---|---|
| **TabPFN v2** | 0.5133 | **0.5918** | **0.7786** | **0.7834** | **0.6168** | 0.2357 | 0.1636 |
| constant (train) | 0.5835 | 0.2634 | 0.5000 | 0.7366 | 0.4242 | 0.0000 | 0.2138 |
| linear | 0.5273 | 0.5306 | 0.7493 | 0.7455 | 0.4811 | 0.0601 | 0.1986 |
| random forest | 0.5786 | 0.5403 | 0.7511 | 0.7711 | 0.5961 | 0.2142 | 0.1983 |
| LightGBM | 0.8141 | 0.4949 | 0.7181 | 0.7593 | 0.6060 | 0.2573 | 0.1427 |
| gradient NN (3-seed mean) | **0.5060** | 0.5672 | 0.7710 | 0.7706 | 0.5776 | 0.1798 | 0.1801 |
| hand-written (final) | 0.5392 | 0.4893 | 0.7481 | 0.7354 | 0.4559 | 0.0354 | 0.1682 |
| hand-written (v0) | 0.5939 | 0.3962 | 0.7132 | 0.7123 | 0.5210 | 0.1525 | 0.2109 |

Regression (649 rows, observed mean 1.4853)

| model | RMSE | MAE | mean pred | derived acc@1.5 | derived ROC AUC |
|---|---|---|---|---|---|
| **TabPFN v2** | **0.4449** | 0.4112 | 1.4804 | **0.6379** | **0.6536** |
| constant (train) | 0.4599 | 0.4306 | 1.4516 | 0.5747 | 0.5000 |
| linear | 0.4583 | 0.4187 | 1.4895 | 0.5855 | 0.6305 |
| random forest | 0.4571 | **0.4098** | 1.4947 | 0.6163 | 0.6356 |
| LightGBM | 0.4520 | 0.4106 | 1.4912 | 0.6210 | 0.6461 |
| gradient NN (3-seed mean) | 0.4590 | 0.4142 | 1.4966 | 0.5953 | 0.6400 |
| hand-written (final) | 0.4577 | 0.4115 | 1.5125 | 0.5948 | 0.6465 |
| hand-written (v0) | 0.4818 | 0.4423 | 1.6351 | 0.4268 | 0.5666 |

In the three test tables bold marks the best value in each column except mean pred and class-1 recall (class-1 recall depends on the 0.5 threshold, not only on ranking); the validation tables are not bolded. Derived columns come from thresholding the regression output; they are not classifier outputs. The classification and presence benchmark rows are probabilities from each model's saved predictions.

### Validation

Classification (437 rows, observed rate 0.3204)

| model | log loss | AP | ROC AUC | acc@0.5 | macro F1 | class-1 recall | mean pred |
|---|---|---|---|---|---|---|---|
| **TabPFN v2** | 0.5642 | 0.5826 | 0.7147 | 0.7346 | 0.6353 | 0.3357 | 0.3126 |
| constant (train) | 0.6469 | 0.3204 | 0.5000 | 0.6796 | 0.4046 | 0.0000 | 0.4170 |
| linear | 0.5921 | 0.5642 | 0.7112 | 0.7208 | 0.6615 | 0.4714 | 0.3445 |
| random forest | 0.5693 | 0.5769 | 0.6977 | 0.7346 | 0.6498 | 0.3786 | 0.3574 |
| LightGBM | 0.5613 | 0.5862 | 0.7165 | 0.7529 | 0.6849 | 0.4500 | 0.3551 |
| gradient NN (3-seed mean) | 0.5820 | 0.5797 | 0.7212 | 0.7292 | 0.6569 | 0.4214 | 0.3335 |

Presence (1,815 rows, observed rate 0.2408)

| model | log loss | AP | ROC AUC | acc@0.5 | macro F1 | class-1 recall | mean pred |
|---|---|---|---|---|---|---|---|
| **TabPFN v2** | 0.4796 | 0.4894 | 0.7493 | 0.7726 | 0.6024 | 0.2456 | 0.2274 |
| constant (train) | 0.5541 | 0.2408 | 0.5000 | 0.7592 | 0.4316 | 0.0000 | 0.2138 |
| linear | 0.4964 | 0.4799 | 0.7362 | 0.7785 | 0.5805 | 0.1899 | 0.2442 |
| random forest | 0.5044 | 0.4294 | 0.7156 | 0.7647 | 0.5945 | 0.2426 | 0.2722 |
| LightGBM | 0.7438 | 0.4125 | 0.6756 | 0.7532 | 0.6103 | 0.3066 | 0.1998 |
| gradient NN (3-seed mean) | 0.4845 | 0.4964 | 0.7460 | 0.7800 | 0.6312 | 0.3013 | 0.2675 |
| hand-written (final) | 0.5007 | 0.4502 | 0.7296 | 0.7686 | 0.5727 | 0.1899 | 0.2646 |
| hand-written (v0) | 0.6189 | 0.3164 | 0.6476 | 0.7008 | 0.5368 | 0.2197 | 0.3022 |

Regression (437 rows, observed mean 1.3721)

| model | RMSE | MAE | mean pred | derived acc@1.5 | derived ROC AUC |
|---|---|---|---|---|---|
| **TabPFN v2** | 0.4249 | 0.3961 | 1.4008 | 0.7307 | 0.7136 |
| constant (train) | 0.4515 | 0.4264 | 1.4516 | 0.6796 | 0.5000 |
| linear | 0.4331 | 0.3819 | 1.3671 | 0.7048 | 0.7010 |
| random forest | 0.4210 | 0.3785 | 1.3890 | 0.7300 | 0.7003 |
| LightGBM | 0.4189 | 0.3804 | 1.3913 | 0.7414 | 0.7106 |
| gradient NN (3-seed mean) | 0.4208 | 0.3741 | 1.3690 | 0.7300 | 0.7132 |
| hand-written (final) | 0.4195 | 0.3799 | 1.3794 | 0.7254 | 0.7131 |
| hand-written (v0) | 0.4867 | 0.4509 | 1.5881 | 0.3936 | 0.6597 |

The hand-written networks exist only for presence and regression. Hand-written, linear, gradient NN, random forest and LightGBM rows come from the earlier runs listed in `scripts/build_comparison.py`; I did not rerun any of them.

## Observations (all from the numbers above)

- **Test, strongest and weakest cases.** TabPFN has the best test log loss, AP and ROC AUC for classification and the best RMSE for regression. For presence it has the best AP, AUC, accuracy and macro F1 but its log loss (0.513) is behind the gradient NN (0.506). For regression MAE it is 0.0014 behind the random forest. The margins between the top models are small, and no uncertainty on them was estimated.
- **Presence calibration on test.** TabPFN's mean predicted probability is 0.164 against an observed 0.263, an under-prediction of about 0.10 (validation: 0.227 against 0.241). The other models also under-predict on test (mean predictions 0.14 to 0.21), and the hand-written note from the earlier run records the same shift. The train, validation and test positive rates are 0.214, 0.241 and 0.263. The ranking (AUC 0.779) holds up better than the probabilities, which is why log loss is not first while AP and AUC are.
- **Class-1 recall at 0.5 is low for presence** (0.236 test, mean over seeds), as for most other models. Only about 191 of 2,464 test rows (7.7%, from the mean confusion counts) get p > 0.5 against 649 observed positives, which is consistent with a threshold effect combined with the under-prediction above. I did not tune a threshold.
- **Regression clipping did nothing.** 0 of 437 validation and 0 of 649 test predictions fell outside [1, 2] for any seed. Raw predictions span 1.18 to 1.72 (validation) and 1.21 to 1.81 (test) while observed values span 1.0 to 2.0, so TabPFN is conservative at the extremes. Raw MSE equals clipped MSE.
- **Classification calibration** is close on both splits (mean predicted 0.313 / 0.427 against observed 0.320 / 0.425).
- **Presence row limit.** The 10,284-row context is 284 rows above TabPFN v2's documented 10,000-sample limit. Using all rows with `ignore_pretraining_limits=True` ran without errors and gave a validation log loss within 0.0002 of the 10,000-row subsample, which was the arm the rule selected. The test numbers above use that subsample (a different random subset per seed). I did not score the ignore-limits arm on test, since it was not selected.
- **Seed noise.** TabPFN's 3-seed sd on test is 0.005 (classification log loss), 0.007 (presence log loss) and 0.0002 (regression RMSE). For the log-loss comparisons that is the same size as the gap to the next-best model (0.006 ahead of LightGBM in classification, 0.007 behind the gradient NN in presence); for regression RMSE the gap to LightGBM (0.007) is much larger than the seed sd. None of this speaks to sampling error of the 649-row and 2,464-row test sets.
- **Cost.** Everything is cheap: fit 0.6 s (classification), 1.2 s (regression), 2.0 s (presence); prediction of the 649-row test set takes 1.7 s, and of the 2,464-row presence test set 14 s. Peak GPU memory 1.0 GB (presence).

## Timing and compute

- Sum of fit + predict wall-clock, from `outputs/selection_trials.csv` and `outputs/timing.csv`: selection 204.4 s (classification 13.0, regression 16.2, presence 175.2) plus final scoring 112.4 s, **316.8 s (5.3 min) in total**. Process wall-clock was about 3 min for selection and 115 s for scoring, including data loading and model loading. Per fit/predict timings per seed: `outputs/timing.csv` (final) and `selection_trials.csv` (selection).
- Peak allocated GPU memory 0.97 GB in selection, 1.0 GB in scoring. The GPU was otherwise idle (407 MiB used by other processes before the run).

## Environment and installs (details in `outputs/environment.txt`, `package_source.txt`)

- Python **3.10.15**, not the preferred 3.11 (deviation). Reason: `tabpfn` 10.2.0 needs torch >= 2.5, and the only such CUDA torch I found on pt10 is torch 2.5.0+cu124 in the existing conda env `~/miniconda3/envs/comfyui` (Python 3.10). The envs I checked besides it (`~/myenv`, the stable-diffusion-webui-forge venv and conda env) have torch 2.3.1; the `logos` conda envs were not checked. The new venv `~/astro-tabpfn-20261126/venv` was created from that interpreter with `--system-site-packages`, so torch, numpy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, scipy 1.14.1 and other base packages are imported read-only from that env. Only 10 packages were installed into the venv: tabpfn 10.2.0, lightgbm 4.7.0, skrub 0.10.1, narwhals, pydantic-settings, typing_extensions 4.16.0, pydot, python-dotenv, cloudpickle, typing-inspection. A find for files modified in the last 150 minutes under that conda env, `~/myenv` and the existing `~/astro-week9-pilot-20261121` returned nothing. pip used its default cache `~/.cache/pip` (not inspected afterwards).
- Downloads: pip packages about 5.7 MB; no torch download; checkpoints 73.4 MB (29.0 MB + 44.4 MB). The work directory on pt10 is about 166 MB (venv 47 MB plus checkpoints, data copies, outputs).
- CUDA torch 2.5.0+cu124 (CUDA 12.4, cuDNN 9.1), GPU RTX 3090, driver 570.124.06, capability 8.6.
- Checkpoints were fetched through `HF_ENDPOINT=https://hf-mirror.com`, because `huggingface.co` times out from pt10 (the same endpoint is exported in pt10's `~/.bashrc`). They were then hash-checked against the official Hugging Face hashes, so the endpoint does not affect what was used. The fetch script sets `HF_HOME` to a scratch location and `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, so the Hugging Face token cache of the pt10 account (`~/.cache/huggingface/token`, untouched) was not used.
- `tabpfn` 10.2.0 wheel SHA-256 `a685df80...7e1a`, equal to the PyPI-published digest; this was checked on a separate `pip download`, not on the installed copy.
- The package reads a `.env` in the working directory (pydantic-settings); none was present.

## Deviations and caveats

1. **Python 3.10 instead of 3.11**, venv layered on an existing conda env (see above).
2. **Checkpoint choice.** "TabPFN v2" here means what `tabpfn` 10.2.0 selects for `ModelVersion.V2`. For the classifier this is the fine-tuned `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, not the original January 2025 `tabpfn-v2-classifier.ckpt` (SHA-256 `f65a3568...f435f`), which I did not evaluate. The regressor default is `tabpfn-v2-regressor.ckpt`. I did not verify whether the 10.2.0 inference code reproduces the original v2 release code in every detail.
3. **Hugging Face mirror** instead of huggingface.co (hash-verified; see above).
4. **Interrupted session.** A network drop during the run killed my connection but not the remote jobs. After it I checked `selection_trials.csv` (48 rows, 0 errors, no process running) and continued without rerunning the selection. The freeze, scoring and environment capture were launched detached (`setsid nohup`) and polled.
5. **Exposure before freezing.** On the instruction of the caller I read `Runs/2026-11-21_handwritten_nn/RESULTS.md` before selection. It contains benchmark validation and test numbers. The TabPFN grid was fixed in advance and choices used only validation numbers of this run, but I cannot claim the benchmark numbers had no influence on my expectations. I opened the benchmark metrics files only after the test scoring.
6. **Per-seed subsample for presence** (a design choice, since the brief only said "a seeded random 10,000-row subsample").
7. `scripts/freeze.py` and `score_frozen.py` are one-shot guards, not security controls: the test partition files sit on the local Mac under the project root and were copied to pt10 by hand after the freeze.
8. `mixed_MAE` in the earlier `Runs/2026-11-21_cell_D_neural/metrics.csv` has no counterpart here and is not compared.
9. No hyperparameter outside the stated grid was explored. In particular I did not try other v2 checkpoints, softmax temperature, preprocessing or finetuning.

## Files

```
FROZEN.json                      selected configs, timestamp, SHA-256 of scripts / loader / trials / checkpoints
scripts/common.py                loader wrapper, model factory, fit/predict timing, metrics
scripts/fetch_checkpoints.py     download + SHA-256 verification (run on pt10)
scripts/inspect_inputs.py        NaN / inf check of train + validation features
scripts/select_config.py         validation-only grid (resumable)
scripts/freeze.py                selection rule -> FROZEN.json
scripts/score_frozen.py          one-shot validation + test scoring
scripts/capture_environment.py   writes outputs/environment.txt
scripts/build_comparison.py      joins with the earlier benchmarks (local, after test scoring)
outputs/selection_trials.csv     every (task, config, seed) validation fit, with timing and metrics
outputs/selection_summary.csv    3-seed means, ranks, selected flag
outputs/metrics.csv, metrics.json   per-seed, mean, sd; constant baselines; confusion counts
outputs/predictions_{task}_{split}.csv   clump_id, y, per-seed predictions (+ raw_seed* for regression), constant
outputs/timing.csv               fit / predict wall-clock per task and seed, peak GPU memory
outputs/comparison.csv           long format: task, split, model, seed, metric, value, stored_value, abs_diff
outputs/comparison_wide.csv      seed-mean key metrics per model
outputs/environment.txt, package_source.txt, checkpoint_hashes.txt/.json, input_check.json, logs/
```

## Commands

On pt10, from the project-root mirror `~/astro-tabpfn-20261126/project` (it holds the `Runs/...` input files at their original relative paths) with the venv interpreter and `TABPFN_V2_CKPT_DIR=~/astro-tabpfn-20261126/checkpoints`:

```sh
export TABPFN_V2_CKPT_DIR=$HOME/astro-tabpfn-20261126/checkpoints
PY=$HOME/astro-tabpfn-20261126/venv/bin/python
S=Runs/2026-11-26_tabpfn_v2/scripts
HF_ENDPOINT=https://hf-mirror.com $PY -I $S/fetch_checkpoints.py
$PY -I $S/inspect_inputs.py
$PY -I $S/select_config.py            # validation only
$PY -I $S/freeze.py                   # writes FROZEN.json; refuses if test files are present
# only now copy X_/y_/ids_test_buffer_0arcmin.csv and spatial test_buffer_0arcmin.csv into place
$PY -I $S/score_frozen.py             # one shot
$PY -I $S/capture_environment.py
```

Locally, from the project root (any Python with pandas and scikit-learn; used `/Users/vold/opt/anaconda3/bin/python3`, pandas 2.1.4, scikit-learn 1.3.0):

```sh
python Runs/2026-11-26_tabpfn_v2/scripts/build_comparison.py
```

Installation on pt10: `~/miniconda3/envs/comfyui/bin/python3.10 -m venv --system-site-packages venv && venv/bin/python -m pip install tabpfn`.

## Paired bootstrap

Code and analysis written 2026-11-26 by a Claude Code subagent (model per its system prompt; launched with model=sonnet, effort=xhigh; session ID unknown). This is analysis tooling and output, not a review. It was run locally from the saved per-row test predictions; nothing was refitted or re-scored on the GPU. It adds uncertainty estimates for the test comparison above; the earlier statement in "Results" that no confidence intervals were computed describes the state before this section and was left unchanged.

**Method.** `scripts/bootstrap_test.py`, B = 10,000, seed 20261126 (`numpy.random.default_rng`, a fresh generator per task and level), same resample for every model in a replicate (paired). Primary = cluster bootstrap over test components (`shared_entity_component_id` from `load_split(..., "test", "D", 0, allow_test=True)`); secondary = clump (row) bootstrap. For TabPFN and the gradient NN each replicate uses the mean over the three seeds of the per-seed metric. Percentile 95% intervals. Difference = TabPFN minus comparator; for log loss, RMSE and MAE negative favours TabPFN, for AP, ROC AUC and acc@0.5 positive favours TabPFN. Comparators: constant, linear, random forest, LightGBM, gradient NN and (presence, regression) hand-written final; the hand-written v0 model is not included.

**Checks.** Rows were aligned on `clump_id` with identical ID sets and identical `y` asserted for every file. All 66 full-sample test values used (6 to 7 models per task, 2 to 4 metrics) reproduce `outputs/comparison_wide.csv` with max absolute difference 4.4e-16 (limit 1e-9). The weighted-resample metric code matches sklearn on explicit index resampling (first 20 replicates of every task and level, max difference 5.9e-15), and the full script rerun gave byte-identical outputs. No replicate had an undefined metric (0 of 10,000 for every task, level and metric). The Week 9 copies of the random forest and LightGBM predictions agree with the cell_D_neural copies to at most 4.4e-16.

**Components in the test sets.** classification 628 components for 649 rows, regression the same 628 (identical rows and components), presence 2,393 for 2,464 rows. The largest component has 3 rows in every task (classification/regression: 609 / 17 / 2 components of 1 / 2 / 3 rows; presence 2,327 / 61 / 5). The cluster and clump interval widths therefore differ little: across all 56 difference intervals the cluster width divided by the clump width ranges from 0.973 to 1.054 (median 1.009).

**Primary comparison** (best non-TabPFN model on test for each task and metric; difference = TabPFN minus comparator; "P better" is the fraction of cluster-bootstrap replicates in which TabPFN is strictly better):

| task | metric | primary comparator | TabPFN | comparator | diff | 95% CI cluster | 95% CI clump | P better |
|---|---|---|---|---|---|---|---|---|
| classification | log loss | LightGBM | 0.6580 | 0.6640 | -0.0060 | [-0.0200, +0.0080] | [-0.0192, +0.0076] | 0.801 |
| classification | AP | gradient NN | 0.6151 | 0.5936 | +0.0214 | [+0.0007, +0.0428] | [+0.0004, +0.0428] | 0.978 |
| classification | ROC AUC | LightGBM | 0.6616 | 0.6444 | +0.0172 | [+0.0008, +0.0342] | [+0.0008, +0.0339] | 0.980 |
| classification | acc@0.5 | LightGBM | 0.6389 | 0.6425 | -0.0036 | [-0.0234, +0.0166] | [-0.0236, +0.0164] | 0.368 |
| presence | log loss | gradient NN | 0.5133 | 0.5060 | +0.0073 | [+0.0011, +0.0137] | [+0.0012, +0.0135] | 0.011 |
| presence | AP | gradient NN | 0.5918 | 0.5672 | +0.0246 | [+0.0089, +0.0393] | [+0.0092, +0.0391] | 0.999 |
| presence | ROC AUC | gradient NN | 0.7786 | 0.7710 | +0.0075 | [+0.0030, +0.0122] | [+0.0029, +0.0122] | 0.999 |
| presence | acc@0.5 | random forest | 0.7834 | 0.7711 | +0.0123 | [+0.0046, +0.0200] | [+0.0046, +0.0200] | 1.000 |
| regression | RMSE | LightGBM | 0.4449 | 0.4520 | -0.0072 | [-0.0135, -0.0009] | [-0.0133, -0.0009] | 0.988 |
| regression | MAE | random forest | 0.4112 | 0.4098 | +0.0014 | [-0.0065, +0.0091] | [-0.0064, +0.0092] | 0.363 |

TabPFN's own 95% cluster intervals: classification log loss [0.6235, 0.6944], AP [0.5556, 0.6749], ROC AUC [0.6171, 0.7049], acc@0.5 [0.6030, 0.6744]; presence log loss [0.4827, 0.5446], AP [0.5508, 0.6345], ROC AUC [0.7575, 0.7993], acc@0.5 [0.7669, 0.7996]; regression RMSE [0.4335, 0.4560], MAE [0.3980, 0.4242]. All comparators, the second-best comparator for each metric and the clump results are in `outputs/bootstrap/summary.md` and `differences.csv`.

**Reading the table (descriptive only).** For classification log loss and acc@0.5 and for regression MAE, the interval for the difference to the primary comparator contains zero. For classification AP and ROC AUC the cluster intervals lie above zero, with lower ends of +0.0007 and +0.0008. For presence the gradient NN has the better log loss: the interval for TabPFN minus the NN lies above zero ([+0.0011, +0.0137]), while the AP, ROC AUC and acc@0.5 intervals lie on TabPFN's side. For regression RMSE the interval is [-0.0135, -0.0009]. The 0.5-threshold and ranking metrics are computed on the same rows as log loss, so these intervals are not independent of each other.

**Limits.** (1) 56 TabPFN-minus-comparator intervals are reported per level (task x metric x comparator), the primary comparator was chosen on the same test rows that are resampled, and no multiplicity adjustment was made; the intervals are marginal 95% intervals, not a family-wise statement or a test of any hypothesis. (2) Only the test rows are resampled. Not captured: training-set variability and the validation-based choices of every model, TabPFN and gradient-NN seed variability beyond the three-seed mean (the three seeds are held fixed), and the choice of spatial split (one frozen split, Cell D, buffer 0). (3) Components capture shared YSO entities only; they do not model spatial autocorrelation between neighbouring clumps. (4) Percentile intervals from 10,000 replicates are approximate. (5) Differences between the strongest models are small relative to the interval widths in several rows (see the table), so the ranking among the top models for those metrics is not settled by this test set.

**Files** (all new, under `outputs/bootstrap/` plus the script): `scripts/bootstrap_test.py`; `outputs/bootstrap/differences.csv` (long format: task, level, metric, comparator, point estimates, difference, 95% CI, bootstrap mean/sd, fraction of replicates better / tied / worse, TabPFN and comparator own intervals, undefined-replicate counts); `metric_ci.csv` (own interval for every model and metric); `summary.md` (compact tables); `checks.json` (component counts, undefined counts, equivalence and consistency checks); `repro_check.csv` (full-sample reproduction against `comparison_wide.csv`).

```sh
/Users/vold/opt/anaconda3/bin/python Runs/2026-11-26_tabpfn_v2/scripts/bootstrap_test.py   # from the project root, about 15 s
```
