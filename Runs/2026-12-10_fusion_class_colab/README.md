# Image + catalogue fusion for the class tasks (binary class, mean class), sample B: README

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-12-10.
Source chat/session: unknown (the parent session identifier was not given to the subagent).
Contributors and roles: Claude Sonnet subagent (original author) wrote this README and every other file in this directory (input builder, notebook generator, notebook, synthetic-run runner, tests). Editor of revision 3 (2026-12-10): a second, separate Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; reasoning effort not verified), spawned by the primary assistant on the user's request to stop using Google Drive; it edited `scripts/build_notebook.py`, `scripts/run_notebook_local.py`, the two notebook-related test files, `outputs/tests.log`, this README, and regenerated the notebook. Supervisor: Claude Code primary assistant (claude-opus-5-5), who wrote the task brief (cohort, fixed choices, gates, the one allowed deviation, the no-local-fit rule) and verified the cohort facts and reference values quoted below before delegating. Template: the finished presence run `Runs/2026-12-06_fusion_colab/` (read and followed, never edited).
Independence: NOT independent. Notebook, builder and tests come from one agent. The supervisor (same session) reviewed the notebook code, re-derived the bundle from its source files (rows, labels, features, heads, reference predictions: all identical) and reran the tests (117 passed locally; 9 passed with real torch 2.15) on 2026-12-10. The notebook has not been run on real data anywhere. Revision 3 was also written by a Claude Sonnet subagent; the supervisor reviewed it on 2026-12-10 (only the intro, setup, new upload and new download cells differ from revision 2; tests rerun: 129 passed, 2 skipped; 9 passed with real torch).
Attribution evidence: current session and spawn briefs (original and revision 3); write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this task may write only inside this directory); the supervisor should add the index entry.
Revision history: (1) 2026-12-10, Claude Sonnet subagent, first version, written before the notebook was run on the real embedding (it is meant to be run on Colab only). (2) 2026-12-10, Claude Code primary assistant (claude-opus-5-5), Independence line updated after the supervisor's review; no code changed. (3) 2026-12-10, second Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort not verified), editor, on the user's request: Google Drive removed. Input: the frozen embedding is chosen in a Colab `files.upload()` file picker (new cell after the setup cell; `EMBEDDING_SOURCE = "upload"` default, `"path"` for non-Colab runs); output: the run folder is written under `/content/fusion_class_runs/<UTC timestamp>/` and a new last cell zips it and calls `files.download()`. Changed: `scripts/build_notebook.py` (setup cell without `drive.mount`/`MyDrive`, two new cell pairs, intro "Setup" text), `scripts/run_notebook_local.py` (mocks `google.colab.files.upload/download`, no Drive mock, `--embedding-source`), `tests/test_notebook_text.py`, `tests/test_notebook_synthetic_run.py` (12 tests added), this README, `outputs/tests.log`, the notebook (regenerated). NOT changed: the embedded bundle (same bytes, SHA-256 `9433d433...b063e0`), the gates, models, hyperparameters, bootstrap, scoring and every other notebook cell (the code of all other cells is byte-identical to revision 2). (4) 2026-12-10, Claude Code primary assistant (claude-opus-5-5), reviewed revision 3 and corrected two stale statements in this README; no code changed. (5) 2026-12-10, same assistant, at the user's request: filed the Colab outputs under `outputs/colab_run_2026-12-10/` and added the section "Colab run, 10 December 2026: results"; no code changed.

## What this is

A validation-only, exploratory Colab notebook (`Week11_fusion_class.ipynb`) that repeats the presence image + catalogue fusion for the two YSO class tasks, **binary class** (the clump's mean class above 1.5; log loss) and **mean class** (mean class in [1, 2]; RMSE of predictions clipped to [1, 2]), in one notebook with one output sub-folder per task. Cohort: the sample B shared class cohort, **2,199 training / 436 validation clumps** (labels v3.2; mean-class labels are identical to v3.1). For each task, four matched arms on the existing frozen ConvNeXt-Tiny `allsub` field+target embedding:

| arm | inputs (columns) | heads |
|---|---|---|
| image | frozen embedding, 7,680 | linear L2 (logistic for binary class, ridge for mean class); 16-unit ReLU MLP x seeds 42, 17, 103 |
| image + catalogue | embedding + 14 catalogue inputs, 7,694 | the same two heads |

plus two references that are **not refitted**: the saved frozen image head (selected on validation, refitted on shared-train in round 3) and the existing catalogue LightGBM. No held-out partition file is read, copied, named or loaded by any script, test or notebook cell (a static-scan test enforces it), and the bundle holds train and validation rows only.

**Caveats (also in the notebook intro).** Same validation set already chose the penalties of the frozen image heads and the catalogue settings, and here it also selects the MLP checkpoints, so every number and interval is exploratory and optimistic, not an independent test. The catalogue references of the two tasks come from **different rounds**: binary class = round-3 LightGBM `lgbm_frozen` seed 42 (no `lgbm_logloss_optimal` exists for binary class; seeds 17 and 103 are identical), mean class = round-2 LightGBM (labels v3.1 = v3.2 for mean class, `Models/ROUNDS.md` section 2; round 3 has no catalogue mean-class models). The 14 catalogue inputs include derived quantities that can incorporate mid-infrared fluxes.

## How to run it in Colab

No Google Drive is used (revision 3): the embedding goes in through the browser, the results come out as one zip.

1. Upload `Week11_fusion_class.ipynb` to Colab (CPU is enough; a GPU is optional for the MLP cells). The 0.6 MB catalogue bundle is embedded in the notebook (form cell, base64) and checked against its SHA-256.
2. Run all cells in order. The cell after the setup cell prints which file to pick and where it is on the Mac, then opens the Colab file picker (a `files.upload()` widget). Pick the single file `frozen_fusion.npz` (373 MB, the same file the presence notebook used) from `~/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Runs/2026-12-06_last_block_colab/outputs/20261206T100444685357Z/frozen_fusion.npz` and wait for the upload (several minutes; the browser transfer is the slow part). The cell requires exactly one `.npz` (zero, two or another extension stop it), writes it to `/content/frozen_fusion_upload/frozen_fusion.npz`, and frees the uploaded copy (`del uploaded`; the dict holds the 373 MB). Its SHA-256 `639e03fe...6296` is then asserted in section 1 (unchanged gate); any other file stops the notebook before anything is fitted. A re-run of that cell in the same session skips the upload when the file is already there with the right hash.
3. Section 1 stops with an assertion if any gate fails (nothing is fitted before it passes): the cohort and partition checks, the image-head reproduction, the catalogue-reference reproduction. Expected gate prints: binary class frozen loss about 0.54334 (stated 0.5433366527), LightGBM 0.56153; mean class frozen RMSE about 0.41370 (stated 0.4136974884), LightGBM RMSE 0.41862, MAE 0.38014, constant RMSE 0.45183.
4. Outputs are written to a new folder `/content/fusion_class_runs/<UTC timestamp>/{binary_class,mean_class}/` on the Colab session disk (same sub-folders and files as before). The last cell (section 6) zips the whole run folder as `/content/fusion_class_outputs_<UTC timestamp>.zip` (inside, the top folder is `<UTC timestamp>/`; the `.pt` state dicts and the linear `.npz` weights are included), checks the zip, prints its file list and SHA-256, and calls `files.download()`. Colab session storage is deleted when the session ends: run the last cell, and check that the zip arrived (if the browser blocks the download, allow it or take the zip from the Files panel). Look for any `WARNING:` line about a best epoch equal to 50 (the head may be undertrained).
5. Outside Colab: set `EMBEDDING_SOURCE = "path"` and `EMBEDDING_PATH` in the upload cell (the default `"upload"` raises a clear error when `google.colab` is missing). The last cell then only prints where the zip stays.

## Files

| path | what |
|---|---|
| `Week11_fusion_class.ipynb` | the notebook (unexecuted; bundle embedded; revision 3 = no Drive, file-picker input, zip download; cell ids are random per generation, so the file hash changes whenever it is regenerated, the cell sources do not) |
| `week11_fusion_class_inputs.zip`, `bundle_receipt.json`, `provenance.json` | the embedded bundle (SHA-256 `9433d433...b063e0`, 600,852 bytes; deterministic bytes, rebuilding gives the same hash) and its receipt/provenance; provenance holds the SHA-256 of every source file, the embedding file included |
| `scripts/build_inputs.py` | builds the bundle from the repository's saved files (train and validation only) with hard consistency checks |
| `scripts/build_notebook.py` | generates the notebook; `make_notebook(bundle, expected)` is also what the tests use with a synthetic bundle |
| `scripts/run_notebook_local.py` | runs every code cell in plain Python on SYNTHETIC inputs only (mocks `google.colab.files.upload` / `files.download`, redirects `/content`; `--embedding-source path` for the notebook's non-Colab option; no Drive mock), refuses anything real, including any extra file the mock picker is told to upload |
| `tests/` | synthetic-data tests; `tests/real_torch/` runs the notebook's MLP code against real torch (separate environment); `tests/golden/` is a trajectory written by real torch to validate the numpy stand-in |
| `outputs/tests.log` | log of the final test runs (both environments) |
| `outputs/real_reference_reproduction.json` | numbers measured by the real-data reference-reproduction test (saved heads and predictions applied, nothing fitted) |

Bundle contents (`class_rows.csv`: clump_id, partition, component, `y_binary_class`, `y_mean_class`, the 14 inputs, and per-row `image_reference_*` / `catalogue_reference_*` for each task on validation rows only; `head_binary_class.npz` and `head_mean_class.npz`: image standardisation `mean`/`scale`, `coef`, `bias`, `lam`, `grid_index` of the selected frozen head; `receipt.json`; `provenance.json`).

## Cohort and inputs

* Rows: sample B, task binary_class / mean_class of `Runs/2026-11-28_tabular_fair_comparison_v1/outputs/inputs_v3_2/membership.csv` (identical sets for the two tasks), 2,199 train / 436 validation, all present in the frozen embedding with matching partitions. The round-3 binary validation file has 437 rows: clump **9049** is not in sample B nor in the embedding and is dropped (the builder drops by membership and asserts that 9049 is the only extra row).
* Binary features/labels/components from the round-3 binary files; mean-class labels from the mean-class ablation zip (`Runs/2026-12-09_catalogue_ablation_mean_class_colab`). The builder asserts that the 14 features and `component` are identical between the two on the same rows and that binary y equals (mean y > 1.5) (the 1.5 value exists and maps to 0).
* Image heads: `Models/round3_post_antigravity/image_probe_v2_shared_train/.../B__b0__allsub__gray__convnext_tiny__none__field_target__none__{binary_class,mean_class}.npz`, grid indices 15 (lambda 3.1622776601683795) and 17 (lambda 31.622776601683793), the penalties selected on validation (`refit_results_shared_train.csv`). Their `feature_mean`/`feature_scale` are identical and equal the class-cohort training statistics (max |mean diff| 1.0e-7, max relative scale diff 2.0e-7).
* Per-row image references: the saved shared-train predictions (`external_hook_shared_train/...B_{task}_validation.csv`). Catalogue references: see caveats above.

## Design (as presence, with the task differences)

* **Preprocessing** (class-cohort TRAIN rows only): signed log1p on the first 12 inputs, training-median imputation, no indicator columns, training mean and std (ddof 0) standardisation. Image columns: the frozen head's mean/scale. Both head types see the same processed input per modality.
* **Linear heads.** Binary class: `LogisticRegression(C = 1/(n_train * lambda))`, lbfgs, max_iter 1000, tol 1e-6, convergence checked. Mean class: `Ridge(alpha = n_train * lambda)`, default solver, intercept unpenalised, the same mapping as `v2_heads` / `fit_probe_v2` (`probe_lib_v1.sk_param`); a test checks the notebook's fit equals `fit_probe_v2.fit_predict_model` on shared synthetic inputs (1e-12). Lambda is the frozen head's selected penalty, not a new grid search. Mean-class predictions are clipped to [1, 2] for scoring (the raw values are saved too).
* **MLP.** Linear(d, 16) - ReLU - Linear(16, 1); Adam, lr 0.001, weight decay 0.0001, batch 256, at most 50 epochs, patience 6, improvement threshold 1e-6, epoch-permutation seed `seed + epoch`, seeds 42, 17, 103, checkpoint = best validation epoch. Binary class: BCE with logits, selection on validation log loss. Mean class: MSE on the training-mean-centred target, selection on the validation MSE of predictions clipped to [1, 2]. A warning is printed and recorded (`best_epoch_at_max_epochs` in `settings.json`) if a best epoch is 50.
* **Scores.** Binary: log loss, average precision, Brier, ROC AUC, accuracy at 0.5 (strict `p > 0.5`, the project's rule) plus the constant (training rate) row. Mean: RMSE, MAE, R^2 against the training-mean constant (all on clipped predictions), the number of clipped predictions, plus the constant row (RMSE 0.451832).
* **Paired cluster bootstrap.** 2,000 draws, `np.random.default_rng(42)` re-created for every pair (so every pair sees the same cluster draws, as presence), resampling `component` clusters (428 in validation). Binary: mean row-log-loss difference. Mean: per draw sqrt(resampled MSE of a) - sqrt(resampled MSE of b); the point estimate is the full-sample RMSE difference. Pair list as presence (18 pairs): +catalogue vs image (linear, three MLP seeds), linear image vs frozen image, +catalogue linear vs LightGBM, +catalogue MLP seeds vs frozen image and vs LightGBM, MLP vs linear for both modalities.
* **Where outputs go (revision 3):** `/content/fusion_class_runs/<UTC timestamp>/` on the Colab disk, then one zip download (see how to run). **Outputs per task folder:** `preprocessing.json`, `image_linear.npz`, `image_catalogue_linear.npz` (coefficients and C or alpha), six MLP state dicts `{image,image_catalogue}_mlp_seed{42,17,103}.pt`, `training_history.csv`, `validation_predictions_and_row_losses.csv`, `validation_scores.csv`, `mlp_mean_seed_scores.csv`, `paired_cluster_bootstrap.csv`, `settings.json` (versions, provenance, embedding and bundle SHA-256, lambda, best epochs, bootstrap settings).

## Deviations from the presence notebook, and why

1. **Mean-class MLP trains on the training-mean-centred target** (the one forced deviation). With about 9 batches per epoch (2,199 rows, batch 256) at lr 0.001 an uncentred output bias (target near 1.45) would barely move. The mean is a train-only statistic, added back at prediction; recorded in `preprocessing.json` and `settings.json`. Tests verify the loss is taken against the centred target and the offset is added back (with real torch and with the stand-in).
2. Task-dependent loss/selection metric/scores/bootstrap statistic (above); the classification path is the presence code.
3. Hyperparameters, seeds and the training loop are gathered in two dicts (`MLP`, `BOOTSTRAP`) instead of literals; a test pins their values to the presence ones.

## Choices I made that were not specified

* Linear heads are fitted on **float64** copies of the inputs (presence used float32); the MLPs use float32 as presence. Reason: the saved heads were fitted on float64 features, and a ridge solve in float32 is needlessly less accurate. Recorded in `settings.json` (`linear_fit_dtype`).
* Lambda is read from the saved head at full precision (3.1622776601683795, 31.622776601683793); the notebook's `EXPECTED` block holds the stated roundings and checks them with relative tolerance 1e-7.
* The `frozen_image` arm is the saved per-row reference prediction (as presence used its saved `reference_probability`); the gate also applies the shipped head to the embedding and requires agreement within 1e-5 (observed 2.1e-7 binary, 2.4e-7 mean class).
* Extra hard gates beyond the presence ones: the head standardisation equals the class-cohort training statistics (mean atol 1e-6, scale rtol 1e-5), the embedding file's SHA-256 equals the one the presence run recorded, labels consistent (binary = mean > 1.5), the mean-class constant RMSE (0.451832143), the catalogue MAE, the lambda and grid index.
* The embedding is subset to the cohort rows at load time (memory); the bundle zip is written with fixed member order and timestamps (deterministic hash); bundle `class_rows.csv` does not carry presence's `tile` column (the class files have none).
* Added outputs: `metric` column in `paired_cluster_bootstrap.csv`; constant-baseline rows and `accuracy_at_0_5` (binary), `r2_vs_train_mean` and `n_clipped` (mean class) in `validation_scores.csv`; `_raw` columns and squared-error row columns for mean class; `val_rmse` in the mean-class history; `mlp_mean_seed_scores.csv` carries the seed means of every metric (presence: log loss only); `settings.json` and `preprocessing.json` are written once per task (shared content repeated).
* The runner refuses every notebook whose embedded bundle is not synthetic, not only the fitting cells.

## Reference reproduction (real data, saved heads and predictions applied, NOTHING fitted)

From `outputs/real_reference_reproduction.json` (test `tests/test_real_reference_reproduction.py`):

| quantity | recomputed | stated | difference |
|---|---:|---:|---:|
| binary class, frozen image head applied to the embedding, validation log loss | 0.5433366451 | 0.5433366527 | 7.6e-9 |
| mean class, frozen image head, validation RMSE (clipped; 0 predictions clipped) | 0.4136974853 | 0.4136974884 | 3.1e-9 |
| binary class, catalogue LightGBM (lgbm_frozen seed 42), log loss on the 436 rows | 0.5615314993 | 0.5615314993 | below 1e-10 |
| mean class, round-2 LightGBM RMSE / MAE | 0.4186219009 / 0.3801351908 | 0.4186219009 / 0.3801351908 | below 1e-10 |
| mean class, constant (train mean 1.4515916326) RMSE | 0.4518321434 | 0.451832143414797 | 0 |
| max abs difference of head output vs saved per-row references | 2.1e-7 (binary), 2.4e-7 (mean) | | |
| same, against the saved raw validation predictions in `Runs/2026-11-29_round3_shared_train_followup_v1/outputs/fits` | 2.1e-7 (binary), 2.4e-7 (mean) | | |

The binary constant (training rate) log loss on validation is 0.6464039.

## Colab run, 10 December 2026: results (validation only)

Recorded by the supervisor (Claude Code primary assistant, claude-opus-5-5) from the run's own output files; nothing was refitted locally.

- **Run:** `outputs/colab_run_2026-12-10/fusion_class_outputs_20261210T102109270089Z.zip` (SHA-256 `e97490ed43727e15a204190fa9d610bab44e9a7581d9d3c02aa9d59c13c7e19e`, moved from the user's Downloads folder), unpacked in `outputs/colab_run_2026-12-10/unzipped/20261210T102109270089Z/{binary_class,mean_class}/`.
- **Checks:** embedding SHA-256 `639e03fe...6296` and bundle `9433d433...b063e0` as pinned; 2,199 / 436 clumps; all section 1 gates passed (the run would have stopped otherwise). CPU runtime, torch 2.14.1+cpu, scikit-learn 1.6.1, numpy 2.4.6, Python 3.13.18: the presence fusion's environment. The image-only linear head reproduces the frozen image head (paired difference about 0 in both tasks). Binary logistic fits converged in 65 iterations. No network's best epoch reached the 50-epoch cap (binary 1–2, mean class 4–10).

**Binary class** (log loss; lower is better; train-rate constant 0.6464)

| model | log loss | average precision | Brier | ROC AUC |
|---|---:|---:|---:|---:|
| image + catalogue, linear | 0.54318 | 0.6195 | 0.17988 | 0.7407 |
| image, linear | 0.54332 | 0.6186 | 0.17994 | 0.7403 |
| frozen image head (reference) | 0.54334 | 0.6186 | 0.17995 | 0.7403 |
| catalogue LightGBM (round 3, reference) | 0.56153 | 0.5771 | 0.18812 | 0.7140 |
| image network, mean of 3 seeds | 0.58669 | 0.5526 | 0.19335 | 0.7095 |
| image + catalogue network, mean of 3 seeds | 0.58857 | 0.5627 | 0.19219 | 0.7084 |

**Mean class** (RMSE of predictions clipped to [1, 2]; lower is better; train-mean constant 0.45183)

| model | RMSE | MAE | R² vs train mean |
|---|---:|---:|---:|
| image + catalogue, linear | 0.41364 | 0.3686 | 0.162 |
| image, linear | 0.41370 | 0.3687 | 0.162 |
| frozen image head (reference) | 0.41370 | 0.3687 | 0.162 |
| catalogue LightGBM (round 2, reference) | 0.41862 | 0.3801 | 0.142 |
| image network, mean of 3 seeds | 0.46621 | 0.3666 | −0.065 |
| image + catalogue network, mean of 3 seeds | 0.46871 | 0.3669 | −0.076 |

Paired cluster bootstrap (2,000 draws over `component`, 428 clusters; first minus second, negative favours the first; full tables in `paired_cluster_bootstrap.csv`):

| comparison | binary class Δ log loss (95% interval) | mean class Δ RMSE (95% interval) |
|---|---|---|
| image + catalogue linear − image linear | −0.00014 (−0.00132, +0.00102) | −0.00006 (−0.00034, +0.00022) |
| image + catalogue linear − catalogue LightGBM | −0.01835 (−0.04416, +0.00687) | −0.00498 (−0.01563, +0.00564) |
| network − linear, same inputs (6 per task) | +0.028 to +0.063, every interval above 0 | +0.047 to +0.061, every interval above 0 |
| image + catalogue network − image network, per seed | +0.032, −0.017, −0.010 (all intervals include 0) | −0.002, +0.007, +0.003 (all intervals include 0) |

**Reading (exploratory).**
1. With the matched linear head, adding the 14 catalogue inputs gives no detectable change for either class task (presence, by contrast, gained −0.0011 log loss, interval below 0). The shared penalty is set for 7,680 image columns and is strong here (λ = 3.16 binary, 31.6 mean class; presence λ = 1), so the catalogue coefficients are shrunk to the image coefficients' scale (about 0.005 or less per standardised input for binary class, under 0.001 for mean class) and barely move predictions. This shows that this matched fusion does not use the catalogue, not that the catalogue carries no information beyond the image.
2. The linear fusion beats the catalogue LightGBM on point estimate in both tasks; neither interval excludes 0. The frozen image head is also ahead of the LightGBM (0.5433 vs 0.5615; 0.4137 vs 0.4186); that pair was not in the planned bootstrap list and has no interval here.
3. The 16-unit networks (about 123,000 weights on 2,199 rows) overfit within 1–10 epochs and are worse than the linear heads in every task, input set and seed. Mean-class networks are worse than the constant: their raw predictions range from about −0.2 to 2.8 and 53–107 of 436 per network are clipped. The validation labels are mostly 1.0 (239) or 2.0 (131), so spread-out predictions inflate RMSE while MAE stays similar. Seed-to-seed spread is large (binary 0.571–0.607 log loss).
4. Caveats: validation only (no test rows exist in the inputs); the same validation set selected the reference penalties and the network checkpoints; 436 clumps in 428 components give wide intervals; the two catalogue references come from different rounds.

## What was and was not run locally

Run locally:
* `scripts/build_inputs.py` on the real files (builds the bundle; reads the embedding file only for its ids/partitions and its SHA-256), twice (same bundle hash).
* `scripts/build_notebook.py` (re-run for revision 3; the base64 payload cell is byte-identical to revision 2, so the embedded bundle is unchanged).
* The whole notebook, top to bottom, on SYNTHETIC inputs (invented numbers, 340 cohort clumps, 24 image columns) through `scripts/run_notebook_local.py` (revision 3: the mock `files.upload()` hands over the synthetic embedding, the mock `files.download()` records the zip), with the numpy stand-in for torch (torch is not installed in the Python that has pandas/scikit-learn). The stand-in follows real torch to 1.2e-7 over 25 Adam steps (golden file from real torch 2.15), and the notebook's own MLP function runs against real torch 2.15 on synthetic arrays in a second environment (`tests/real_torch`). On the tiny synthetic data (2 batches per epoch) all MLP arms run to epoch 50, which exercises the warning path.
* The real-data reference-reproduction test above.
* Test results: see `outputs/tests.log` (revision 3: 129 passed, 1 skipped in the numpy/pandas/scikit-learn environment, 2 skipped when the `real_torch` module is also collected by `python3 -m pytest -q tests`; 9 passed with real torch 2.15; revision 2 had 117 passed, 1 skipped, and 9). The 12 added tests check: no `drive.mount`/`MyDrive`/`/content/drive` and no "drive" word in any cell; upload is the default, the instructions are printed before the picker opens, the upload is written under `/content` and freed; zero, two or non-`.npz` uploads are refused; a wrong-hash upload (and a wrong file in `"path"` mode) is refused by the section 1 gate with no model fitted; a re-run skips the upload only if the on-disk file has the right hash; the `"path"` option; the outside-Colab message; the zip holds exactly both tasks' expected files (`.pt` and linear `.npz` included, byte-identical to the folder) and is downloaded once; every absolute path is under `/content/`; the command-line runner in both modes. The one skip is the held-out scan of `test_no_held_out.py` itself, which builds its marker from two string pieces and is covered by the scanner's self-test.

NOT run locally (by rule or by environment): the notebook on the real embedding or any real-data fit (linear, ridge, MLP, bootstrap); anything on a GPU; Colab itself (`google.colab` is mocked, so the real `files.upload()` widget, the 373 MB browser transfer and the browser download dialog are untested). The Colab library versions (newer scikit-learn, torch, pandas) were not available here: the ridge/logistic mapping was verified against this machine's scikit-learn 1.3.0, and the versions used on Colab are recorded in `settings.json` by the run. The real embedding's gate numbers above are reproduced by independent code in the test, not by executing the notebook's section 1 cell.

## Open points for the supervisor

* `Reviews/AUTHORSHIP.md` index entry (not written, outside this directory).
* Whether the mean-class MLP centring (deviation 1) and the float64 linear fits are acceptable; both are recorded in `settings.json`.
* On the real data it is unknown whether any MLP best epoch reaches 50; the notebook prints and records it.
* Revision 3, not verifiable here: how `google.colab.files.upload()` behaves with a 373 MB file. The notebook uses only its documented return value ({file name: bytes}) and does not depend on the picked file's name (the bytes are written to a fixed path). Colab may additionally save its own copy of the picked file in the working directory (`/content`); that copy is not used and only costs disk. If the upload fails midway, re-run the upload cell: it re-prompts until the file on disk has the right hash.
