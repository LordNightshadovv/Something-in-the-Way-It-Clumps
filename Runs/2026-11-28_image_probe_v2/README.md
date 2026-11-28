# Image probe v2 (Phase 2 remediation): SPIRE background normalisation, field-recognition gate and probe fairness fixes (pipeline built and tested; GPU rerun pending)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-28.
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session).
Contributors and roles: Claude Sonnet subagent wrote and ran every script, test and output in this directory and wrote this README. Supervisor: the primary assistant of the parent session (specified the task from the 2026-11-28 Antigravity audit and its remediation prompt, Phase 2). The remediation items (M1, M3, M5, S4) come from the Antigravity audit; image probe v1 and the dataset run it builds on were written by earlier Claude Sonnet subagents (attribution unchanged) and are imported, not edited.
Independence: same-agent implementation, tests and analysis; NOT an independent check. No result of the probe itself exists yet (no CNN feature was extracted and no classifier was fitted); the numbers below are data-preparation diagnostics.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (the brief forbids editing `Reviews/`); the supervisor should add the index entry if this README is to be indexed.
Revision history: 2026-11-28, Claude Sonnet subagent: initial version. 2026-11-28 (later), second Claude Sonnet subagent of the same parent session (fix pass; claude-sonnet-5-5 as stated in its environment, reasoning effort not stated to it: unknown): strict `p > 0.5` hard-label metrics (`scripts/v2_metrics.py`), authorship block of `outputs/PLAN.md` (generator updated); details in the section "Revision history" at the end.

## What this is, and what was and was not run

The remediation prompt (`Reviews/2026-11-28_antigravity_claude_fix_prompt.md`, Phase 2) asks for a validation-only rerun of the frozen-network image probe with the SPIRE background normalisation fixed (M1), the field-recognition gate of `Policies/image_cutout_policy_v1.md` section 9 (S4), the probe fairness fixes (M3) and better intervals plus a buffer sensitivity (M5). This directory holds **the complete, unit-tested v2 pipeline and the cheap Mac-side steps**; the CNN feature extraction and the classifier sweep (needs torch on the GPU machine pt10) are the rerun the user has still to authorise. **Test data are not used anywhere**: every script opens only train and validation clumps, and a static test, an `open()` hook on a full synthetic pipeline and the export verification all enforce it.

| Step | Status |
|---|---|
| M1 training-only constants of the two variants (`v1`: as built; `allsub`: BKGVAL subtracted in all five bands) and the `z_bkg` check, train vs validation | **run** (37 s) |
| S4 field-recognition gate, both variants, on the real train + validation summaries (no CNN) | **run** (sample B, buffer 0; 20 permutations; about 9 min of CPU in all) |
| Export (dry run: ids, labels, tiles, clusters, brightness controls, log N; `v1` arrays verified bit for bit against the original loader on the validation clumps of all four sample / buffer pairs; the brightness-feature files of both background rules and the label files of samples A and B are byte-identical, by SHA-256, to image probe v1's export) | **dry run done** (30 s); the full export (5.8 GB) is part of the rerun |
| M3 fairness fixes, M5 bootstrap, representation / LayerNorm ablations, buffer sensitivity, driver, plan | **implemented and tested** (synthetic data; torch tests in `tests_gpu/` for pt10) |
| CNN feature extraction (36 jobs), classifier sweep (420 configurations), aggregation | **not run** (pt10 GPU; `outputs/PLAN.md` lists the exact commands and expected tables) |

## M1: the two normalisation variants and the z_bkg check (run now)

`scripts/v2_norm.py` mirrors `fit_normalization.py` (SHA-256 c3354a3f...) and the loader's `normalize_stack` (da22f8b0...) exactly; the only change is the set of bands in which the stored background BKGVAL is subtracted before `y = arcsinh(x / s_band)` and the z-score: `v1` = 70, 160 um (what `image_probe_v1` used; SPIRE unsubtracted); `allsub` = 70, 160, 250, 350, 500 um. Constants are fitted on the training clumps of each sample and buffer only (A and B, buffers 0, 1, 5; `outputs/normalization_constants_v2.json`). Checks: the recomputed `v1` constants equal the dataset run's `normalization_constants.json` **exactly** (difference 0.0 in every s, mu, sigma and pixel count for all six sample / buffer fits); the `v1` normalised arrays equal the original loader's bit for bit on the validation clumps (including the clumps with filled pixels); `s_band` is identical for both variants; no clump has a withheld background in any band, so the two variants use the same clumps.

Sample B, buffer 0 (training clumps 11,201): `mu_band` (v1 -> allsub) 250 um 3.4124 -> 0.3234, 350 um 3.4292 -> 0.3348, 500 um 3.4438 -> 0.3177; `sigma_band` 250 um 0.5833 -> 1.1705, 350 um 0.5402 -> 1.1766, 500 um 0.5260 -> 1.1680 (70 and 160 um unchanged: 0.2964 / 0.2974 and 1.4796 / 1.1964).

**z_bkg** = the z-value of each clump's own background level (`x_bkg` = BKGVAL for an unsubtracted band, 0 for a subtracted one; `outputs/z_bkg_report.json|csv`, `z_bkg_table.md`). Sample B, buffer 0 (sample A and buffers 1, 5 are in the report), constants fitted on the training clumps, **train vs validation only** (the held-out partition is not computed; the audit's held-out column cannot be checked here):

| band (um) | variant | train mean | validation mean | shift (val - train) | train std | validation std |
|---:|---|---:|---:|---:|---:|---:|
| 70 | v1 = allsub | -0.2003 | -0.2003 | 0 | 0 | 0 |
| 160 | v1 = allsub | -0.2486 | -0.2486 | 0 | 0 | 0 |
| 250 | v1 | -0.0603 | +0.3104 | **+0.3706** | 0.9555 | 0.9350 |
| 250 | allsub | -0.2763 | -0.2763 | **0** | 0 | 0 |
| 350 | v1 | -0.0665 | +0.2593 | **+0.3258** | 0.9483 | 0.9823 |
| 350 | allsub | -0.2846 | -0.2846 | **0** | 0 | 0 |
| 500 | v1 | -0.0617 | +0.2231 | **+0.2848** | 0.9508 | 1.0258 |
| 500 | allsub | -0.2720 | -0.2720 | **0** | 0 | 0 |

The `v1` values reproduce the audit's train and validation figures (+0.3104 / +0.2593 / +0.2231 and -0.0603 / -0.0665 / -0.0617) to 5e-5, i.e. within the audit's four-decimal rounding. With `allsub` the z_bkg of every clump in a band is the constant -mu/sigma, so zero shift and zero spread are **true by construction** (the test on synthetic data with a regional background offset shows the same: allsub equal across splits, v1 not). The part of this that is not by construction is the pixel level: the per-clump mean of z over the field (valid pixels) has a validation - train shift of +0.375 (250 um), +0.334 (350 um), +0.293 (500 um) in `v1` and +0.041, +0.045, +0.042 in `allsub` (sample B; 0.39 -> 0.16, 0.34 -> 0.17, 0.30 -> 0.16 of the training spread), so the regional offset is removed from the images but a small residual validation - train difference remains (real structure and noise, not a background level). The spread of the field mean in `allsub` is 0.26 to 0.27 (v1: 0.98).

## S4: the field-recognition gate (run now, `outputs/field_recognition_gate.json|md`)

Policy section 9: "test whether per-image summary values predict the source field better than expected from sky position. Report it. Do not tune on it." Implemented in `scripts/v2_gate.py` / `field_recognition_gate.py`: target = the source Hi-GAL tile of each clump (`field_lon_250` of the cutout manifest: 18 tiles, 14,035 sample-B train + validation clumps; all five bands come from the same tile for 96.5% of the clumps); 45 per-image summaries (per band mean, std, 10 / 50 / 90 percentiles of z over the field, plus the 20 brightness totals and peaks) computed with the training-only constants of each variant; multinomial logistic regression (fixed C = 1, nothing tuned), 5-fold cross-validation grouped by 0.5 x 0.5 deg sky blocks (302 blocks), pooled out-of-fold accuracy and log loss; two position models, linear [l, b] and a piecewise-linear spline in l (knots every 0.55 deg) + b; a global and a within-0.25-deg-block permutation null of the effect of adding the summaries (20 permutations each).

| model (B, buffer 0) | accuracy v1 | log loss v1 | accuracy allsub | log loss allsub |
|---|---:|---:|---:|---:|
| chance (class prior) | 0.054 | 2.935 | 0.054 | 2.935 |
| position, linear [l, b] | 0.663 | 1.140 | 0.663 | 1.140 |
| position, spline | 0.988 | 0.039 | 0.988 | 0.039 |
| summaries only | 0.156 | 2.367 | 0.095 | 2.827 |
| position (linear) + summaries | 0.600 | 1.101 | 0.572 | 1.164 |
| position (spline) + summaries | 0.986 | 0.042 | 0.984 | 0.045 |

Reading (report only; the policy sets no threshold and none was applied): (1) The tile is almost a deterministic function of position (nearest tile centre), so the spline position model already identifies it in 98.8% of cases and leaves little headroom; the gate cannot show more than about 1.2 percentage points. (2) The summaries alone do carry a field / position signature: tile accuracy 15.6% (v1) against 5.4% by chance, and the longitude can be regressed from them with R^2 = 0.61 (RMSE 6.5 deg against 10.3 deg). With `allsub` that falls to 9.5% and R^2 = 0.15 (RMSE 9.5 deg): the all-band subtraction removes most of what lets the summaries recognise where on the sky an image comes from, as M1 predicts. (3) Given the position, the summaries add **no** tile information: the log loss of position + summaries is higher than that of position alone (+0.0027 for v1, +0.0058 for allsub; accuracy -0.20 and -0.38 percentage points), less than the permuted-summary nulls (global: +0.0056 +- 0.0014 and +0.0072 +- 0.0015; within-block: +0.0088 +- 0.0022 and +0.0099 +- 0.0016), i.e. the real summaries are marginally less harmful than shuffled ones: p = 0.048 for both nulls in v1 and for the within-block null in allsub, 0.286 for the global null in allsub (0.048 is the smallest value 20 permutations can give). (4) With a linear position model the summaries do help the log loss in v1 (-0.039) because a straight line in (l, b) cannot trace the tile boundaries, but not in allsub (+0.024); this comparison is dominated by the weakness of the position model. So the answer to the policy question is **no, not better than position at this resolution; but the v1 summaries carry far more position information than the allsub ones**. The gate does not test whether a CNN can recognise a field from texture (no CNN here); that, and the by-eye part, remain with `USER_INSPECTION.md`.

## What each fix implements

| Item | Where | What |
|---|---|---|
| M1 | `v2_norm.py`, `build_normalization.py`, `build_export_v2.py`, `configs/rerun_config.json` | the `allsub` variant next to `v1` (reproducible); both exported as `{S}_X_{variant}.npy`, extracted and fitted side by side; paired `allsub - v1` differences in `side_by_side_norm.csv` |
| S4 gate | `v2_gate.py`, `field_recognition_gate.py`, `USER_INSPECTION.md` | above |
| M3a | `v2_lib.clip_mean_class`, `fit_probe_v2`, `aggregate_v2` | mean-class ridge predictions bounded to [1, 2] with the catalogue regressors' expression `np.clip(raw, 1.0, 2.0)` (a test reads the tabular code and checks it); selection and scoring both on the clipped prediction (`mode = clipped`, primary); raw predictions stored for every penalty, `mode = unclipped` reported as well; `n_clipped_val`; paired `ridge_clipped_minus_unclipped` |
| M3b | `v2_lib.penalty_grid`, `edge_info` | lambda 1e-7 ... 1e2 (19 values; v1's grid is a subset; verified) for every model, plus lambda = 0 (plain logistic / least squares) for models with at most 64 features (the controls); `edge_flags_v2.csv` lists every selection at the first or last grid value, with the side and whether it is the unregularised option |
| M3c | `v2_lib.log_n_ellipse`, `standardize_with_area`, `brightness_columns` | CNN features + log N_ellipse (`logN`; N_ellipse = the number of pixels of the 50 x 50 target mask, proportional to the angular area at the 3 arcsec pixel scale) and with the column x100 after standardisation (`logN_free`, effectively unpenalised); controls: ellipse + field brightness (v1's 20 features), **ellipse-free brightness-only** (the 10 field totals and peaks), log N alone, each with the v1 or the all-band background rule |
| M3d | `repr_plans.py`, `probe_torch_v2.py` | ConvNeXt-Tiny features after `classifier[0]` (LayerNorm2d): `pooled` (the head's own order: pool, then normalise) and `map` (per cell, then pool); representations `gray_clip` (z clipped to the ImageNet range [-2.118, 2.640]), `gray_imagenet` (fixed window z in [-3, 5] to [0, 1], then the ImageNet mean / std per channel), `rgb2` (two images per clump, (R, G, B) = (350, 160, 70) and (500, 350, 250) um) with and without the range handling; `gray` reproduces v1. torch is imported only when extracting |
| M5 | `v2_lib.group_bootstrap_counts`, `aggregate_v2` | cluster bootstrap over `shared_entity_component_id` (primary; whole clusters resampled; the id comes from `splits/{S}/{part}_buffer_{b}arcmin.csv` of the dataset run), tile-grouped and 0.5 x 0.5 deg sky-block bootstraps as sensitivities, the v1 iid interval (v1's seeds) for comparison; the same resamples for every configuration of a sample and task, so differences are paired (also across variants and buffers, whose validation clumps are identical) |
| buffer | config tier `buffer`, `build_export_v2 --pairs` | sample B at buffers 0, 1, 5 (the loader's supported values), both variants, both networks; paired `buffer_b_minus_0` |
| driver | `run_all.py`, `outputs/PLAN.md` | explicit steps (norm, gate, export, sync, extract, tests_gpu, fit, aggregate, reproduction check, provenance) with the exact commands; the driver starts only local commands, with argument lists (no shell) |

Configuration matrix (`configs/rerun_config.json`; every tier, value and control can be switched off): 420 configurations (core 204: samples B and A, buffer 0, both variants, both networks, field and field + target, three area options, six controls; ln_ablation 48; rep_ablation 120; buffer 48) and 36 extraction jobs; estimated sizes 5.8 GB export, 12.1 GB features. The paired `allsub - v1` difference, `vs_brightness_only_ellipse`, `vs_brightness_only_field`, `vs_brightness_only_field_same_area` and `vs_area_only` comparisons answer "how much of v1's skill was the diffuse SPIRE background level, and how much is clump structure".

## Tests

`outputs/tests.log` (verbatim): **106 passed, 0 failed, 0 skipped** (`/Users/vold/opt/anaconda3/bin/python3`, Python 3.9.18, numpy 1.26.3, pandas 2.1.4, scikit-learn 1.3.0, pytest 7.4.0; about 20 s; `nice -n 10`, 2 threads). Groups: normalisation (constants equal the original `fit_one` on synthetic data and the dataset run's file on real data; the `allsub` transform equals an independent per-pixel formula; zero z_bkg shift on synthetic data with a regional offset; real saved z_bkg report), fairness (clipping parity with the tabular convention, selection on clipped vs raw predictions, grid with 1e-7 and the unregularised option, edge flags, `fit_predict` equal to v1's `fit_probe` for every v1 grid value, area column, ellipse-free brightness, representation plans), bootstrap (whole clusters resampled, cluster interval wider than iid for correlated labels, paired differences), gate (synthetic positive and null cases, real saved output), a full synthetic pipeline (constants, export verified against the original loader, fits, aggregation, buffer pairing, reproduction-check mapping, plan and driver) test discipline (static scan of every script and test, partition guards, a hook on `open()` showing that none of the decoy held-out files was opened) and, added in the fix pass of 2026-11-28, the strict hard-label rule (`test_metrics_strict.py`, 12: exact-0.5 probabilities through `all_metrics`, `weighted_metrics`, `weighted_metrics_safe`, `grid_record` and `entry_stats`; parity with the verbatim v1 library where it is intended; an AST scan of every v2-owned script for a greater-or-equal probability threshold and for direct calls of v1's hard-label metrics) and the authorship block of `outputs/PLAN.md` (1). `tests_gpu/test_probe_torch_v2.py` (**not counted above**; for pt10) has two groups: the `*_fake` tests (stand-in backbones, 7 collected on CPU; no torchvision) were smoke-run on the CPU of another conda environment already on the Mac (torch 2.15, numpy 2.4.6; nothing installed) and all 7 passed; the tests that build the real torchvision networks with random weights (7 collected on CPU, more with CUDA; they include a check that the `gray` representation reproduces image probe v1's extraction) **have not been run**.

## Deviations, literal readings, limits and what was not done

1. **No feature extraction, no classifier fit, no probe score** (brief). All probe results of `image_probe_v1` stand unchanged. The side-by-side comparison, clipping effects, area control, ablations, cluster intervals and buffer sensitivity are produced by the rerun only.
2. **z_bkg zero shift is true by construction for `allsub`** (see above); the informative companion is the field-mean z. The held-out column of the audit is not computed (discipline).
3. **Gate design.** The tile is a function of position, so the nested comparison has little headroom and the p-values are bounded below by 1/21; fixed settings, 20 permutations, sample B only (sample A is a subset; `--samples B A` runs it). Summary features are mine (45); the policy does not define them. No threshold or verdict is applied.
4. **Representation choices are declared, not tuned**: the z window [-3, 5] of `gray_imagenet`, the ImageNet clip range and the two RGB stacks.
5. **Validity feature dropped.** v1 reported with and without the validity number (identical to the third decimal); v2 omits it. Sample B still uses the loader's nearest-valid filled pixels.
6. **The `logN_free` option** (x100 after standardisation) is my way of making the area control effectively unpenalised; the plain `logN` column is shrunk like every other column.
7. **Not done, outside this phase:** the independent 64-clump recomputation and the user's by-eye scoring (`USER_INSPECTION.md` asks for the latter); the Phase 1, 3 and 4 items; any edit of `Reviews/` (including `AUTHORSHIP.md`); any test-partition access; git (read-only).
8. The audit also reports the `shared_entity_component_id` / sky-overlap argument for wider intervals: the clusters (533 multi-clump components of 17,017) are mostly singletons, so the cluster interval will be only modestly wider than the iid one; the tile bootstrap has 4 to 5 validation tiles and is a stress test, and the 0.5 degree block bootstrap is the more informative spatial sensitivity.
9. `provenance.json` is written after this README and lists it (it does not list itself).
10. **Hard-label rule and v1 parity (fix pass).** `scripts/probe_lib_v1.py` is kept verbatim (byte-equal to image probe v1's `probe_lib.py`, tested), including its `p >= 0.5` rule in `accuracy`, `balanced_accuracy` and `weighted_metrics`. Every v2 hard-label metric (`fit_probe_v2.grid_record`, `aggregate_v2.entry_stats`, `v2_lib.weighted_metrics_safe`) now goes through `scripts/v2_metrics.py`, which takes v1's `all_metrics` / `weighted_metrics` and replaces accuracy and balanced accuracy by the strict scikit-learn rule `p > 0.5` (an exact tie is class 0); log loss, average precision, Brier, RMSE and MAE are v1's, unchanged bit for bit. Consequences: (a) v2 and v1 accuracy agree exactly unless some probability is exactly 0.5 (a fitted logistic probability almost never is); (b) the v1 reproduction check (`aggregate_v2 --v1-grid-only --compare-v1`) compares only the main metric (log loss, RMSE), which is threshold-free, so it is unaffected; (c) the v1-parity tests that stay on `probe_lib_v1` do so on purpose: `fit_predict` against v1's `fit_probe` (predictions), the penalty grid, the threshold-free metrics, and accuracy when no probability equals 0.5 (`tests/test_metrics_strict.py` pins the exact-0.5 difference: 0.8 strict against 0.6 for v1 on its five-row example). A static test forbids a greater-or-equal probability threshold in any v2-owned script.

## Files

| Path | Content |
|---|---|
| `scripts/probe_lib_v1.py` | verbatim copy of `Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py` (SHA-256 f3934cb8657e545ab435d6d9858fa3ba77530044ced44d0c57b2c4986e8be360), a test checks equality |
| `scripts/v2_upstream.py` | SHA-256 pins of every upstream file imported or read; read-only loader access |
| `scripts/v2_norm.py`, `build_normalization.py` | M1 constants, transforms, z_bkg |
| `scripts/v2_data.py` | train / validation-only data access with partition guards |
| `scripts/v2_gate.py`, `field_recognition_gate.py` | S4 gate |
| `scripts/v2_lib.py`, `repr_plans.py` | M3 / M5 numpy helpers, configuration matrix, representations |
| `scripts/v2_metrics.py` | hard-label metrics with the strict `p > 0.5` rule on top of `probe_lib_v1` (fix pass) |
| `scripts/build_export_v2.py` | export (and dry run) with loader verification |
| `scripts/probe_torch_v2.py`, `extract_features_v2.py` | torch side (pt10) |
| `scripts/fit_probe_v2.py`, `aggregate_v2.py` | classifier fits (pt10 or Mac) and aggregation (Mac) |
| `scripts/run_all.py`, `make_provenance_probe_v2.py` | driver and plan, provenance |
| `configs/rerun_config.json` | the configuration matrix |
| `tests/` (Mac), `tests_gpu/` (pt10) | tests |
| `USER_INSPECTION.md` | how to inspect the contact sheets before any test unlock |
| `outputs/PLAN.md` | the commands and expected tables of the rerun (generated by `scripts/run_all.py --write-plan`; the authorship block is in the generator) |
| `outputs/normalization_constants_v2.json`, `z_bkg_report.json|csv`, `z_bkg_table.md` | M1 |
| `outputs/field_recognition_gate.json|md` | S4 |
| `outputs/export_dry_run/` | dry-run export: indices, labels, brightness features, manifest (the arrays are not written in a dry run) |
| `outputs/tests.log`, `provenance.json` | test log, SHA-256 of every file and every upstream input |

## How to rerun

See `outputs/PLAN.md` (generated by `python scripts/run_all.py --write-plan`). Mac steps use `/Users/vold/opt/anaconda3/bin/python3`, `nice -n 10`, `OMP_NUM_THREADS=2`; extraction and fitting run on pt10 after the user authorises the copy of the export.

## Revision history

- **2026-11-28, initial version** (Claude Sonnet subagent): pipeline, Mac steps, 93 tests.
- **2026-11-28, fix pass** (a second Claude Sonnet subagent of the same parent session, spawned by the supervising assistant; it changed only files of this run):
  1. **Hard-label rule (D3).** The verbatim `probe_lib_v1.py` uses `p >= 0.5`; v2's accuracy and balanced accuracy (point estimates and bootstrap, in `fit_probe_v2.grid_record`, `aggregate_v2.entry_stats` and `v2_lib.weighted_metrics_safe`) now use the strict scikit-learn rule `p > 0.5` through the new `scripts/v2_metrics.py`; `probe_lib_v1.py` is unchanged (still byte-equal to the upstream file) so v1 parity stays testable; see item 10 of the deviations. New tests: `tests/test_metrics_strict.py` (12); `tests/test_bootstrap.py` now compares with v2's metrics and, where no probability is exactly 0.5, with the verbatim v1 library. No fit exists yet, so no stored number changed.
  2. **Authorship (D7).** `outputs/PLAN.md` is generated by `scripts/run_all.py --write-plan`; the authorship block is now a constant (`PLAN_AUTHORSHIP`) written by the generator immediately below the title, and `outputs/PLAN.md` was regenerated (the rest of the text is byte-identical to the previous version); test in `tests/test_upstream_and_docs.py`.
  3. Tests: 93 -> 106, no skips (`outputs/tests.log` overwritten); `provenance.json` regenerated with `scripts/make_provenance_probe_v2.py`, every hash re-verified against the disk.
