# Round 3 follow-up: image probes refitted on the shared-train cohort, and a paired cluster bootstrap against the catalogue (validation only)

Author: Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified), session `0e292da3-fc25-47b4-8541-9c6bec4d61b9`, 2026-11-29. Contributor roles: the Sonnet subagent wrote the scripts and tests, ran the refit on pt10 and the bootstrap on the Mac, and wrote this README; the primary assistant specified the task. User decisions that shaped it: refit the primary image probes on shared-train within a 30-minute wall-time budget (estimate first); run the bootstrap now, the user reviews it later.
Independence: **not independent.** Same-session implementation and run; an extension of the round-3 runs, not an external check. The readings below are the subagent's, not findings that anyone has checked.
Scope: **train and validation only. Validation numbers, optimistic** (penalties, catalogue settings and model choices were made on these same validation clumps; the intervals do not include that optimism nor the variability of the training sets). No held-out file was opened, copied, loaded, scored or hashed; no guard was bypassed; test scoring is not approved. **For later statistical review by the user.**
The frozen runs `Runs/2026-11-28_image_probe_v2` and `Runs/2026-11-28_tabular_fair_comparison_v1` (and their `Models/` directories) were only read: both still verify against their `FROZEN_round3.json` (a test runs `make_frozen_round3.py --verify` and the dry run of `freeze_round3.py`). Everything new is in this run, in `Models/round3_post_antigravity/image_probe_v2_shared_train/`, and one registry block (below).

## Why

The round-2/3 diagnosis (`Reviews/2026-11-29_claude_round2_round3_validation_diagnosis.md`) listed two things to fix before any test scoring: **A2**, the image probes were trained on their own, larger training set while the catalogue models used the shared-train cohort, so the side-by-side numbers compared unequal training sets; and **A1**, the catalogue-vs-image gaps had no paired intervals.

## A2: the shared-train refit (pt10, 8.2 minutes, inside the 30-minute budget)

**Estimate (before starting).** The frozen run recorded the wall time of every configuration; the same 60 configurations took 9.5 minutes in the frozen run on a contended machine (8 jobs; presence CNNs 8.6 of them), and the shared-train cohort has about 5% fewer rows. Estimate: about 10 minutes at most, well under the 30-minute limit. **Actual: 490 s (8.2 min) of fitting**, 23:00:47 to 23:08:58 on 2026-11-29, 12 joblib workers x 2 BLAS threads (`OPENBLAS/MKL/OMP_NUM_THREADS=2`; the script refuses to start otherwise or when workers x threads exceeds the cores), on a machine that another agent's job was using (load 16 to 24 on 32 cores). **Cold fits only**: warm starts were not needed and so not used (and not verified).

**What was fitted** (`scripts/01_refit_shared_train.py`, which imports the frozen `fit_probe_v2.py`, `v2_lib.py`, `v2_heads.py` by path; SHA-256 of the pt10 copies equal the repository files): 60 configurations = samples B and A x tasks presence, binary class, mean class x {allsub CNN: ResNet-18, ConvNeXt-Tiny x field, field + target; controls: `bright_ell`, `bright_field` of `allsub`, `v1`, `nosub`}; buffer 0, label_version v3.2, grey input, LayerNorm none, no area column; the constant needs no fit. **Training rows = exactly the shared-train cohort** of the (sample, task) from `Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/shared_membership_v3_2.csv` (SHA-256 `bd635f81...37bf`, the receipt of the tabular run), validation rows = the shared-validation cohort. Counts (train / validation): B presence 10,302 / 1,809 (the probe's own: 10,863 / 2,759), B binary and mean class 2,199 / 436 (2,300 / 569), A presence 10,257 / 1,790 (10,815 / 2,728), A binary and mean class 2,187 / 428 (2,286 / 561); they equal the tabular bundle's (a test compares the row counts, ids and labels). Same penalty grid (lambda 1e-7 ... 1e2, plus lambda = 0 for the low-dimensional controls), standardisation with the TRAINING rows' statistics, selection of the smallest validation main metric with ties to the stronger penalty, mean-class clipping to [1, 2]: all by calling the frozen code (`Workspace.task_rows` is the only thing overridden, to restrict the rows). The penalty is therefore selected on the shared-validation clumps the score is computed on, like the catalogue models' choices.

**Outputs.** `outputs/fits/` (120 fit files, the grid scores and raw validation predictions of every penalty), `outputs/refit_results_shared_train.csv` (selected penalty, edge and convergence flags, validation metrics, per configuration), `Models/round3_post_antigravity/image_probe_v2_shared_train/2026-11-29_round3_shared_train_followup_v1__label_v3_2/` (60 heads, allow_pickle-free npz + json, `manifest.csv`; 123 files, 19 MB; its README describes them), `outputs/cohort/` (the cohort rows and receipt), `outputs/pt10_logs/`. Everything copied back from pt10 was verified: `shasum -a 256` of 246 files against the list computed on pt10, 0 differences. **Heads verified** (`scripts/05_verify_heads_shared.py`, pt10): all 1,176 penalty heads reproduce the fit's stored raw validation predictions exactly (max difference 0.0, tolerance 1e-12) and their standardisation equals the one recomputed from the shared-train rows (0.0).

**Per-clump validation predictions in the tabular `--external` format**: `outputs/external_hook_shared_train/image_probe_v2_shared_train__{S}_{task}_validation.csv` (`clump_id` as string, `y`, ten probability columns named like the frozen hook's: `allsub__{net}__{featset}`, `{variant}__bright_ell|bright_field`; exactly the shared-validation clumps, labels equal to the tabular bundle's; the mean-class files have the same format for the bootstrap, the hook itself takes presence and binary class only) and `external_hook_shared_train_manifest.json`.

**Aggregation** (`scripts/03_run_aggregate.py` runs the frozen `03_aggregate.py` with `--out-dir outputs/results_v3_2_shared_vs_own_train`; 80 `--external` entries: for A and B x presence and binary class the same ten configurations as `image_probe_v2 shared-train ...` and `image_probe_v2 own-train ...`, the own-train files taken unchanged from the frozen hook after a SHA-256 check): `outputs/results_v3_2_shared_vs_own_train/results.md` and `side_by_side_*.csv`. The tabular harness has no mean-class task, so mean class is compared in the bootstrap and in the like-for-like tables. `outputs/like_for_like_tables.md|csv` is the compact version with single-model cluster intervals for all three tasks; every number in it equals the frozen aggregation's to 5e-11 (checked in the bootstrap script and in a test).

### Like-for-like numbers (validation; identical clumps; lower log loss / RMSE is better)

Training set: catalogue and refits = shared-train; "own" = the frozen round-3 probe (its own, larger training set).

| presence, log loss (AP / ROC AUC) | B, 1,809 clumps | A, 1,790 clumps |
|---|---|---|
| constant (shared-train rate) | 0.5562 | 0.5538 |
| best catalogue: LightGBM, log-loss-optimal | 0.4890 (0.474 / 0.738) | 0.4865 (0.473 / 0.740) |
| linear L2 + missing indicators | 0.4904 (0.479 / 0.730) | 0.4888 (0.477 / 0.729) |
| ConvNeXt field+target, allsub: own / shared | 0.4821 / **0.4828** (0.485 / 0.743) | 0.4802 / **0.4806** (0.481 / 0.744) |
| ResNet-18 field+target, allsub: own / shared | 0.4852 / **0.4860** (0.487 / 0.745 own) | 0.4856 / **0.4857** (0.482 / 0.739) |
| brightness `bright_ell`, allsub: own / shared | 0.5041 / 0.5036 | 0.5016 / 0.5011 |
| brightness `bright_ell`, v1: own / shared | 0.4692 / 0.4688 | 0.4673 / 0.4672 |
| brightness `bright_ell`, nosub: own / shared | 0.4753 / 0.4754 | 0.4746 / 0.4746 |

| binary class, log loss | B, 436 clumps | A, 428 clumps |
|---|---|---|
| constant | 0.6464 | 0.6480 |
| best catalogue: LightGBM, frozen | 0.5615 | 0.5576 |
| linear L2 + missing indicators | 0.5628 | 0.5625 |
| ConvNeXt field+target, allsub: own / shared | 0.5440 / **0.5433** | 0.5454 / **0.5453** |
| ResNet-18 field+target, allsub: own / shared | 0.5468 / **0.5451** | 0.5487 / **0.5472** |
| brightness `bright_ell`, v1: own / shared | 0.5471 / 0.5462 | 0.5485 / 0.5481 |

| mean class, RMSE clipped to [1, 2] | B, 436 clumps | A, 428 clumps |
|---|---|---|
| constant | 0.4518 | 0.4528 |
| best catalogue (round-2 regressors: B LightGBM, A random forest) | 0.4186 | 0.4177 |
| ConvNeXt field+target, allsub: own / shared | 0.4136 / **0.4137** | 0.4147 / **0.4150** |
| ResNet-18 field+target, allsub: own / shared | 0.4161 / **0.4160** | 0.4167 / **0.4168** |
| brightness `bright_ell`, v1: own / shared | 0.4176 / 0.4176 | 0.4183 / 0.4183 |

**Reading (subagent's):** training on the shared-train cohort instead of the probe's own, about 5% larger set changes no number materially: for the 10 refitted configurations per cohort the main-metric change (shared minus own) lies within -0.0006 to +0.0008 in log loss for presence, -0.0022 to +0.0012 for binary class and -0.0002 to +0.0006 in RMSE for mean class, and no main-metric interval excludes 0 (group iv below: 0 of 60). 37 of the 60 selected penalties are identical to the own-train ones (the CNN ones in 22 of 24; the controls move along a flat optimum). So the A2 caveat of the diagnosis ("unequal training sets") does not change the comparison; the like-for-like gaps to the catalogue are those of the earlier table (about -0.006 presence, about -0.02 binary class for ConvNeXt).

Selection and convergence: no selected head is non-converged; 3 of 60 selections are at the unregularised edge (low-dimensional controls, sample B); two ConvNeXt field-only presence configurations (A and B) have 6 weak-penalty fits (<= 3.2e-6) at `max_iter`, none selected.

## A1: paired cluster bootstrap on the shared validation cohort (CPU, 26 s)

`scripts/04_bootstrap_paired.py` (+ `boot_lib.py`): for each sample x task, the shared-train refits, the own-train probes, the catalogue models and the constant, on the identical validation clumps (B presence 1,809, binary class 436, mean class 436; A 1,790 / 428 / 428). **Resampling:** whole clusters of `shared_entity_component_id` (the export index's `cluster_id`, which defines the same partition of the clumps as the tabular bundle's `component`; checked), via the frozen `v2_lib.group_bootstrap_counts` (the cluster bootstrap of `aggregate_v2.py`); **2,000 replicates**; fixed seeds (cluster seed 20261129 + 1000 x sample index + 10 x task index; iid and tile add 100,000 / 200,000), the SAME resamples for every model of a (sample, task), so differences are paired. Percentile 95% intervals, the mean of the replicate differences and the observed difference are both reported; iid-clump and source-tile resamplings are given for comparison (there are only **4 tiles** in the validation region, so the tile interval is a stress test, not an estimate). Clusters are almost clumps (1,753 clusters for 1,809 B presence clumps), so the cluster and iid intervals are nearly equal.

**Metrics.** Main: log loss (presence, binary class; clip 1e-15, as the frozen code) or RMSE on predictions clipped to [1, 2] (mean class); also average precision and ROC AUC (new weighted AUC, tested against scikit-learn) and, for mean class, MAE. **Catalogue models: `03_aggregate.py`'s `mean3` exactly**, i.e. the mean over the seeds 42, 17, 103 of the per-seed METRIC (not the metric of the mean probability); in each replicate every seed's metric is computed on the same resample and then averaged. Point values equal the frozen `aggregated_metrics.csv` to 5e-11 (20 catalogue models, 40 own-train columns; hard check in the script). The constant is the shared-train rate (v3.2): it differs slightly from the "constant" row of the frozen tables, which is a round-2 output scored on 1,806 clumps (B presence log loss 0.5562 on 1,809 clumps against 0.5549). **Best catalogue model by validation** (lowest main metric, resolved in the script): presence LightGBM log-loss-optimal (A and B); binary class LightGBM frozen (A and B; the `*_logloss_optimal` models are aliases of the frozen ones there); mean class the round-2 re-run's regressors (B LightGBM, A random forest). **Mean class has no round-3 catalogue run and no linear catalogue regressor**: its catalogue comparators are the round-2 re-run's saved shared-train regressors (v3.1 labels, which do not differ from v3.2 for the class tasks; the labels were checked equal to 5e-9), so "vs linear L2" does not exist for mean class.

**Pairs** (difference = first - second; negative favours the first for log loss and RMSE): **i** allsub ConvNeXt field+target (shared-train) vs best catalogue, linear L2 + indicators, constant; **ii** the same for ResNet-18; **iii** the brightness controls (`bright_ell` and `bright_field` of v1, nosub, allsub; shared-train refits) vs the best catalogue model; **iv** shared-train minus own-train of the same configuration (10 per cohort); extras (not headline): the CNN field-only configurations vs the references, and the allsub CNNs vs the allsub brightness control; all other catalogue models as second members. Outputs in `outputs/bootstrap/`: `paired_bootstrap_shared_validation.csv` (544 rows: every pair x metric, with the observed difference, bootstrap mean, cluster / iid / tile intervals, "excludes zero" flags, seeds), `paired_bootstrap_tables.md` (headline pairs by cohort), `point_metrics_shared_validation.csv` (every model, with single-model intervals), `bootstrap_meta.json`.

### Main-metric differences (cluster 95% interval; `*` = excludes 0; validation only)

| pair (first - second) | presence B | presence A | binary class B | binary class A | mean class B | mean class A |
|---|---|---|---|---|---|---|
| i ConvNeXt vs best catalogue | -0.0061 [-0.0177, +0.0059] | -0.0059 [-0.0177, +0.0055] | -0.0182 [-0.0442, +0.0075] | -0.0123 [-0.0366, +0.0140] | -0.0049 [-0.0160, +0.0064] | -0.0028 [-0.0145, +0.0084] |
| i ConvNeXt vs linear + ind. | -0.0075 [-0.0204, +0.0060] | -0.0083 [-0.0217, +0.0054] | -0.0195 [-0.0502, +0.0086] | -0.0172 [-0.0447, +0.0116] | n/a | n/a |
| i ConvNeXt vs constant | **-0.0733 [-0.0897, -0.0563]** `*` | **-0.0732 [-0.0916, -0.0560]** `*` | **-0.1031 [-0.1382, -0.0654]** `*` | **-0.1026 [-0.1390, -0.0651]** `*` | **-0.0381 [-0.0535, -0.0228]** `*` | **-0.0378 [-0.0530, -0.0224]** `*` |
| ii ResNet-18 vs best catalogue | -0.0030 [-0.0138, +0.0092] | -0.0007 [-0.0126, +0.0114] | -0.0164 [-0.0393, +0.0063] | -0.0104 [-0.0334, +0.0121] | -0.0026 [-0.0123, +0.0073] | -0.0009 [-0.0115, +0.0091] |
| ii ResNet-18 vs linear + ind. | -0.0044 [-0.0168, +0.0092] | -0.0031 [-0.0171, +0.0105] | -0.0177 [-0.0465, +0.0090] | -0.0153 [-0.0393, +0.0103] | n/a | n/a |
| ii ResNet-18 vs constant | **-0.0702 [-0.0865, -0.0531]** `*` | **-0.0680 [-0.0838, -0.0505]** `*` | **-0.1013 [-0.1301, -0.0707]** `*` | **-0.1008 [-0.1297, -0.0694]** `*` | **-0.0358 [-0.0478, -0.0237]** `*` | **-0.0360 [-0.0480, -0.0238]** `*` |
| iii `bright_ell` allsub vs best catalogue | **+0.0146 [+0.0022, +0.0275]** `*` | **+0.0146 [+0.0019, +0.0272]** `*` | -0.0073 [-0.0337, +0.0184] | -0.0012 [-0.0249, +0.0238] | +0.0044 [-0.0071, +0.0175] | +0.0060 [-0.0065, +0.0186] |
| iii `bright_ell` v1 vs best catalogue | **-0.0201 [-0.0327, -0.0077]** `*` | **-0.0193 [-0.0318, -0.0069]** `*` | -0.0153 [-0.0439, +0.0119] | -0.0095 [-0.0359, +0.0190] | -0.0010 [-0.0127, +0.0120] | +0.0005 [-0.0127, +0.0134] |
| iii `bright_ell` nosub vs best catalogue | **-0.0136 [-0.0256, -0.0017]** `*` | -0.0118 [-0.0247, +0.0011] | -0.0077 [-0.0345, +0.0207] | -0.0010 [-0.0278, +0.0269] | +0.0007 [-0.0110, +0.0133] | +0.0025 [-0.0098, +0.0147] |
| iv shared-train - own-train, ConvNeXt | +0.0007 [-0.0004, +0.0018] | +0.0003 [-0.0008, +0.0014] | -0.0006 [-0.0033, +0.0022] | -0.0001 [-0.0028, +0.0028] | +0.0001 [-0.0009, +0.0011] | +0.0002 [-0.0008, +0.0012] |
| iv shared-train - own-train, ResNet-18 | +0.0008 [-0.0002, +0.0019] | +0.0002 [-0.0009, +0.0012] | -0.0017 [-0.0047, +0.0012] | -0.0015 [-0.0042, +0.0011] | -0.0001 [-0.0010, +0.0008] | +0.0001 [-0.0008, +0.0009] |

(Best catalogue model: presence LightGBM log-loss-optimal; binary class LightGBM frozen; mean class round-2 LightGBM (B) / random forest (A). Field+target CNNs, shared-train refits. The `bright_field` controls, the other variants, AP and ROC AUC differences, and the iid / tile intervals are in the CSV and `paired_bootstrap_tables.md`.)

**Which gaps exclude 0 (cluster 95%, main metric):**
- **CNN vs the best catalogue model and vs the linear model: none excludes 0, in any of the six cohorts.** Neither the ConvNeXt nor the ResNet-18 field+target probe is separated from them (all 20 main-metric intervals include 0; the point differences are -0.001 to -0.008 in presence, -0.010 to -0.020 in binary class, -0.001 to -0.005 in RMSE). The AP and ROC AUC point differences favour the CNNs (presence AP +0.004 to +0.010, AUC -0.001 to +0.015; binary class AP +0.014 to +0.042, AUC +0.009 to +0.034), but of the 56 pair-metric rows (ConvNeXt and ResNet-18 vs best catalogue and linear, every metric) only one excludes 0: mean-class MAE, sample B, ConvNeXt vs the round-2 LightGBM, -0.0115 [-0.0218, -0.0012] (RMSE for the same pair does not). The gaps the diagnosis called "about 0.007 (presence) and about 0.02 (binary class)" are real as point estimates, but they are **not** distinguishable from zero on these clumps: the interval half-width is about 0.012 in presence and about 0.026 in binary class. Against the other round-3 catalogue models (non-headline rows): the CNNs are clearly better than the frozen LightGBM (-0.27, excludes 0) and the frozen random forest (-0.03 to -0.04, excludes 0) in presence, the two models whose settings were chosen on macro F1.
- **Every image or catalogue model vs the constant: yes**, in all six cohorts (e.g. presence B -0.073 and -0.070 for the two CNNs).
- **Brightness controls vs the best catalogue model (presence only):** allsub `bright_ell` is WORSE than the catalogue (+0.0146, excludes 0, A and B) and allsub `bright_field` worse still (+0.030); the v1-rule `bright_ell` is BETTER (-0.020 B, -0.019 A, excludes 0), and the nosub-rule `bright_ell` is better in B (-0.0136, excludes 0) but not in A (-0.0118 [-0.0247, +0.0011]). In binary class only the ellipse-free allsub `bright_field` control differs (worse by +0.027 B / +0.032 A, excludes 0); in mean class no control does (B allsub `bright_field` +0.012 [+0.0000, +0.0238] is borderline, its lower limit is +0.00003). I.e. the earlier finding that a 20-feature brightness summary with the background left in beats the catalogue in presence is not a noise effect on these clumps, while the CNN-vs-catalogue gap is.
- **Own-train vs shared-train: no main-metric pair excludes 0 (0 of 60)**; the training-set effect on the main metric is at most 0.0022 (of the 160 pair-metric rows including AP and AUC, 9 exclude 0: AP of the brightness controls up to 0.007, MAE up to 0.006).
- **allsub CNN vs the allsub brightness control of the same refit (extra rows):** presence B -0.0207 [-0.0342, -0.0065] (ConvNeXt) and -0.0176 [-0.0302, -0.0056] (ResNet-18), A -0.0205 and -0.0153, all excluding 0; binary and mean class include 0.
- Counts: of the 128 headline pairs, 22 exclude 0 (i: 6, ii: 6, iii: 10, iv: 0); the six in i and ii are the constant.
- With only 4 tiles the tile bootstrap flags some pairs the cluster bootstrap does not (e.g. binary class B ConvNeXt vs LightGBM); that interval is not a reliable estimate.

## Tests

`tests/` (20 tests, `outputs/tests.log`): cohort row counts, ids and labels equal the tabular bundle's (and the saved cohort file's); the membership reader refuses any partition but train / validation and any file but the receipted one; static scan of every script and test for held-out file names and unlock flags (pattern of the frozen runs' discipline tests, forbidden fragments built by concatenation), none writes inside a frozen run; the 60 specs are exactly the requested configurations and each key exists among the frozen run's fits with the same grid, `max_iter`, `tol` and feature count and a strictly smaller training set; the selection rule (ties to the stronger penalty, clipping); head round trip on synthetic data (reload reproduces the fit to 1e-12, no pickle), the saved real heads (sidecars, npz hashes, sizes, the pt10 verification file); the hook files against the fits and the cohort; weighted AUC against scikit-learn on tied scores and integer weights; the cluster bootstrap keeps clusters whole and is identical for equal seeds; mean-of-seed-metrics definition; the real bootstrap rerun twice is identical; the tabular aggregation and the bootstrap point metrics agree (100 models); both frozen runs still verify against their freeze records.

## Registry

`Models/tools/build_registry.py` got a second block (`register_round3_shared_train`, after the image-probe block, same style): it registers the 60 heads when their directory exists, after checking `manifest.csv` against the files, every sidecar (label v3.2, not smoke, npz hash, `n_train` = the shared-train size of the cohort receipt) and the fit each head came from. `python3 Models/tools/build_registry.py` was run once (879 -> 939 rows: 60 added, none changed or removed) and `--check` passes (939 rows). `Models/README.md` row counts are still the stale ones (not touched).

## Deviations, limits and what was not done

- The primary interval is the cluster bootstrap; the validation region has 4 tiles and about as many clusters as clumps, so the intervals are close to iid. The bootstrap resamples validation clumps only: it does not include the variability of the training set (a different shared-train sample), of the 3 catalogue seeds beyond the `mean3` average, or the optimism of tuning on these clumps.
- The comparisons use the penalty selected on the same validation clumps for every model (catalogue settings were chosen on them too): the CNN-vs-catalogue differences are not corrected for that.
- Mean class: the catalogue comparators are the round-2 regressors (no round-3 mean-class run; no linear model).
- The constant of this run (v3.2 shared-train rate on the full 1,809 / 1,790 clumps) is not the frozen tables' "constant" row (round 2, v3.1, 1,806 / 1,787 clumps).
- The round-2 image comparators of the tabular tables (constant, brightness, ResNet-18, ConvNeXt of image probe v1 on 1,806 clumps) also appear in `results_v3_2_shared_vs_own_train/results.md`; they are not part of this follow-up.
- The unstable configuration of diagnosis item A3 (ResNet-18, v1, `gray_imagenet`) was not touched; no test scoring, no refit on train + validation, no git, no edit of `Reviews/` or `Models/ROUNDS.md`.
- pt10: the work directory `~/astro-probe-20261129-shared-train` (fits, heads, logs; 20 MB) was left in place; the frozen run's work directory was only read.

## Files

`scripts/`: `st_lib.py` (paths, receipts, specs, the shared-cohort workspace), `01_refit_shared_train.py` (pt10), `02_make_hook.py`, `03_run_aggregate.py`, `04_bootstrap_paired.py` + `boot_lib.py`, `05_verify_heads_shared.py` (pt10), `06_like_for_like_tables.py`, `07_provenance.py`; `tests/`; `outputs/` (as above plus `aggregate_command.json`, `heads_verification_shared_train.json`); `provenance.json` (SHA-256 of code, inputs, outputs).

## How to rerun

pt10: `export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2; ~/astro-probe-20261127/venv/bin/python -B scripts/01_refit_shared_train.py --jobs 12 --frozen-scripts ~/astro-probe-20261128/scripts --membership shared_membership_v3_2.csv` (copy `scripts/st_lib.py`, the two pt10 scripts and the membership file first), then `05_verify_heads_shared.py --heads <heads dir>`; copy `fits/`, `cohort/`, the heads and the logs back with rsync. Mac (`/Users/vold/opt/anaconda3/bin/python3 -B`): `02_make_hook.py`, `03_run_aggregate.py`, `04_bootstrap_paired.py`, `06_like_for_like_tables.py`, then `python -B -m pytest tests -p no:cacheprovider`, `07_provenance.py`.

## Revision history

- 2026-11-29: first version (this author).
