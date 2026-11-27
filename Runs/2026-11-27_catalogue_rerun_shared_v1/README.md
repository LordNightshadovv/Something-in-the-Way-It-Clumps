# Frozen cell-D catalogue models re-run on the clumps shared with the image dataset, against the image probe and the brightness-only control (second catalogue result, validation only)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-27 (computations 23:43 to 23:55 +0800); README finalised 2026-11-28.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411 (parent session).
Contributors and roles: Claude Sonnet subagent wrote and ran every script, check and output in this directory (on the Mac and on pt10) and wrote this README. Supervisor: Claude Opus 5.5 (primary assistant; wrote the task brief and relayed the user's decision on the main comparison and the CPU limit). The user decided that the main comparison trains and scores every model only on clumps eligible for both the catalogue and the image models, authorised pt10 for the heavy work and set the Mac CPU limit. Code imported from earlier work, attribution unchanged: the frozen week-9 loader and model code (`Runs/2026-11-21_week9_maruccia/scripts/data.py`, `model.py`; see that run's README), the probe helpers (`Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py`, an earlier Claude Sonnet subagent).
Independence: implementation, checks and analysis by the same agent. NOT an independent check. The independent recomputations in `scripts/06_checks.py` (scikit-learn metrics, shared sets from the frozen loader's rows) are by the same author.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this run may write only inside this directory); the supervisor should add the index entry if this README is to be indexed.
Revision history: 2026-11-27, Claude Sonnet subagent: initial version. 2026-11-28, Claude Opus 5.5 (supervising assistant, claude-opus-5-5, same session), at the user's request: replaced the "post hoc" banner and added "Why this is a re-run, not a post-hoc analysis". No result changed. This hand edit means `scripts/07_make_readme.py` no longer regenerates the README exactly, and `outputs/provenance.json` records both README hashes.

> **Second catalogue result: the unchanged 21 November pipeline, re-run on the clumps shared with the image dataset.** Run after the image dataset (`Runs/2026-11-27_image_cutouts_v2`) changed which clumps are scored. No setting was changed. It does not replace the 21 November frozen result. Validation only.
> The original 21 November results (`Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/` and the model backups) are untouched. Nothing here was scored on the test partition; no test file was opened (details under "Test-data discipline").

## Why this is a re-run, not a post-hoc analysis

*Added 2026-11-28 by the supervising assistant at the user's request (see revision history).*

- **No setting changed.** The six catalogue models use exactly their frozen 21 November hyperparameters and seed (42), with no new tuning. That includes tree settings, learning rates and the selection rule. The image probe uses exactly the penalty strengths selected in `Runs/2026-11-27_image_probe_v1`. The brightness-only control and the constant use the same procedures as in that run.
- **Only the clumps changed, and for a reason unrelated to any result.** The comparison needs identical clumps. The image dataset excludes some clumps for its own reasons (the 150″ field crossing a section boundary; holes in the target ellipse), and the catalogue models exclude clumps lacking a physical value. The shared set is their intersection. No test score or test-region label informed which clumps are used.
- **No tailoring to the test set.** Nothing here was scored on test, and no choice was revised after seeing the 21 November test scores. In particular, the presence LightGBM's poorly calibrated probabilities were left as frozen.
- **What remains true:**
  - This comparison was designed after the first results existed. It is reported as a second result and does not replace the first.
  - The validation scores are optimistic for both sides, because both sides' hyperparameters were chosen on validation clumps that include these (see Headline).
  - When test is scored, both test results (21 November and this one) must be reported, not whichever looks better.

## What this is

The six frozen cell-D catalogue models of 21 November (presence, binary class and mean-class regression; LightGBM and random forest; buffer 0; the 14 base features; `complete_physical`; sky region), with their frozen hyper-parameters and seed (42), were refit **without any new tuning** on the clumps that are eligible for both the catalogue models and the image dataset (`Runs/2026-11-27_image_cutouts_v2`, sample B as main, sample A alongside), and compared with the image probe (`Runs/2026-11-27_image_probe_v1`: ResNet-18 and ConvNeXt-Tiny, field + target features), the brightness-only control and a constant, on **identical validation clumps**.

**Main comparison (the user's decision).** Every model is trained on the shared-train clumps and scored on the shared-validation clumps, for all three tasks: catalogue frozen configurations refit on shared-train (fit 1), image-probe configurations refit with the probe's selected penalty on shared-train (fit 3b), brightness-only control and constant refit on shared-train. Sample B is the main one, sample A is reported alongside. Models fitted on their own full training sets (fit 2, and the probe's existing predictions, fit 3a) appear **only** as a reproduction check and as secondary notes, labelled as not part of the comparison. The combinations (fit 5) are exploratory.

Shared clumps: B presence 10274 train / 1806 validation; B binary class and mean class 2199 / 436; A presence 10229 / 1787; A binary class and mean class 2187 / 428.

Reading of "missing catalogue values": the catalogue-eligible rows are exactly the frozen loader's (task label, sky region, all seven physical features present). Clumps with a missing physical feature are excluded and enter no analysis. As in the frozen loader, clumps with missing band-derived features (Herschel fluxes, colours) stay in the sample (LightGBM treats them natively, the forest and the linear models use training medians); their numbers are in the table "Shared rows with missing band-derived features" below, in case the user wants a stricter set.

## Headline (validation; every model fitted on the shared-train clumps, scored on the shared-validation clumps)

Interval = percentile 95% bootstrap over the shared-validation clumps (1,000 resamples, one draw per sample and task shared by every model, so differences are paired). `diff` = model minus reference, so negative is better for log loss and RMSE. The intervals do not include the variability of the training set or of the fit, and the hyper-parameters of both sides were chosen on validation clumps that include these shared-validation clumps (catalogue: macro F1 or MSE of the three-seed mean on the 21 November validation set; probe: penalty on log loss or RMSE on the probe's validation set), so the scores are optimistic.

### Sample B (main)

| Model | presence: log loss [95% CI] | binary class: log loss [95% CI] | mean class: RMSE [95% CI] |
|---|---|---|---|
| constant (shared-train rate / mean) | 0.5549 [0.5318, 0.5808] | 0.6464 [0.6318, 0.6610] | 0.4518 [0.4423, 0.4610] |
| catalogue LightGBM (frozen) | 0.7531 [0.6965, 0.8126] | 0.5590 [0.5215, 0.5953] | 0.4186 [0.4021, 0.4357] |
| catalogue random forest (frozen) | 0.5421 [0.4926, 0.6065] | 0.5677 [0.5315, 0.6042] | 0.4209 [0.4036, 0.4395] |
| brightness-only | 0.4702 [0.4458, 0.4946] | 0.5462 [0.5033, 0.5944] | 0.4176 [0.4003, 0.4358] |
| ResNet-18 field+target | 0.4833 [0.4617, 0.5063] | 0.5423 [0.4995, 0.5892] | 0.4184 [0.4016, 0.4355] |
| ConvNeXt-Tiny field+target | 0.4776 [0.4545, 0.5016] | 0.5378 [0.4914, 0.5911] | 0.4101 [0.3908, 0.4297] |

### Sample A (alongside)

| Model | presence: log loss [95% CI] | binary class: log loss [95% CI] | mean class: RMSE [95% CI] |
|---|---|---|---|
| constant (shared-train rate / mean) | 0.5524 [0.5269, 0.5779] | 0.6480 [0.6333, 0.6627] | 0.4528 [0.4433, 0.4619] |
| catalogue LightGBM (frozen) | 0.7791 [0.7147, 0.8500] | 0.5559 [0.5209, 0.5914] | 0.4180 [0.4013, 0.4339] |
| catalogue random forest (frozen) | 0.5036 [0.4803, 0.5288] | 0.5646 [0.5291, 0.6007] | 0.4177 [0.3998, 0.4342] |
| brightness-only | 0.4686 [0.4436, 0.4947] | 0.5482 [0.5084, 0.5890] | 0.4183 [0.3997, 0.4349] |
| ResNet-18 field+target | 0.4822 [0.4602, 0.5070] | 0.5456 [0.5001, 0.5945] | 0.4168 [0.4008, 0.4329] |
| ConvNeXt-Tiny field+target | 0.4755 [0.4523, 0.5011] | 0.5376 [0.4913, 0.5846] | 0.4101 [0.3919, 0.4280] |

Full tables with the paired differences against the constant, the catalogue LightGBM and the brightness-only control and the other metrics follow (also in `outputs/results_metrics.csv`, `outputs/results_paired_differences.csv`, `outputs/results_tables.md`).

#### Sample B, presence (shared-validation clumps 1806; shared-train clumps 10274)

| Model | log loss [95% CI] | diff vs constant [95% CI] | diff vs catalogue LightGBM [95% CI] | diff vs brightness-only [95% CI] | avg. precision | accuracy at 0.5 | Brier |
|---|---|---|---|---|---|---|---|
| constant (shared-train rate / mean) | 0.5549 [0.5318, 0.5808] | - | -0.1983 [-0.2497, -0.1481] | +0.0847 [+0.0674, +0.1017] | 0.241 [0.224, 0.261] | 0.759 [0.739, 0.776] | 0.184 [0.174, 0.195] |
| catalogue LightGBM (frozen) | 0.7531 [0.6965, 0.8126] | +0.1983 [+0.1481, +0.2497] | - | +0.2830 [+0.2343, +0.3313] | 0.400 [0.357, 0.452] | 0.740 [0.720, 0.760] | 0.203 [0.189, 0.218] |
| catalogue random forest (frozen) | 0.5421 [0.4926, 0.6065] | -0.0128 [-0.0605, +0.0476] | -0.2110 [-0.2691, -0.1413] | +0.0720 [+0.0292, +0.1294] | 0.431 [0.389, 0.482] | 0.767 [0.747, 0.785] | 0.166 [0.158, 0.176] |
| brightness-only | 0.4702 [0.4458, 0.4946] | -0.0847 [-0.1017, -0.0674] | -0.2830 [-0.3313, -0.2343] | - | 0.534 [0.487, 0.582] | 0.785 [0.765, 0.803] | 0.152 [0.142, 0.161] |
| ResNet-18 field+target | 0.4833 [0.4617, 0.5063] | -0.0716 [-0.0878, -0.0562] | -0.2699 [-0.3191, -0.2220] | +0.0131 [+0.0012, +0.0246] | 0.483 [0.435, 0.535] | 0.776 [0.756, 0.793] | 0.157 [0.149, 0.167] |
| ConvNeXt-Tiny field+target | 0.4776 [0.4545, 0.5016] | -0.0773 [-0.0948, -0.0606] | -0.2756 [-0.3232, -0.2276] | +0.0074 [-0.0054, +0.0210] | 0.492 [0.444, 0.545] | 0.776 [0.757, 0.794] | 0.156 [0.146, 0.166] |

#### Sample B, binary class (shared-validation clumps 436; shared-train clumps 2199)

| Model | log loss [95% CI] | diff vs constant [95% CI] | diff vs catalogue LightGBM [95% CI] | diff vs brightness-only [95% CI] | avg. precision | accuracy at 0.5 | balanced accuracy |
|---|---|---|---|---|---|---|---|
| constant (shared-train rate / mean) | 0.6464 [0.6318, 0.6610] | - | +0.0874 [+0.0573, +0.1161] | +0.1002 [+0.0605, +0.1354] | 0.319 [0.275, 0.362] | 0.681 [0.638, 0.725] | 0.500 [0.500, 0.500] |
| catalogue LightGBM (frozen) | 0.5590 [0.5215, 0.5953] | -0.0874 [-0.1161, -0.0573] | - | +0.0128 [-0.0171, +0.0402] | 0.588 [0.505, 0.674] | 0.755 [0.713, 0.796] | 0.674 [0.630, 0.720] |
| catalogue random forest (frozen) | 0.5677 [0.5315, 0.6042] | -0.0787 [-0.1070, -0.0486] | +0.0087 [-0.0026, +0.0207] | +0.0215 [-0.0105, +0.0496] | 0.578 [0.494, 0.656] | 0.736 [0.693, 0.780] | 0.642 [0.601, 0.685] |
| brightness-only | 0.5462 [0.5033, 0.5944] | -0.1002 [-0.1354, -0.0605] | -0.0128 [-0.0402, +0.0171] | - | 0.600 [0.511, 0.688] | 0.755 [0.709, 0.796] | 0.667 [0.621, 0.714] |
| ResNet-18 field+target | 0.5423 [0.4995, 0.5892] | -0.1041 [-0.1419, -0.0653] | -0.0167 [-0.0464, +0.0130] | -0.0039 [-0.0359, +0.0242] | 0.583 [0.502, 0.678] | 0.716 [0.674, 0.759] | 0.623 [0.582, 0.671] |
| ConvNeXt-Tiny field+target | 0.5378 [0.4914, 0.5911] | -0.1086 [-0.1486, -0.0625] | -0.0212 [-0.0529, +0.0106] | -0.0084 [-0.0424, +0.0252] | 0.612 [0.524, 0.696] | 0.729 [0.686, 0.771] | 0.654 [0.609, 0.700] |

#### Sample B, mean class (shared-validation clumps 436; shared-train clumps 2199)

| Model | RMSE [95% CI] | diff vs constant [95% CI] | diff vs catalogue LightGBM [95% CI] | diff vs brightness-only [95% CI] | MAE |
|---|---|---|---|---|---|
| constant (shared-train rate / mean) | 0.4518 [0.4423, 0.4610] | - | +0.0332 [+0.0182, +0.0471] | +0.0342 [+0.0188, +0.0505] | 0.427 [0.413, 0.440] |
| catalogue LightGBM (frozen) | 0.4186 [0.4021, 0.4357] | -0.0332 [-0.0471, -0.0182] | - | +0.0010 [-0.0125, +0.0137] | 0.380 [0.363, 0.397] |
| catalogue random forest (frozen) | 0.4209 [0.4036, 0.4395] | -0.0309 [-0.0466, -0.0141] | +0.0023 [-0.0038, +0.0085] | +0.0033 [-0.0112, +0.0171] | 0.378 [0.362, 0.396] |
| brightness-only | 0.4176 [0.4003, 0.4358] | -0.0342 [-0.0505, -0.0188] | -0.0010 [-0.0137, +0.0125] | - | 0.373 [0.355, 0.391] |
| ResNet-18 field+target | 0.4184 [0.4016, 0.4355] | -0.0334 [-0.0477, -0.0189] | -0.0002 [-0.0121, +0.0124] | +0.0008 [-0.0126, +0.0132] | 0.377 [0.360, 0.394] |
| ConvNeXt-Tiny field+target | 0.4101 [0.3908, 0.4297] | -0.0417 [-0.0591, -0.0245] | -0.0085 [-0.0205, +0.0041] | -0.0075 [-0.0218, +0.0055] | 0.360 [0.342, 0.380] |

#### Sample A, presence (shared-validation clumps 1787; shared-train clumps 10229)

| Model | log loss [95% CI] | diff vs constant [95% CI] | diff vs catalogue LightGBM [95% CI] | diff vs brightness-only [95% CI] | avg. precision | accuracy at 0.5 | Brier |
|---|---|---|---|---|---|---|---|
| constant (shared-train rate / mean) | 0.5524 [0.5269, 0.5779] | - | -0.2267 [-0.2861, -0.1730] | +0.0838 [+0.0657, +0.1014] | 0.240 [0.220, 0.259] | 0.760 [0.741, 0.780] | 0.183 [0.172, 0.194] |
| catalogue LightGBM (frozen) | 0.7791 [0.7147, 0.8500] | +0.2267 [+0.1730, +0.2861] | - | +0.3105 [+0.2612, +0.3654] | 0.390 [0.348, 0.434] | 0.733 [0.712, 0.752] | 0.207 [0.191, 0.223] |
| catalogue random forest (frozen) | 0.5036 [0.4803, 0.5288] | -0.0488 [-0.0686, -0.0293] | -0.2755 [-0.3264, -0.2306] | +0.0350 [+0.0190, +0.0506] | 0.428 [0.384, 0.478] | 0.762 [0.741, 0.781] | 0.165 [0.156, 0.175] |
| brightness-only | 0.4686 [0.4436, 0.4947] | -0.0838 [-0.1014, -0.0657] | -0.3105 [-0.3654, -0.2612] | - | 0.532 [0.481, 0.582] | 0.789 [0.770, 0.809] | 0.151 [0.141, 0.161] |
| ResNet-18 field+target | 0.4822 [0.4602, 0.5070] | -0.0702 [-0.0840, -0.0551] | -0.2969 [-0.3536, -0.2458] | +0.0136 [+0.0016, +0.0262] | 0.476 [0.428, 0.523] | 0.776 [0.755, 0.795] | 0.157 [0.147, 0.167] |
| ConvNeXt-Tiny field+target | 0.4755 [0.4523, 0.5011] | -0.0770 [-0.0928, -0.0614] | -0.3036 [-0.3572, -0.2520] | +0.0068 [-0.0061, +0.0205] | 0.492 [0.445, 0.541] | 0.781 [0.760, 0.799] | 0.155 [0.145, 0.165] |

#### Sample A, binary class (shared-validation clumps 428; shared-train clumps 2187)

| Model | log loss [95% CI] | diff vs constant [95% CI] | diff vs catalogue LightGBM [95% CI] | diff vs brightness-only [95% CI] | avg. precision | accuracy at 0.5 | balanced accuracy |
|---|---|---|---|---|---|---|---|
| constant (shared-train rate / mean) | 0.6480 [0.6333, 0.6627] | - | +0.0921 [+0.0635, +0.1208] | +0.0998 [+0.0658, +0.1342] | 0.322 [0.278, 0.367] | 0.678 [0.633, 0.722] | 0.500 [0.500, 0.500] |
| catalogue LightGBM (frozen) | 0.5559 [0.5209, 0.5914] | -0.0921 [-0.1208, -0.0635] | - | +0.0077 [-0.0191, +0.0334] | 0.600 [0.521, 0.688] | 0.755 [0.713, 0.797] | 0.677 [0.633, 0.724] |
| catalogue random forest (frozen) | 0.5646 [0.5291, 0.6007] | -0.0834 [-0.1114, -0.0561] | +0.0087 [-0.0022, +0.0184] | +0.0164 [-0.0127, +0.0449] | 0.601 [0.525, 0.680] | 0.741 [0.701, 0.780] | 0.643 [0.603, 0.688] |
| brightness-only | 0.5482 [0.5084, 0.5890] | -0.0998 [-0.1342, -0.0658] | -0.0077 [-0.0334, +0.0191] | - | 0.604 [0.526, 0.691] | 0.752 [0.713, 0.792] | 0.665 [0.624, 0.709] |
| ResNet-18 field+target | 0.5456 [0.5001, 0.5945] | -0.1024 [-0.1424, -0.0593] | -0.0103 [-0.0406, +0.0220] | -0.0026 [-0.0329, +0.0287] | 0.594 [0.514, 0.682] | 0.724 [0.680, 0.764] | 0.633 [0.592, 0.676] |
| ConvNeXt-Tiny field+target | 0.5376 [0.4913, 0.5846] | -0.1104 [-0.1500, -0.0701] | -0.0183 [-0.0500, +0.0131] | -0.0106 [-0.0430, +0.0220] | 0.617 [0.539, 0.700] | 0.738 [0.699, 0.780] | 0.666 [0.622, 0.713] |

#### Sample A, mean class (shared-validation clumps 428; shared-train clumps 2187)

| Model | RMSE [95% CI] | diff vs constant [95% CI] | diff vs catalogue LightGBM [95% CI] | diff vs brightness-only [95% CI] | MAE |
|---|---|---|---|---|---|
| constant (shared-train rate / mean) | 0.4528 [0.4433, 0.4619] | - | +0.0348 [+0.0207, +0.0495] | +0.0345 [+0.0195, +0.0514] | 0.428 [0.414, 0.442] |
| catalogue LightGBM (frozen) | 0.4180 [0.4013, 0.4339] | -0.0348 [-0.0495, -0.0207] | - | -0.0004 [-0.0132, +0.0123] | 0.380 [0.363, 0.396] |
| catalogue random forest (frozen) | 0.4177 [0.3998, 0.4342] | -0.0350 [-0.0519, -0.0199] | -0.0002 [-0.0065, +0.0057] | -0.0006 [-0.0140, +0.0126] | 0.376 [0.359, 0.393] |
| brightness-only | 0.4183 [0.3997, 0.4349] | -0.0345 [-0.0514, -0.0195] | +0.0004 [-0.0123, +0.0132] | - | 0.374 [0.355, 0.391] |
| ResNet-18 field+target | 0.4168 [0.4008, 0.4329] | -0.0360 [-0.0502, -0.0215] | -0.0012 [-0.0126, +0.0108] | -0.0015 [-0.0140, +0.0124] | 0.375 [0.359, 0.391] |
| ConvNeXt-Tiny field+target | 0.4101 [0.3919, 0.4280] | -0.0426 [-0.0595, -0.0266] | -0.0078 [-0.0204, +0.0056] | -0.0082 [-0.0219, +0.0066] | 0.361 [0.343, 0.380] |

Notes on the numbers: the catalogue regression models are scored with their predictions bounded to [1, 2], as in the frozen scoring (none of the shared-validation predictions of either catalogue regression model was clipped, samples B and A: 0 clipped, `outputs/aggregate_summary.json`); the probe's ridge predictions are not bounded. The log loss clips probabilities at 1e-15 (the probe's definition). The frozen presence LightGBM (800 rounds, learning rate 0.2) and presence random forest (fully grown trees) are scored here with the log loss as defined above. The frozen settings were selected on macro F1 (classification and presence) and MSE (regression), not on log loss. The presence LightGBM was trained on the CUDA build, which is not bit-reproducible; the spread over 20 refits is in the section on reproduction (log loss sd 0.0003 on B, 0.0003 on A); the headline value is the first fit.

## Exploratory combinations (EXPLORATORY; not part of the comparison)

Linear models (the probe's classifier types: L2 logistic regression for presence and binary class, ridge for mean class) on the 14 catalogue features (the 12 positive-scale columns sign-preserving log1p transformed as in the probe's brightness features, the two colours untouched, shared-train medians for missing values, then standardised together with the other block) joined with the brightness-only features or the image-probe features (field + target). **The penalty is chosen on the shared-validation clumps themselves over the same 13-value grid (1e-4 to 1e2), so these scores are optimistic**; a star marks a selection at the first or last grid value. "Catalogue only, linear" is the same model on the catalogue block alone (a reference for the linear preprocessing). The preprocessing is a choice made here, not part of any frozen specification. Differences are against the headline catalogue LightGBM (shared-train).

### Sample B

| Model (EXPLORATORY) | presence: log loss [95% CI]; selected penalty | binary class: log loss [95% CI]; selected penalty | mean class: RMSE [95% CI]; selected penalty |
|---|---|---|---|
| catalogue only, linear (penalty on shared-val) | 0.4910 [0.4701, 0.5153]; 0.0001* | 0.5619 [0.5170, 0.6100]; 0.0001* | 0.4262 [0.4111, 0.4428]; 0.316 |
| catalogue + brightness-only (penalty on shared-val) | 0.4653 [0.4406, 0.4907]; 0.0001* | 0.5293 [0.4826, 0.5810]; 0.000316 | 0.4106 [0.3917, 0.4301]; 0.001 |
| catalogue + ResNet-18 field+target (penalty on shared-val) | 0.4810 [0.4597, 0.5039]; 1 | 0.5414 [0.4983, 0.5873]; 1 | 0.4182 [0.4016, 0.4353]; 10 |
| catalogue + ConvNeXt-Tiny field+target (penalty on shared-val) | 0.4763 [0.4533, 0.5006]; 1 | 0.5377 [0.4907, 0.5902]; 1 | 0.4101 [0.3909, 0.4296]; 10 |

| Model (EXPLORATORY) | presence: diff vs catalogue LightGBM (shared-train) [95% CI] | binary class: diff vs catalogue LightGBM (shared-train) [95% CI] | mean class: diff vs catalogue LightGBM (shared-train) [95% CI] |
|---|---|---|---|
| catalogue only, linear (penalty on shared-val) | -0.2621 [-0.3089, -0.2158] | +0.0029 [-0.0173, +0.0254] | +0.0076 [-0.0001, +0.0153] |
| catalogue + brightness-only (penalty on shared-val) | -0.2878 [-0.3346, -0.2407] | -0.0297 [-0.0562, -0.0005] | -0.0080 [-0.0196, +0.0026] |
| catalogue + ResNet-18 field+target (penalty on shared-val) | -0.2721 [-0.3215, -0.2242] | -0.0176 [-0.0472, +0.0111] | -0.0004 [-0.0125, +0.0121] |
| catalogue + ConvNeXt-Tiny field+target (penalty on shared-val) | -0.2769 [-0.3244, -0.2289] | -0.0213 [-0.0523, +0.0097] | -0.0085 [-0.0207, +0.0039] |

### Sample A

| Model (EXPLORATORY) | presence: log loss [95% CI]; selected penalty | binary class: log loss [95% CI]; selected penalty | mean class: RMSE [95% CI]; selected penalty |
|---|---|---|---|
| catalogue only, linear (penalty on shared-val) | 0.4893 [0.4675, 0.5131]; 0.0316 | 0.5621 [0.5169, 0.6102]; 0.0001* | 0.4260 [0.4109, 0.4395]; 0.316 |
| catalogue + brightness-only (penalty on shared-val) | 0.4653 [0.4384, 0.4937]; 0.0001* | 0.5295 [0.4827, 0.5777]; 0.000316 | 0.4109 [0.3902, 0.4294]; 0.001 |
| catalogue + ResNet-18 field+target (penalty on shared-val) | 0.4800 [0.4584, 0.5058]; 1 | 0.5446 [0.4991, 0.5936]; 1 | 0.4165 [0.4006, 0.4328]; 10 |
| catalogue + ConvNeXt-Tiny field+target (penalty on shared-val) | 0.4742 [0.4512, 0.5000]; 1 | 0.5373 [0.4907, 0.5838]; 1 | 0.4100 [0.3918, 0.4279]; 10 |

| Model (EXPLORATORY) | presence: diff vs catalogue LightGBM (shared-train) [95% CI] | binary class: diff vs catalogue LightGBM (shared-train) [95% CI] | mean class: diff vs catalogue LightGBM (shared-train) [95% CI] |
|---|---|---|---|
| catalogue only, linear (penalty on shared-val) | -0.2898 [-0.3444, -0.2393] | +0.0062 [-0.0149, +0.0302] | +0.0081 [+0.0007, +0.0153] |
| catalogue + brightness-only (penalty on shared-val) | -0.3138 [-0.3667, -0.2643] | -0.0264 [-0.0509, -0.0003] | -0.0071 [-0.0191, +0.0050] |
| catalogue + ResNet-18 field+target (penalty on shared-val) | -0.2991 [-0.3556, -0.2480] | -0.0113 [-0.0405, +0.0202] | -0.0014 [-0.0127, +0.0102] |
| catalogue + ConvNeXt-Tiny field+target (penalty on shared-val) | -0.3048 [-0.3582, -0.2534] | -0.0186 [-0.0494, +0.0127] | -0.0079 [-0.0205, +0.0052] |

The full per-task tables (all metrics, differences against the constant, the catalogue LightGBM and the brightness-only control) for these rows are in `outputs/results_tables.md`.

## Counts and reasons rows drop

Definitions. **Catalogue-eligible** = the rows of the frozen loader (`data.py`, unchanged, hash-checked against the snapshot) applied to the assembly v2 inputs: cell D, buffer 0, base features, `complete_physical`, paper sky region (10 <= l <= 60 deg, |b| <= 1 deg) and the task's label (presence: `eligible_presence`; binary class: `eligible_binary_class`; mean class: `eligible_mean_class_regression`). **Image-eligible** = clumps of the image dataset's sample B (or A), zero buffer, with the task's label (eligibility flag true and label not null). **Shared** = intersection, separately for train and validation (the shared-train and shared-validation sets are disjoint). The per-clump status of every clump is in `outputs/shared_sets/clump_status.csv`, the shared clump IDs in `outputs/shared_sets/membership.csv`. The sky region removes no task-eligible row in either partition (the "task label" and "in sky region" columns are equal).

### Counts, sample B

| Task | Partition | v2 partition rows | task label | in sky region | complete physical = **catalogue-eligible** | image partition rows | **image-eligible** | **shared** | catalogue-eligible, not shared | image-eligible, not shared | positives (cat / img / shared) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| presence | train | 11217 | 10851 | 10851 | 10284 | 11201 | 10835 | 10274 | 10 | 561 | 2199 / 2300 / 2199 |
| presence | validation | 2855 | 2774 | 2774 | 1815 | 2834 | 2754 | 1806 | 9 | 948 | 437 / 569 / 436 |
| binary class | train | 11217 | 2299 | 2299 | 2199 | 11201 | 2300 | 2199 | 0 | 101 | 917 / 965 / 917 |
| binary class | validation | 2855 | 571 | 571 | 437 | 2834 | 569 | 436 | 1 | 133 | 140 / 212 / 139 |
| mean class | train | 11217 | 2299 | 2299 | 2199 | 11201 | 2300 | 2199 | 0 | 101 | mean label 1.4516 / 1.4536 / 1.4516 |
| mean class | validation | 2855 | 571 | 571 | 437 | 2834 | 569 | 436 | 1 | 133 | mean label 1.3721 / 1.4192 / 1.3713 |

### Counts, sample A

| Task | Partition | v2 partition rows | task label | in sky region | complete physical = **catalogue-eligible** | image partition rows | **image-eligible** | **shared** | catalogue-eligible, not shared | image-eligible, not shared | positives (cat / img / shared) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| presence | train | 11217 | 10851 | 10851 | 10284 | 11152 | 10787 | 10229 | 55 | 558 | 2199 / 2286 / 2187 |
| presence | validation | 2855 | 2774 | 2774 | 1815 | 2802 | 2723 | 1787 | 28 | 936 | 437 / 561 / 428 |
| binary class | train | 11217 | 2299 | 2299 | 2199 | 11152 | 2286 | 2187 | 12 | 99 | 917 / 961 / 914 |
| binary class | validation | 2855 | 571 | 571 | 437 | 2802 | 561 | 428 | 9 | 133 | 140 / 211 / 138 |
| mean class | train | 11217 | 2299 | 2299 | 2199 | 11152 | 2286 | 2187 | 12 | 99 | mean label 1.4516 / 1.4545 / 1.4525 |
| mean class | validation | 2855 | 571 | 571 | 437 | 2802 | 561 | 428 | 9 | 133 | mean label 1.3721 / 1.4216 / 1.3735 |

### Why catalogue-eligible clumps are not image-eligible (reasons from `reason_B` / `reason_A` of `cutout_manifest.csv`, read with `float_precision='round_trip'`), sample B

| Reason | presence train | presence validation | binary class train | binary class validation | mean class train | mean class validation |
|---|---|---|---|---|---|---|
| image sample B excludes the clump: hole_in_ellipse:160 | 1 | 0 | 0 | 0 | 0 | 0 |
| image sample B excludes the clump: hole_in_ellipse:250 | 1 | 3 | 0 | 0 | 0 | 0 |
| image sample B excludes the clump: section_support_fail | 8 | 6 | 0 | 1 | 0 | 1 |

### The same, sample A

| Reason | presence train | presence validation | binary class train | binary class validation | mean class train | mean class validation |
|---|---|---|---|---|---|---|
| image sample A excludes the clump: incomplete:160 | 7 | 0 | 1 | 0 | 1 | 0 |
| image sample A excludes the clump: incomplete:250 | 40 | 22 | 11 | 8 | 11 | 8 |
| image sample A excludes the clump: section_support_fail | 8 | 6 | 0 | 1 | 0 | 1 |

### Why image-eligible clumps are not catalogue-eligible (sequential in the loader's order: label, sky, physical), sample B

| Reason | presence train | presence validation | binary class train | binary class validation | mean class train | mean class validation |
|---|---|---|---|---|---|---|
| a physical feature is missing (complete_physical) | 559 | 948 | 99 | 133 | 99 | 133 |
| not a row of assembly v2 (new row under the image footprint) | 2 | 0 | 2 | 0 | 2 | 0 |

### The same, sample A

| Reason | presence train | presence validation | binary class train | binary class validation | mean class train | mean class validation |
|---|---|---|---|---|---|---|
| a physical feature is missing (complete_physical) | 558 | 936 | 99 | 133 | 99 | 133 |

"Not a row of assembly v2" are the two training clumps (18975, 20682) that return under sample B's footprint and are not in assembly v2 (see the dataset README); they have no catalogue-eligible partner. All other image-eligible clumps that are not shared lack at least one of the seven physical features.

### Image dataset funnel (parents of each partition by centre rule -> sample, manifest reasons; all labels and tasks together)

Sample B:

| Partition | parents (centre rule) | manifest reason_B | parents |
|---|---|---|---|
| train | 11255 | included | 11201 |
| train | 11255 | section_support_fail | 28 |
| train | 11255 | hole_in_ellipse:250 | 24 |
| train | 11255 | hole_in_ellipse:160 | 1 |
| train | 11255 | hole_in_ellipse:250;hole_in_ellipse:350 | 1 |
| validation | 2891 | included | 2834 |
| validation | 2891 | section_support_fail | 33 |
| validation | 2891 | hole_in_ellipse:250 | 20 |
| validation | 2891 | map_edge:160 | 2 |
| validation | 2891 | hole_in_ellipse:250;hole_in_ellipse:350 | 1 |
| validation | 2891 | map_edge:70;map_edge:160 | 1 |

Sample A:

| Partition | parents (centre rule) | manifest reason_A | parents |
|---|---|---|---|
| train | 11255 | included | 11152 |
| train | 11255 | incomplete:250 | 66 |
| train | 11255 | section_support_fail | 28 |
| train | 11255 | incomplete:160 | 7 |
| train | 11255 | incomplete:70;incomplete:160;incomplete:250;incomplete:350;incomplete:500 | 2 |
| validation | 2891 | included | 2802 |
| validation | 2891 | incomplete:250 | 50 |
| validation | 2891 | section_support_fail | 33 |
| validation | 2891 | incomplete:160 | 2 |
| validation | 2891 | incomplete:160;incomplete:250;incomplete:350 | 1 |
| validation | 2891 | incomplete:70;incomplete:160 | 1 |
| validation | 2891 | incomplete:160;incomplete:250;incomplete:350;incomplete:500 | 1 |
| validation | 2891 | incomplete:250;incomplete:350;incomplete:500 | 1 |

### Shared rows with missing band-derived features

| Sample | Task | Partition | shared rows | with at least one missing band-derived feature (flux, colour) | with all 14 features |
|---|---|---|---|---|---|
| B | presence | train | 10274 | 7497 | 2777 |
| B | presence | validation | 1806 | 1220 | 586 |
| B | binary class | train | 2199 | 1160 | 1039 |
| B | binary class | validation | 436 | 208 | 228 |
| B | mean class | train | 2199 | 1160 | 1039 |
| B | mean class | validation | 436 | 208 | 228 |
| A | presence | train | 10229 | 7467 | 2762 |
| A | presence | validation | 1787 | 1208 | 579 |
| A | binary class | train | 2187 | 1155 | 1032 |
| A | binary class | validation | 428 | 203 | 225 |
| A | mean class | train | 2187 | 1155 | 1032 |
| A | mean class | validation | 428 | 203 | 225 |

## Identity of the inputs

The feature values of the shared rows are assembly v2's (the frozen loader's). They equal the image dataset's catalogue inputs: for every row present in both (train and validation, samples B and A) all 27 columns of `X_*` and all columns of `y_*` are identical as text (`outputs/verification/v2_vs_image_catalogue_inputs_identity.json`, 0 mismatching cells), and on the shared rows the seven physical and five Herschel flux columns are equal as numbers (`shared_rows_feature_identity.json`, 0 unequal cells). The labels of the shared rows equal between the loader and the image dataset's `y_*` files (asserted for every sample, task and partition). The Elia distance used to scale the fluxes to 1 kpc comes from the frozen spatial partition file read by the loader; the image dataset's catalogue inputs do not carry it.

## Reproduction check of the 21 November validation scores (fit 2 setup; NOT part of the comparison)

The six frozen configurations were refit on the full original catalogue training set (as on 21 November: the loader's training rows, seed 42, jobs 4, LightGBM on CUDA, in the original runtime, see below) and scored on the full original catalogue validation set, then compared with `cell_D_frozen_test_v1/{key}_validation.csv` and with the validation entries of that run's `metrics.json` (only the `validation` and `validation_rows` entries are read; no test entry is used).

| Frozen model (21 Nov key) | validation rows | max abs difference of probability / raw prediction, refit vs 21 Nov csv | label flips | recorded scores (refit; 21 Nov value in brackets) | not recorded on 21 Nov, for reference | reproduced to the recorded precision |
|---|---|---|---|---|---|---|
| presence_lightgbm | 1815 | 8.6e-02 | 1 | accuracy 0.752617 (recorded 0.753168); macro F1 0.609822 (recorded 0.610281); class-1 recall 0.306636 (recorded 0.306636) | log loss 0.744160 (frozen csv 0.743801) | no |
| presence_random_forest | 1815 | 0.0e+00 | 0 | accuracy 0.764738 (recorded 0.764738); macro F1 0.594503 (recorded 0.594503); class-1 recall 0.242563 (recorded 0.242563) | log loss 0.504371 (frozen csv 0.504371) | yes (scores and confusion matrix equal) |
| classification_lightgbm | 437 | 2.5e-09 | 0 | accuracy 0.752860 (recorded 0.752860); macro F1 0.684856 (recorded 0.684856); class-1 recall 0.450000 (recorded 0.450000) | log loss 0.561337 (frozen csv 0.561337) | yes (scores and confusion matrix equal) |
| classification_random_forest | 437 | 2.2e-16 | 0 | accuracy 0.734554 (recorded 0.734554); macro F1 0.649782 (recorded 0.649782); class-1 recall 0.378571 (recorded 0.378571) | log loss 0.569251 (frozen csv 0.569251) | yes (scores and confusion matrix equal) |
| regression_lightgbm | 437 | 1.5e-09 | - | RMSE 0.418863 (recorded 0.418863; difference +4.9e-11); MAE 0.380440 (recorded 0.380440; difference +2.4e-11); clipped 0 (recorded 0) | - | yes (within 1e-8) |
| regression_random_forest | 437 | 6.7e-16 | - | RMSE 0.420986 (recorded 0.420986; difference +0.0e+00); MAE 0.378550 (recorded 0.378550; difference +0.0e+00); clipped 0 (recorded 0) | - | yes (within 1e-8) |

Five of the six reproduce the 21 November validation predictions to within floating-point noise (largest difference of a probability or prediction 2.5e-9 for the LightGBM models; the random forests agree to 6.7e-16 or exactly) and every recorded validation score is reproduced (accuracy, macro F1, class-1 recall and the confusion matrix equal for the five classification models other than the presence LightGBM; RMSE and MAE within 1e-8 and the clipped count equal for the two regressions). **The presence LightGBM does not reproduce bit for bit**: two refits of the identical configuration on identical data differ on the CUDA build (largest difference of a probability 0.086 between two fits on the original training set, 0.087 on B shared-train, 0.120 on A shared-train), whereas the 100-round classification and regression LightGBM models agree between two fits to about 5e-9. The first presence refit differs from the 21 November csv by at most 0.086 in a probability, flips one of 1815 predicted labels and has validation accuracy 0.752617 against the recorded 0.753168. The 21 November csv itself equals the recorded scores. The spread of 20 refits (`scripts/02b_presence_gpu_repeats.py`, same code path):

| Fit | validation rows | refits | log loss min / median / max | sd | accuracy range | max pairwise abs. difference of probability | 21 Nov frozen csv log loss |
|---|---|---|---|---|---|---|---|
| original training set -> original validation set | 1815 | 20 | 0.74375 / 0.74419 / 0.74480 | 0.00029 | 0.75262 to 0.75372 | 0.124 | 0.74380 |
| sample B shared-train -> shared-validation | 1806 | 20 | 0.75256 / 0.75316 / 0.75364 | 0.00028 | 0.74031 to 0.74086 | 0.100 | - |
| sample A shared-train -> shared-validation | 1787 | 20 | 0.77798 / 0.77862 / 0.77915 | 0.00029 | 0.73251 to 0.73419 | 0.120 | - |

The 21 November csv's log loss (0.74380) lies inside the range of the refits (0.74375 to 0.74480); its accuracy (0.753168) lies inside the range of the refits' (0.752617 to 0.753719). The comparison uses the same code path, so the presence LightGBM numbers in it carry this GPU run-to-run noise.

## Secondary notes (NOT part of the comparison)

These rows are scored on the same shared-validation clumps but come from models fitted on their own full training sets: the catalogue models on the full original catalogue training set (fit 2; its predictions on the shared-validation clumps are the refit of the reproduction check) and the image probe, brightness-only control and constant on the probe's own training set (fit 3a: the probe's existing validation predictions restricted by clump ID; the probe's csv is rounded to ten decimals). Those probe-side training sets contain the clumps that lack catalogue values; the scored clumps are shared ones only. The rows are labelled in the full tables (`outputs/results_tables.md`) with paired differences within this group.

### Sample B

| Model (secondary; NOT part of the comparison) | presence: log loss [95% CI] | binary class: log loss [95% CI] | mean class: RMSE [95% CI] |
|---|---|---|---|
| constant (catalogue own training rate / mean) | 0.5549 [0.5318, 0.5809] | 0.6464 [0.6318, 0.6610] | 0.4518 [0.4423, 0.4610] |
| constant (probe own training rate / mean) | 0.5552 [0.5319, 0.5813] | 0.6474 [0.6333, 0.6616] | 0.4522 [0.4428, 0.4613] |
| catalogue LightGBM, own full training set | 0.7415 [0.6814, 0.8040] | 0.5590 [0.5215, 0.5953] | 0.4186 [0.4021, 0.4357] |
| catalogue random forest, own full training set | 0.5043 [0.4821, 0.5295] | 0.5677 [0.5315, 0.6042] | 0.4209 [0.4036, 0.4395] |
| brightness-only, probe own training set | 0.4705 [0.4466, 0.4949] | 0.5471 [0.5052, 0.5931] | 0.4176 [0.4005, 0.4356] |
| ResNet-18 field+target, probe own training set | 0.4827 [0.4614, 0.5057] | 0.5409 [0.5003, 0.5859] | 0.4167 [0.3997, 0.4334] |
| ConvNeXt-Tiny field+target, probe own training set | 0.4770 [0.4544, 0.5008] | 0.5360 [0.4918, 0.5871] | 0.4090 [0.3903, 0.4288] |

### Sample A

| Model (secondary; NOT part of the comparison) | presence: log loss [95% CI] | binary class: log loss [95% CI] | mean class: RMSE [95% CI] |
|---|---|---|---|
| constant (catalogue own training rate / mean) | 0.5524 [0.5269, 0.5779] | 0.6476 [0.6327, 0.6625] | 0.4526 [0.4431, 0.4618] |
| constant (probe own training rate / mean) | 0.5527 [0.5270, 0.5785] | 0.6490 [0.6347, 0.6632] | 0.4531 [0.4437, 0.4622] |
| catalogue LightGBM, own full training set | 0.7354 [0.6712, 0.8012] | 0.5581 [0.5226, 0.5946] | 0.4183 [0.4019, 0.4339] |
| catalogue random forest, own full training set | 0.5023 [0.4781, 0.5287] | 0.5660 [0.5294, 0.6019] | 0.4202 [0.4023, 0.4374] |
| brightness-only, probe own training set | 0.4689 [0.4439, 0.4949] | 0.5485 [0.5087, 0.5904] | 0.4184 [0.3997, 0.4349] |
| ResNet-18 field+target, probe own training set | 0.4818 [0.4600, 0.5066] | 0.5434 [0.4997, 0.5896] | 0.4148 [0.3993, 0.4307] |
| ConvNeXt-Tiny field+target, probe own training set | 0.4755 [0.4523, 0.5011] | 0.5355 [0.4899, 0.5814] | 0.4090 [0.3908, 0.4269] |

## Environment and versions

| Step | Where | Interpreter and packages |
|---|---|---|
| Catalogue refits (stage 2, 2b) | pt10, `~/astro-week9-pilot-20261121/runtime` used read-only as interpreter (`python -I -B`) | Python 3.11.18, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.3.0, LightGBM 4.6.0 (CUDA build, `lib_lightgbm.so` SHA-256 `77f732793f3b723b64d461f4458e65207f58f628d0d41f04264ce7aff4abaad9`), joblib 1.2.0; GPU NVIDIA GeForce RTX 3090, 570.124.06 |
| Probe-type refits and combinations (stage 3) | pt10, `~/astro-tabpfn-20261126/venv` used read-only as interpreter (`python -I -B`) | Python 3.10.15, numpy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, scipy 1.14.1, joblib 1.4.2; OMP_NUM_THREADS 2, 8 worker processes |
| Shared sets, checks, aggregation, bootstrap, tables (stages 1, 4 to 8) | Mac | Python 3.9.18, numpy 1.26.3, pandas 2.1.4, scikit-learn 1.3.0, scipy 1.11.4, joblib 1.2.0 |

Against `Runs/2026-11-21_week9_maruccia/requirements.txt` (numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.3.0, lightgbm 4.6.0, Boruta 0.4.3, joblib 1.2.0): the catalogue refits ran in the same environment that produced the frozen results (the week-9 runtime on pt10: every pinned package equal, Python 3.11.18 as in `training_environment.txt`, and the LightGBM library hash equal to the one recorded there); Boruta is not used. The Mac steps use numpy 1.26.3, pandas 2.1.4, scikit-learn 1.3.0, scipy 1.11.4, joblib 1.2.0; they fit no model and only compute metrics, bootstraps and tables. The probe-type refits use the environment the probe itself used on pt10 (Python 3.10.15, numpy 1.26.4, scikit-learn 1.5.2, scipy 1.14.1, pandas 2.2.3, joblib 1.4.2: the probe's `environment.json`); these differ from the week-9 pins (Python 3.10.15 against 3.11.18, numpy 1.26.4 against 1.26.3, pandas 2.2.3 against 2.1.4, scipy 1.14.1 against 1.11.4, scikit-learn 1.5.2 against 1.3.0, joblib 1.4.2 against 1.2.0); no LightGBM and no random forest runs there. The refits on the probe's own training clumps with the same settings reproduce the probe's saved validation predictions exactly (maximum absolute difference 0.0 for all 18 refits: 3 configurations x 3 tasks x 2 samples, `outputs/probe_refit_results.json`), which is the check that this environment and my code path equal the probe's. The existing venv `~/astro-tabpfn-20261126/venv` has LightGBM 4.7.0 without CUDA; it was **not** used for LightGBM, because the frozen LightGBM models were trained on the CUDA build (see deviation 1).

## Deviations from the brief, literal readings and things not done

1. **Interpreter for the catalogue refits.** The brief allowed the existing tabpfn venv (LightGBM 4.7.0) or a new venv. That venv's LightGBM has no CUDA support (`CUDA Tree Learner was not enabled in this build`), while the frozen models were fitted with `device_type='cuda'` on LightGBM 4.6.0. I therefore used the week-9 runtime (`~/astro-week9-pilot-20261121/runtime`, the environment that produced the frozen models) read-only as interpreter, with `python -I -B`, no installation and no download. Nothing in that directory was changed (a `find` for files newer than the start of the run in `~/astro-week9-pilot-20261121`, `~/astro-tabpfn-20261126` and `~/astro-probe-20261127`, repeated after the last run, found none).
2. **The frozen presence LightGBM is not bit-reproducible** (CUDA build); see the reproduction section. Run-to-run spread is reported; the headline uses the first fit. Stage 2b (20 refits of the presence LightGBM on the three training sets) is an addition to the brief, made to quantify this.
3. **Seeds.** Only the frozen model's seed (42) is used. The other two seeds of the frozen sweep (17, 103) were used there for selection only and are not refit here.
4. **Penalty of the probe refits.** The probe's selected penalty strength lambda (not the scikit-learn parameter) is kept; the scikit-learn parameter is recomputed with the probe's rule for the number of training clumps of the refit (`C = 1 / (n_train * lambda)`, `alpha = n_train * lambda`; `probe_lib.sk_param`).
5. **Brightness-only and image configurations.** Sample B: the "(no validity)" configurations (ResNet-18 and ConvNeXt-Tiny field + target, the plan's main) and the primary brightness-only control; sample A: field + target and brightness-only. The probe's field-only, validity and variant configurations are not refit. The brightness and image features are the probe's saved ones (their SHA-256 equal the probe's provenance).
6. **Combination preprocessing** (log1p of the 12 positive-scale catalogue columns, training-median imputation, joint standardisation) and the reference "catalogue only, linear" were chosen here; they are exploratory and optimistic (penalty on shared-validation). Several selections sit at the first grid value (marked with a star); no selected fit failed to converge.
7. **Catalogue regression** is scored with predictions bounded to [1, 2] (frozen convention); the raw values are in the per-clump files.
8. **Bootstrap seeds** follow the probe's scheme (20261127 + 1000 * sample index + 10 * task index); the clump counts differ, so the draws differ from the probe's. The paired-difference references are the constant, the catalogue LightGBM (frozen) and the brightness-only control of the same group.
9. **Manifest and `metrics.json` reads.** The cutout manifest (17,596 parents, columns `clump_id, section, incl_A, incl_B, status, reason_A, reason_B`) was read in full; rows of test-section parents were not used, counted in any output or joined to anything (the funnel table filters on the train and validation sections). During exploration I printed totals of the manifest status and reason columns over all parents, which include test-section parents; they are the counts already published in the dataset README. The 21 November `metrics.json` was parsed whole, but only its `validation` entries and `validation_rows` were used; no test value was printed or used.
10. **pt10 side effects.** All files written on pt10 are under `~/astro-catrerun-20261127/`. A search of the home directory (excluding that directory) for files modified since the start of the run found only desktop-session background files: the GNOME file indexer's cache (`~/.cache/tracker3`) and a remote-access application's logs (`~/.local/share/todesk/Logs`); I did not touch them, and nothing under the three existing run directories or the CUDA compute cache (`~/.nv`) changed. `pip` was never run. No package was downloaded or installed on either machine.
11. **Not done:** test scoring; any new tuning; re-extraction of image features; the 21 November neural-network run (`Runs/2026-11-21_cell_D_neural`, not re-run); field recognition; `Reviews/AUTHORSHIP.md` (outside the write scope); git (read-only queries only).
12. **Provenance.** `outputs/provenance.json` is written after this README and lists the README's SHA-256 (it does not list itself).

## Test-data discipline

Only the train and validation partitions are named in the code (`cr_common.PARTITIONS`); `scripts/06_checks.py` scans the code lines of every script for any test file name, test partition literal or `allow_test` unlock (none). The frozen loader was called for `train` and `validation` only. Image-side files read: `ids_*`, `y_*`, `X_*` of the image dataset's catalogue inputs for train and validation, `cutout_manifest.csv` (see deviation 9), the probe's train/validation exports, features and fits. Nothing was copied to pt10 that holds a test clump: the probe's features, brightness arrays and labels contain train and validation clumps only (14,035 / 13,954 clumps with longitude below 47 deg, per the probe's export manifest); the catalogue bundle holds the loader's train and validation rows. No test `y_` or `diagnostics_` file, no test image and no test score was opened or computed.

## Files

| Path | Content |
|---|---|
| `scripts/cr_common.py` | paths, constants, hashing |
| `scripts/01_define_shared.py` | Mac: frozen-loader rows and flags, image-side labels, shared sets, counts and reasons, identity checks, the pt10 input bundle |
| `scripts/02_catalogue_fit.py`, `02b_presence_gpu_repeats.py` | pt10 (week-9 runtime): frozen configurations refit on shared-train (comparison) and on the original training set (reproduction), determinism, repeats |
| `scripts/03_probe_refit.py` | pt10 (probe-type environment): probe, brightness and constant refits on shared-train, pipeline check, exploratory combinations |
| `scripts/04_reproduction_check.py` | Mac: comparison with the 21 November validation csv and recorded scores |
| `scripts/05_aggregate.py` | Mac: per-clump predictions, metrics, bootstrap, tables |
| `scripts/06_checks.py`, `07_make_readme.py`, `08_provenance.py` | checks, this README, provenance |
| `outputs/shared_counts.csv`, `drops_*.csv`, `image_dataset_funnel.csv`, `shared_sets/` | counts, reasons, membership, per-clump status |
| `outputs/results_metrics.csv`, `results_paired_differences.csv`, `results_tables.md`, `combination_selected_penalties.csv`, `aggregate_summary.json` | scores with intervals, differences, all tables |
| `outputs/predictions/{sample}__{task}_shared_validation_predictions.csv` | per-clump shared-validation predictions of every model (columns `group__model`) |
| `outputs/cat_preds/`, `cat_preds_repeats/`, `probe_preds/` | raw predictions from pt10 (catalogue refits with their metadata, repeats, probe-type refits and combination grids) |
| `outputs/reproduction_check.json`, `cat_determinism.json`, `probe_refit_results.json`, `env_*.json`, `pt10_logs/`, `checks.log`, `verification/` | checks, environments, logs |
| `outputs/pt10_inputs/` | the bundle copied to pt10 (loader rows of train and validation, membership, frozen configurations) |
| `outputs/provenance.json` | input, code and output hashes, environments |

## How to rerun

```bash
export PYTHONDONTWRITEBYTECODE=1
# Mac (project root is the Astro x AI directory)
python -B Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/01_define_shared.py
# copy outputs/pt10_inputs to ~/astro-catrerun-20261127/inputs, the probe's export_meta, brightness arrays, selected_configs.csv, the
# fits of the configurations used and the 8 feature files to inputs/probe, the frozen model.py to frozen/, and scripts/ to scripts/
# pt10
~/astro-week9-pilot-20261121/runtime/bin/python -I -B scripts/02_catalogue_fit.py ; ... scripts/02b_presence_gpu_repeats.py
OMP_NUM_THREADS=2 CR_JOBS=8 ~/astro-tabpfn-20261126/venv/bin/python -I -B scripts/03_probe_refit.py
# Mac, after copying outputs/{cat_preds,cat_preds_repeats,probe_preds,*.json} back
python -B scripts/04_reproduction_check.py ; python -B scripts/05_aggregate.py ; python -B scripts/06_checks.py
python -B scripts/07_make_readme.py ; python -B scripts/08_provenance.py
```
