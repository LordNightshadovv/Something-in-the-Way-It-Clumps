# Issue A3: the unstable `gray_imagenet` ResNet-18 probe (`v1` background rule) — diagnosis, patch and patched refits (train and validation only)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-29.
Source chat/session: 0e292da3-fc25-47b4-8541-9c6bec4d61b9 (parent session).
Contributors and roles: Claude Sonnet subagent diagnosed the anomaly on pt10, wrote the patch, the refit driver, the aggregation wrapper, the comparison scripts and the tests, ran the refits (CPU, pt10) and wrote this README. Supervisor: the Claude Code primary assistant (claude-opus-5-5; specified the task from issue A3 of `Reviews/2026-11-29_claude_round2_round3_validation_diagnosis.md` and the fix policy). Code imported by path, attribution unchanged: everything under `Runs/2026-11-28_image_probe_v2/scripts/` (a further Claude Sonnet subagent of the same session; frozen in `FROZEN_round3.json`), which this run does not edit.
Independence: diagnosis, implementation and tests by the same agent. NOT an independent check. The frozen round-3 results were produced by another subagent of the same session; the interpretation sentences below are readings of the numbers, not findings that anyone has checked.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (the brief forbids editing `Reviews/`); the supervisor may add an index entry.
Revision history: 2026-11-29, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: initial version (diagnosis, patch, refits, tests).

**Scope and discipline.** Train and validation only: every script reads the round-3 export's train and validation rows (the export holds no held-out clump) and the round-3 features; nothing held out was opened, copied or scored (a static test scans this run's scripts and tests). The frozen round-3 run (`Runs/2026-11-28_image_probe_v2/`, `FROZEN_round3.json`) and `Models/` were **not modified**: all 1,080 frozen fit files still match `outputs/fits_sha256.txt` (a test checks it), no head of a refit is saved, and the refit fits live only in this directory. No GPU was used (no re-extraction was needed). No commit, no push. Everything is validation-set performance with the penalty selected on the same validation clumps (as in round 3).

## 1. Result in brief

* **Diagnosis: a numerical-robustness flaw in the probe's standardisation, triggered by ReLU-sparse ResNet-18 features; not a bug in the `gray_imagenet` transform and not a data defect.** `probe_lib_v1.standardize` (used by `v2_lib.standardize_with_area`, i.e. by every fit of round 3) divides each column by its training standard deviation and protects only an *exactly zero* deviation. A mean-pooled post-ReLU ResNet-18 column that is non-zero in one or two of the 2,300 training rows of the class tasks has sd of 1e-6 to 1e-7; a validation clump that activates it by an ordinary 0.01 to 0.2 gets a z-score of 1e4 to 1e5. In the anomalous configuration three validation clumps (ids **7831, 6648, 5288**; row norms 133,000 / 47,900 / 14,800 against a median of 57) carry the whole anomaly: evaluating the *unchanged* frozen fits without those three clumps gives a best binary-class log loss of 0.5618 (instead of 0.6659) at penalty 1 (interior, instead of the grid edge 100).
* **Why this cell.** The `v1` rule leaves the SPIRE bands (250/350/500 um) unsubtracted; their z images are nearly flat fields at a clump-dependent level (median within-field std of z 0.17 to 0.18, against 0.91 to 0.94 with `allsub`), and `gray_imagenet` compresses z by 1/8 and re-expands it by 1/(0.226) (about 0.55 network-input units per z unit instead of 1.0 for `gray`). The product of the two (about 0.09 input units per field standard deviation, against 0.17 for `v1` + `gray` and 0.50 for `allsub` + `gray_imagenet`) leaves 99 of the 5,120 columns with training sd < 1e-3 (26 exactly zero; `v1` + `gray`: 6, `allsub` + `gray_imagenet`: 4), all of them in the 250 to 500 um blocks. This reading of the product is consistent with the counts of six neighbouring configurations; it was not tested by an extra extraction.
* **Scope.** The same flaw is present in **nearly every ResNet-18 configuration** (the largest validation |z| exceeds 100 in 19 of the 22 ResNet-18 feature matrices for the class tasks and in 21 of 22 for presence; the worst non-anomalous one is 4,578), never in ConvNeXt-Tiny (dense signed features: largest |z| 13 to 15 in all 26 matrices). In all but the anomalous cell its effect on the selected validation metric is small (section 4).
* **Fix.** `scripts/robust_std.py`: after the original standardisation the z-scores of the feature columns are winsorised at +-10 (training and validation rows alike; statistics from the training rows only; the log N column is never touched; off = bit-identical to the original). All 186 ResNet-18 configurations (124 binary-class / mean-class, 62 presence) were refit with the original fit code (`fit_probe_v2.run_all`), the original labels, grid, selection and scoring.
* **Fixed against frozen, anomalous configuration (`v1`, `gray_imagenet`, ResNet-18, field + target, sample B, buffer 0, area none):** binary-class log loss 0.6659 -> **0.5575** (selected penalty 100 -> 1; the constant is 0.6649); unclipped mean-class RMSE 0.8958 -> **0.4204** (clipped 0.4237 -> 0.4199); presence log loss 0.4679 -> **0.4459**. The four CNN edge selections of the frozen run are gone. The extreme paired differences vanish: `rep_gray_imagenet_minus_gray` maximum +0.1036 -> +0.0046 (binary), +0.4708 -> +0.0028 (mean class), `ridge_clipped_minus_unclipped` minimum -0.4721 -> -0.0006. Dropping the configuration instead of fixing it gives the same extremes as fixing it (section 5).
* **The choice among patches does not matter for the diagnosis:** clip +-5, clip +-10 and a 0.1 x median-sd floor (no clip) all repair the anomalous configuration (binary-class log loss 0.5589 / 0.5575 / 0.5615) and move the other ResNet-18 class-task results by -0.009 to +0.003 (section 4). The primary patch (+-10) was fixed after seeing the loss curves of the anomalous configuration, so it is not a blind choice; it is a declared constant, not fitted.

## 2. Evidence, in the order of the brief

### 2.1 Is it only this cell? (frozen results, sample B, buffer 0, field + target, area none, validation metric: binary-class and presence log loss, mean-class RMSE clipped / unclipped)

| net | variant | rep | binary class | mean class clipped / unclipped | presence |
|---|---|---|---|---|---|
| ResNet-18 | v1 | gray | 0.5624 | 0.4236 / 0.4250 | 0.4448 |
| ResNet-18 | v1 | gray_clip | 0.5685 | 0.4248 / 0.4264 | 0.4440 |
| ResNet-18 | v1 | **gray_imagenet** | **0.6659** | 0.4237 / **0.8958** | **0.4679** |
| ResNet-18 | v1 | rgb2_imagenet | 0.5730 | 0.4271 / 0.4271 | 0.4457 |
| ResNet-18 | allsub | gray_imagenet | 0.5747 | 0.4241 / 0.4243 | 0.4520 |
| ResNet-18 | nosub | gray | 0.5599 | 0.4193 / 0.4234 | 0.4454 |
| ConvNeXt-Tiny | v1 | gray_imagenet | 0.5567 | 0.4180 / 0.4182 | 0.4363 |
| ConvNeXt-Tiny | allsub | gray_imagenet | 0.5615 | 0.4208 / 0.4208 | 0.4396 |

The anomaly is specific to ResNet-18 + `v1` + `gray_imagenet`: the same representation is healthy for ConvNeXt-Tiny and for `allsub` ResNet-18, and `v1` ResNet-18 is healthy for `gray`, `gray_clip` and `rgb2_imagenet`. `gray_imagenet` exists only for sample B, buffer 0, field + target, `v1` and `allsub` (the representation ablation tier), so there is no sample-A or field-only neighbour. The frozen grid shows the signature: the validation loss of the anomalous configuration falls monotonically with the penalty up to the grid edge 100 (binary class 9.36 at 1e-7 ... 0.741 at 1 ... 0.666 at 100), while the `allsub` curve has an interior minimum (0.5747 at 3.2); the unclipped mean-class RMSE is 87.3 at the smallest penalty and falls to 0.896 at 100, while the clipped one is 0.4237 at penalty 10.

### 2.2 The feature matrix (`outputs/diagnostics/scan.log`, `offenders.txt`; stats over train + validation rows of the binary-class task: 2,300 + 569)

| matrix (B, b0, ResNet-18, binary class) | NaN / inf | feature min / max | columns with train sd = 0 / < 1e-3 / < 1e-2 | largest validation \|z\| | largest validation row norm (median) |
|---|---|---|---|---|---|
| `v1` `gray_imagenet` | 0 / 0 | 0 / 23.4 | **26 / 99 / 451** | **99,312** | **132,976 (56.6)** |
| `allsub` `gray_imagenet` | 0 / 0 | 0 / 20.4 | 0 / 4 / 70 | 282 | 421 (60.9) |
| `v1` `gray` | 0 / 0 | 0 / 22.4 | 1 / 6 / 108 | 4,578 | 4,611 (57.4) |
| `v1` `gray_clip` | 0 / 0 | 0 / 22.4 | 0 / 2 / 93 | 168 | 422 (56.3) |
| `v1` `rgb2_imagenet` | 0 / 0 | 0 / 17.2 | 5 / 15 / 94 | 658 | 711 (38.7) |
| ConvNeXt-Tiny `v1` `gray_imagenet` | 0 / 0 | -6.6 / 15.8 | 0 / 0 / 0 | 11.1 | 175 (78.1) |

No NaN, inf or negative-activation problem: the matrices are finite and non-negative (ResNet). The extreme values are not in the features (max 23.4) but in the *standardised* features: the offending columns are tiny in absolute terms. Standardisation (training mean and population sd, zero sd -> 1) of the worst columns: column 5002 (500 um, target block, channel 394): training mean 4.7e-8, sd 2.2e-6, non-zero in **1** of 2,300 training rows (maximum 1.1e-4); clump 7831 has the value 0.223 there, z = 99,312. Column 4989 (500 um, target, channel 381): sd 2.6e-7, non-zero in 1 training row; clump 6648 has 0.0124, z = 47,895. The top offenders (`outputs/diagnostics/offenders.txt`) are all target-pooled columns of the 350 and 500 um bands with 1 to 10 non-zero training rows. 117 validation rows have a non-zero value in at least one of the 99 columns with training sd < 1e-3. In the training rows themselves the same columns cap at z = sqrt(n - 1) = 48 (one non-zero row), which is why nothing looked wrong in the training loss.

### 2.3 The `gray_imagenet` transform (`scripts/repr_plans.py` of round 3; `tests/test_robust_std.py`)

`u = clip((z - (-3)) / 8, 0, 1)` followed by `(u - mean_c) / std_c`: bounded for any finite input, including +-1e6 (every channel within [-2.118, +2.640]; a test checks the bound and the exact mapping at u = 0, 0.5, 1 for the three channels). There is no division by anything small. The transform is therefore not the source of the outliers; it matters only through the contrast it leaves in the low-contrast `v1` SPIRE images (section 1). The raw cutouts of the offending clumps are not corrupted: clump 7831 (the worst) is a very bright region (v1 z means 2.7, 3.1, 4.2, 4.3, 4.4 in the five bands; 47% of its 500 um pixels above the window top; std of z at 70/160 um above the 99.8th percentile of the training clumps), but clumps 6648 and 5288 are unremarkable (their per-band maximum and std of z lie between the 76th and 99th percentile of the training clumps): they have the large z only because they activate a column that is dead in the training rows (`outputs/diagnostics/cutouts.txt`). Near-dead column counts by band (`outputs/diagnostics/bands.txt`, training sd < 1e-3): `v1` `gray_imagenet` field 250/350/500 um 9/4/12, target 18/17/39 (none at 70 and 160 um, which are identical to `allsub`); `allsub` `gray_imagenet` 0/0/0 and 1/1/2; median within-field std of z of the training clumps, 250/350/500 um: `v1` 0.17/0.18/0.18, `allsub` 0.91/0.93/0.94.

### 2.4 The fit curve and the causal tests (`outputs/diagnostics/causal.txt`; binary class, validation log loss over the 19-value penalty grid 1e-7 ... 1e2, best value and penalty)

| treatment (anomalous configuration) | best log loss | at penalty |
|---|---|---|
| original standardisation (the frozen fit) | 0.6659 | 100 (edge) |
| frozen fits, evaluated without the largest-norm validation clump (7831) | 0.6273 | 32 |
| ... without the three largest (7831, 6648, 5288) | 0.5618 | 1 |
| ... without the ten largest | 0.5639 | 1 |
| refit without the 99 columns with train sd < 1e-3 | 0.5714 | 3.2 |
| refit without the 451 columns with train sd < 1e-2 | 0.5604 | 1 |
| sd floored at 0.001 / 0.01 / 0.1 x the median sd | 0.5787 / 0.5723 / 0.5616 | 3.2 / 3.2 / 1 |
| z winsorised at +-5 / +-10 | 0.5589 / 0.5575 | 1 / 1 |
| floor 0.01 + clip 10 | 0.5577 | 1 |

(The log-loss curves are in the file; a repeat of the first row on 1 thread instead of 6 differs in the third decimal of some penalties, lbfgs at tol 1e-4.) Every treatment that removes the influence of the near-dead columns (or of the three clumps) restores an interior minimum at penalty 1 to 3.2 and a log loss of 0.556 to 0.579 (an improvement of 0.09 to 0.11), i.e. in the range of the neighbouring healthy configurations (0.5624 for `v1` `gray`, 0.5747 for `allsub` `gray_imagenet`); the three clumps are sufficient to explain the anomaly (leaving out ten gives the same value). The monotone fall with the penalty is the mechanism: the ridge shrinks the weights on the huge-z columns only at penalties of 10 to 100, which costs everything else.

## 3. Diagnosis

**Numerical issue, latent in the code (an unguarded near-zero scale), exposed by a representation; not a data property and not a transform bug.** (a) Latent code flaw: `probe_lib_v1.standardize` (verbatim copy in `scripts/probe_lib_v1.py`, inherited from image probe v1) guards `sd > 0` only. (b) Trigger: ReLU-sparse mean-pooled ResNet-18 features, a small training set (2,300 rows in the class tasks; presence has 10.8k rows and is affected too, see below), and an input whose effective contrast is low (`v1` SPIRE bands through the compressive fixed window). (c) Not a data property: the three clumps are ordinary; the flaw is that a column that is dead in training is amplified to unit scale. ConvNeXt-Tiny is immune because its features are dense and signed. Unresolved: the contrast-product reading of why `v1` + `gray_imagenet` has about 100 near-dead columns and its neighbours a handful is a reading of six counts, not a tested mechanism.

## 4. Scope: every configuration the flaw can touch, and what the patch does to it

Scan of the standardisation of **every** feature matrix of round 3 (48 pairs of feature files x 3 tasks x field / field + target, `outputs/diagnostics/scan_standardisation.csv`; `outputs/before_after/affected_configs.csv` joins it to the metrics): ResNet-18, field + target: the largest validation |z| exceeds 100 in 19 of 22 matrices (class tasks) and 21 of 22 (presence); ConvNeXt-Tiny: 0 of 26 (maximum 13.1 binary class, 14.9 presence).

Largest validation |z| (ResNet-18, field + target, class tasks): `v1` `gray_imagenet` B b0 **99,312** (presence 142,527); `nosub` / `v1` `gray` B b0, b1, b5 4,578 / 4,570 / 4,401 (A b0: 1,526); `allsub` `rgb2_imagenet` B b0 1,390; `allsub` `gray` B b0, b1, b5 685 / 683 / 676 (A b0: 507; presence 1,491, 1,485, 1,478 / A 717); `v1` `rgb2_imagenet` 658; `v1` `rgb2` 308; `allsub` `gray_imagenet` 282; `v1` `gray_clip` 168; `allsub` `gray_clip` 107; the rest below 100. So the **primary variant (`allsub`) ResNet-18 rows are exposed too** (685 sigma), though not wrecked.

**Class tasks (all 124 ResNet-18 binary-class and mean-class configurations refit with clip +-10; `outputs/before_after/before_after_results.csv`, `sensitivity_class_tasks.csv`):** change of the selected validation metric against the frozen fit, anomalous configuration excluded: median -0.0004, range -0.0060 to +0.0026 (log loss and RMSE; 186 metric values per setting: binary class, mean class clipped and unclipped), 78% of the metric values improve; the largest improvements are `v1` `rgb2` (-0.0060), `v1` `gray_clip` (-0.0041), `allsub` `gray` in sample A (-0.0037); the largest deteriorations are `nosub` `gray` field + target (+0.0021 to +0.0026, binary class). The anomalous configuration: -0.108 (binary), -0.004 (clipped RMSE), -0.475 (unclipped RMSE). Sensitivity (same 124 configurations): clip +-5 median -0.0008 (range -0.0085 to +0.0018), floor 0.1 x median sd median -0.0004 (range -0.0058 to +0.0026): the three patches agree to within about 0.003 on every configuration except the anomalous one, where they all give 0.5575 to 0.5615.

**Presence (all 62 ResNet-18 presence configurations refit with clip +-10, 20 to 150 s each).** The anomalous configuration improves from 0.4679 to 0.4459 (-0.0220; selected penalty 3.2 -> 1). The other 60 change by a median of -0.0010 (range -0.0044 to +0.0001; 57 improve, 3 deteriorate by at most 0.0001): the flaw is present in presence (largest validation |z| up to 1,491 outside the anomalous cell, with 10,863 training rows) but moves the selected log loss by at most 0.004. The primary variant's ResNet-18 `gray` field + target (area none): sample B 0.4468 -> 0.4459, sample A 0.4476 -> 0.4466. Merged aggregation: 186 of the 540 configurations replaced, 248 of the 732 result rows changed in their selected value (the others are ConvNeXt-Tiny, controls and the constant), the number of edge selections falls from 41 to 37 (the four CNN edge selections of the frozen run were all this configuration; none remains).

Before / after of the anomalous configuration (the 8 rows are the area options x tasks; `outputs/before_after/before_after_anomaly.csv`):

| task | mode | area | metric | frozen | patched | change | selected penalty frozen -> patched | at edge frozen -> patched |
|---|---|---|---|---:|---:|---:|---|---|
| binary_class | - | logN | log_loss | 0.6658 | 0.5575 | -0.1083 | 100 -> 1 | True -> False |
| binary_class | - | none | log_loss | 0.6659 | 0.5575 | -0.1084 | 100 -> 1 | True -> False |
| mean_class | clipped | logN | rmse | 0.4237 | 0.4199 | -0.0037 | 10 -> 3.16228 | False -> False |
| mean_class | clipped | none | rmse | 0.4237 | 0.4199 | -0.0038 | 10 -> 3.16228 | False -> False |
| mean_class | unclipped | logN | rmse | 0.8946 | 0.4203 | -0.4743 | 100 -> 10 | True -> False |
| mean_class | unclipped | none | rmse | 0.8958 | 0.4204 | -0.4755 | 100 -> 10 | True -> False |
| presence | - | logN | log_loss | 0.4679 | 0.4459 | -0.0220 | 3.16228 -> 1 | False -> False |
| presence | - | none | log_loss | 0.4679 | 0.4459 | -0.0220 | 3.16228 -> 1 | False -> False |

All other ResNet-18 configurations whose selected result changed (patched - frozen; negative = lower error; `outputs/before_after/before_after_results.csv`):

| task / mode | n changed | median | min | max | improved | worse |
|---|---:|---:|---:|---:|---:|---:|
| binary_class  | 60 | -0.0009 | -0.0060 | +0.0026 | 38 | 22 |
| mean_class clipped | 60 | -0.0003 | -0.0010 | +0.0013 | 50 | 10 |
| mean_class unclipped | 60 | -0.0004 | -0.0041 | +0.0013 | 52 | 8 |
| presence  | 60 | -0.0010 | -0.0044 | +0.0001 | 57 | 3 |

`outputs/before_after/affected_configs.csv` lists every CNN configuration with its scan numbers (near-dead columns, largest validation |z|, rows above 100) and the before / after metric. Of the 186 ResNet-18 configurations the 124 class-task ones were also refit under two other patches (`sensitivity_class_tasks.csv`).

## 5. Paired-difference summaries with the configuration fixed or excluded

Pooled over **ResNet-18 rows only** (the ConvNeXt-Tiny rows are identical in all columns); `paired_summary_resnet18.csv` (all CNN rows: `paired_summary.csv`) has every comparison and task; the frozen "without" columns drop every paired row in which the anomalous configuration is the first or the reference configuration, the patched columns come from `outputs/aggregate_clip10/paired_differences_v2.csv` (same bootstrap seeds and clusters as the frozen aggregation). Minimum / maximum over the rows, `[k/n]` = the number of rows whose cluster 95% interval excludes zero.

| comparison | task | frozen min / max [excl. 0] | patched min / max [excl. 0] | frozen without the anomalous config min / max | patched without it min / max |
|---|---|---|---|---|---|
| rep_gray_imagenet_minus_gray | presence | +0.005 / +0.023 [2/4] | +0.002 / +0.005 [0/4] | +0.005 / +0.005 | +0.005 / +0.005 |
| rep_gray_imagenet_minus_gray | binary_class | +0.004 / +0.104 [2/4] | -0.006 / +0.002 [0/4] | +0.004 / +0.004 | +0.002 / +0.002 |
| rep_gray_imagenet_minus_gray | mean_class | -0.003 / +0.471 [2/8] | -0.003 / -0.003 [0/8] | -0.003 / -0.002 | -0.003 / -0.003 |
| ridge_clipped_minus_unclipped | mean_class | -0.472 / +0.000 [12/62] | -0.000 / +0.000 [2/62] | -0.004 / +0.000 | -0.000 / +0.000 |
| norm_allsub_minus_v1 | presence | -0.016 / +0.011 [2/24] | +0.002 / +0.010 [5/24] | -0.000 / +0.011 | +0.002 / +0.010 |
| norm_allsub_minus_v1 | binary_class | -0.092 / +0.012 [2/24] | -0.004 / +0.014 [0/24] | -0.008 / +0.012 | -0.004 / +0.012 |
| norm_allsub_minus_v1 | mean_class | -0.471 / +0.005 [2/48] | -0.001 / +0.005 [0/48] | -0.002 / +0.005 | -0.001 / +0.005 |
| norm_allsub_minus_nosub | presence | +0.001 / +0.007 [0/14] | +0.002 / +0.008 [3/14] | +0.001 / +0.007 | +0.002 / +0.008 |
| norm_allsub_minus_nosub | binary_class | +0.009 / +0.017 [0/14] | +0.005 / +0.015 [0/14] | +0.009 / +0.017 | +0.005 / +0.015 |
| norm_allsub_minus_nosub | mean_class | +0.002 / +0.009 [11/28] | +0.006 / +0.009 [12/28] | +0.002 / +0.009 | +0.006 / +0.009 |
| vs_constant | presence | -0.069 / -0.044 [62/62] | -0.070 / -0.056 [62/62] | -0.069 / -0.055 | -0.070 / -0.056 |
| vs_constant | binary_class | -0.106 / +0.001 [60/62] | -0.107 / -0.083 [62/62] | -0.106 / -0.081 | -0.104 / -0.083 |
| vs_constant | mean_class | -0.044 / +0.434 [122/124] | -0.043 / -0.032 [124/124] | -0.044 / -0.031 | -0.043 / -0.032 |
| vs_brightness_only_ellipse | presence | -0.022 / +0.035 [52/62] | -0.022 / +0.015 [46/62] | -0.022 / +0.019 | -0.022 / +0.015 |
| vs_brightness_only_ellipse | binary_class | -0.013 / +0.099 [2/62] | -0.011 / +0.011 [0/62] | -0.013 / +0.014 | -0.011 / +0.011 |
| vs_brightness_only_ellipse | mean_class | -0.009 / +0.470 [2/124] | -0.008 / +0.004 [0/124] | -0.009 / +0.005 | -0.008 / +0.004 |
| vs_brightness_only_field | presence | -0.036 / +0.011 [46/62] | -0.037 / -0.006 [50/62] | -0.036 / -0.003 | -0.037 / -0.006 |
| vs_brightness_only_field | binary_class | -0.038 / +0.075 [41/62] | -0.035 / -0.014 [45/62] | -0.038 / -0.011 | -0.035 / -0.014 |
| vs_brightness_only_field | mean_class | -0.018 / +0.462 [57/124] | -0.018 / -0.004 [54/124] | -0.018 / -0.003 | -0.018 / -0.004 |
| area_logN_minus_none | presence | -0.001 / -0.000 [21/22] | -0.001 / -0.000 [18/22] | -0.001 / -0.000 | -0.001 / -0.000 |
| area_logN_minus_none | binary_class | -0.002 / -0.000 [2/22] | -0.002 / +0.000 [2/22] | -0.002 / -0.000 | -0.002 / -0.000 |
| area_logN_minus_none | mean_class | -0.001 / +0.000 [19/44] | -0.001 / +0.000 [12/44] | -0.001 / +0.000 | -0.001 / -0.000 |
| rep_gray_clip_minus_gray | presence | -0.001 / +0.001 [0/4] | -0.001 / +0.001 [0/4] | -0.001 / +0.001 | -0.001 / +0.001 |
| rep_gray_clip_minus_gray | binary_class | -0.000 / +0.006 [0/4] | -0.000 / +0.001 [0/4] | -0.000 / +0.006 | -0.000 / +0.001 |
| rep_gray_clip_minus_gray | mean_class | +0.001 / +0.001 [0/8] | +0.001 / +0.001 [0/8] | +0.001 / +0.001 | +0.001 / +0.001 |
| rep_rgb2_minus_gray | presence | +0.004 / +0.007 [0/4] | +0.005 / +0.007 [1/4] | +0.004 / +0.007 | +0.005 / +0.007 |
| rep_rgb2_minus_gray | binary_class | +0.001 / +0.018 [0/4] | +0.002 / +0.011 [0/4] | +0.001 / +0.018 | +0.002 / +0.011 |
| rep_rgb2_minus_gray | mean_class | +0.000 / +0.005 [0/8] | +0.000 / +0.005 [0/8] | +0.000 / +0.005 | +0.000 / +0.005 |
| rep_rgb2_imagenet_minus_gray | presence | +0.001 / +0.010 [2/4] | +0.002 / +0.010 [2/4] | +0.001 / +0.010 | +0.002 / +0.010 |
| rep_rgb2_imagenet_minus_gray | binary_class | +0.011 / +0.014 [0/4] | +0.006 / +0.013 [0/4] | +0.011 / +0.014 | +0.006 / +0.013 |
| rep_rgb2_imagenet_minus_gray | mean_class | +0.001 / +0.004 [0/8] | +0.003 / +0.004 [0/8] | +0.001 / +0.004 | +0.003 / +0.004 |

Reading. (1) **Fixing and excluding agree**: the two extreme families of the diagnosis review have the same range whether the anomalous configuration is excluded from the frozen run or fixed. `rep_gray_imagenet_minus_gray`, maximum over the remaining rows (binary class / mean class / presence): +0.004 / -0.002 / +0.005 frozen-without against +0.002 / -0.003 / +0.005 patched-without; `ridge_clipped_minus_unclipped` minimum: -0.004 frozen-without against -0.0005 patched. (2) What fixing adds over excluding: the patched ResNet-18 rows are tighter (the frozen "without" ranges still contain the smaller deviations of `v1` `gray`, `nosub` `gray` and `rgb2` ResNet-18 configurations: for example `ridge_clipped_minus_unclipped` has 12 of 62 intervals excluding zero in the frozen run and 2 of 62 patched). (3) With the patch every ResNet-18 binary-class row is better than the constant with an interval excluding zero (62 of 62; frozen 60 of 62, the two anomalous rows had a difference of +0.001 [-0.048, +0.081]), and no ResNet-18 binary-class or mean-class row differs significantly from the ellipse-brightness control of the same background rule (0 of 62 and 0 of 124 intervals exclude zero; frozen 2 and 2, all four the anomalous configuration, significantly worse). (4) The sign of `norm_allsub_minus_v1` for the anomalous configuration flips (frozen -0.0913 [-0.1783, -0.0363] binary class, i.e. it was the one place where `allsub` looked much better than `v1`; patched +0.0142 [-0.0036, +0.0309]). (5) The comparison of the primary variant's (`allsub`) ResNet-18 rows with the ellipse-brightness control moves by at most 0.0037 over its 96 paired rows (typical example, sample B presence, field + target, area none, `gray`: -0.0192 [-0.0303, -0.0086] -> -0.0201 [-0.0312, -0.0096]; binary class +0.0001 -> -0.0016, intervals include zero in both). In the patched aggregation all 32 core-tier `allsub - v1` rows of the `gray` representation (2 networks x 2 feature sets x presence / binary / mean class clipped and unclipped x 2 samples) are still positive (smallest +0.0017): the frozen sentence that the all-band subtraction did not lower the error of any CNN configuration still holds for the core tier; the negative `allsub - v1` rows of the patched run are `rgb2` / `rgb2_clip` ablation rows (largest -0.0035). (6) Over all 3,892 paired rows the cluster-interval-excludes-zero flag changes in 103 rows (`vs_brightness_only_field` 17, `area_logN_minus_none` 14, `ridge_clipped_minus_unclipped` 14, `norm_allsub_minus_nosub` 10, `vs_brightness_only_ellipse` 10, `vs_brightness_only_field_same_area` 9, `rep_rgb2_clip_minus_gray` 8, `norm_allsub_minus_v1` 7, `rep_gray_imagenet_minus_gray` 6, `vs_constant` 4, others 4). 30 of the 103 involve the anomalous configuration; the other 73 are rows whose nearest interval bound lay within 0.004 (patched) or 0.008 (frozen) of zero and whose point difference moved by a median of 0.0013 (maximum 0.0044): the ResNet-18 rows of round 3 that are near a significance boundary are not stable to this patch, so no reading that rests on one of those 73 intervals should be kept without a note.

Paired rows of the anomalous configuration itself (sample B, area none; difference [cluster 95% interval], frozen -> patched):

| comparison | task / mode | frozen | patched |
|---|---|---|---|
| norm_allsub_minus_v1 | binary_class  | -0.0913 [-0.1783, -0.0363] | +0.0142 [-0.0036, +0.0309] |
| norm_allsub_minus_v1 | mean_class clipped | +0.0004 [-0.0077, +0.0089] | +0.0033 [-0.0055, +0.0117] |
| norm_allsub_minus_v1 | mean_class unclipped | -0.4715 [-0.9937, -0.0093] | +0.0030 [-0.0040, +0.0097] |
| norm_allsub_minus_v1 | presence  | -0.0159 [-0.0510, +0.0004] | +0.0045 [-0.0000, +0.0091] |
| rep_gray_imagenet_minus_gray | binary_class  | +0.1035 [+0.0450, +0.1926] | -0.0060 [-0.0214, +0.0093] |
| rep_gray_imagenet_minus_gray | mean_class clipped | +0.0001 [-0.0067, +0.0073] | -0.0031 [-0.0112, +0.0044] |
| rep_gray_imagenet_minus_gray | mean_class unclipped | +0.4708 [+0.0097, +0.9906] | -0.0026 [-0.0078, +0.0029] |
| rep_gray_imagenet_minus_gray | presence  | +0.0232 [+0.0066, +0.0579] | +0.0022 [-0.0028, +0.0069] |
| ridge_clipped_minus_unclipped | mean_class clipped | -0.4721 [-0.9956, -0.0114] | -0.0005 [-0.0047, +0.0035] |
| vs_brightness_only_ellipse | binary_class  | +0.0995 [+0.0402, +0.1860] | -0.0090 [-0.0325, +0.0132] |
| vs_brightness_only_ellipse | mean_class clipped | -0.0018 [-0.0122, +0.0084] | -0.0056 [-0.0163, +0.0051] |
| vs_brightness_only_ellipse | mean_class unclipped | +0.4703 [+0.0084, +0.9953] | -0.0052 [-0.0149, +0.0043] |
| vs_brightness_only_ellipse | presence  | +0.0346 [+0.0154, +0.0688] | +0.0126 [+0.0044, +0.0214] |
| vs_brightness_only_field | binary_class  | +0.0749 [+0.0193, +0.1629] | -0.0335 [-0.0633, -0.0074] |
| vs_brightness_only_field | mean_class clipped | -0.0099 [-0.0229, +0.0027] | -0.0137 [-0.0280, +0.0004] |
| vs_brightness_only_field | mean_class unclipped | +0.4617 [+0.0003, +0.9838] | -0.0137 [-0.0258, -0.0013] |
| vs_brightness_only_field | presence  | +0.0111 [-0.0091, +0.0445] | -0.0109 [-0.0211, -0.0016] |
| vs_constant | binary_class  | +0.0010 [-0.0482, +0.0812] | -0.1074 [-0.1398, -0.0751] |
| vs_constant | mean_class clipped | -0.0379 [-0.0516, -0.0245] | -0.0417 [-0.0567, -0.0267] |
| vs_constant | mean_class unclipped | +0.4342 [-0.0278, +0.9569] | -0.0413 [-0.0533, -0.0287] |
| vs_constant | presence  | -0.0436 [-0.0642, -0.0086] | -0.0655 [-0.0765, -0.0542] |

## 6. The patch (`scripts/robust_std.py`)

`robust_standardize(orig, Ftr, Fva, Ltr, Lva, area, clip, floor_rel)` calls the original `v2_lib.standardize_with_area` (training statistics, population sd, zero sd -> 1) and then optionally (a) floors the per-column sd at `floor_rel` x the median training sd of the non-constant columns and (b) clips the z-scores of the feature columns to +-`clip`, in training and validation rows alike. The log N column (`area` option) is last and is never clipped or floored. With both options off the result is bit-identical to the original (tested for the three area options). `install(v2_lib, clip, floor_rel)` swaps the function; `scripts/refit_resnet18.py` installs it and runs the original `fit_probe_v2.run_all` (same specs from the round-3 config, labels verified against the v3.2 receipts, same penalty grid and `max_iter`, `tol`) writing only to a new directory (it refuses `<work>/fits`, saves no head). Primary setting: clip = 10, no floor (declared, not fitted; on ConvNeXt-Tiny the largest |z| is 13 to 15 so a clip at 10 would touch only a handful of entries, but ConvNeXt was not refit because it is not affected).

## 7. Caveats and what was not done

1. **The patched numbers are not the round-3 numbers.** The frozen results stand; this run provides a replacement for the ResNet-18 rows that the supervisor may adopt or not. In the merged aggregation (`outputs/aggregate_clip10/`) all 186 ResNet-18 configurations carry the patched values; ConvNeXt-Tiny, the controls and the constant keep their frozen values (identical files).
2. **The +-10 patch was chosen after looking at the anomalous configuration's loss curves** (all three candidate patches repair it; the others move the remaining ResNet-18 results by at most 0.009). All numbers remain validation-set performance with the penalty selected on the same clumps, and the clip is a (small) additional degree of freedom of the ResNet-18 probe that the ConvNeXt probe does not have.
3. **No head of a refit was saved** (the `Models/` tree is frozen; the heads of round 3 still carry the unpatched standardisation, so a saved ResNet-18 head applied to a clump with an activation in a dead column reproduces the flaw).
4. **Other code with the same standardisation was not examined:** `Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py` (v1's ResNet-18 probes; its `v1` `gray` binary-class matrix has the same 4,578 sigma clump), `Runs/2026-11-29_round2_save_v1/scripts/02_probe_save.py`, `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/03_probe_refit.py` and the shared-train follow-up `Runs/2026-11-29_round3_shared_train_followup_v1/` (allsub ResNet-18 refit on the shared training cohort, whose training set is smaller and therefore has more near-dead columns). They were not rerun; their ResNet-18 probes are exposed in the same way.
5. The statements of the frozen README about `gray_imagenet` ("the cause was not investigated", "worse for one configuration") and the figures of the section "Unexpected" item 1 are superseded by this diagnosis; the frozen README was not edited.

## 8. Reproduction, files, tests

* Diagnostics (pt10, probe venv, read-only, about 3 minutes in all): `scripts/diag_scan.py`, `diag_offenders.py`, `diag_bands.py`, `diag_cutouts.py`, `diag_causal.py` (helpers in `diag_common.py`); outputs copied to `outputs/diagnostics/`.
* Refits (pt10): `python -I scripts/refit_resnet18.py --work ~/astro-probe-20261128 --orig-scripts ~/astro-probe-20261128/scripts --out-fits ~/astro-probe-20261128-issue3/fits_clip10 --tasks binary_class mean_class presence [--only KEY_PREFIX ...] --jobs 4` (4 joblib workers x 2 BLAS threads, `nice`); sensitivities with `--clip 5` and `--clip 0 --floor-rel 0.1`. Logs: `outputs/logs/`. Fits: `outputs/fits_clip10/` (json + npz, the format of round 3), `outputs/fits_clip5/`, `outputs/fits_floor0.1/` (json only).
* Aggregation (Mac): `python -I scripts/aggregate_fixed.py --fix-fits outputs/fits_clip10 --out outputs/aggregate_clip10 --merged-dir <scratch>` (the original `aggregate_v2.aggregate` on a directory of symlinks to the frozen fits with the refit files swapped in; same bootstrap seeds, selection and paired differences); then `compare_before_after.py --fixed outputs/aggregate_clip10 --out outputs/before_after`, `make_affected_table.py`, `sensitivity_table.py`.
* Run order on pt10: `scripts/run_chain.sh` (class tasks, clip 10; sensitivities clip 5 and floor 0.1; its last phase, all presence fits, was replaced by `scripts/run_chain2.sh`: prioritised presence list, then the remaining presence configurations; the first chain was stopped when its presence phase started, so `outputs/logs/chain.log` has no 'chain finished' line). The first six configurations (the anomalous one) were run by hand (`outputs/logs/refit_clip10_anomaly.log`). Total: about 70 minutes of CPU wall time at 8 threads, shared machine.
* Tests: 22 passed (`outputs/tests.log`): `tests/test_robust_std.py` (15: the bug on synthetic data, the patch, identity when off, area column untouched, training-only statistics, floor, install/uninstall, a run of the original `run_spec` with the patch, the bounded transform, discipline) and `tests/test_real_outputs.py` (the real outputs: freeze hashes, scan, offenders, refit specs, the fixed configuration, paired summaries, merged aggregation); verbatim log `outputs/tests.log`.
* Not committed, not pushed; `Reviews/` and `Models/ROUNDS.md` not touched.
