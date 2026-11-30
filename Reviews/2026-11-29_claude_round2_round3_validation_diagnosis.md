# Rounds 2 and 3: validation results and diagnosis

Author: Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified), session `0e292da3-fc25-47b4-8541-9c6bec4d61b9`, 2026-11-29.
Contributors: training, aggregation and freezing by three Claude Sonnet subagents of the same session (claude-sonnet-5-5 as stated in their environments; effort requested xhigh, not verified). The primary assistant re-read the result files, ran the catalogue-vs-image aggregation (`03_aggregate.py --external`), checked the freeze records and wrote this diagnosis. The user set the round design (round 2 on v3.1; round 3 on v3.2 with the audit fixes; `allsub` primary, `nosub` kept) and asked for this diagnosis before any merge or test scoring.
Independence: not independent. The same session supervised the implementation and the runs. Internal diagnosis, not an external review.
Scope: **train and validation only.** No test file was opened, copied, loaded or scored. All numbers below are validation numbers and are optimistic in the usual way, because choices were made on the same validation clumps.

## 1. What ran

| Run | Labels | Models | Freeze record |
|---|---|---|---|
| Round 2 save-run (`Runs/2026-11-29_round2_save_v1`) | v3.1 | 18 catalogue + 90 image-probe heads (126 registry rows) | `Models/round2_shared_clumps_2026-11-27/FROZEN.json` (`7ad3f953…`) |
| Round 3 catalogue (`Runs/2026-11-28_tabular_fair_comparison_v1`) | v3.2 | 188 models (LightGBM, RF, linear) | `FROZEN_round3.json` (`63f0b934…`), 909 entries |
| Round 3 image probe (`Runs/2026-11-28_image_probe_v2`) | v3.2 | 540 probe heads (420 CNN + 120 controls) | `FROZEN_round3.json` (`90f55eee…`), 109 entries, re-verified: 0 differences |

The model registry check (`Models/tools/build_registry.py --check`) passes with 879 rows. The catalogue-vs-image comparison on identical clumps is in `Runs/2026-11-28_tabular_fair_comparison_v1/outputs/results_v3_2_with_image_probe_v2/`. It was written after the catalogue freeze into a new folder, so the frozen outputs are unchanged.

## 2. Round 2 refit: is it the same pipeline?

Yes, within the known GPU nondeterminism.

- **Exact reproduction:** random forests, class-task LightGBM and all 90 probes reproduce the saved round-2 validation predictions (max |diff| ≤ 4e-9; probes 0.0).
- **Presence LightGBM (CUDA):** individual predictions differ by up to 0.12, as in round 2's own repeats. Log loss is inside round 2's 20-repeat range for the shared A and B cohorts. For the own cohort it is 0.74355 against a range of 0.74375–0.74480 (z = −2.3). One of three fresh draws falling just outside a 20-repeat range is unremarkable; it is recorded, not treated as a failure.

## 3. Round 3 results (validation)

### 3.1 Catalogue models

| Presence (log loss, 3-seed mean) | Sample B | Sample A |
|---|---:|---:|
| LightGBM, frozen (selected on macro F1) | 0.750 | 0.758 |
| LightGBM, log-loss-optimal | **0.489** | **0.487** |
| Random forest, frozen | 0.517 | 0.523 |
| Random forest, log-loss-optimal | 0.490 | 0.488 |
| Linear L2 + missing indicators | 0.490 | 0.489 |
| Constant | 0.555 | 0.552 |

- **Audit item M2 is confirmed and fixed.** The frozen week-9 LightGBM was badly calibrated for log loss because it was chosen on macro F1. Choosing on log loss drops presence log loss by 0.26 (as the audit predicted, ≈ −0.257). The forest gains 0.027–0.035.
- **Linear ≈ trees.** A regularised linear model on the same 14 columns matches the best trees within 0.002. The catalogue signal is close to linear.
- **Mid-IR circularity (M4) costs little.** Removing the mid-IR-derived columns raises log loss by only 0.003 (LightGBM-optimal). Keeping Herschel photometry only raises it by 0.02.
- **P1 sensitivity:** dropping presence-0 clumps with no classified detections changes the optimal models by +0.005 to +0.010 log loss, at a higher base rate. Small.

### 3.2 Image probes (own validation set: sample B presence, 2,759 clumps; 95% cluster-bootstrap intervals)

| Presence, buffer 0, grey input | `allsub` (primary) | `v1` | `nosub` |
|---|---|---|---|
| ConvNeXt field+target | 0.4392 [0.419, 0.459] | 0.4372 | 0.4399 |
| ResNet-18 field+target | 0.4468 [0.428, 0.465] | 0.4448 | 0.4454 |
| Brightness-only control (20 features) | 0.4660 [0.448, 0.486] | **0.4333** | 0.4371 |
| Constant | 0.5115 | | |

- **The background rule barely matters for the CNNs.** `allsub − v1` is +0.002 to +0.004 in every CNN row, and every interval includes 0. No CNN improved with all-band subtraction.
- **It matters a lot for the brightness control.** Under `allsub`, the control loses 0.033 log loss (interval excludes 0). With the background left in (`v1`), a 20-feature brightness summary is the best presence model of the whole run, and no CNN beats it.
- **Field-recognition gate:** brightness summaries identify the source sky tile in 15.6% (`v1`), 9.5% (`allsub`) and 33.2% (`nosub`) of cases, against 5.4% by chance. The unsubtracted SPIRE background therefore carries location information. Part of the `v1` brightness control's advantage may be a location shortcut rather than clump physics. This is the audit's M1 concern, and it is why `allsub` is the primary variant.
- **Under the primary variant (`allsub`), CNNs beat the brightness control:** ConvNeXt −0.027 [−0.039, −0.016], ResNet-18 −0.019 [−0.030, −0.009]. Under `v1` and `nosub` they do not.
- **Robustness:** buffers 1 and 5 change results by ≤ 0.002 (no sign of boundary leakage). The area column, the LayerNorm tap and most input representations change results by ≤ 0.001.
- **Reproduction check against image probe v1** (binary and mean class, v1 grid): max difference 1e-10, identical selected penalties.

### 3.3 Catalogue vs images on identical clumps (shared validation cohort; 3-seed means)

| Sample B presence (1,809 clumps) | Log loss | AP | ROC AUC |
|---|---:|---:|---:|
| Brightness control, `v1` | 0.469 | 0.540 | 0.759 |
| ConvNeXt field+target, `v1` | 0.479 | 0.494 | 0.750 |
| ConvNeXt field+target, `allsub` (primary) | 0.482 | 0.485 | 0.745 |
| LightGBM, log-loss-optimal | 0.489 | 0.474 | 0.738 |
| Linear L2 + indicators | 0.490 | 0.478 | 0.729 |
| Constant | 0.555 | 0.241 | 0.500 |

| Sample B binary class (436 clumps) | Log loss | AP | ROC AUC |
|---|---:|---:|---:|
| ConvNeXt field+target, `nosub` | 0.532 | 0.639 | 0.755 |
| ConvNeXt field+target, `allsub` (primary) | 0.544 | 0.623 | 0.740 |
| LightGBM, frozen | 0.562 | 0.577 | 0.714 |
| Linear L2 + indicators | 0.563 | 0.576 | 0.726 |
| Constant | 0.646 | 0.319 | 0.500 |

Sample A shows the same ordering.

- On the same clumps, the image models are ahead of the catalogue models by about 0.007 (presence, primary variant) and about 0.02 (binary class) in log loss.
- **These gaps have no intervals yet.** The catalogue aggregation produces seed spreads only, and the presence gap is smaller than the image-side cluster intervals (about ±0.02). They must not be called significant until a paired cluster bootstrap on these clumps is run (issue A below).

## 4. Issues found

### A. Needs action before any test scoring

1. **No paired intervals for catalogue vs image.** The headline comparison (§3.3) has only point estimates. A paired cluster bootstrap on the shared validation clumps, using the existing saved predictions, is needed. Training is not needed.
2. **Unequal training sets in §3.3.** The image probes were trained on their own (larger) image training set. The catalogue models were trained on the shared-train cohort. Both are scored on the same validation clumps, but the training cohorts differ. Either refit the probes on shared-train (cheap: the features exist), or state this plainly next to every side-by-side number.
3. **One unstable configuration:** ResNet-18 field+target, `v1`, `gray_imagenet` input, sample B. Binary-class log loss is 0.666 (no better than the constant), the penalty is selected at the grid edge (λ = 100), and unclipped mean-class RMSE is 0.896 against 0.424 clipped. It produces the extreme ±0.47 values in the representation and clipping comparisons. The cause is not known. It does not affect the primary rows, but it should be investigated and the paired-difference summaries should be reported with and without it.
4. **The test step must be pre-specified.** There are 540 image configurations and 188 catalogue models. Scoring all of them on test once would still turn test into a selection set. Before you authorise test scoring, a short, dated list should be written of exactly which models are scored (for example: the primary `allsub` CNNs, the brightness controls of each variant, the log-loss-optimal and frozen catalogue models, the constant) and which comparisons are primary. The primary variant must stay `allsub`, as decided before the results. Switching to `v1` because it scored better on validation would be post hoc.

### B. Worth knowing; no action needed before test

5. **Non-convergence:** 397 of 10,380 grid fits hit the iteration cap, all at λ ≤ 1e-3 (the newly added weak penalties). No selected CNN head is non-converged; selected CNN penalties are 0.316 to 100. Two brightness controls were selected at λ = 1e-7 while non-converged; their log loss is within 0.0002 of the same control without the area column.
6. **Grid edges:** 41 of 720 selections are at an edge, mostly the unregularised option of low-dimensional controls (expected). Four CNN selections are at an edge, all in the unstable configuration of issue 3 and its neighbours. No primary-tier CNN selection is at an edge.
7. **Validation reuse:** round 1 selection, round 2 penalties and round 3 choices all used validation clumps that overlap the shared validation set, so all validation numbers are optimistic. The test step corrects for this.
8. **Runtime:** the image fits took 3.7 h, against a plan estimate of minutes. The cause is the extended penalty grid (about 3.7 times more solver iterations per presence fit) and BLAS threads ignoring `OMP_NUM_THREADS=2` (workers used 3.5–4.5 cores each). For any rerun: set `OPENBLAS_NUM_THREADS` and warm-start along the penalty path.
9. **One test fails by construction** in the tabular suite after the real run (`test_smoke_flag_…` asserts the default prediction folder does not exist). The guard assertions pass. The suite passed fully (159) before the run.
10. **Bookkeeping:**
    - `Models/README.md` row counts are stale (it says 160; the registry has 879).
    - The 28 GB of features on pt10 include about 14 GB of duplicate shards.
    - Nothing from this session's training is committed yet. Committing adds about 350 MB of probe heads plus small round-2 and round-3 catalogue files to git.
    - The 33 large forests (round 2: 3, round 3: 30) are packed into an unuploaded release set, 2026-11-29b.

## 5. Scientific reading (validation only; provisional)

- **Catalogue:** the 14 catalogue features give a modest, mostly linear signal for presence (0.489 against 0.555 constant). The original frozen LightGBM looked worse only because it was chosen on the wrong metric.
- **Images:** the frozen-CNN probes reach about 0.44 log loss on their own validation set and are slightly ahead of the catalogue on identical clumps. Their advantage does not depend on the background rule.
- **The brightness control is the warning sign:** with the background left in, simple brightness summaries are the best model. The field-recognition gate shows that background carries location information. Removing it (`allsub`) costs the control a lot and the CNNs almost nothing. This suggests the CNNs use morphology rather than the background level, but it does not prove it.
- **What would settle it is the test region**, a different stretch of sky (l = 47°–60°). A location shortcut should transfer badly there and real clump physics should transfer well. This is the main reason the pre-specified test step (issue 4) is worth doing.

## 6. Recommended order (each step needs the user's approval)

1. User reviews this diagnosis.
2. Fix A1–A3 (paired bootstrap; shared-train probe refit or explicit caveat; investigate the unstable configuration). This is validation-only work on saved predictions and features.
3. Commit and push the training outputs; update `Models/README.md`; upload release set 2026-11-29b.
4. Merge the research-update branches into `main`.
5. Write the dated, pre-specified test list (A4) and get the user's explicit authorisation.
6. Score rounds 2 and 3 on test once, under the `Models/ROUNDS.md` protocol.

## 7. Follow-up results for A1 and A2 (added 2026-11-29, later)

Source: `Runs/2026-11-29_round3_shared_train_followup_v1/`. Implemented by a Claude Sonnet subagent; the primary spot-checked the files, the tests (20 passed), the registry check (939 rows) and the image freeze verification (0 differences).

- **A2 (unequal training sets): resolved.** 60 primary configurations were refitted on exactly the shared-train cohort in 8.2 minutes on pt10. The main metric changes by at most 0.0022 in any configuration, and 22 of 24 CNN penalty selections are identical. The training-set difference does not affect the comparison.
- **A1 (paired cluster bootstrap, 2,000 replicates; for the user's later statistical review):**
  - **CNN vs best catalogue model:** no difference excludes 0 in any of the six cohorts. ConvNeXt vs LightGBM-optimal on presence is −0.006 [−0.018, +0.006] in sample B.
  - **Every model vs the constant:** excludes 0.
  - **The `allsub` CNN beats the `allsub` brightness control:** about −0.02, excluding 0.
  - **The `v1` brightness control beats the best catalogue model on presence:** about −0.02, excluding 0. The location-shortcut question therefore remains the most interesting test-set comparison.
  - **Caveats:** the validation region has only 4 sky tiles, so tile intervals are unusable. Clusters are nearly singletons (1,753 for 1,809 clumps), so cluster and iid intervals almost coincide.
- **Revised reading of §3.3:** on validation, the image probes and the catalogue models are statistically tied. The small image advantage is not established.

## 8. Follow-up result for A3 (added 2026-11-30)

Source: `Runs/2026-11-29_issue3_gray_imagenet_fix_v1/` (22 tests pass; the frozen round-3 image run still verifies).

- **Cause: a numerical flaw in the probe's standardisation.** It is not a bug in the input transform and not bad data. Some ResNet-18 feature columns (post-ReLU, mean-pooled) are non-zero in only 1 or 2 training clumps, so their training sd is about 1e-6 to 1e-7. A validation clump that activates such a column gets z-scores of 1e4 to 1e5. Three validation clumps did this and wrecked the fit. The `v1` SPIRE images are near-flat, which makes such dead columns far more common in that one configuration.
- **Fix:** winsorise z at ±10, using training-row statistics. The anomalous configuration's binary-class log loss goes from 0.666 to 0.558, unclipped mean-class RMSE from 0.896 to 0.420, and the four CNN grid-edge selections disappear. An sd floor or ±5 clipping give the same repair.
- **Scope:** the same exposure exists in milder form in most ResNet-18 matrices, including the primary `allsub` ResNet-18 (largest validation |z| 685 to 1,491). It moves other ResNet-18 results by a median of 0.0004 to 0.0010. ConvNeXt-Tiny is not exposed (largest |z| 15). The same standardisation code is used in image probe v1, the round-2 save-run, the catalogue re-run's probe refits and the shared-train follow-up.
- **Caveat:** the ±10 constant was chosen after seeing this configuration. All three candidate patches agree, but it remains a post-validation change and must be disclosed as such.
- **Decision for the user:** whether the patched standardisation becomes the version for all ResNet-18 probes in the reporting and the test list (a documented bug fix), or whether the frozen rows stand with a pointer to this run.

## 9. User sign-off (2026-11-30)

The user reviewed this diagnosis and signed it off on 2026-11-30 ("Yes, sign off"). Decisions recorded:

- **ResNet-18 for the test step:** the frozen, unpatched `allsub` ResNet-18 probes are the versions to be test-scored. The issue-3 standardisation patch (§8) was found and tuned on validation, so it is post hoc. It is reported only as a disclosed sensitivity analysis. ConvNeXt-Tiny is unaffected.
- **Primary variant:** `allsub` stays primary, as decided before the results.
- **Test list (user's outline, to be written and committed as a dated document before any test data is touched):**
  - Primary: the round-3 `allsub` CNN probes against the catalogue models on cell D with v3.2 labels.
  - Shortcut probes: the `v1` and `nosub` brightness models.
  - Ablations are excluded and stay validation-only.
- **Next gates:** commit and push; merge into `main`; dated test list; test-scoring machinery (test export and CNN feature extraction on pt10); explicit user authorisation; score once.

## Revision history

- 2026-11-29: first version (this author).
- 2026-11-29 (later): added §7 with the A1 and A2 follow-up results (this author).
- 2026-11-30: added §8 with the A3 diagnosis and fix (this author).
- 2026-11-30: added §9, the user's sign-off and decisions (this author).
