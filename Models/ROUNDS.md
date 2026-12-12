# Why there are three rounds of models, and what we can and cannot claim about them

Author: Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified), session `0e292da3-fc25-47b4-8541-9c6bec4d61b9`, 2026-11-29.
Contributors: dated evidence collected by a Claude Sonnet subagent of the same session (requested at xhigh effort, not verified), read-only. The user set the framing questions (why three rounds; whether they are post hoc or leaky) and the test-scoring position in section 5.
Independence: not independent. The author's session supervised the round-2 runs and the planning for round 3. This is a provenance and methods record, not an external review.
Evidence level: file contents, in-file timestamps and git history as cited. Session transcripts were not opened. Claims marked **unverified** have no dated record behind them.

## 1. Summary

| Round | Folder | What changed | Why | Test partition |
|---|---|---|---|---|
| 1 | `round1_original_cellD_2026-11-21/` | First models: cell D, zero buffer, 14 catalogue features, presence labels v3.1 | First benchmark | Scored on 21 Nov (trees, neural, hand-written) and 26 Nov (TabPFN) |
| 2 | `round2_shared_clumps_2026-11-27/` | **Only the clumps.** Restricted to clumps that also have a usable image (no holes in the target ellipse). Labels stay v3.1 | So that catalogue and image models are compared on the same objects | Scored once, 1 Dec 2026 (approved plan) |
| 3 | `round3_post_antigravity/` | Presence labels v3.2, plus preprocessing and fairness fixes (SPIRE background in all five bands as the primary image variant, selection metric, penalty grid, determinism, tie rule, missingness) | The v3.2 label rule (signed off 29 Nov) and bugs and unfair comparisons found by an independent code audit on 28 Nov | Trained and frozen 29 Nov; scored once, 1 Dec 2026 (approved plan). No catalogue mean-class models (§2) |

**The progression is a debugging line, not a search for better test scores** (user's framing, 29 Nov). Each step fixes a documented problem:

- **Round 1 → 2 fixes the image holes.** Some clumps have no usable image, so they can't be in a matched comparison, and the catalogue models are retrained on the shared clumps. Nothing else changes, including the labels.
- **Round 2 → 3 adopts the v3.2 presence rule and the anti-gravity fixes.** v3.2 stops withholding the presence label from clumps whose only YSO evidence is a GLIMPSE/AllWISE disagreement about Class I vs Class II. Both catalogues call it a YSO, so presence is 1. In cell D this adds 28 train and 5 validation labels and changes nothing for mean or binary class.
- **Why round 2 stays on v3.1.** Round 2 is a re-run of a recorded v3.1 analysis, and its save-run is checked against the saved round-2 predictions. The user decided against a separate v3.2 version of round 2 to keep the line simple (29 Nov). Consequence: the round 2 → 3 step changes the presence labels and the code fixes together, so for presence the two effects aren't separated. For binary and mean class the labels are identical, so the step isolates the fixes.

The short version of the scientific position:

- **Leakage** (test information entering training or model selection) is controlled by code in every round. No round-2 or round-3 script opens a test file for training, selection or scoring, and both round-3 pipelines have tests that fail if one does (section 4).
- **"Not post hoc" holds in a narrow sense only.** No setting was changed in response to a test score, and round 2 changed no setting at all. But rounds 2 and 3 were designed by people and agents who already knew round 1's test results and some test-region statistics. So their designs are not blind to the test partition. We disclose that rather than claim otherwise (section 3).
- **Round 1 is the only result committed before any test score was seen.** Rounds 2 and 3 were test-scored once on 1 Dec 2026, under the protocol in section 5, and are reported next to round 1, not in place of it.
- **Everything after 1 Dec is post-test work** (§5b). It cannot change rounds 2 and 3, and any new model it produces is a new, labelled round.

## 2. The three rounds

### Round 1: original cell D models (21 November)

- **Models:** LightGBM and random forests (the six designated test models, plus four cell A pilots), a small neural network (`catalogue_neural/`), a hand-set network (`handwritten_nn/`), and TabPFN v2 (external, hash-pinned).
- **Selection:** on validation only. Trees by three-seed mean macro F1 (classification, presence) or bounded MSE (mean class). The neural network by validation log loss or RMSE.
- **Freeze before test, by model family:**
  - **Trees, verified.** The test metrics file `Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/metrics.json` records the SHA-256 of the frozen `frozen_snapshot/SHA256.json`, and the scoring script verifies every hash before it opens the test partition. The exact time of the test run is **unverified**: git collapses all round-1 work into one commit on 26 Nov.
  - **TabPFN, verified.** Frozen at 20:54:18 on 26 Nov with no test file present, and scored once at 20:55–20:57. Caveat recorded in its README: before selecting, its author read a results file that contained earlier benchmark test numbers.
  - **Hand-written network, partly verified.** `FROZEN.json` is dated 21 Nov; held-out scoring was at 22:27:36 that day.
  - **Neural network, not verified.** Test-scored on 21 Nov with no lock beforehand. A hash lock was added retroactively on 28 Nov. Its original author is not recorded.

### Round 2: same pipeline, shared clumps (27 November)

- **Why it exists:** some clumps have no usable image: a hole or invalid pixel inside the target ellipse, mainly at 250 µm. An image model can't be scored on those, so a fair catalogue-versus-image comparison needs both on the same clumps. This was announced before the image pilot, in `Policies/image_cutout_policy_v1.md` (25 Nov): "Those models must be re-run on the final IDs."
- **What stayed fixed:** the six catalogue models' frozen 21 November hyperparameters and seed 42, with no new tuning. Also fixed: cell D, buffer 0, the 14 features, the loader and the sky split. The image probe reused the penalties already selected in image probe v1. Only exploratory combinations re-chose a penalty, on validation.
- **What changed:** the clump set only (intersection of image-eligible and catalogue-eligible clumps).
- **Weights:** the 18 catalogue fits (3 cohorts × 3 tasks × 2 model families) and all image-probe fits were trained but **not saved**. Only predictions and metrics were kept. A save-run with the same frozen settings is pending (section 5).

On the user's point that round 2 "did not change hyperparameters or initial settings": that is correct for round 2, and it is the strongest argument that round 2 is a re-run rather than a new analysis. Two refinements:

- Most of these models are not trained by backpropagation. LightGBM builds trees one after another, random forests use no gradients, the image probes are logistic or ridge regressions, and TabPFN does no training. "Same seed, same fitting code, same settings" is the accurate wording.
- Identical settings show that we did not tune on the new data. They don't show that the decision to rerun was independent of results. That second question is section 3.

### Round 3: after the anti-gravity audit (28 November onwards)

- **Why it exists:** an independent code and methods audit by Antigravity (`Reviews/2026-11-28_antigravity_ml_and_pipeline_code_audit.md`) found problems:
  - Unsubtracted SPIRE background, which acts as a sky-location shortcut.
  - Week-9 models chosen on macro F1 but compared on log loss.
  - A probe penalty grid cut off at 1e-4.
  - Unclipped ridge predictions.
  - Non-deterministic CUDA LightGBM (up to 0.124 probability drift between identical runs).
  - A `>= 0.5` tie rule.
  - Missingness erased by median imputation.

  The SPIRE location concern had already been flagged in image-cutout policy v1 on 25 Nov.
- **Round 3 deliberately changes settings.** The changes are listed in full in the round-3 run READMEs:
  - Background variants for the image input: `v1` (unchanged), `allsub` (all five bands subtracted) and `nosub` (none).
  - Probe penalty grid widened from 13 values to 19, plus an unregularised option.
  - Ridge predictions clipped to [1, 2].
  - LightGBM run on the CPU with deterministic settings.
  - Strict `p > 0.5` tie rule.
  - Missing-value indicators added.
  - New comparison models, log-loss-optimal ones among them.
  - One random forest option (`leaf5_sqrt`) removed from the grid.
  - Cluster and tile bootstrap intervals.

  These are bug fixes and fairness fixes, not tuning, but **round 3 cannot be described as "nothing changed"**.
- **Selection:** still validation only.
- **Run folders:** `Runs/2026-11-28_tabular_fair_comparison_v1` (catalogue) and `Runs/2026-11-28_image_probe_v2` (images). Trained and frozen on 29 Nov (`Models/round3_post_antigravity/`).
- **Tasks: catalogue mean class was not fitted in round 3.** The catalogue harness ran presence and binary class only (`--tasks presence binary_class`). The image mean-class ridge probes were fitted. For catalogue mean class, the round-2 LightGBM and random forest are the reference models. None of round 3's catalogue changes would have changed them:
  - v3.2 changes only presence labels, so mean-class labels are the same as v3.1.
  - Mean class was already selected on bounded MSE, not macro F1.
  - The tie rule applies only to classification.
  - Catalogue regressors already clipped to [1, 2]; the clipping fix was for the image ridge probes.
  - Round-2 class-task LightGBM differed by only about 4e-9 between CUDA runs.

  Round 3 would only have added comparators: the missingness-indicator linear model, the feature-set variants and three seeds. The round-2 mean-class models were test-scored on 1 Dec. Test RMSE was 0.452 for LightGBM and 0.457–0.459 for the random forest, against 0.463–0.464 for the constant. Fitting round-3 catalogue mean-class models now would be post hoc, because the test set has been seen. They would have to be a new, labelled round, and they are not planned.

## 3. Post hoc: the honest account

A rerun is post hoc if the decision to run it, or what it changes, responded to results. That is the risk here, and identical hyperparameters alone don't rule it out.

**Evidence that rounds 2 and 3 are not driven by test scores:**

1. Round 2's motivation (shared clumps) is written down in a policy dated before the run (25 Nov).
2. Round 2 changed no model setting.
3. Round 3's concerns can be checked without test data:
   - The SPIRE train-to-validation offset is +0.37σ at 250 µm (`Runs/2026-11-28_image_probe_v2/outputs/z_bkg_table.md`).
   - The 0.7438 vs 0.4871 log-loss gap between LightGBM configurations is measured on validation.
   - Ties, the grid cut-off and CUDA variance are train and validation facts.
4. No document says a round was started because of a test score.

**Evidence against, disclosed here rather than hidden:**

1. **Round 2 was designed after round-1 test results existed.** Its own README says so, and policy v1 says "the test partition has already been scored by catalogue models (21 November)".
2. **The round-2 README's self-description changed.** Its generator script first labelled it "post hoc". On 28 Nov the README was edited, at the user's request, to read "a re-run, not a post-hoc analysis". No result changed. The original wording is still in `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/07_make_readme.py`.
3. **Test-region information reached the round-2 design inputs.** Policy v1's evidence table includes test-region pixel statistics, without labels. The image dataset build extracted and numerically checked test images. The re-run printed manifest totals that include test parents.
4. **The audit that triggered round 3 quotes test numbers:** a held-out SPIRE shift of −1.39σ, a test log loss of 0.8141 and test base rates. The fix prompt forbids reading test data, but the motivation for some fixes (especially background subtraction) was framed partly with test-partition statistics.
5. **The test partition has been scored repeatedly:** round 1 for four model families (trees, neural, hand-written, TabPFN), then rounds 2 and 3 once on 1 Dec 2026. Reusing one test set repeatedly weakens it, freezes or not. Every analysis after 1 Dec is designed by people and agents who know the round-2 and round-3 test results (§5b).
6. **Validation is reused across all rounds** for selection: round-1 selection, round-2 exploratory penalties, round-3 log-loss-optimal choices. Validation scores in later rounds are therefore optimistic.

**What we claim:** no model setting in any round was chosen using test data. Round 2 holds every setting fixed. Round 3 changes settings only to fix documented bugs. **What we do not claim:** that rounds 2 and 3 were designed without knowledge of the test partition.

## 4. Leakage controls

- **Fixed spatial split** (train, validation and test sky regions) and zero buffer, the same in every round.
- **Round 1:**
  - The tree scoring script verifies the frozen manifest before loading test.
  - TabPFN's freeze script refuses to run if any test-named file exists.
- **Round 2:**
  - `cr_common.PARTITIONS` lists only train and validation.
  - `06_checks.py` scans the code for test file names and `allow_test`.
  - The image probe export shares no clump ID with the 3,450 test-section clumps.
- **Round 3:**
  - `tfc_common.check_partition` refuses the test partition, and 37 tests enforce it.
  - `image_probe_v2` has a static scan, plus an `open()` hook in a full synthetic pipeline showing that decoy held-out files are never opened.
  - Both plans require a separate dated freeze and explicit user authorisation before any test scoring.
- **One recorded exception:** the round-3 P1 sensitivity analysis reads a clump table that also includes non-train and non-validation clumps, and filters it on read (tabular README, deviation 7).

## 5. Protocol for test-scoring rounds 2 and 3

Rounds 2 and 3 had to be test-scored: published comparisons use test numbers, and validation scores can't be compared with earlier work. This protocol was followed in the single run of 1 Dec 2026 (§5b). It was written to keep the test scores from feeding back into the models:

1. **Save, then freeze.** Train with the settings already fixed on validation. Write every model to `Models/roundN_*/`, record the SHA-256 hashes in `registry.csv` and a `FROZEN.json`, and commit, all before any test file is copied to the scoring machine.
   - **Round 2:** a new save-run refits the 18 catalogue models and the image probes with the frozen settings. The original run folder is not edited, because its script hashes are recorded.
   - The refit models are checked against the saved round-2 validation predictions. Random forests and the class-task LightGBM models should match. The presence LightGBM models used non-deterministic CUDA (identical runs differed by up to 0.12), so for those we report the size of the difference instead.
2. **Score once.** One script verifies the hashes and refuses to overwrite existing test outputs.
3. **No changes after scoring.** If a real bug is found after test scoring, the fix becomes a new, labelled round with its own dated reason, never an edit to an existing round.
4. **Report everything.** All rounds go side by side with their dates and reasons: round 1 as the result committed in advance, rounds 2 and 3 as test runs made after the test set had already been seen once. Worse results are reported too.

## 5a. Post-hoc changes found after round 3 (recorded 2026-11-30)

- **Issue 3 (ResNet-18 standardisation).** A numerical flaw was found on validation: near-zero training sd in some post-ReLU columns blows up validation z-scores. A winsorising patch was chosen after seeing the affected configuration, so it is post hoc. Decision (user, 2026-11-30): the frozen, unpatched round-3 `allsub` ResNet-18 probes are the test versions, and the patch is reported only as a disclosed sensitivity. On the `allsub` ResNet-18 probes it moves validation log loss by at most 0.004. ConvNeXt-Tiny is unaffected. Details: `Reviews/2026-11-29_claude_round2_round3_validation_diagnosis.md` §8 and §9; `Runs/2026-11-29_issue3_gray_imagenet_fix_v1/`.
- **Shared-train refit (A2) and paired bootstrap (A1)** are a comparability check and an analysis. They changed no model setting.

## 5b. The test run and work after it (recorded 2026-12-09)

**The run.** The user approved the plan `Policies/round2_round3_test_plan_v1.json` (SHA-256 `079ebd02…5e5f5`, commit `e0c223a7`) and authorised the run on 1 Dec 2026. Before approval, the user had an independent audit of the scoring scripts done and its four findings fixed.
- `Runs/2026-11-30_test_scoring_v1/run_test.sh test` ran once, 19:26–19:30 (+0800).
- All freeze records were verified before scoring, with 0 problems, and score-once locks were in place.
- The outputs are hashed in `outputs/test_run/FROZEN_TEST_SHA256.txt` (206 files), and the folder is read-only.
- No model or setting changed after scoring. Results: `Reviews/2026-12-01_claude_round2_round3_test_results.md`.

**Work after the test run.** None of it edits rounds 1–3, and none of it is a test result. Each piece is validation-only unless a later, separately approved test plan says otherwise:

- **Week 11 last-block fine-tuning and fusion** (`Runs/2026-12-06_last_block_colab/`, `Runs/2026-12-06_fusion_colab/`, weights in `Models/post_test_week11_finetune_fusion_presence_2026-12-06/`). These fine-tune the round-3 `allsub` ConvNeXt (sample B, v3.2 presence) and fuse it with catalogue inputs. Train and validation only.
  - The first attempt (6 Dec) left out the saved head's L2 penalty and applied AdamW decay to the head (`Reviews/2026-12-07_codex_week11_fine_tuning_and_fusion_review.md`). It was corrected and rerun on 7 Dec.
  - That notebook's internal "round 1 / round 2" labels refer to these two fine-tuning attempts, not to the model rounds in this file.
  - They were designed after the round-2 and round-3 test results were known. If any of them is test-scored, it is a new, labelled round, reported as a post-test model.
- **Catalogue feature ablation** (`Runs/2026-12-09_catalogue_ablation_colab/`, pre-registered `PLAN.md`). The round-3 catalogue models are refitted on feature subsets at fixed round-3 settings, using the frozen round-3 train/validation split only. Tasks are presence and binary class. It explains the round-3 catalogue models; it adds no new model to compare.
  - The first Colab run stopped at its reproduction gate: the binary-class linear model scored 0.563914 against round 3's 0.562823 (tolerance 5e-4). Colab's `GroupKFold` split the train clumps differently, so the inner cross-validation picked C = 0.0316 instead of 0.1. Plan revision 4 ships round 3's fold split in the input zip; the full-set linear fits then reproduce round 3 to about 4e-11. Tolerances and every other rule are unchanged, and no Colab ablation result existed when the fix was made.
  - The corrected run completed on Colab on 9 Dec; outputs in `outputs/colab_run_2026-12-09/`. All six task/model pairs passed the gate (LightGBM to about 1e-11, linear within 6e-5, forest within 8e-5), and LightGBM refits were bit-identical. The run also recorded that Colab's own `GroupKFold` split differs from round 3's, which confirms the diagnosis. Pre-registered verdict (presence; LightGBM and linear): only G1 (mass, temp, surf_dens) is important (validation log loss rises by 0.017 and 0.014 when it is removed; sky-block 95% intervals above zero for both); G2–G4 are not. Binary class and the forest are descriptive only and point the same way. The Mac check of the linear and forest results before this run is disclosed in `PLAN.md`.
- **Mean-class catalogue ablation** (`Runs/2026-12-09_catalogue_ablation_mean_class_colab/`, pre-registered `PLAN.md`). The same design applied to the round-2 mean-class regressors (LightGBM and random forest; sample B, labels v3.1; train/validation only). Run on Colab on 9 Dec; outputs in `outputs/colab_run_2026-12-09/`. Both models passed the reproduction gate (|ΔRMSE| 4.7e-5 and 4.3e-5). Pre-registered verdict: only G1 (mass, temp, surf_dens) is important (removing it raises validation RMSE by 0.015 for LightGBM and 0.017 for the forest; sky-block 95% intervals above zero for both); G2–G4 are not.

- **Class-task image + catalogue fusion** (`Runs/2026-12-10_fusion_class_colab/`). The presence fusion design applied to binary class and mean class on the sample B shared class cohort (2,199 train / 436 validation; frozen ConvNeXt-Tiny `allsub` field+target embedding; λ of each task's frozen image head; references: round-3 binary LightGBM, round-2 mean-class LightGBM). Not pre-registered; exploratory. Run on Colab (CPU) on 10 Dec; outputs in `outputs/colab_run_2026-12-10/`. All reproduction gates passed. Adding the 14 catalogue inputs to the linear head changed nothing detectable (binary Δ log loss −0.00014, 95% cluster interval −0.0013 to +0.0010; mean class Δ RMSE −0.00006, −0.0003 to +0.0002), unlike presence (−0.0011, interval below 0); the strong shared penalty leaves the catalogue coefficients near zero, so this is a limit of the matched fusion, not evidence that the catalogue is redundant. The linear fusion is ahead of the catalogue LightGBM on point estimate (−0.018 log loss; −0.005 RMSE), intervals include 0. The 16-unit networks overfit and are worse than linear in every case; for mean class they are worse than the constant. Details: the run's `README.md`.

- **Catalogue ablation on the test partition** (`Runs/2026-12-10_catalogue_ablation_test_colab/`). The exception to "validation-only" above: the user chose to run it on the test partition. It is a post-test exploratory analysis. It is not pre-registered, it is not a confirmation of the Dec 9 verdicts, and it adds no new model.
  - **Design.** The Dec 9 ablations were refitted with the same 25 feature sets, models, settings, seeds and train rows, then scored on the sample-B test cohort.
    - Cohort: presence 2,473; binary and mean class 648. This is 4 and 1 clumps fewer than Dec 1, because those clumps are missing from the image export.
    - Primary intervals: paired 0.5° sky-block bootstrap, 2,000 draws, set minus full.
  - **Package.** Written by Codex. Independently audited, with minor fixes applied (`Reviews/2026-12-10_claude_ablation_fusion_test_code_audit.md`).
  - **Run.** Colab, 10 Dec, input zip `767b0015…a894e`; outputs in `outputs/colab_run_2026-12-10/`.
    - All 500 fits reproduced their Dec 9 validation metrics before any test row was read (largest difference 5e-11).
    - Every reloaded model reproduced its gated validation score (largest difference 2.2e-16).
  - **Full-set test scores** (three-seed means).

    | Task | LightGBM | Linear | Forest |
    |---|---|---|---|
    | Presence log loss | 0.502 | 0.511 | 0.504 |
    | Binary class log loss | 0.665 | 0.669 | 0.666 |
    | Mean class RMSE | 0.452 | – | 0.458 |

    For mean class, R² against the training-mean constant is 0.03 for LightGBM and 0.01 for the forest.
  - **Group verdicts** (Dec 9 two-model rule; sky-block, mean of three seeds). They differ from validation.
    - **Presence:** G2 (luminosity) and G4 (cold dust) come out important. Removing G2 raises test log loss by +0.0056 for LightGBM and +0.0054 for linear; removing G4 raises it by +0.0037 and +0.011. Both intervals are above 0 for both models.
    - **Presence G1** (important on validation) is not important on test. LightGBM gives +0.009 (interval 0.002 to 0.016), but the linear interval spans 0 (+0.001, −0.003 to +0.006).
    - **Mean class:** no group is important on test, including G1. The only interval above 0 is G3 for LightGBM (+0.003), and the forest does not support it.
    - **Binary class** (descriptive): every interval includes 0, except G4 for the forest (barely above 0).
  - **Interpretation.** The test region (l = 47–60°) has systematically lower masses and luminosities than training, so group importance may be region-dependent. The intervals cover test-sample uncertainty only. They are not adjusted for multiplicity, and they cannot establish causal importance.

- **Fusion heads on the test partition** (`Runs/2026-12-10_fusion_test_colab/`). Post-test and exploratory, like the ablation above: the frozen Week 11 presence heads and the 10 Dec class-task heads (image-only and image + catalogue; linear head and 16-unit MLP, seeds 42/17/103) were applied unchanged to the sample-B test cohort. Inference only; no fitting or selection.
  - **Run.** Colab (CPU), 12 Dec, input zip `9facbaa6…0469d`; outputs in `outputs/20261212T053131898179Z/`. Every head reproduced its saved validation predictions, and the held-out image embeddings reproduced the 1 Dec round-3 image heads within 1.3e-6 (limit 1e-4).
  - **Cohort.** Presence 2,473; binary and mean class 648 (the same clumps as the test ablation). Paired 0.5° sky-block bootstrap, 2,000 draws; difference = first minus second, negative favours the first.
  - **Scores** (log loss; RMSE for mean class; MLP = mean of the three seed metrics).

    | Task | Image linear | Fusion linear | Image MLP | Fusion MLP | Catalogue LightGBM |
    |---|---|---|---|---|---|
    | Presence | 0.480 | 0.479 | 0.503 | 0.520 | 0.502 |
    | Binary class | 0.662 | 0.661 | 0.665 | 0.687 | 0.665 |
    | Mean class | 0.4487 | 0.4484 | 0.480 | 0.493 | 0.452 |

  - **Linear heads.** Adding the catalogue lowers test loss by a tiny amount on all three tasks, with intervals below 0: presence −0.0012 (−0.0016 to −0.0007), binary −0.0017 (−0.0025 to −0.0008), mean class −0.0003 (−0.0005 to −0.0001). On validation only presence was detectable. Fusion linear beats the presence LightGBM reference by −0.023 (−0.034 to −0.012); against the class references the intervals include 0.
  - **MLP heads.** Adding the catalogue makes the MLP worse on all three tasks (seed-mean differences +0.017, +0.022, +0.013, intervals above 0), with large seed-to-seed spread; the fusion MLP is also worse than LightGBM on presence and mean class. The MLP heads overfit; the linear head is the usable fusion.
  - **Limits.** The three catalogue references are different models per task. Intervals cover test-sample variation for the fitted heads only and are not adjusted for multiplicity. The heads were designed after the 1 Dec test results were known.

**Deferred (user decision, 2026-12-09).**
- A comparison of random (non-region-aware) k-fold CV against the region-aware split, if time remains. It will be kept separate and labelled, grouped by `component`, and will never use the test region (l = 47–60).

## 6. Not established

- Exact times of the round-1 tree and neural test scoring.
- The author of the round-1 neural run.
- The date of the planning document `docs/planning/high_mass_clump_multimodal_ai_track.pdf`, which already proposed catalogue, image and fused comparisons "under identical splits".
- Whether the 21 November validation-to-test review (`Reviews/2026-11-21_codex_cell_d_binary_class_accuracy.md`) influenced later work. They are linked by date only.

## Revision history

- 2026-11-29: first version (this author).
- 2026-11-29 (later), same author: recorded the user's decisions: round 3 uses presence labels v3.2 (policy signed off), round 2 stays on v3.1, `allsub` is the primary image variant with `v1` and `nosub` as comparisons; added the debugging-progression framing to section 1.
- 2026-11-30, same author: added §5a (issue-3 post-hoc fix and the user's test-version decision).
- 2026-12-09, Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified; session ID unknown), at the user's request: recorded that rounds 2 and 3 were test-scored once on 1 Dec 2026 (§1 table and summary, §3, §5, new §5b); removed the item "Nothing in round 2 or 3 has been scored on test" from §3's evidence list, since it is no longer true; added the absence of round-3 catalogue mean-class models and why round 2 stands in for them (§2); recorded the post-test Week 11 and ablation work and the deferred items (§5b). Evidence: the files cited in those sections. Earlier text is otherwise unchanged.
- 2026-12-09 (later), Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified; session ID unknown), at the user's request: §5b now records the mean-class ablation as run (no longer deferred), with its gate and verdict, and the presence/binary ablation's gate stop and plan revision 4. Evidence: `Runs/2026-12-09_catalogue_ablation_mean_class_colab/outputs/colab_run_2026-12-09/` and `Runs/2026-12-09_catalogue_ablation_colab/PLAN.md` §11.
- 2026-12-09 (later still), same assistant, at the user's request: §5b records the corrected presence/binary ablation run, its gate and its verdict. Evidence: `Runs/2026-12-09_catalogue_ablation_colab/outputs/colab_run_2026-12-09/` (`reproduction_gate.csv`, `verdict_presence.csv`, `run_record.json`).
- 2026-12-10, Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified; session ID unknown), at the user's request: §5b records the class-task image + catalogue fusion run and its results. Evidence: `Runs/2026-12-10_fusion_class_colab/outputs/colab_run_2026-12-10/`.
- 2026-12-10 (later), Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified; session `c9070164-0389-4fd7-9537-340fddad8a3b`), at the user's request: §5b records the catalogue ablation run on the test partition (post-test, exploratory), its gates, full-set scores and group verdicts. Evidence: `Runs/2026-12-10_catalogue_ablation_test_colab/outputs/colab_run_2026-12-10/unzipped/` (`COMPLETE.json`, `validation_reproduction_gate.csv`, `reload_check.csv`, `aggregated_metrics.csv`, `group_verdicts.csv`, `paired_differences.csv`).
- 2026-12-12, Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified; session ID unknown), at the user's request: §5b records the held-out run of the fusion heads (post-test, exploratory), its gates and scores. Evidence: `Runs/2026-12-10_fusion_test_colab/outputs/20261212T053131898179Z/` (`settings.json`, `test/*_scores.csv`, `test/*_seed_summary.csv`, `test/*_paired_skyblock.csv`).
