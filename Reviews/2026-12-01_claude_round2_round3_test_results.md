# Rounds 2 and 3: one-shot test results

Author: Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified), session `0e292da3-fc25-47b4-8541-9c6bec4d61b9`, 2026-12-01.
Contributors:
- The user approved the test plan (`Policies/round2_round3_test_plan_v1.json`, SHA-256 `079ebd02d4dd09971ae486e6d0e5de3cb75c9f9cbbff7256c27dae9543fae5f5`, commit `e0c223a7`) and authorised the run on 2026-12-01.
- The user ran an independent audit of the scoring scripts beforehand; its four findings were fixed before approval.
- The scoring machinery was built by Claude Sonnet subagents of this session; the primary reviewed it and ran `run_test.sh test` once.
Independence: not independent. The same session built the models and the scoring.
Scope: **the single, pre-specified test run.** Numbers below are copied from `Runs/2026-11-30_test_scoring_v1/outputs/test_run/s5_metrics/tables.md` and `metrics_by_model.csv`.

## 1. The run

- **When and how:** 2026-12-01, 19:26–19:30 (+0800), about 4 minutes, exit 0, no errors or refusals.
- **Guards:** test mode with the committed, approved plan; receipt issued at 19:26:03; all freeze records verified with 0 problems; a score-once lock on every step.
- **Data:** only test clumps, 3,425 (sample A) and 3,429 (B), at l = 47.03°–59.97°. The `v1` export is bit-identical to the original loader's.
- **Frozen:** every output file is hashed in `outputs/test_run/FROZEN_TEST_SHA256.txt` (206 files; SHA-256 of the list `5f96e4a6…73ce`), and the folder is read-only.
- **Nothing changed after scoring.**

## 2. Base rates shifted in the test region

The test region has more YSO-positive clumps than training: the presence base rate is about 26.7% on the shared test cohort, against about 21% in training. A constant prediction scores 0.588 log loss for presence and 0.682 for binary class. All models are judged against that.

## 3. Primary comparisons (paired cluster bootstrap, 2,000 replicates; negative favours the first model)

### C1: `allsub` ConvNeXt field+target vs the best catalogue model (LightGBM, log-loss-optimal), shared test clumps

| Task | Sample | ConvNeXt | Catalogue | Difference | 95% cluster | Excludes 0 |
|---|---|---:|---:|---:|---|---|
| Presence | A | 0.4799 | 0.5015 | −0.0215 | [−0.0319, −0.0109] | **yes** |
| Presence | B | 0.4794 | 0.5018 | −0.0224 | [−0.0329, −0.0116] | **yes** |
| Binary class | A | 0.6597 | 0.6633 | −0.0036 | [−0.0286, +0.0199] | no |
| Binary class | B | 0.6627 | 0.6649 | −0.0021 | [−0.0271, +0.0215] | no |

On validation, presence was a statistical tie (−0.006 [−0.018, +0.006]). On test, the image probe is clearly better for presence. Binary class is a tie on both.

### C2: `allsub` ConvNeXt vs the `allsub` brightness control, image test clumps

| Task | Sample | Difference | 95% cluster | Excludes 0 |
|---|---|---:|---|---|
| Presence | A | −0.0595 | [−0.0711, −0.0474] | **yes** |
| Presence | B | −0.0600 | [−0.0724, −0.0483] | **yes** |
| Binary class | A / B | +0.0036 / +0.0046 | both include 0 | no |
| Mean class (RMSE) | A / B | +0.0013 / +0.0015 | both include 0 | no |

For presence, CNN features add a lot beyond background-subtracted brightness. The gap is wider than on validation (−0.021). For the class tasks they add nothing measurable.

### C3: the location-shortcut check (presence, shared test clumps)

| Sample | Comparison | Validation diff [95% cluster] | Test diff [95% cluster] |
|---|---|---|---|
| A | `v1` brightness − catalogue | −0.0192 [−0.0313, −0.0074] | +0.0010 [−0.0120, +0.0125] |
| B | `v1` brightness − catalogue | −0.0198 [−0.0319, −0.0077] | +0.0001 [−0.0122, +0.0129] |
| A | `nosub` brightness − catalogue | −0.0119 [−0.0239, −0.0001] | +0.0035 [−0.0105, +0.0154] |
| B | `nosub` brightness − catalogue | −0.0136 [−0.0263, −0.0015] | +0.0027 [−0.0102, +0.0162] |
| A | `v1` brightness − `allsub` ConvNeXt | −0.0130 [−0.0259, −0.0004] | **+0.0225 [+0.0095, +0.0343]** |
| B | `v1` brightness − `allsub` ConvNeXt | −0.0130 [−0.0260, −0.0004] | **+0.0225 [+0.0097, +0.0346]** |
| A | `nosub` brightness − `allsub` ConvNeXt | −0.0056 [−0.0186, +0.0066] | **+0.0250 [+0.0121, +0.0374]** |
| B | `nosub` brightness − `allsub` ConvNeXt | −0.0068 [−0.0197, +0.0061] | **+0.0251 [+0.0121, +0.0377]** |

- **The unsubtracted-brightness advantage did not transfer.** On validation, the `v1` and `nosub` brightness controls beat the catalogue model and the `allsub` CNN. In the new sky region they are tied with the catalogue and clearly worse than the `allsub` CNN.
- **This is the pattern a location shortcut predicts:** information tied to where a clump sits on the sky, carried by the unsubtracted SPIRE background, which helps within one region and fails in another.
- **It is consistent with that reading but does not prove it.** The test region also differs in base rate and class mix, and these controls may simply transfer worse for other reasons.

## 4. Secondary observations

- **Class tasks are near the baseline on test.**
  - Binary class: the best models reach 0.656–0.664 log loss against 0.682 for the constant. On validation they were 0.53–0.56 against 0.665.
  - Mean class: RMSE about 0.45 against 0.464 for the constant.
  - The class-mix shift between regions that round 1 already showed (`Reviews/2026-11-21_codex_cell_d_binary_class_accuracy.md`) is the likely main cause. No model, catalogue or image, predicts evolutionary class well in the new region.
- **Presence is the task where something transfers.** `allsub` ConvNeXt reaches 0.474 (own image cohort) against a 0.575 constant.
- **Round 2 (labels v3.1):**
  - The round-2 ConvNeXt probe scores about 0.477 for presence, similar to round 3.
  - The round-2 catalogue models score 0.55–0.58. The frozen-metric selection problem (audit M2) persists in round 2's LightGBM, which round 3 fixed.
  - The comparison with round 1's recorded test numbers was not implemented and is left as descriptive follow-up work.
- **Full tables:** every model and every metric with intervals are in `metrics_by_model.csv`; all primary and secondary pairs are in `paired_differences.csv`.

## 5. Reading (provisional; for the user's review)

- **Presence of a Class I/II YSO candidate:**
  - Frozen ImageNet CNN features of the background-subtracted Herschel cutouts predict better than the 14 catalogue features in an unseen sky region.
  - They do so without relying on the background level.
- **Evolutionary class (binary and mean):** neither catalogue nor image models generalise usefully to the new region.
- **The validation-era best model** (brightness with the SPIRE background left in) was an artefact of the validation region. Choosing `allsub` as primary before seeing results was the right call.

## Revision history

- 2026-12-01: first version (this author).
