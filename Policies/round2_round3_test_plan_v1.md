# Test plan for rounds 2 and 3 (pre-specified, v1)

Author: Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified), session `0e292da3-fc25-47b4-8541-9c6bec4d61b9`, 2026-11-30.
Contributors: the user set the outline (round-3 `allsub` models on corrected cell D; the `v1` and `nosub` brightness models as shortcut probes; ablations excluded) and signed off the validation diagnosis on 2026-11-30.
Machine-readable version: [`round2_round3_test_plan_v1.json`](round2_round3_test_plan_v1.json). The scoring scripts read that file, and its SHA-256 is recorded in every test output.
Status: **APPROVED by the user on 2026-12-01** ("Approve the plan"). Test scoring still requires the user's separate, explicit authorisation naming the SHA-256 of the committed JSON plan. No test file has been read.

## Why this list exists

The test partition is a different stretch of sky (l = 47°–60°). It gives an honest estimate only if what we look at is fixed in advance. Rounds 2 and 3 produced 540 image configurations and 188 catalogue models; scoring all of them and picking the best would turn the test set into a selection set. This plan fixes a short list, the primary comparisons and the statistics *before* any test data is read (`Models/ROUNDS.md` §5).

## What is scored (cell D, buffer 0, samples A and B, each model once)

**Round 3 (labels v3.2), frozen before scoring:**

| Group | Models | Tasks |
|---|---|---|
| Primary image probes | `allsub` ConvNeXt-Tiny and ResNet-18, field and field+target, grey input; frozen heads at the validation-selected penalty. ResNet-18 is the frozen, unpatched version (user decision 2026-11-30). | presence, binary class, mean class |
| Brightness controls | ellipse+field (`bright_ell`) and field-only (`bright_field`) brightness for `allsub`, `v1` and `nosub` | presence, binary class, mean class |
| Catalogue | LightGBM (log-loss-optimal and frozen), random forest (log-loss-optimal and frozen), linear L2 + missing indicators; full features; seeds 42, 17, 103 | presence, binary class |
| Baseline | constant (shared-train base rate or mean) | all |

**Round 2 (labels v3.1), frozen 2026-11-29:** the 18 catalogue models (own, shared A, shared B × three tasks × LightGBM and random forest) and the round-2 image probes (ConvNeXt and ResNet-18 field and field+target, `v1` brightness and `allsub` brightness).

**Not scored:** all ablation tiers (input representations, LayerNorm, area features, buffers 1 and 5), the `v1` and `nosub` CNN probes, the issue-3 patched probes, and the shared-train refits. These stay validation-only.

## Primary comparisons (round 3, decided now)

| ID | Comparison | Question |
|---|---|---|
| C1 | `allsub` ConvNeXt field+target vs the best catalogue model (LightGBM log-loss-optimal), on the shared test clumps; presence and binary class | Do image probes beat the catalogue? |
| C2 | `allsub` ConvNeXt field+target vs the `allsub` brightness control; all three tasks | Do CNN features add anything beyond background-subtracted brightness? |
| C3 | `v1` and `nosub` brightness controls vs LightGBM-optimal and vs `allsub` ConvNeXt, on the shared test clumps; presence. Reported next to the same differences on validation. | **Location-shortcut check:** on validation, the unsubtracted brightness controls were the best presence models. If that advantage came from recognising sky location through the background, it should shrink or vanish in the new sky region. |

Everything else listed is secondary and descriptive. Round 2's test numbers are reported next to round 1's recorded test numbers.

## Statistics

- **Main metric:** log loss for presence and binary class (probabilities clipped at 1e-15); RMSE with predictions clipped to [1, 2] for mean class. Secondary: average precision, ROC AUC, Brier score, MAE. Hard labels use `p > 0.5`.
- **Intervals:** paired cluster bootstrap over `shared_entity_component_id`, 2,000 replicates, 95% percentile intervals; seed 20261201 for the cluster scheme and 20261202 for the iid intervals reported alongside. Catalogue-only clumps take their cluster from the catalogue inputs' component column.
- **Catalogue seeds:** mean over seeds 42, 17 and 103 of each seed's metric, as in the validation aggregation.
- **Cohorts:** primary comparisons use the shared test cohort (clumps eligible for both catalogue and image models, same rule as validation). Each model is also scored on its own full test cohort.

## Rules

1. This plan is committed before any test file is read. The scoring scripts refuse test mode unless the committed plan's hash is supplied and the output folder is new.
2. Every model is scored exactly once. Nothing in the list, the models or the settings changes after scoring.
3. A bug found after scoring is fixed in a new, labelled run and reported as such; the original result stays.
4. All listed results are reported, including unfavourable ones.
5. Before scoring, the scripts must reproduce the frozen validation predictions exactly (dry run on validation).

## Revision history

- 2026-11-30: first version (this author), draft for the user's approval.
- 2026-12-01: bootstrap seeds made explicit per scheme, and the cluster source for catalogue-only clumps stated, after the user's independent audit (this author). Still a draft.
- 2026-12-01: approved by the user; status updated (this author). No other change.
