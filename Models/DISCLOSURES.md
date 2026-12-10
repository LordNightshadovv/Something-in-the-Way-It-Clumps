# Disclosures for the paper appendix

Author: Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified; session ID unknown), at the user's request, 2026-12-10.
Contributors: the user set the scope (everything that could raise a reader's eyebrow about leakage, post hoc choices, or settings that differ between experiments). Facts are compiled from the files cited in each item; no new analysis was run for this file.
Independence: not independent. This assistant supervised the ablation notebooks and several earlier runs described here.
Evidence level: file contents and in-file dates as cited. Where a source says "unverified", so does this file.
Revision history: 2026-12-10, first version (this author). 2026-12-10 (later), Claude Code primary assistant (claude-opus-5-5; reasoning effort not verified; session ID unknown), in a different session, at the user's request: added E9 (why the neural heads lose to the linear heads) and updated the E row of the summary table; evidence is the class-task fusion run of 10 Dec and its code audit in that session. Other text unchanged.

## How to use this file

The body of the paper reports the latest bug-free pipeline: the round-3 models, the 1 December test results, the image-catalogue fusion and the catalogue feature ablations. It does not go into tuning details or the history of earlier rounds. This file lists everything a careful reader could object to, so that it can go into an appendix. Each item says **what happened**, **why**, **what risk it raises** (leakage, post hoc, or a discontinuity between experiments) and **where the evidence is**.

The full provenance record for rounds 1–3 is [`ROUNDS.md`](ROUNDS.md). Items A1–A5 summarise it; cite `ROUNDS.md` for detail.

Risk labels:
- **Leakage**: information from data a model should not see reached its training or selection.
- **Post hoc**: a choice was made after seeing a result it could favour.
- **Discontinuity**: two experiments that the paper compares differ in a setting, cohort or definition.
- **Reuse**: a data partition was used more than once for selection or scoring.

## Summary table

| # | Item | Risk | Severity for the paper's claims |
|---|---|---|---|
| A1 | Three model rounds, and why | Post hoc (perceived) | Low: each round fixes a documented problem; see A2 |
| A2 | Rounds 2 and 3 were designed after round-1 test results existed | Post hoc, reuse | Medium: disclose; no setting chosen on test |
| A3 | The test partition has been scored several times | Reuse | Medium: later test numbers are not untouched confirmatory results |
| A4 | Test-region statistics reached some design inputs | Leakage (indirect) | Low–medium: unlabelled statistics only |
| A5 | Round-2 README wording changed from "post hoc" to "re-run" | Post hoc (perceived) | Low: no result changed |
| B1 | Validation reused for selection in every round | Reuse | Medium: all validation scores are optimistic |
| B2 | Tree settings come from the week-9 validation sweep | Reuse | Low |
| B3 | Linear model re-selects C per feature set (train-only CV) | Discontinuity | Low: intended; validation never chooses C |
| B4 | Neural heads select their epoch on validation | Reuse | Medium for Week 11 validation numbers |
| C1–C8 | Differences in labels, cohorts, metrics and intervals between experiments | Discontinuity | Low–medium: state them where numbers are compared |
| D1–D6 | Ablation-specific choices and events | Post hoc, reuse | Low–medium |
| E1–E9 | Fine-tuning and fusion (E9: neural heads lose to linear heads; settings, not a bug) | Bug, reuse, discontinuity | Medium for fine-tuning attempt 1 (superseded); low otherwise |
| F1–F3 | Bugs found after freezing | Post hoc | Low: frozen versions reported; fixes labelled |
| G1–G3 | Environment and reproducibility | Discontinuity | Low |
| H1 | Code written and reviewed by AI agents | Transparency | Disclose |

## A. The three rounds and the test partition

**A1. Why there are three rounds.** Round 1 (21 Nov) was the first benchmark on cell D. Round 2 (27 Nov) refits the same models, with every setting fixed, on the clumps that also have a usable image, so that catalogue and image models are compared on the same objects. Round 3 (28–29 Nov) adopts presence labels v3.2 and fixes bugs and unfair comparisons found by an independent code audit (SPIRE background as a location shortcut, a macro-F1-versus-log-loss selection mismatch, a truncated penalty grid, unclipped ridge predictions, non-deterministic CUDA LightGBM, a `>= 0.5` tie rule, missingness erased by imputation). The progression is a debugging line: each step answers a documented problem, and the reasons are dated before the runs. *Evidence:* `ROUNDS.md` §1–2; `Policies/image_cutout_policy_v1.md` (25 Nov); `Reviews/2026-11-28_antigravity_ml_and_pipeline_code_audit.md`.

**A2. "Not post hoc" holds only in a narrow sense.** No model setting in any round was chosen using test data, and round 2 changed no setting at all. But rounds 2 and 3 were designed after round 1 had been test-scored, by people and agents who knew those scores. The audit that triggered round 3 quotes test-region numbers (a held-out SPIRE shift of −1.39σ, a test log loss of 0.8141, test base rates). We claim no test-based selection; we do not claim the designs were blind to the test partition. *Evidence:* `ROUNDS.md` §3.

**A3. Repeated use of the test partition.** The same test region (l = 47–60°) was scored for round 1 (four model families, 21 and 26 Nov) and once for rounds 2 and 3 (1 Dec, under a pre-approved plan with hash-verified freezes and score-once locks). Any later test scoring (the ablation and fusion test notebooks of 10 Dec, see D6 and E7) is a post-test evaluation by analysts who know the earlier test results; it is exploratory, not an untouched confirmatory test. *Evidence:* `ROUNDS.md` §5, §5b; `Reviews/2026-12-01_claude_round2_round3_test_results.md`.

**A4. Indirect test-region information in design inputs.** The image-cutout policy's evidence table includes test-region pixel statistics (no labels); the image dataset build extracted and checked test images; the round-2 re-run printed manifest totals that include test parents. No labels were used. *Evidence:* `ROUNDS.md` §3, evidence-against items 3–4.

**A5. Round-2 self-description.** The round-2 README was first generated with the label "post hoc" and edited on 28 Nov, at the user's request, to "a re-run, not a post-hoc analysis". No result changed; the original wording survives in `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/07_make_readme.py`. Report this rather than let a reader find it. *Evidence:* `ROUNDS.md` §3.

**A6. Round-1 freeze evidence varies by model family.** Trees: verified hash freeze before test, exact test time unverified. TabPFN: frozen and scored within minutes; its author had read a file with earlier test numbers before selecting. Hand-written network: partly verified. Round-1 neural network: test-scored with no prior lock; a hash lock was added retroactively on 28 Nov, and its author is not recorded. *Evidence:* `ROUNDS.md` §2 (round 1), §6.

**A7. Round 2 stays on labels v3.1; round 3 uses v3.2.** For presence the round 2 → 3 step changes labels and code fixes together, so their effects are not separated. For binary and mean class the labels are identical, so the step isolates the fixes. *Evidence:* `ROUNDS.md` §1.

## B. Validation reuse and hyperparameter choices

**B1. Validation is reused for selection.** Round-1 model choice, round-2 exploratory penalties, round-3 log-loss-optimal settings and image-probe penalties, and the neural checkpoints in Week 11 were all chosen on validation clumps. Every validation score in this project is therefore optimistic; test scores (1 Dec) are the reference. *Evidence:* `ROUNDS.md` §3 item 6.

**B2. Tree settings.** LightGBM `shallow` (learning rate 0.03, 100 trees, 7 leaves, at least 50 clumps per leaf) and random forest `leaf15` (100 trees, at least 15 clumps per leaf) are the "log-loss-optimal" settings: the best mean validation log loss in the saved week-9 sweep (5 LightGBM and 3 forest settings, round 1's cell D validation clumps). Week 9 originally chose by macro-F1, which for presence picked the `original` settings (LightGBM log loss 0.26 worse); round 3 adds the log-loss-optimal comparators. The ablations and fusion reuse these settings unchanged. *Evidence:* `Runs/2026-11-28_tabular_fair_comparison_v1/scripts/tfc_models.py` (`LGBM_GRID`, `RF_GRID_FROZEN`, `COMPARATOR_SETTINGS`); `.../outputs/PLAN.md`.

**B3. The linear model re-selects C for every fit, using the training data only.** C is the inverse strength of the L2 penalty of the logistic regression (grid 1e-3 to 1e2, 11 values). Round 3 and the ablation choose it by 5-fold `GroupKFold` cross-validation within the train clumps, grouped by `component`; validation never chooses C. In the ablation each feature set therefore gets its own C (presence: full set 31.6, without G1 1, without G3 10). This is intended: a C suited to 14 features can be wrong for 2, so the ablation's linear contrast measures the loss of information when the model may readjust its regularisation, not a mismatched penalty. The tree models, by contrast, keep identical settings for every feature set. Earlier ablation text said "all hyperparameters fixed", which is accurate only for the trees; the Codex audit flagged this and the reports now say so (correction notes in each run's `outputs/colab_run_2026-12-09/`). *Evidence:* `Runs/2026-12-09_catalogue_ablation_colab/PLAN.md`; `.../outputs/colab_run_2026-12-09/unzipped/linear_selected_C.csv`; `Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md` finding 2.

**B4. Neural heads select their epoch on validation.** The Week 11 fine-tuning arms keep their best validation epoch (patience 2, at most 5 epochs). The 16-unit fusion networks use early stopping on validation (patience 6, at most 50 epochs). The linear fusion heads do not: their penalty is fixed in advance at the image head's round-3 value (λ = 1 for presence; 3.16 and 31.6 for binary and mean class), which round 3 had itself selected on validation. *Evidence:* `Runs/2026-12-06_last_block_colab/outputs/20261207T084448262765Z/settings.json`; `Runs/2026-12-06_fusion_colab/outputs/20261206T122359350024Z/settings.json`; `Runs/2026-12-10_fusion_class_colab/README.md`.

## C. Differences between experiments (discontinuities)

**C1. Cohorts.** Round 1 uses all cell D clumps; rounds 2–3, the ablations and fusion use the shared catalogue-image clumps (samples A and B; sample B is primary). Counts differ by task: presence 10,302 train / 1,809 validation / 2,473 test; class tasks 2,199 / 436 / 648 (sample B). On the 1 Dec test, mean-class catalogue models are scored on 648 shared clumps while image models and the constant use their own 833-clump image cohort. *Evidence:* `Reviews/2026-12-10_codex_catalogue_ablation_test_runner_review.md`; `Models/results_overview/README.md`.

**C2. Mean class has no round-3 catalogue model.** The round-3 catalogue harness ran presence and binary class only. Round 2's LightGBM and forest regressors (labels v3.1, identical to v3.2 for mean class) stand in, and none of round 3's catalogue changes would have changed them. Fitting round-3 mean-class catalogue models after 1 Dec would be post hoc; none were fitted. *Evidence:* `ROUNDS.md` §2.

**C3. Round-2 presence LightGBM was trained on non-deterministic CUDA.** Identical runs differed by up to 0.12 in a predicted probability; the saved files are one draw of that spread. Round 3 runs LightGBM on CPU with deterministic settings. The mean-class ablation reproduces the round-2 regressors within a tolerance that allows for this (3e-3 RMSE). *Evidence:* `Models/README.md` (known gaps); `Runs/2026-12-09_catalogue_ablation_mean_class_colab/PLAN.md`.

**C4. Interval schemes differ.** The 1 Dec test and Week 11 fusion intervals resample shared-entity clusters (`component` / `cluster_id`); the ablations resample 0.5° sky blocks (primary) with components as a secondary scheme. Most components hold one validation clump, so component intervals behave almost like clump-level intervals and are narrower than sky-block intervals. State the scheme next to every interval; the fusion audit recomputed the presence fusion contrast with sky blocks and it still excludes zero. *Evidence:* `Reviews/2026-12-10_codex_image_catalogue_fusion_audit.md` finding 1.

**C5. Mean-class RMSE definition.** The November image-catalogue combinations scored raw ridge predictions; later runs clip predictions to [1, 2]. For one sample-B combination the RMSE moves from 0.4182 to 0.4160. Compare only consistently scored numbers. *Evidence:* fusion audit, "Earlier image–catalogue fusions".

**C6. Binary log loss has three numerical definitions in the fusion code** (training BCE on logits, scikit-learn log loss on float probabilities, and a clipped per-row loss in the bootstrap). It did not materially change any archived result. *Evidence:* fusion audit finding 4.

**C7. Round-1 trees use the week-9 macro-F1 settings.** Their presence LightGBM log loss (0.81) is worse than the constant; rounds 2+3 use the log-loss-optimal settings (B2). *Evidence:* `Models/results_overview/` headline test page footnote.

**C8. Base rates differ by region.** The test region has more YSO-positive clumps (presence about 26.7 % against about 21 % in training), and the class mix shifts. Validation advantages can therefore fail to transfer; the 1 Dec location-shortcut check shows one such reversal. *Evidence:* `Reviews/2026-12-01_claude_round2_round3_test_results.md` §2, §3 (C3).

## D. Catalogue feature ablations (9 December)

**D1. Designed after the 1 Dec test results.** Pre-registered on validation (plan written before any fit), but by analysts who had seen the test results. Validation only. *Evidence:* both `PLAN.md` files; `ROUNDS.md` §5b.

**D2. Some ablation results were seen before the Colab run.** A local check on the Mac (without LightGBM) produced the linear and random-forest presence ablation results before plan revision 3 and before the Colab run; the implementing agent reported its leave-one-group-out numbers to the supervisor. LightGBM results had not been computed. Revision 3's changes were not motivated by those results (see the revision text). For the mean-class ablation no local real-data run was made. *Evidence:* `Runs/2026-12-09_catalogue_ablation_colab/PLAN.md` revision history (3).

**D3. Plan revisions after real-data fits, all before any Colab ablation result.**
- Revision 2: the first real fit (full-set linear, presence) differed from round 3 by 1.5e-5 because of the BLAS thread count; the linear matched-environment tolerance became 1e-4 and BLAS was pinned to 2 threads.
- Revision 3: a random-forest gate failure became a warning instead of a stop (the forest is descriptive only); LightGBM pinned to 4.6.0; extra integrity checks.
- Revision 4: the first Colab run stopped at the gate (binary-class linear 0.563914 against 0.562823) because Colab's `GroupKFold` split the train clumps differently and inner CV chose C = 0.0316 instead of 0.1. The fix ships round 3's fold split in the inputs. Tolerances unchanged.
- Revision 5 (10 Dec, after both Colab runs; revision 2 of the mean-class plan): the Codex audit fixes (wording, output isolation, smoke-run labelling, seed check, undefined intervals, permutation seeds, table headers). No scientific setting changed; the saved results were not re-run.

*Evidence:* `Runs/2026-12-09_catalogue_ablation_colab/PLAN.md` revision history and §11.

**D4. Reproduction in a newer environment.** Colab used scikit-learn 1.6.1 against round 3's 1.3.0. With the pinned folds, the presence full-set linear model still chose C = 31.6 against round 3's 10; its log loss matched within 6e-5 (tolerance 5e-4) but individual clump probabilities differ by up to 0.057. LightGBM reproduced to about 1e-11 and refits were bit-identical. *Evidence:* `Runs/2026-12-09_catalogue_ablation_colab/outputs/colab_run_2026-12-09/unzipped/reproduction_gate.csv`; Codex audit finding 2.

**D5. Only presence carries a verdict.** The plan names presence primary and binary class descriptive (binary class has 436 validation clumps in 44 sky blocks against 1,809 in 49). The random forest, single-feature drops, group-only sets, 70 µm controls and permutation importance are descriptive only. Mean class has its own pre-registered verdict (LightGBM and forest). Single-feature conclusions (for example that surface density carries most of G1's value) are descriptive and post hoc in emphasis. *Evidence:* `PLAN.md` §1 and line 70.

**D6. Ablation on the test partition (prepared 10 Dec).** A Codex-built notebook refits the 500 ablation models on the same training data and scores them on test. It would be the fourth use of that partition and is labelled exploratory post-test. *Evidence:* `Runs/2026-12-10_catalogue_ablation_test_colab/README.md`; `Reviews/2026-12-10_codex_catalogue_ablation_test_runner_review.md`.

## E. Week 11 fine-tuning and fusion

**E1. Designed after the 1 Dec test results**, on train and validation only. *Evidence:* `ROUNDS.md` §5b.

**E2. Fine-tuning attempt 1 had an objective bug.** It omitted the saved head's L2 penalty and applied AdamW decay to the head and intercept, so even the head-only control changed objective. It was corrected and rerun on 7 Dec (attempt 2); attempt 1 is superseded and reported only as such. *Evidence:* `Reviews/2026-12-07_codex_week11_fine_tuning_and_fusion_review.md`.

**E3. The fusion run used the frozen embedding, not a fine-tuned one.** The presence fusion (6 Dec) predates the corrected fine-tuning run; it builds on the frozen ConvNeXt-Tiny embedding (SHA-256 `639e03fe…6296`), which the head bug did not affect. *Evidence:* `Runs/2026-12-06_fusion_colab/outputs/20261206T122359350024Z/settings.json`.

**E4. Equal MLP seeds do not give equal starting weights across arms.** Adding the 14 catalogue inputs changes the first layer's size and initialisation, so a single-seed fusion-versus-image difference mixes the effect of the inputs with initialisation noise. Report seed means and the linear heads as the primary contrast. *Evidence:* fusion audit finding 3.

**E5. Fusion results in brief, for context.** The linear presence head improves slightly with catalogue features (−0.0011 log loss, sky-block interval excluding zero); binary and mean class do not change detectably; the 16-unit networks are worse with fusion on average in every task, and every mean-class network is worse than the training-mean predictor. *Evidence:* fusion audit, "Matched validation results".

**E6. Class-task fusion deviates from the presence template in one respect:** the mean-class network trains on a training-mean-centred target (a train-only statistic, added back at prediction). *Evidence:* `Runs/2026-12-10_fusion_class_colab/README.md`, "Deviations".

**E7. Fusion on the test partition (prepared 10 Dec).** Inference only: no fitting, selection or tuning; it first reproduces every saved validation prediction. It is a post-test evaluation on the partition scored on 1 Dec. *Evidence:* `Runs/2026-12-10_fusion_test_colab/README.md`; `Reviews/2026-12-10_codex_fusion_test_notebook_verification.md`.

**E8. Small unexplained gap.** The Week 11 frozen image head scores 0.482843 validation log loss on 1,809 clumps; the 1 Dec dry run's ConvNeXt `allsub` probe scores 0.482145 on the same clumps. The sources do not explain the 0.0007 difference. *Evidence:* `Models/results_overview/cross_check_report.txt`.

**E9. Why the neural heads lose to the linear heads, and why better settings are unlikely to reverse it.** Risk: discontinuity (the two head types are not equally regularised). Severity: low for the paper's claims, which rest on the linear heads, but a reader will ask.

*What happened.* In every fusion run the 16-unit ReLU networks score worse on validation than the linear heads with the same inputs. Presence: networks 0.493–0.513 log loss against 0.4829 for the image linear head (10,302 training clumps). Binary class: 0.571–0.607 against 0.5433 (every network-minus-linear cluster-bootstrap interval above zero). Mean class: RMSE 0.461–0.475 against 0.4137, and worse than the training-mean constant (0.4518); raw network predictions range from about −0.2 to 2.8, and 53–107 of 436 per network are clipped to [1, 2]. This holds although each network's checkpoint was chosen at its best validation epoch, which favours the networks.

*Not a code fault.* A code audit of the class-task notebook (10 Dec) checked the usual causes: validation rows entering training, labels misaligned with inputs after shuffling, different or misordered inputs from the linear heads (the image-only linear head reproduces the saved image head, so rows and columns line up), output/label shape broadcasting in the loss, a wrong or mutated checkpoint (for all 12 networks the reported score equals the logged validation loss at the selected epoch), and the mean-class target centring (train-only mean, added back at prediction). None was present. The networks have no dropout or batch normalisation, so training/evaluation mode cannot matter.

*Argument that the settings make the networks worse.*
1. A 16-unit ReLU network kept small by regularisation can approximate a linear model, so the architecture alone should not lose by 0.03–0.06 log loss.
2. The regularisation is badly mismatched. The linear heads only work with strong L2 penalties chosen on validation (λ = 1 presence, 3.16 binary, 31.6 mean class, on mean loss + λ/2‖w‖²). The networks use Adam weight decay 1e-4 (equivalent penalty about 1e-4/2‖w‖²): 10,000 times weaker for presence, about 32,000 times for binary class and 316,000 times for mean class. Early stopping is effectively their only regularisation, for about 123,000 weights.
3. The step size is large for 7,680 standardised inputs. Adam at learning rate 1e-3 moves every input weight of every hidden unit at once, so a single epoch (about 9 steps for 2,199 clumps) already shifts predictions far. Every class-task network is worse than its linear head from epoch 1; mean-class networks are worse than the constant after one epoch (RMSE 0.508 against 0.452), while training mean squared error keeps falling to 0.06–0.17 against about 0.21 on validation. Best epochs are 1–2 (binary) and 4–10 (mean class).
4. The same pattern with five times more training clumps (presence) points to the settings rather than only to sample size.

*Argument that even well-chosen settings are unlikely to beat the linear head clearly.*
1. The image signal is weak and spread thin: the validation-selected penalties are strong, so only a small, smooth part of the 7,680 frozen ImageNet features is predictive. Estimating interactions on top of that needs far more than 2,199 (or 10,302) clumps.
2. Catalogue interactions look limited: LightGBM, which models interactions, scores below the image linear head in all three tasks (presence 0.4890 vs 0.4829; binary 0.5615 vs 0.5433; mean-class RMSE 0.4186 vs 0.4137), and the catalogue ablations find only one important group (G1: mass, temp, surf_dens).
3. In early fusion the 14 catalogue columns sit among 7,680 image columns under one penalty, so any network has little room to learn image–catalogue interactions from them.
4. Resolution: with 436 validation clumps, network comparisons have intervals about ±0.02–0.04 wide, so a real gain of a few thousandths would not be detectable.
The expected outcome of tuning is therefore a tie with the linear head, not a clear improvement. This is a judgement from the evidence above; no tuned network was run.

*A fair test, if one is ever run* (not planned; it would be a new, labelled, exploratory run): weight decay matched to the linear λ or a much lower learning rate; or late fusion (the image head's score plus the 14 catalogue features in a small model, so interactions need few weights); with tuning by cross-validation on the training clumps grouped by `component`, never on validation.

*Evidence:* `Runs/2026-12-10_fusion_class_colab/README.md` ("Colab run, 10 December 2026: results") and its outputs in `outputs/colab_run_2026-12-10/` (`validation_scores.csv`, `paired_cluster_bootstrap.csv`, `training_history.csv`, `settings.json`, `linear` and `mlp` weights); presence: `Runs/2026-12-06_fusion_colab/outputs/20261206T122359350024Z/`.

## F. Bugs found after freezing

**F1. Issue 3: ResNet-18 standardisation.** Near-zero training standard deviations blow up some validation z-scores. A winsorising patch was chosen after seeing the affected configuration (post hoc). The frozen, unpatched `allsub` ResNet-18 probes were test-scored; the patch is a disclosed sensitivity only (at most 0.004 validation log loss on those probes; ConvNeXt unaffected). *Evidence:* `ROUNDS.md` §5a.

**F2. Ablation code audit (10 Dec).** Seven findings, none affecting the saved results' numbers; see D3 revision 5 and each run's correction note.

**F3. Fusion audit (10 Dec).** Interval grouping (C4), a presence input check that cannot catch a training-row embedding swap (the audit recommends comparing the embedding hash before training, as the class-task notebook already does; both runs record the same embedding hash), initialisation (E4) and loss definitions (C6). The saved weights reproduce every validation prediction. *Evidence:* fusion audit.

## G. Environment and reproducibility

**G1.** Round-3 catalogue models were trained with scikit-learn 1.3.0 / numpy 1.26.3; Colab runs used newer versions. Gates compare each rerun with the saved round-3 or round-2 results, with tolerances set before the runs (D3).

**G2.** LightGBM is run on CPU with `deterministic=True` everywhere after round 2; refits are bit-identical.

**G3.** Every frozen model has a SHA-256 in `Models/registry.csv` or its run's freeze record; the test outputs of 1 Dec are hashed in `Runs/2026-11-30_test_scoring_v1/outputs/test_run/FROZEN_TEST_SHA256.txt`.

## H. Use of AI agents

**H1.** Most code, plans and reviews were written by AI agents (Claude Code with Claude Sonnet subagents, Codex with GPT subagents, Gemini, Antigravity) under the user's direction, with implementation and review usually done by different agents. Who wrote and who reviewed each document is recorded in [`Reviews/AUTHORSHIP.md`](../Reviews/AUTHORSHIP.md) and in each file's authorship block. Journals increasingly ask for this; state it.

## Open items

- The ablation and fusion test notebooks (D6, E7) had not been run when this file was written. When they are, record the date, the plan they followed, and that this was a further use of the test partition.
- E8 is unexplained.
- The planned exploratory follow-up (drop mass and temperature together, keep surface density) would be post hoc by design; label it so.
