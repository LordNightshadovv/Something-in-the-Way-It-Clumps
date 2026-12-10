# Results overview (all trained models)

```text
Authoring agent/tool: Claude Sonnet subagent (Claude Code), supervised by the Claude Code primary assistant
Model / reasoning effort: subagent claude-sonnet-5-5 as stated in its own environment (not otherwise verified); effort requested xhigh, not verified. Primary assistant claude-opus-5-5, effort not verified.
Date: 2026-12-09
Source chat/session: unknown (session ID not available to the subagent)
Contributors and roles: Claude Sonnet subagent wrote build_overview.py, ran it and checked the rendered pages. The Claude Code primary assistant specified the task and constraints, and supervises. No other contributors.
Independence: compiled from existing outputs by an agent working to the primary assistant's specification. Not an independent check and not a new analysis; no model was run or re-scored.
Attribution evidence: current chat (task brief) and the write record of the files in this folder.
Revision history: 2026-12-09, Claude Sonnet subagent, first version (original author retained). 2026-12-09, Claude Code primary assistant (claude-opus-5-5, effort not verified): independently re-read 207 of 217 CSV values from their source files (0 mismatches); added a page-1 footnote that round-1 trees use the frozen macro-F1 week-9 settings. 2026-12-09, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by Claude Code primary assistant (claude-opus-5-5): added the presence/binary ablation (new pages 5 and 6, 78 new CSV rows, 102 new cross-checks; the earlier tables moved to pages 7 onward; the 217 earlier CSV rows are unchanged). 2026-12-10, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by Claude Code primary assistant (claude-opus-5-5): descriptive image names, split badges, test-first page order (page references are now by page title; the C3 validation-side rows moved to their own validation table page, so the PDF has 16 pages). No number and no row of results_overview.csv changed.
```

This folder is a one-glance summary of every model result in `Models/`, drawn only from saved metric and summary files. Nothing is computed from predictions. Re-run it with:

```bash
python3 -B Models/results_overview/build_overview.py --date 2026-12-09
```

Python 3.9, numpy, pandas and matplotlib only. The script reads only the files named in its `SRC` table (it refuses test prediction, partition and array paths by pattern), asserts that each file and each expected row exists, writes `results_overview.csv` first, reads that CSV back, and draws every figure and table from the read-back data. No result value is typed into the script.

## Files

| File | What it is |
|---|---|
| `results_overview.pdf` | 16 pages in two parts. Part 1: test results (2 chart pages, then 5 table pages). Part 2: validation-only results (4 chart pages, then 5 table pages) |
| `results_overview.png` | Cover: byte-identical copy of `test_headline_model_scores.png` (PDF page 1) |
| `test_headline_model_scores.png` | Chart page "Test: Headline test results": three tasks, round 1 and rounds 2+3 test, all models against the constant |
| `test_paired_model_comparisons.png` | Chart page "Test: Key paired comparisons": C1, C2 and C3 forest plots (the C3 panel also shows the validation dry run, hollow) |
| `test_table_headline_scores_1.png` to `_4.png` | Test table, 4 pages: every row behind the headline chart (samples A and B), then ROC AUC and average precision |
| `test_table_paired_comparisons.png` | Test table, 1 page: the C1, C2 and C3 test differences |
| `validation_week11_finetune_fusion.png` | Chart page "Validation: Week 11 ConvNeXt last-block fine-tuning and image + catalogue fusion" |
| `validation_ablation_mean_class.png` | Chart page "Validation: Catalogue feature ablation, mean class" |
| `validation_ablation_presence_binary.png` | Chart page "Validation: Catalogue feature ablation, presence and binary class" |
| `validation_ablation_groups_70um.png` | Chart page "Validation: Catalogue feature ablation, group-only sets and 70 µm controls" |
| `validation_table_week11.png` | Validation table, 1 page: every Week 11 row |
| `validation_table_ablations_1.png` to `_3.png` | Validation table, 3 pages: every row of the three ablation charts (mean class, presence and binary class, group-only and 70 µm) |
| `validation_table_c3_dry_run.png` | Validation table, 1 page: the validation (dry run) side of C3 |
| `results_overview.csv` | One row per plotted or tabulated number (295 rows) |
| `cross_check_report.txt` | 273 cross-checks against other copies of the same numbers (1 mismatch, below) |
| `build_overview.py` | The only code. It deletes stale `page*.png` and stale `test_*.png` / `validation_*.png` files it no longer writes (nothing else) |

Every image is one page of the PDF at 200 dpi and carries its PDF page number in the footer ("page N of 16"). Numbered suffixes appear only where one table spans several pages.

CSV columns: `section, evaluation_set, split, task, metric, model, sample, value, ci_lo, ci_hi, source_file, source_key, note`, then three extra columns: `n_rows` (clumps behind the value), `cohort` (which clump set the value was scored on) and `role` (`model`, `constant`, `paired`, `verdict`). `source_file` is repo-relative; `source_key` names the column, row or JSON path used.

## Pages (PDF order)

Every page has a split badge in the top right (a rounded box: **TEST** on light grey; **VALIDATION ONLY** on white with a dark border and a short second line, for example "post-test; optimistic"), a line at the top left ("Part 1: test results" or "Part 2: validation-only results (post-test work)") and a title that starts with "Test:" or "Validation:". Badge colours are neutral on purpose (no status colours). Pages refer to each other by title, never by page number, so references stay correct if pages move.

**Part 1: test results**

1. `test_headline_model_scores.png`. **Test: Headline test results.** Top row: round 1 test, cell D buffer 0, labels v3.1 (n = 2,464 presence; 649 binary and mean class). Bottom row: rounds 2+3 test, shared clumps, sample B, scored once on 1 Dec (n = 2,473 presence; 648 binary class). Columns are presence log loss, binary-class log loss and mean-class RMSE. Dot = value, bar = 95% cluster-bootstrap interval, dashed line = constant (base-rate) prediction. Lower is better. Sample A is in the tables.
2. `test_paired_model_comparisons.png`. **Test: Key paired comparisons.** C1 (ConvNeXt vs best catalogue model), C2 (ConvNeXt vs brightness control) and C3 (location-shortcut check: brightness-only controls vs LightGBM and ConvNeXt, validation vs test) as a forest plot with a zero line. Negative favours the first model. The C3 validation side (hollow markers) is from the validation dry run of the same scoring pipeline; the TEST badge of this page says so.
3. to 6. `test_table_headline_scores_1.png` to `_4.png`. **Test: Table of headline model scores.** Every row behind the chart "Test: Headline test results" (model, sample, cohort, n, value, interval), plus ROC AUC and average precision where the metric files carry them.
7. `test_table_paired_comparisons.png`. **Test: Table of paired comparisons.** The test rows behind the paired-comparison chart.

**Part 2: validation-only results (post-test work)**

8. `validation_week11_finetune_fusion.png`. **Validation: Week 11 ConvNeXt last-block fine-tuning and image + catalogue fusion.** Last-block fine-tuning, attempt 1 (6 Dec, head-objective bug) against attempt 2 (7 Dec, corrected); fusion of image and catalogue inputs (linear head and MLP mean of seeds, image-only against image + catalogue) with the LightGBM reference. The constant baseline (0.556) is off the plotted scale and is annotated.
9. `validation_ablation_mean_class.png`. **Validation: Catalogue feature ablation, mean class (9 Dec).** Change in RMSE when each feature group G1 to G4 is removed, both models, 0.5 degree sky-block 95% intervals, zero line, the pre-registered verdict per group, and the RMSE levels. The presence and binary-class ablation is on the next two chart pages.
10. `validation_ablation_presence_binary.png`. **Validation: Catalogue feature ablation, presence and binary class (9 Dec, plan revision 4).** Validation split, sample B, cell D buffer 0, labels v3.2, round-3 models at fixed settings; presence 1,809 validation clumps in 49 sky blocks, binary class 436 clumps in 44 sky blocks. Left: presence leave-one-group-out, change in log loss (positive = worse without the group) with the 0.5 degree sky-block 95% interval for LightGBM, linear (L2) and random forest, and the pre-registered verdict per group from `verdict_presence.csv` (displayed as `important` or `not detected`; the file's `not_important` is shown as `not detected`, as on the mean-class ablation page). Right: the same for binary class, labelled descriptive only, no verdict. LightGBM and linear are the two decision models of the presence rule (filled markers); the random forest is hollow (descriptive only). Footer: the decision rule, the full-model log loss and constant levels, and the reproduction gate result (|difference| per task and model, all six passed).
11. `validation_ablation_groups_70um.png`. **Validation: Catalogue feature ablation, group-only sets and 70 µm controls (9 Dec).** Change in log loss against the full 14-feature model (positive = worse than the full model) with the sky-block 95% interval, for the four group-only sets (`only_group_*`) and the two 70 micron controls (`det70_only`, `full_minus_G3_plus_det70`), both tasks, three models, zero line. All descriptive only; no verdict.
12. `validation_table_week11.png`. **Validation: Table of Week 11 fine-tuning and fusion.**
13. to 15. `validation_table_ablations_1.png` to `_3.png`. **Validation: Table of catalogue ablation results.** Rows behind the three ablation charts (mean class, presence and binary class, group-only sets and 70 µm controls), including levels and reproduction gates.
16. `validation_table_c3_dry_run.png`. **Validation: Table of C3 validation-side comparisons (dry run).** The eight validation-split rows of the dry run of the 1 Dec scoring that are drawn hollow in the C3 panel of the chart "Test: Key paired comparisons". These rows are validation, not test, and (unlike the Week 11 and ablation pages) are not post-test work; the badge says "validation dry run; optimistic".

## Sources

Round 1 (test, cell D buffer 0): `Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/metrics.json`, `Runs/2026-11-21_cell_D_neural/metrics.csv`, `Runs/2026-11-21_handwritten_nn/outputs/heldout_scores.csv`, `Runs/2026-11-26_tabpfn_v2/outputs/{metrics.csv,comparison_wide.csv,bootstrap/metric_ci.csv}`.

Rounds 2+3 (test, 1 Dec): `Runs/2026-11-30_test_scoring_v1/outputs/test_run/s5_metrics/{metrics_by_model.csv,paired_differences.csv,bootstrap_summary.json}`. Validation side of C3: `Runs/2026-11-30_test_scoring_v1/outputs/dryrun_validation/05_metrics_bootstrap/{metrics_by_model.csv,paired_differences.csv}`.

Week 11 (validation): `Runs/2026-12-06_last_block_colab/outputs/20261206T100444685357Z/` (attempt 1) and `.../20261207T084448262765Z/` (attempt 2), each `{validation_scores.csv,paired_validation_log_loss.csv,settings.json}`; `Runs/2026-12-06_fusion_colab/outputs/20261206T122359350024Z/{validation_scores.csv,mlp_mean_seed_scores.csv,paired_cluster_bootstrap.csv,settings.json}`.

Ablation (validation): `Runs/2026-12-09_catalogue_ablation_mean_class_colab/outputs/colab_run_2026-12-09/unzipped/{verdict_mean_class.csv,reproduction_gate.csv,constant_baseline.csv,paired_differences.csv,aggregated_metrics.csv}`.

Ablation, presence and binary class (validation): `Runs/2026-12-09_catalogue_ablation_colab/outputs/colab_run_2026-12-09/unzipped/{verdict_presence.csv,paired_differences.csv,reproduction_gate.csv,aggregated_metrics.csv,constant_baseline.csv,run_record.json,plan.json}`; `Runs/2026-12-09_catalogue_ablation_colab/PLAN.md` is read only for its SHA-256 (it equals `plan_md_sha256` in `run_record.json`). Plotted values are the `scheme == block`, `metric == log_loss`, `aggregation == mean3` rows of `paired_differences.csv`; verdicts are from `verdict_presence.csv`.

Read only for cross-checks, never for plotted values: `Reviews/2026-12-01_claude_round2_round3_test_results.md` (its C1/C2/C3 tables and the constants in its section 2), `Runs/2026-11-21_handwritten_nn/RESULTS.md`, `Policies/round2_round3_test_plan_v1.json`.

## Caveats

- **Different evaluation sets are never on one axis.** Round 1 (cell D) and rounds 2+3 (shared clumps, sample B) are different clumps with different base rates; compare models within a row, not across rows. Round 3 uses labels v3.2, round 1 and round 2 use v3.1.
- **Validation is optimistic.** Every page in Part 2, and the hollow C3 markers on the paired-comparison chart in Part 1, are validation-only: settings were chosen on those clumps, so they cannot be read as test performance. Week 11 and the 9 Dec ablations are also post-test work; the C3 validation side is from the dry run of the 1 Dec scoring.
- **Mean class on rounds 2+3 mixes two cohorts.** Catalogue regressors are the round-2 models on the shared cohort (n = 648 for B); image models and the constant are on their own image cohort (n = 833). The metrics file has no constant for the 648 cohort. Both n values are on the page and in the CSV notes.
- **Round 1 tree log loss** is not in the trees' `metrics.json`; it is taken from the neural run's `metrics.csv`, which re-scored the same frozen tree predictions (the TabPFN bootstrap `checks.json` records a maximum absolute difference of 0.0). Round 1 AUC and AP for the trees come from `comparison_wide.csv`.
- **Round 1 neural net and TabPFN are 3-seed means.** The round 1 "linear" model is an unregularised logistic regression (C = 1e6) and appears under the family "Linear (logistic / L2)" for colour consistency; in rounds 2+3 the same family is the L2 model.
- **Week 11 constant baseline** is not in the Week 11 sources; it is taken from the validation dry run (sample B, presence, n = 1,809, asserted equal to the Week 11 `n_validation`).
- **Presence/binary ablation (the two charts "Validation: Catalogue feature ablation, presence and binary class" and "... group-only sets and 70 µm controls").** Only the presence leave-one-group-out result for the two decision models (LightGBM, linear) carries a pre-registered verdict (one group, G1 SED / bulk, is important; the other three are not detected). The random forest, binary class, group-only sets and 70 micron controls are descriptive only. The intervals cover the finite validation sample (49 and 44 sky blocks) and not the variability of the training set. The run was on Colab with scikit-learn 1.6.1 (round 3: 1.3.0), so the linear and forest gates are not in a matched environment (tolerances 5e-4 and 3e-3; observed differences 5.9e-05 and 7.6e-05 for presence). The full-set presence linear model selected C = 31.6 against 10 in round 3 despite the pinned inner folds (the gate still passed, 5.9e-05 against 5e-4); this is recorded in the gate rows' notes.
- **Colour.** There are nine families and the fixed palette is used in order; the fusion arms reuse violet with a square marker, and the brightness control is grey with a diamond.

## Cross-check results

273 checks were run (see `cross_check_report.txt`): 171 for the headline, paired, Week 11 and mean-class ablation pages and 102 for the presence/binary ablation. All C1/C2/C3 table values in the 1 Dec review and the constants in its section 2 (0.588 presence, 0.682 binary class) agree with the source files. The 102 new checks (all pass) compare `verdict_presence.csv` with `paired_differences.csv` (block and component intervals), `aggregated_metrics.csv` log-loss differences with the paired deltas, the pre-registered rule re-applied to the intervals with the file's verdict and with `run_record.json`, the gate with `run_record.json`, the constants and cluster counts with the 1 Dec validation dry run, the clump counts with `plan.json`, and the SHA-256 of `PLAN.md` and `plan.json` with `run_record.json`.

One mismatch: `Runs/2026-11-21_handwritten_nn/RESULTS.md` gives the neural-net presence test average precision as "0.564 to 0.573"; the seed values in the metric file span 0.5642 to 0.5725 (0.572 when rounded). This is a rounding difference in the prose; the plotted number is the metric file's.

One informational difference, not a mismatch in this folder: the Week 11 frozen image head scores 0.482843 on the 1,809 validation clumps, against 0.482145 for the dry-run ConvNeXt allsub model on the same clumps (difference 0.0007). The sources do not explain it. The Week 11 LightGBM reference matches the dry run exactly.

`Models/ROUNDS.md` section 5b still lists the mean-class ablation as deferred although its outputs now exist in `Runs/2026-12-09_catalogue_ablation_mean_class_colab/`.

The index in `Reviews/AUTHORSHIP.md` has not been updated for this folder; that entry is left for the primary assistant.
