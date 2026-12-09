# Results overview (all trained models)

```text
Authoring agent/tool: Claude Sonnet subagent (Claude Code), supervised by the Claude Code primary assistant
Model / reasoning effort: subagent claude-sonnet-5-5 as stated in its own environment (not otherwise verified); effort requested xhigh, not verified. Primary assistant claude-opus-5-5, effort not verified.
Date: 2026-12-09
Source chat/session: unknown (session ID not available to the subagent)
Contributors and roles: Claude Sonnet subagent wrote build_overview.py, ran it and checked the rendered pages. The Claude Code primary assistant specified the task and constraints, and supervises. No other contributors.
Independence: compiled from existing outputs by an agent working to the primary assistant's specification. Not an independent check and not a new analysis; no model was run or re-scored.
Attribution evidence: current chat (task brief) and the write record of the files in this folder.
Revision history: 2026-12-09, Claude Sonnet subagent, first version (original author retained). 2026-12-09, Claude Code primary assistant (claude-opus-5-5, effort not verified): independently re-read 207 of 217 CSV values from their source files (0 mismatches); added a page-1 footnote that round-1 trees use the frozen macro-F1 week-9 settings.
```

This folder is a one-glance summary of every model result in `Models/`, drawn only from saved metric and summary files. Nothing is computed from predictions. Re-run it with:

```bash
python3 -B Models/results_overview/build_overview.py --date 2026-12-09
```

Python 3.9, numpy, pandas and matplotlib only. The script reads only the files named in its `SRC` table (it refuses test prediction, partition and array paths by pattern), asserts that each file and each expected row exists, writes `results_overview.csv` first, reads that CSV back, and draws every figure and table from the read-back data. No result value is typed into the script.

## Files

| File | What it is |
|---|---|
| `results_overview.pdf` | 11 pages: 4 figure pages and 7 table pages |
| `results_overview.png` | Page 1 at 200 dpi |
| `page1.png` to `page11.png` | Each page at 200 dpi |
| `results_overview.csv` | One row per plotted or tabulated number (217 rows) |
| `cross_check_report.txt` | 171 cross-checks against other copies of the same numbers (1 mismatch, below) |
| `build_overview.py` | The only code |

CSV columns: `section, evaluation_set, split, task, metric, model, sample, value, ci_lo, ci_hi, source_file, source_key, note`, then three extra columns: `n_rows` (clumps behind the value), `cohort` (which clump set the value was scored on) and `role` (`model`, `constant`, `paired`, `verdict`). `source_file` is repo-relative; `source_key` names the column, row or JSON path used.

## Pages

1. **Headline test results.** Top row: round 1 test, cell D buffer 0, labels v3.1 (n = 2,464 presence; 649 binary and mean class). Bottom row: rounds 2+3 test, shared clumps, sample B, scored once on 1 Dec (n = 2,473 presence; 648 binary class). Columns are presence log loss, binary-class log loss and mean-class RMSE. Dot = value, bar = 95% cluster-bootstrap interval, dashed line = constant (base-rate) prediction. Lower is better. Sample A is in the tables.
2. **Key paired comparisons (1 Dec test).** C1 (ConvNeXt vs best catalogue model), C2 (ConvNeXt vs brightness control) and C3 (location-shortcut check: brightness-only controls vs LightGBM and ConvNeXt, validation vs test) as a forest plot with a zero line. Negative favours the first model. The C3 validation side is from the validation dry run of the same scoring pipeline.
3. **Week 11 (validation only, not test).** Last-block fine-tuning, attempt 1 (6 Dec, head-objective bug) against attempt 2 (7 Dec, corrected); fusion of image and catalogue inputs (linear head and MLP mean of seeds, image-only against image + catalogue) with the LightGBM reference. The constant baseline (0.556) is off the plotted scale and is annotated.
4. **Catalogue feature ablation, mean class (validation only, 9 Dec).** Change in RMSE when each feature group G1 to G4 is removed, both models, 0.5 degree sky-block 95% intervals, zero line, the pre-registered verdict per group, and the RMSE levels. The presence and binary-class ablation is pending and is not shown.
5. **Pages 5 to 9: tables** of every row behind pages 1 and 2 (model, sample, cohort, n, value, interval), plus ROC AUC and average precision where the metric files carry them. **Pages 10 and 11** are extra tables for pages 3 and 4.

## Sources

Round 1 (test, cell D buffer 0): `Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/metrics.json`, `Runs/2026-11-21_cell_D_neural/metrics.csv`, `Runs/2026-11-21_handwritten_nn/outputs/heldout_scores.csv`, `Runs/2026-11-26_tabpfn_v2/outputs/{metrics.csv,comparison_wide.csv,bootstrap/metric_ci.csv}`.

Rounds 2+3 (test, 1 Dec): `Runs/2026-11-30_test_scoring_v1/outputs/test_run/s5_metrics/{metrics_by_model.csv,paired_differences.csv,bootstrap_summary.json}`. Validation side of C3: `Runs/2026-11-30_test_scoring_v1/outputs/dryrun_validation/05_metrics_bootstrap/{metrics_by_model.csv,paired_differences.csv}`.

Week 11 (validation): `Runs/2026-12-06_last_block_colab/outputs/20261206T100444685357Z/` (attempt 1) and `.../20261207T084448262765Z/` (attempt 2), each `{validation_scores.csv,paired_validation_log_loss.csv,settings.json}`; `Runs/2026-12-06_fusion_colab/outputs/20261206T122359350024Z/{validation_scores.csv,mlp_mean_seed_scores.csv,paired_cluster_bootstrap.csv,settings.json}`.

Ablation (validation): `Runs/2026-12-09_catalogue_ablation_mean_class_colab/outputs/colab_run_2026-12-09/unzipped/{verdict_mean_class.csv,reproduction_gate.csv,constant_baseline.csv,paired_differences.csv,aggregated_metrics.csv}`.

Read only for cross-checks, never for plotted values: `Reviews/2026-12-01_claude_round2_round3_test_results.md` (its C1/C2/C3 tables and the constants in its section 2), `Runs/2026-11-21_handwritten_nn/RESULTS.md`, `Policies/round2_round3_test_plan_v1.json`.

## Caveats

- **Different evaluation sets are never on one axis.** Round 1 (cell D) and rounds 2+3 (shared clumps, sample B) are different clumps with different base rates; compare models within a row, not across rows. Round 3 uses labels v3.2, round 1 and round 2 use v3.1.
- **Validation is optimistic.** Pages 3 and 4 and the C3 validation side are validation-only: settings were chosen on those clumps, so they cannot be read as test performance. Week 11 and the 9 Dec ablation are also post-test work.
- **Mean class on rounds 2+3 mixes two cohorts.** Catalogue regressors are the round-2 models on the shared cohort (n = 648 for B); image models and the constant are on their own image cohort (n = 833). The metrics file has no constant for the 648 cohort. Both n values are on the page and in the CSV notes.
- **Round 1 tree log loss** is not in the trees' `metrics.json`; it is taken from the neural run's `metrics.csv`, which re-scored the same frozen tree predictions (the TabPFN bootstrap `checks.json` records a maximum absolute difference of 0.0). Round 1 AUC and AP for the trees come from `comparison_wide.csv`.
- **Round 1 neural net and TabPFN are 3-seed means.** The round 1 "linear" model is an unregularised logistic regression (C = 1e6) and appears under the family "Linear (logistic / L2)" for colour consistency; in rounds 2+3 the same family is the L2 model.
- **Week 11 constant baseline** is not in the Week 11 sources; it is taken from the validation dry run (sample B, presence, n = 1,809, asserted equal to the Week 11 `n_validation`).
- **Colour.** There are nine families and the fixed palette is used in order; the fusion arms reuse violet with a square marker, and the brightness control is grey with a diamond.

## Cross-check results

171 checks were run (see `cross_check_report.txt`). All C1/C2/C3 table values in the 1 Dec review and the constants in its section 2 (0.588 presence, 0.682 binary class) agree with the source files.

One mismatch: `Runs/2026-11-21_handwritten_nn/RESULTS.md` gives the neural-net presence test average precision as "0.564 to 0.573"; the seed values in the metric file span 0.5642 to 0.5725 (0.572 when rounded). This is a rounding difference in the prose; the plotted number is the metric file's.

One informational difference, not a mismatch in this folder: the Week 11 frozen image head scores 0.482843 on the 1,809 validation clumps, against 0.482145 for the dry-run ConvNeXt allsub model on the same clumps (difference 0.0007). The sources do not explain it. The Week 11 LightGBM reference matches the dry run exactly.

`Models/ROUNDS.md` section 5b still lists the mean-class ablation as deferred although its outputs now exist in `Runs/2026-12-09_catalogue_ablation_mean_class_colab/`.

The index in `Reviews/AUTHORSHIP.md` has not been updated for this folder; that entry is left for the primary assistant.
