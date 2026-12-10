# Correction note for the saved Colab run of 2026-12-09 (catalogue ablation: presence and binary class)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified. Supervised by the Claude Code primary assistant (claude-opus-5-5).
Date: 2026-12-10.
Source chat/session: unknown (the parent session identifier was not given to the subagent).
Contributors and roles: Claude Sonnet subagent wrote this note, and the revision-5 code, plan, notebook and tests it refers to, on the supervisor's brief after the independent Codex audit `Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md` (author of the audit: Codex; see that file and `Reviews/AUTHORSHIP.md` for its attribution). Supervisor: Claude Code primary assistant (claude-opus-5-5).
Independence: NOT independent of the revision-5 implementation (the same agent wrote both); the facts below were read from the saved files of this directory and can be re-checked from them.
Attribution evidence: current session and spawn brief; write records of this session.

## What this note is

The saved Colab run of 2026-12-09 (`catalogue_ablation_outputs.zip`, `unzipped/`) is **not changed and not re-run**, and none of its numbers is withdrawn. The independent audit found that some statements in the saved report and in the notebook text are inaccurate or incomplete. This note lists them and gives the correct statement. The code and the plan were corrected in plan revision 5 (2026-12-10; `PLAN.md` section 12), which only affects future runs of the notebook. Revision 5 changes no scientific setting. The saved run used the notebook of plan revision 4 (input zip `8a1bc5cf...81897`, `receipt.json` `36d60a9b...168f`, `plan.json` `72a17e9d...b4acb4`; recorded in `unzipped/run_record.json`).

## Inaccurate statements of the saved run, and the correct statement

1. **"Hyper-parameters are fixed" (finding 2).** Saved `unzipped/results.md`, Notes: "Hyper-parameters are the round-3 values and were not re-tuned per feature set; ..." and "... nor the choice of the three fixed hyper-parameter settings". The same claim stands in the notebook text ("fixed round-3 hyper-parameters; nothing is re-tuned per feature set"), in `PLAN.md` section 1 of revision 4 and in `plan.json` (`no_retuning_per_feature_set: true`). **Correct statement:** the tree models (LightGBM `shallow`, random forest `leaf15`) use fixed round-3 settings for every feature set. The linear model's PROCEDURE is fixed, but its C is re-selected for every feature set by 5-fold group cross-validation on the train rows only (pinned round-3 folds, grid 1e-3 to 1e2); the validation rows never select C. The linear model's Delta therefore measures the cost of removing features when C can readjust, not the effect of removing them at a fixed C. (The saved `results.md` does contain a section "Linear model: selected C per feature set" with the C values, and `plan.json` records the selection rule; only the summary sentences were inaccurate.)
2. **The gate report did not show that the full-set linear fit chose another C than round 3 (finding 2).** Saved gate table (`unzipped/reproduction_gate.csv`; the columns `selected_C`, `round3_selected_C` and `max_abs_prob_diff_seed42` are in the CSV but not in the table of `results.md`):

   | task | model | log loss (3-seed mean) | round 3 | absolute difference | selected C | round-3 C | max per-clump probability difference (seed 42) |
   |---|---|---|---|---|---|---|---|
   | presence | linear_l2_missing_ind | 0.490424 | 0.490365 | 5.87e-05 | **31.62** | **10** | **0.0573** |
   | binary_class | linear_l2_missing_ind | 0.562861 | 0.562823 | 3.88e-05 | 0.1 | 0.1 | 0.0012 |
   | presence | lgbm_logloss_optimal | 0.488955 | 0.488955 | 1.27e-11 | not applicable | not applicable | 0 |
   | binary_class | lgbm_logloss_optimal | 0.561531 | 0.561531 | 2.70e-11 | not applicable | not applicable | 0 |
   | presence | rf_logloss_optimal | 0.490254 | 0.490329 | 7.58e-05 | not applicable | not applicable | 0.0299 |
   | binary_class | rf_logloss_optimal | 0.565638 | 0.565642 | 4.04e-06 | not applicable | not applicable | 0.0033 |

   **Correct statement:** the aggregate validation log-loss gate passed for the presence linear model (difference 5.87e-05, inside the 5e-4 tolerance that applies outside the matched environment; the Colab environment was scikit-learn 1.6.1, numpy 2.4.6, scipy 1.16.3, Python 3.13), but its full-set fit selected C = 31.62 where round 3 selected C = 10, and its predictions differ from the saved round-3 predictions by up to 0.0573 for a single clump. The presence linear fit of the saved run is therefore **not a bit-reproduction** of round 3's linear model, although the aggregate gate passed. The cause was not diagnosed (the inner cross-validation losses were not saved). The binary-class linear fit selected the same C as round 3 (0.1; largest probability difference 0.0012). LightGBM reproduced round 3 to 1.3e-11 and 2.7e-11 (probability difference 0).
3. **Gate table headers (finding 7).** The header `|diff|` of the gate table in the saved `results.md` contains vertical bars, which Markdown reads as extra cell delimiters: the header row has more cells than the delimiter row, so some Markdown viewers do not render that table (the numbers are intact in `reproduction_gate.csv`). Revision 5 renames the column "absolute difference" and escapes bars in every table.

## Linear model: selected C per feature set (saved run, from `unzipped/linear_selected_C.csv`)

Presence / binary class; round 3 selected C = 10 / 0.1 for the full set.

| feature set | presence | binary class |
|---|---|---|
| full | 31.62 | 0.1 |
| drop_group_G1_sed_bulk | 1 | 0.316 |
| drop_group_G2_luminosity | 3.16 | 0.1 |
| drop_group_G3_70um | 10 | 0.316 |
| drop_group_G4_cold_dust | 3.16 | 0.1 |
| only_group_G1_sed_bulk | 0.1 | 0.316 |
| only_group_G2_luminosity | 1 | 0.316 |
| only_group_G3_70um | 100 | 0.316 |
| only_group_G4_cold_dust | 0.1 | 0.316 |
| drop_feat_mass | 10 | 0.1 |
| drop_feat_temp | 31.62 | 0.1 |
| drop_feat_l_bol | 3.16 | 0.1 |
| drop_feat_t_bol | 0.1 | 1 |
| drop_feat_lratio | 31.62 | 0.1 |
| drop_feat_surf_dens | 10 | 1 |
| drop_feat_l_bol_over_mass | 10 | 0.1 |
| drop_feat_f70_1kpc | 10 | 0.1 |
| drop_feat_f160_1kpc | 31.62 | 0.1 |
| drop_feat_f250_1kpc | 1 | 0.1 |
| drop_feat_f350_1kpc | 3.16 | 0.1 |
| drop_feat_f500_1kpc | 10 | 0.1 |
| drop_feat_color_70_250 | 10 | 0.1 |
| drop_feat_color_250_350 | 1 | 0.1 |
| det70_only | 1 | 0.316 |
| full_minus_G3_plus_det70 | 10 | 0.316 |

C ranges from 0.1 to 100 across the presence feature sets (the full set 31.62; the leave-one-group-out sets 1, 3.16, 10 and 3.16 for G1 to G4). The linear Delta of a leave-one-group-out set against `full` therefore compares fits at different C. How much of the linear contrasts is due to the C readjusting was not measured. For the pre-registered verdict, the decision rule and its inputs are unchanged; the verdict (G1_sed_bulk important; G2, G3 and G4 not important) stands as computed, and its linear half should be read with the correct statement of point 1.

## Findings that did not affect the saved run

- **Finding 1 (output directory collision): not affected.** `unzipped/run_record.json`: `smoke` false, `n_boot` 2000, `repeats` 20, started 2026-12-09 15:24:46 UTC, finished 15:37:19 UTC. The output archive holds 24 members, all for presence and binary class (no mean-class file; no `verdict_mean_class.csv`), and every member's timestamp (15:25:12 to 15:37:22 UTC) lies inside the run window, so no file of an earlier execution or of the mean-class notebook was packed. The mean-class run was a separate Colab session.
- **Finding 3 (smoke verdict under the production name): not affected.** The run was a production run (`smoke` false, all 25 feature sets, 2000 replicates, 20 repeats, all three models). The saved `verdict_presence.csv` has no `run_mode` or `n_boot` columns (added in revision 5) but is the production verdict.
- **Finding 5 (undefined regression interval): not affected.** All 1728 rows of `unzipped/paired_differences.csv` have `n_finite` = `n_boot` = 2000 and finite `lo` and `hi`; every interval that entered the verdict is defined, and re-applying the revision-5 decision rule to the saved table (a test in `tests/test_revision5.py`) returns exactly the saved verdicts. (The defect concerned the mean-class regression metric and, in principle, any non-finite prediction.)
- **Finding 4 (seed check): would not have changed the saved check.** The saved `unzipped/seed_statistics_check.csv` already holds the per-clump probability difference across seeds: 0 for LightGBM (three seeds, 25 feature sets, both tasks; the seed-42 and 3-seed-mean statistics differ by at most 1.1e-16) and, trivially, for the linear model (a single seed). All four rows have `coincide` True under both the saved and the revision-5 condition (tolerance 1e-12).
- **Finding 6 (permutation seeds): affects only runs that omit a model.** The saved run ran all three models, so the model index `enumerate(cfg.models)` equals the plan's fixed model position (LightGBM 0, linear 1, forest 2) and the saved `permutation_importance.csv` is what revision 5 produces.

## What was not changed

The saved outputs (including `unzipped/results.md`, which still carries the inaccurate sentences quoted above), the input zip, the verdict and every number. The statements are corrected here, in `PLAN.md` section 12 and in the revision-5 notebook and code, not in the saved files.
