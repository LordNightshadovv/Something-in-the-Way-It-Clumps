# Fair tabular-versus-image validation comparison, mid-IR band-overlap ablation and the M6 tabular fixes (harness built and unit-tested; the model sweep has NOT been run)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-28.
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session).
Contributors and roles: Claude Sonnet subagent wrote every script, test, output and this README in this directory. Supervisor: the primary assistant of the parent session (model identifier not stated to the subagent: unknown); it wrote the task brief. Specification: `Reviews/2026-11-28_antigravity_claude_fix_prompt.md` (Phase 1 item 5, Phase 3) and the audit it derives from, `Reviews/2026-11-28_antigravity_ml_and_pipeline_code_audit.md` (M2, M4, M5 cohort notes, M6, P1), both by an independent reviewer (Antigravity). Code imported unchanged, attribution as in their runs: the frozen week-9 loader and model (`Runs/2026-11-21_week9_maruccia/scripts/data.py`, `model.py`).
Independence: implementation, tests, smoke test and analysis by one agent. NOT an independent check of itself; no one has reviewed this code.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this task may not edit `Reviews/`); the supervisor should add the index entry if this README is to be indexed.
Revision history: 2026-11-28, Claude Sonnet subagent: initial version. 2026-11-28 (later), second Claude Sonnet subagent of the same parent session (fix pass; claude-sonnet-5-5 as stated in its environment, reasoning effort not stated to it: unknown): log-loss definitions and README correction, `log_loss_sklearn_eps` column, smoke and audit tables re-scored, path-containment fix, authorship block of `outputs/PLAN.md`; details in the section "Revision history" at the end.

> **Status.** The scripts the user will run later to redo training and validation are built and unit-tested (126 tests, no skips, `outputs/tests.log`). Read-only audits and a small smoke test (random forests and a linear model on sample B presence, full feature set) were run. **No LightGBM fit and no sweep has been run**; LightGBM is not installed on the Mac. The commands, the split between Mac and pt10 and the expected tables are in [`outputs/PLAN.md`](outputs/PLAN.md). Train and validation only: no held-out file is read by any code here.

## What this is

| Audit item | What was built | Where |
|---|---|---|
| **M2** selection-metric inversion on presence | harness that fits, on the identical shared train clumps of sample B and sample A, both the frozen `macro_f1@0.5`-selected configurations (`original` LightGBM / forest) and the `log_loss`-optimal ones of the same week-9 sweep (`shallow` LightGBM, `leaf15` forest), scores validation with log loss, AP, ROC AUC, Brier, accuracy, macro F1, reports **seed 42 and the 3-seed mean for every comparator**, and puts them beside the image probes on the same clumps | `02_fit_tabular.py`, `03_aggregate.py`, `tfc_models.py`, `tfc_compare.py` |
| **M4** mid-IR band-overlap ablation (Policy v3 section 5) | feature sets `full` (14), `no_midir_derived` (drop `t_bol`, `l_bol`, `lratio`, `l_bol_over_mass`), `herschel_only` (the audit's list), plus one extra control; `f21`, `f22`, `f24`, `evol_flag` and the `_tot` variants asserted absent everywhere | `tfc_features.py` |
| **M6a** random-forest 0.50 ties | hard label = `model.predict(X)` saved explicitly; scoring with scikit-learn's strict `p > 0.5`, never `>=` | `tfc_metrics.py`, `02_fit_tabular.py` |
| **M6b** missingness | was-missing indicators before median imputation, signed log1p, standardise, all fitted on train, for linear and neural tabular models; an L2 logistic comparator with and without the indicators | `tfc_preprocess.py`, `tfc_linear.py` |
| **M6c** LightGBM determinism, sweep redundancy | parameter builder: `device_type='cpu'`, `deterministic=True`, `force_col_wise=True`, fixed `n_jobs`; CUDA mode refuses fewer than 3 repeats and records the per-row probability spread; `leaf5_sqrt` removed from the classification / presence forest grid | `tfc_models.py` |
| **P1** sensitivity (optional) | mode that excludes Cell D `has_detected_yso == 0` clumps with `N_classified == 0`, and separately with `N_eligible_non_excess == 0`, from train and validation | `tfc_cohort.py` |
| hooks | external comparator (for `image_probe_v2`): `--external "B/presence:LABEL=PATH:COLUMN"`, scored on exactly the shared validation clumps or refused | `tfc_compare.py`, `03_aggregate.py` |

## Verified before any refit (read-only, train and validation only; `outputs/audit/`)

**1. The log-loss-optimal configurations of the week-9 sweep, from the saved validation predictions (presence, 1,815 original week-9 validation clumps).**
The spec was right: shallow LightGBM and the `leaf15` forest. Saved scores, seed 42 (3-seed mean in brackets):

| Model | setting | log loss | AP | ROC AUC | Brier | accuracy | macro F1 |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (selected on macro_f1@0.5) | `original` | 0.7438 (0.7439) | 0.4125 | 0.6756 | 0.1988 | 0.7532 | 0.6103 (0.6101) |
| LightGBM, log-loss-optimal | `shallow` | **0.4871** (0.4871) | 0.4701 | 0.7387 | 0.1586 | 0.7719 | 0.5900 (0.5900) |
| random forest, frozen | `original` | 0.5044 (**0.5168**) | 0.4294 | 0.7156 | 0.1651 | 0.7647 | 0.5945 (0.5929) |
| random forest, log-loss-optimal | `leaf15` | **0.4901** (0.4897) | 0.4590 | 0.7327 | 0.1598 | 0.7714 | 0.5795 (0.5762) |

The frozen LightGBM costs 0.257 nats against `shallow`. The LightGBM log-loss optimum is a plateau (`shallow` 0.4871, `small` 0.4874, `short` 0.4875; AP is best for `short`, 0.4708); the forest optimum is clearer (`leaf15` 0.4897 against `leaf5` 0.4948). Seed 42 is the best of the three seeds for the frozen forest (0.5044 against 0.5207 and 0.5254), so a seed-42-only report flatters it by 0.012 nats: the reason both aggregations are reported. For the binary-class task the frozen choice already is the log-loss optimum (`shallow`, `leaf15`; log loss 0.5613 and 0.5693 seed 42), so there `*_logloss_optimal` is an alias of `*_frozen` and is not refitted. Full table: `outputs/audit/week9_selection_table.csv`; all 18 setting-by-seed combinations: `week9_sweep_validation_metrics.csv` (which now also carries `log_loss_sklearn_eps`: it differs from `log_loss` only for the frozen forest `original` at seeds 17 and 103, by +0.0008 each (0.5254 -> 0.5263, 0.5207 -> 0.5216), so its 3-seed mean is 0.5174 instead of 0.5168 and the seed-42 value is unchanged; all other settings agree to 1e-9). The selection was made on validation clumps that include the shared validation clumps, so the later numbers are optimistic for the log-loss-optimal side as well (README of the catalogue re-run says the same of the frozen side).

**2. Exact-0.50 ties of the forest and the `>=` versus `>` flips, reproduced from the saved validation predictions of the catalogue re-run** (`Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/cat_preds/{own,shared_B,shared_A}__presence__random_forest.csv`, validation clumps only, SHA-256 in `outputs/audit/audit_summary.json`):

| Cohort | validation clumps | exact ties | flipped by `>=` | accuracy `>` (sklearn) / `>=` (buggy) | macro F1 `>` / `>=` |
|---|---|---|---|---|---|
| sample B (shared) | 1,806 | 19 | **19** | 0.768549 / 0.766888 | 0.6021 / 0.6084 |
| sample A (shared) | 1,787 | 14 | **14** | 0.763850 / 0.761612 | 0.5974 / 0.6004 |
| original week-9 cohort | 1,815 | 14 | 14 | 0.764738 / 0.762534 | 0.5945 / 0.5976 |

Both audited counts (19 and 14) are validation-derived and reproduce exactly; the buggy rule understates accuracy by about 0.002 and overstates macro F1 by 0.003 to 0.006. The saved week-9 `predicted` columns already follow the strict rule (0 disagreements in all 18 saved sweeps). No LightGBM prediction has an exact tie. The refit of the frozen forest by this harness on sample B reproduces the catalogue re-run's probabilities with maximum difference 0.0, and its saved `predicted` equals `p > 0.5` on every row.

**3. Feature audit.** `FORBIDDEN_FEATURES = {f21, f22, f24, evol_flag, f21_tot, f22_tot, f24_tot}`. The assembly `X_*.csv` files contain all seven; the frozen loader's source never names them and returns exactly the 14 `BASE_FEATURES`; the bundle holds the 14; every feature set passes `assert_no_forbidden` at selection time and again at fit time (`tests/test_feature_sets.py`).

**4. Missingness (shared cohorts; train / validation):**

| Feature | presence B | presence A | binary class B |
|---|---|---|---|
| `f70_1kpc` and `color_70_250` (always missing together) | 64.3% / 55.8% | 64.4% / 56.0% | 43.6% / 34.6% |
| `f160_1kpc` | 18.9% / 11.1% | | 10.7% / 6.4% |
| `f500_1kpc` | 10.1% / 14.0% | | 10.0% / 14.0% |

The seven physical columns, `f250_1kpc`, `f350_1kpc` and `color_250_350` are never missing (the loader requires the physical ones). The 70 um missing rate is lower in validation than in train, so a model that uses the indicator meets a shifted prior. (Full table: `missingness_by_split.csv`.)

**5. Cohorts.** Shared counts equal the catalogue re-run's: B presence 10,274 / 1,806, B binary class 2,199 / 436, A presence 10,229 / 1,787, A binary class 2,187 / 428 (train / validation); train and validation share no clump and no entity component. Funnel (`cohort_funnel.csv`): requiring the seven physical properties drops 5.2% of the presence train clumps (567 of 10,851) and 34.6% of validation (959 of 2,774), and the presence rate moves from 0.214 (train) to 0.241 (validation): the M5 cohort shift, which this run does not remove but now documents next to the comparison. Sharing with the images removes 10 (B) or 55 (A) train and 9 or 28 validation presence clumps.

**6. P1 row counts** (presence, Cell D, shared cohorts; `p1_counts.csv`):

| Cohort | rows | negatives | excluded with `N_classified == 0` | excluded with `N_eligible_non_excess == 0` | positive rate: before, after |
|---|---|---|---|---|---|
| B train | 10,274 | 8,075 | 562 (7.0% of negatives) | 623 (7.7%) | 0.2140; 0.2264 / 0.2279 |
| B validation | 1,806 | 1,370 | 131 (9.6%) | 143 (10.4%) | 0.2414; 0.2603 / 0.2622 |
| A train | 10,229 | 8,042 | 558 (6.9%) | 618 (7.7%) | 0.2138; 0.2261 / 0.2276 |
| A validation | 1,787 | 1,359 | 126 (9.3%) | 137 (10.1%) | 0.2395; 0.2577 / 0.2594 |

(All eligible clumps: train 564 and 625, validation 134 and 146. Every `N_classified == 0` negative also has `N_eligible_non_excess == 0`; 61 train and 12 validation negatives have only the second.) The columns come from the frozen Evo-Stats v1 `cell_D_primary_clump_stats.csv`.

## Smoke test (validation numbers, sample B presence, full feature set; NOT the planned run)

`outputs/smoke/` holds the random forests and the two linear models fitted on the 10,274 shared-train clumps and scored on the 1,806 shared-validation clumps, next to the image comparators read from the catalogue re-run's per-clump predictions (shared-train refits) and re-scored here with the same metric code. Seed 42 / 3-seed mean:

| Model | log loss | AP | ROC AUC | Brier | accuracy | macro F1 |
|---|---|---|---|---|---|---|
| random forest, frozen (`original`) | 0.5421 / 0.5183 | 0.4311 / 0.4378 | 0.7122 / 0.7151 | 0.1661 / 0.1652 | 0.7685 / 0.7665 | 0.6021 / 0.6011 |
| random forest, log-loss-optimal (`leaf15`) | 0.4900 / 0.4895 | 0.4682 / 0.4670 | 0.7341 / 0.7355 | 0.1596 / 0.1594 | 0.7658 / 0.7676 | 0.5721 / 0.5781 |
| linear L2, no indicators (no seed) | 0.4909 | 0.4771 | 0.7278 | 0.1585 | 0.7846 | 0.6246 |
| linear L2, with indicators (no seed) | 0.4890 | 0.4771 | 0.7298 | 0.1582 | 0.7785 | 0.6126 |
| constant | 0.5549 | 0.2414 | 0.5000 | 0.1839 | 0.7586 | 0.4314 |
| brightness-only control | 0.4702 | 0.5342 | 0.7546 | 0.1516 | 0.7852 | 0.6081 |
| ResNet-18 field+target | 0.4833 | 0.4830 | 0.7447 | 0.1572 | 0.7757 | 0.5776 |
| ConvNeXt-Tiny field+target | 0.4776 | 0.4921 | 0.7504 | 0.1559 | 0.7763 | 0.5897 |

Log loss with scikit-learn's default clip (`log_loss_sklearn_eps`, added in the fix pass of 2026-11-28; all other columns are unchanged): frozen forest 0.5438 (seed 42) / 0.5188 (3-seed mean) against 0.5421 / 0.5183 above; every other row is identical to four decimals (no wrong prediction is exactly 0 or 1). `outputs/smoke/results/` was regenerated from the saved smoke predictions with `scripts/03_aggregate.py` and every earlier column compared equal.

What this shows and does not: the log-loss-optimal forest closes 0.052 (seed 42) of the 0.073-nat gap between the frozen forest and the brightness-only control, and a regularised linear model on the same 14 columns is as good (0.489); the indicators change the linear log loss by only 0.002 here. It does not show the LightGBM numbers, the feature-set ablation or the P1 effect: those are the planned run. The smoke numbers are validation-only and optimistic in the way the README of the catalogue re-run describes.

## Design

- **Comparators.** `lgbm_frozen`, `rf_frozen` (settings from the frozen sweep receipts), `lgbm_logloss_optimal`, `rf_logloss_optimal` (verified above), and two optional linear variants. The frozen forest is the frozen `fit_model` (unchanged, SHA-256 checked); LightGBM uses the frozen z-score transform and the new parameter builder. Hyper-parameters equal the week-9 grid (parsed from `sweep_cell_d.py` in a test).
- **Seeds.** 42, 17, 103 for every seeded comparator; a missing seed is an error, not a smaller mean. Comparators without a seed (constant, image probes, linear models) are flagged `seed_invariant` and enter both aggregations unchanged. LightGBM with these parameters has no bagging or feature sub-sampling, so on the deterministic CPU path its three seeds are expected to give one model (checked on pt10 by `tests_gpu/`; if not, the two aggregations will differ and say so).
- **Why CPU LightGBM.** The frozen presence LightGBM was trained on the CUDA build, which is not bit-reproducible (up to 0.124 in a probability across identical fits). The rerun uses `deterministic=True`, `force_col_wise=True`, fixed threads; `--cpu-repeats 2` aborts if two fits differ. The CPU model is a replacement, not a reproduction: `tests_gpu/` checks it against the saved week-9 validation log loss (tolerance 5e-3 for `shallow`, 2e-2 for `original`). An optional CUDA mode (`--cuda-repeats >= 3`) quantifies the old noise.
- **Metrics.** `tfc_metrics.py`. **Log loss is reported twice.** `log_loss` (primary) clips the probability to [1e-15, 1 - 1e-15]: this is the definition of the image probes (`probe_lib.log_loss`, `EPS = 1e-15`) and of the catalogue re-run built on them (its `06_checks.py` checks it against scikit-learn called with `eps=1e-15`), so the side-by-side tables compare like with like; it is **not scikit-learn's default**. `log_loss_sklearn_eps` clips to the float64 machine epsilon (2.22e-16), which is what the installed scikit-learn 1.3.0 `log_loss(y, p)` does by default (`eps="auto"`; the `eps` argument is deprecated in 1.3 and removed in 1.5). The two differ only when a probability lies within 1e-15 of 0 or 1 and is wrong, which a fully grown forest produces (an exact 0.0 or 1.0 costs 34.54 nats under the primary clip and 36.04 under scikit-learn's). Example, saved smoke output `outputs/smoke/preds/B__presence__full__p1-none__rf_frozen__native__s42.csv` (two such rows among 1,806): **0.542117** (primary; equals the catalogue re-run's 0.5421) against **0.543783** (scikit-learn default). Not every earlier project run used the 1e-15 clip: the image probes, the catalogue re-run and `Runs/2026-11-21_handwritten_nn` do, while `Runs/2026-11-21_cell_D_neural/evaluate.py` and the TabPFN v2 run (`scripts/common.py`; its bootstrap uses the machine epsilon explicitly) report scikit-learn's default, so `log_loss_sklearn_eps` is the column to compare with those. Accuracy and macro F1 use the explicit saved labels; the number of disagreements with `p > 0.5` is stored (0 expected).
- **Image side.** Main rows: the catalogue re-run's shared-train refits of the constant, the brightness-only control and the two probes (`headline_shared_train__*` columns of its per-clump prediction files), re-scored here with every metric. Secondary rows, labelled as such: the probe's own saved predictions (its own training set) restricted to the same clumps, and its recorded scores on its own larger validation set (`results_validation.csv`). `image_probe_v2` enters through `--external`.
- **Linear comparator.** L2 logistic regression; C chosen by 5-fold group cross-validation on train rows only (groups = shared-entity component, preprocessing refitted per fold), never on validation (unlike the exploratory combinations of the catalogue re-run).

## Literal readings, deviations and things to know

1. **`no_midir_derived` and `herschel_only` are the same ten columns.** The frozen 14 contain nothing beyond the four mid-IR-derived columns and the audit's Herschel list, so "full minus the four" equals "mass, temp, surf_dens, five fluxes, two colours". Both names are kept and asserted equal; asking for either fits one set; the ablation table prints both. The audit's three-way comparison is therefore two-way. I added `herschel_photometry_only` (five fluxes and two colours, without the SED-derived `mass`, `temp`, `surf_dens`) as a labelled extra control; it is not in the audit.
2. **Dropping the four columns removes the documented mid-IR route, not necessarily every route.** The audit names only `t_bol`, `l_bol`, `lratio` (and `l_bol_over_mass`, their ratio to mass) as integrating 21 to 24 um fluxes. Whether `mass`, `temp` and `surf_dens` carry any mid-IR information was not checked here; that is what the extra `herschel_photometry_only` control is for.
3. **The frozen forest keeps train-median imputation** (scikit-learn 1.3 forests cannot take NaN), and LightGBM keeps its native NaN handling, as the brief says for trees. The missingness preprocessor is for linear and neural models. It was not applied to `Runs/2026-11-21_cell_D_neural` (another agent is working there); `tfc_preprocess.MissingnessPreprocessor` can be imported by that run's successor.
4. **Binary class.** `*_logloss_optimal` is an alias of `*_frozen` there (same settings), so binary-class tables have one tree row per family. The P1 mode applies to presence only.
5. **Seed-42 flattery.** Documented above (forest, 0.012 nats). TabPFN and the gradient NN were reported as 3-seed means, trees as seed 42; the harness reports both for every comparator.
6. **Selection on validation.** The log-loss-optimal settings were chosen on validation clumps that contain the shared validation clumps. A train-only cross-validated selection would remove this; it is not implemented (the brief names the week-9 sweep).
7. **P1 file read.** `cell_D_primary_clump_stats.csv` holds every parent clump, including those outside train and validation. It is read in chunks and filtered to train and validation clump IDs on read; rows of other clumps are never printed, counted or kept.
8. **Not done here:** no LightGBM fit, no sweep, no feature-set ablation result, no P1 effect, no bootstrap or cluster-bootstrap intervals (that is the image side's M5), no train-only selection, no change to any frozen run or to `Reviews/`.

## Test-data discipline

The only place that names the held-out partition is `tfc_common.check_partition` (it refuses it; `allow_test` exists, defaults to False, is never set, and even `True` does not open it); a static test scans every script and every `tests_gpu` file for held-out file patterns, the unlock flag and the literal. The bundle contains train and validation rows only (five csv files, asserted). Readers of saved predictions refuse names carrying the held-out marker; the path-containment test inside that guard is `Path.resolve().is_relative_to` (it was a string-prefix test that mishandled a sibling directory such as `<base>-other`, and a symlink could hide a held-out target name; fixed 2026-11-28). The frozen loader was called for train and validation only. Incidentally, documents I was told to read quote some held-out scores (the audit; the results section of `Runs/2026-11-26_tabpfn_v2/README.md`, lines 60 to 90, which I saw when reading the seed-aggregation notes); no such number is used or reproduced in this run, and no held-out data file or prediction file was opened.

## Tests

`outputs/tests.log`: **126 passed, 0 skipped** (Mac, Python 3.9.18, pytest 7.4.0; about 25 s): `test_ties.py` 9 (strict rule at exactly 0.50 with a real two-tree forest, flip counts 19 and 14 on saved validation predictions, no `>=` in any scoring path), `test_missingness.py` 8, `test_feature_sets.py` 17, `test_seed_aggregation.py` 5, `test_test_discipline.py` 37, `test_lgbm_params.py` 14 (parameter dictionaries without importing LightGBM, CUDA repeat rule, fit plumbing through a stand-in module), `test_p1_sensitivity.py` 5, `test_metrics_and_hooks.py` 7, `test_pipeline_end_to_end.py` 7 (both command-line stages on real rows; both log-loss columns reach every table), and, added in the fix pass of 2026-11-28, `test_log_loss_definitions.py` 10 (exact 0 and 1 probabilities scored under both definitions against closed forms and scikit-learn, the smoke example above, the README claim), `test_path_containment.py` 5 (sibling-directory, symlink and `..` cases of `refuse_held_out_name`, AST scan for string-prefix containment) and `test_plan_authorship.py` 2. `tests_gpu/test_lightgbm_fits.py` (7 cases, pt10, NOT counted): real LightGBM fits, CPU bit-reproducibility, seed invariance, strict labels, agreement with the saved week-9 validation log loss, the CUDA spread; collection fails loudly where LightGBM is missing. Its plumbing was exercised on the Mac against a throw-away stand-in `lightgbm` module kept outside this directory (5 cases ran, the 2 comparing with the saved week-9 numbers need the real library), so the first pt10 run is its first run against LightGBM itself.

## Files

| Path | Content |
|---|---|
| `scripts/tfc_common.py`, `tfc_features.py`, `tfc_metrics.py`, `tfc_preprocess.py`, `tfc_models.py`, `tfc_linear.py`, `tfc_cohort.py`, `tfc_week9.py`, `tfc_compare.py` | libraries |
| `scripts/00_audit_inputs.py`, `01_build_bundle.py` | stages 0 and 1 (done) |
| `scripts/02_fit_tabular.py`, `03_aggregate.py` | stages 2 and 3 (later) |
| `scripts/05_provenance.py` | provenance |
| `tests/`, `tests_gpu/` | Mac suite (counted, 126); pt10 suite (not counted) |
| `outputs/PLAN.md` | exact commands, Mac versus pt10, expected tables |
| `outputs/audit/` | stage 0 outputs |
| `outputs/inputs/` | the bundle (train and validation rows, membership, manifest) |
| `outputs/smoke/` | the smoke test |
| `outputs/tests.log` | Mac test log |
| `provenance.json` | SHA-256 of every file here and of every upstream input read |

## Revision history

- **2026-11-28, initial version** (Claude Sonnet subagent): harness, audits, smoke test, 109 tests.
- **2026-11-28, fix pass** (a second Claude Sonnet subagent of the same parent session, spawned by the supervising assistant; it changed only files of this run): 
  1. **Log loss (D1).** The README said the 1e-15 clip is "the probe's and scikit-learn's definition"; it is the probe's, not scikit-learn's (installed 1.3.0 uses the machine epsilon). The claim was checked against the code of the earlier runs: the image probe library, the catalogue re-run (and its scikit-learn cross-check with `eps=1e-15`) and the handwritten network use 1e-15; the cell-D neural evaluation and the TabPFN v2 run use scikit-learn's default. The primary definition stays at 1e-15 (it matches the comparators this run tabulates, whose numbers it reproduces: 0.5421 for the frozen smoke forest equals the catalogue re-run's); `scripts/tfc_metrics.py` now has `log_loss(y, p, eps=1e-15)`, `log_loss_sklearn_eps` (machine epsilon), the module documents both, `EXTRA_METRICS` carries `log_loss_sklearn_eps` (so it reaches `per_seed_metrics.csv`, `aggregated_metrics.csv`, every `side_by_side_*` table, the M2 difference table as `d_log_loss_sklearn_eps`, and `results.md` as a seventh column via `REPORT_METRICS`). `outputs/smoke/results/*` and `outputs/audit/week9_sweep_validation_metrics.csv` were regenerated by the scripts that wrote them (`03_aggregate.py` on `outputs/smoke/preds`; the audit script into a scratch directory, where every other audit file came out byte-identical); every earlier column compared equal, only the new column was added. The `code_sha256` entries of the smoke prediction sidecars (`outputs/smoke/preds/*.json`) record the scripts as they were when those models were fitted and were deliberately not rewritten (the predictions are unchanged). New tests: `tests/test_log_loss_definitions.py`.
  2. **Path containment (D6).** `scripts/tfc_week9.py` `refuse_held_out_name` used `str(p).startswith(str(base))`; now `Path.resolve().is_relative_to`, and the resolved target's name is checked too. New tests: `tests/test_path_containment.py`.
  3. **Authorship (D7).** `outputs/PLAN.md` now has the authorship block immediately below its title (test: `tests/test_plan_authorship.py`); the plan's test count and expected-output notes were updated; no command changed.
  4. Tests: 109 -> 126, no skips (`outputs/tests.log` overwritten); `provenance.json` regenerated with `scripts/05_provenance.py`, every hash re-verified against the disk.
