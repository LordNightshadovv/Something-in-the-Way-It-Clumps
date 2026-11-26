# Week 8 readiness and sample distributions

Authoring agent/tool: Codex primary assistant.
Model / reasoning effort: unknown / unknown.
Date: 2026-11-21 (Asia/Singapore).
Source chat/session: 01a1dee8-befe-7b92-b92e-fa9887ad9cc9.
Contributors and roles: primary assessed readiness, inspected sources and rendered figure, independently checked 36 distribution rows; Codex subagent /root/sample_summary, explicitly configured gpt-6.2-sol with high reasoning, implemented descriptive summaries and plots.
Independence: supervising implementation reviewer; internal readback, not independent scientific validation.
Attribution evidence: current chat, explicit subagent configuration and tool/write records.
Revision history: 2026-11-21, Codex primary, initial assessment following accepted presence v3.1 implementation.

## Readiness

The versioned data assembly is ready for an operational-label baseline. The remaining Week 8 work is closure and methods documentation, not rebuilding the feature audit, labels or spatial split. No training was started and no ClickUp status changed.

| Work | Current evidence and action |
|---|---|
| Label implementation | Presence v3.1 and downstream assembly v2 accepted in the linked implementation review; 71 tests passed in the preceding implementation checks. The V3 preservation gate and minimum-detection rule are implemented. |
| Feature audit and join | Completed 27-predictor eligible matrix, nine-column core matrix, ID-based target joins and task-specific masks. YSO-derived diagnostics remain outside predictors. |
| Sample and split | Completed 17,596-parent inventory; 17,505 rows in the zero-buffer assembly after image/support exclusions. Training-side 0, 1 and 5 arcmin variants preserve held-out IDs. |
| Distribution assessment | Updated here for all four cells, three buffers and three partitions. Counts and means independently read back from exports. |
| Scientific acceptance | Existing bounded source checks and implementation reviews exist. The located representative-source report explicitly is not truth validation; v2 documentation still says scientific acceptance pending. Consolidate the existing evidence and identify any specific unclosed validation claim, rather than infer from ClickUp that all validation is undone. User/mentor owns acceptance of the operational target. Physical association is outside the agreed task. |
| Methods writing | Located manuscript still contains placeholders in feature/input dependence, split strategy and leakage/training-selection sections. Assistant should draft these from frozen artifacts; user reviews scientific wording. This writing does not technically block exploratory fitting. |
| Training configuration | Freeze the headline cell and buffer, target masks, model/metric specification, seeds and train-only preprocessing before the first reported experiment. Selecting the headline is distinct from implementing all variants. Do not select it by test performance. |
| Deferred scope | Information-family/cold-material ablations belong to later weeks by user decision; X_core is not a cold-only matrix. SHAP was discarded. These are not Week 8 reopening requirements. |

Live [Week 8](https://app.clickup.com/t/123jdbamvkr) remains in progress. Its description includes manuscript drafting and sufficiently validated labels. Live [Week 6](https://app.clickup.com/t/123jdbamvkf) remains just begun. Task status alone does not establish scientific incompletion. Before formally closing Week 8, reconcile its old ablation wording with the user's deferral and attach the accepted artifacts and methods draft.

Training engineering is the next stage: construct and verify fold-local imputation/encoding/scaling as needed, fit simple catalogue baselines, and compare eligible inputs with training-fold Boruta. CNN input sizing and normalization remain training implementation work, not missing catalogue assembly. Keep held-out test data out of fitting and selection.

## Label semantics

Presence 1 means at least one accepted count-eligible Class I/II candidate. Presence 0 means no accepted candidate, no held-native positive or qualifying conflict, and at least one recorded GLIMPSE I or AllWISE detection. This is a minimum-detection rule, not proof of sufficiently complete photometric classification. Do not describe every zero as a confirmed absence of YSOs.

Presence null covers no GLIMPSE I/AllWISE detection and the remaining unresolved cases without an accepted positive. UKIDSS-only detections neither enter Evo-Stats nor exclude mixed clumps. The amendment changes the same 13 clumps from zero to null. No entirely empty parent inventories occurred in this dataset.

Mean class is (N_I + 2 N_II)/(N_I + N_II), conditional on positive accepted support; it is null for zero support. Secondary binary class is 0 for mean <= 1.5 and 1 above 1.5. Presence-zero rows remain eligible for presence training but not mean-class training. Null rows remain traceable in exports and are excluded through the relevant task mask.

## Descriptive reference: Cell A, zero buffer

This is a readable reference, not a newly selected headline configuration.

| Split | All rows | Presence 0 | Presence 1 / defined mean | Presence null | Positive among presence-eligible |
|---|---:|---:|---:|---:|---:|
| Train | 11,217 | 8,589 | 1,959 | 669 | 18.57% |
| Validation | 2,855 | 2,211 | 515 | 129 | 18.89% |
| Test | 3,433 | 2,492 | 629 | 312 | 20.15% |

Mean-class averages are 1.4762, 1.4459 and 1.4792 respectively. Training has 947 exact Class-I means, 857 exact Class-II means and 155 intermediate means. Single-candidate clumps constitute 82.9%, 76.1% and 77.4% of mean-labelled training, validation and test rows. Thus this target is largely endpoint-valued and often describes one candidate, not a richly sampled population mixture.

At 1 and 5 arcmin buffers the training row counts become 11,199 and 11,144; validation/test stay fixed. Cell A presence-eligible training counts are 10,548 / 10,531 / 10,485 for 0 / 1 / 5 arcmin. Mean-labelled training counts are 1,959 / 1,957 / 1,945.

Regional missingness is material: mass is missing in 5.08% / 34.36% / 24.67% of train/validation/test rows. Diameter and bolometric luminosity show similar shifts; lratio missingness is 1.80% / 0.18% / 22.17%. This is descriptive evidence of availability shift, not proof of leakage or of model reliance on a shortcut. Record it and handle preprocessing within training folds; do not silently remove audited features based on test-set behavior.

## Artifacts and verification

- [Distribution figure](2026-11-21_codex_sample_distributions/sample_distributions.png) and [PDF](2026-11-21_codex_sample_distributions/sample_distributions.pdf).
- [All 36 cell/buffer/split summaries](2026-11-21_codex_sample_distributions/labels_by_cell_buffer_split.csv).
- [Full parent counts](2026-11-21_codex_sample_distributions/labels_full_parent_by_cell.csv).
- [Actual labelled examples](2026-11-21_codex_sample_distributions/worked_examples_cell_A_buffer0.csv); deterministic examples illustrate cases and are not representative random samples.
- [Feature missingness](2026-11-21_codex_sample_distributions/feature_missingness_buffer0.csv).
- [Reproducible descriptive script](2026-11-21_codex_sample_distributions/summarize.py), [hash receipt](2026-11-21_codex_sample_distributions/source_and_output_hashes.json), and [primary readback](2026-11-21_codex_sample_distributions/primary_readback.json).
- [Accepted implementation review](2026-11-21_codex_presence_v3_1_review.md), [assembly](../Runs/2026-11-21_model_ready_assembly_v2/README.md), and [prior progress reconciliation](2026-11-20_codex_week8_progress_reconciliation.md).

The summary script verified the 54 assembly CSV hashes and four parent label CSV hashes, aligned rows by ID and checked target formulas/masks. Primary inspected its computations and rendered figure, independently checked counts and mean values for all 36 summary rows against exported CSVs (means within 1e-9 serialization tolerance), and separately recomputed key feature missingness. These checks validate the descriptive readback, not astrophysical truth.
