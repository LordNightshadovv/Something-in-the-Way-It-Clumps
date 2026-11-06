# Evo-Stats implementation and scientific comparison

Authoring agent/tool: Codex, primary assistant.
Model / reasoning effort: unknown / unknown.
Date: 2026-11-02 (Asia/Singapore).
Source chat/session: 01a19cc2-af92-7d00-9f00-450f249f2c6c.
Contributors and roles: Primary assistant inspected the published definitions and existing pipeline, specified aggregation checks, and authored this review. Codex subagent `/root/evo_implementation`, verified requested model `gpt-6-luna`, reasoning `xhigh`, implements aggregation and tests. Codex subagent `/root/evo_diagnostics`, verified requested model `gpt-6-luna`, reasoning `xhigh`, implements and executes upstream discrepancy diagnostics.
Independence: Internal implementation review. The primary assistant directed implementation and is not an independent scientific validator; the diagnostic agent has a separate task within the same chat.
Attribution evidence: Current chat, explicit subagent configurations and file-write records. Primary model and reasoning effort are not independently verified.
Revision history: 2026-11-02, Codex, initial review; same-date completion added the executed results, input-integrity checks, discrepancy accounting and acceptance decision.

## Definition and scope

For a clump with at least one counted Class I or II candidate,

\[
N_{\rm YSO}=N_I+N_{II},\qquad
\overline C=\frac{N_I+2N_{II}}{N_I+N_{II}}=1+f_{II}.
\]

Maruccia's benchmark is 0 when the mean is at most 1.5, and 1 otherwise. Equivalently, target 1 requires strictly more Class II than Class I candidates. Ties belong to target 0. The arithmetic mean is a class-composition statistic; converting it into a physical age would require additional assumptions. Equal means can have very different support: one I plus one II and fifty of each both give 1.5. Counts therefore accompany every score. A clump with no selected YSOs has an undefined mean and target, rather than a value of zero. Benchmark target 0 is not an individual Class 0 designation.

The score has no new adjustable scientific parameter. The important choices concern which entities count and which clumps they are associated with. This run retains the existing v2 choices and reports their named alternatives. It does not change the source classifiers, parent selection, ellipse geometry or matching rules. Photometric feature aggregation, distance corrections, inferred ages, spatial clustering estimators and physical surface densities are outside this implementation.

The current input run explicitly states that scientific validation is pending. The new run can verify aggregation of those outputs; it cannot make the individual classifications or positional associations scientifically validated. The requested execution is consequently a provisional reconstruction and benchmark check. Final aggregate-label acceptance remains withheld while those prerequisites and the large reconstruction discrepancy remain unresolved.

## Counting and denominator decisions

| Decision | Implemented meaning and reason |
|---|---|
| Counting unit | One eligible entity per clump. Detection-ledger rows repeat an accepted group's label and cannot be summed as separate YSOs. |
| Multiple clump associations | Preserve the existing union of member links. An entity linked to two clumps contributes once to each; global unique entities and summed clump associations are reported separately. These are projected associations. |
| Class subtypes | Preserve the upstream mapping of I, embedded I and recovered I to 1, and II/transition disks to 2. No new subtype assignment occurs here. |
| Conflicts and unresolved identity | Follow the v2 primary exclusions. Named variants quantify the consequences without selecting the variant nearest the paper's totals. |
| Other populations | Retain contaminants, eligible non-excess, unclassified and withheld records separately. Eligible non-excess is not spectroscopic proof of a field star. |
| Population fractions | Retain `N_YSO/N_classified` as `delta_yso_classified`. Add `N_YSO/N_all_entities` as `delta_yso_all_entities`. The latter follows the paper's all-source denominator concept, but the unresolved-source inventory and entity definition remain reconstruction choices. Neither is a surface density. |
| Zero denominator | Preserve null ratios. Missing classification evidence is not a measured absence of physical YSOs. |
| Small populations | Report singleton, mixed-class and threshold-tie support. Do not impose an undocumented minimum-YSO cut or invent calibrated confidence intervals. |

These decisions are traceable to the [existing classification policy](../Policies/yso_classification_policy_v2.md), especially §§1, 4–6. No additional literature prescription is needed for the mean, tie handling or zero-denominator arithmetic. New physical interpretations would need separate scientific justification.

The exclusion diagnostics overlap: for example, an unclassified UKIDSS-only entity can also have counting eligibility false. Summing all diagnostic columns would double-count such records. `N_excluded_or_unclassified = N_all_entities - N_classified` is the combined remainder; the individual diagnostic columns describe its causes and related label states.

## Paper benchmark and reading guide

The published article is [Maruccia et al. (2025), Astronomy and Computing 53, 100985](https://doi.org/10.1016/j.ascom.2025.100985). The locally supplied journal PDF/text and the [arXiv HTML](https://arxiv.org/html/2506.08905v1) were inspected. The following are the specific passages relevant to this implementation:

| Passage | What it establishes |
|---|---|
| §3.3, journal pp. 3–4 | Evo-Stats population aggregation and the arithmetic mean of individual YSO classes. |
| §3.4, p. 4 | A catalogue with 6,940 populated clumps and 10,600 YSOs; the all-source denominator for the YSO fraction. |
| §5, p. 7, adjacent to Fig. 4 | A modelling sample of 6,079, reduced to 6,075 after four physical-feature NaNs; the 1.5 threshold and 3,552/2,523 target counts. |
| §3.4 and the M25 reference | Sensitivity-limit handling and distance-based extinction treatment differ from this project's current classifier inputs; details are delegated to a separate work listed as submitted in the journal reference list. |
| Data availability, p. 12 | The study data are described as confidential. |

The paper does not establish the selection linking the 6,940-object catalogue to the 6,079-object modelling sample in the inspected passages. The 861-object difference precedes the four stated NaN exclusions and must not be attributed to those four. Exact paper object IDs and a sample-selection manifest are unavailable in the inspected materials. Target fractions can therefore be compared descriptively, while exact sample replication remains unverified. The article's quoted total also does not resolve unique-source versus repeated overlapping-clump association accounting. Both reconstructed totals must remain visible.

## Discrepancy investigation

The existing native-classification funnel contains 5,257 GLIMPSE and 530 AllWISE Class I/II detections, totaling 5,787 before cross-survey entity reconciliation. These are survey detections, not 5,787 established distinct physical YSOs. This already shows that changing the averaging formula cannot by itself recover the paper's source census. The diagnostic run measures subsequent collapse, exclusions and overlap separately.

All 5,787 native YSO detections have at least one saved clump association; together they produce 5,851 distinct `(survey, source, clump)` links. Thus loss of all clump links for a native YSO is not the explanation in these saved inputs. Mapping these native links to entities, followed by the primary exclusions, gives the following accounting. Counts in the final three columns are entity-clump pairs; the second column measures links collapsed when changing from native detections to entities.

| Matching cell | Native links collapsed | Remaining entity-clump pairs excluded | Primary YSO entity-clump pairs |
|---|---:|---:|---:|
| A | 39 | 1,877 | 3,935 |
| B | 267 | 902 | 4,682 |
| C | 222 | 814 | 4,815 |
| D | 273 | 778 | 4,800 |

Each row satisfies `5,851 − collapsed − excluded = primary`. There are no primary YSO links without a same-clump native YSO member in this dataset. This empirically checks the effect of the accepted-member union for the selected YSOs; it does not establish physical membership.

The native route breakdown is 4,342 G09 Phase 1 selections, 915 G09 Phase 2 selections, 324 standard KL14 selections, 204 2MASS–WISE fallback selections and two W4 AGN-recovery selections. The existing `held_native` sensitivities reach 5,355–5,786 YSO links in 4,049–4,182 clumps, so relaxing this counting exclusion alone still leaves a large discrepancy. These variants can count unresolved counterparts separately and are not physical upper bounds or validated corrections.

The parent footprint contains 22,824 Elia rows, while the adopted geometry/matching sample has 17,596 parents. The 5,228 other parents are outside this run's assessed population. They must not be assigned zero YSOs. This selection difference is documented by the [preprocessing report](../Maps%20%26%20Catalog/Data%20Exploration%20and%20Visualization%20Scripts/Elia%202021%20Molinari%202016%20YSO%20preprocessing/README.md) and [accepted-parent report](../Maps%20%26%20Catalog/Data%20Exploration%20and%20Visualization%20Scripts/Elia%202021%20Molinari%202016%20accepted%20parent%20clump%20table/README.md). Without the paper's source IDs, its contribution to the discrepancy cannot be measured.

Other documented differences include catalogue-associated 2MASS rather than an implemented UKIDSS transformation, strict usable-photometry requirements, the existing Phase 2 extinction choices, unavailable genuine MIPS data, and withholding unresolved identities/conflicting classifications. These are candidate explanations for differences between pipelines. Their individual causal contributions relative to Maruccia have not been established. The current task quantifies available counting sensitivities without altering upstream scientific choices to force agreement.

## Execution evidence

The [versioned run](../Runs/2026-11-02_evo_stats_v1/README.md) recomputed all four cells and all seven existing classification/counting variants. All 28 serialized clump tables match the eight corresponding v2 metrics across all 17,596 parents: counts, classified/excluded support, mean, binary label and the original classified-source fraction. Counts match exactly; floating-point readback is compared at absolute tolerance `1e-12`. Every cell has unique entity keys and entity-clump pairs, no unknown labels, no orphan parent/entity links and no unlinked entities. The primary assistant reran seven new aggregation/integrity tests and all 27 existing v2 tests; all passed. The final script, tests and config hashes were checked against the new run's recorded hashes.

Primary results are below. I/II columns count entity-clump associations; the unique-entity total separately removes repeated associations across clumps.

| Cell | Clumps with YSOs | I links | II links | Total YSO links | Unique YSO entities | Target 0 / 1 | Singleton clumps | Ties at 1.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 3,129 | 2,127 | 1,808 | 3,935 | 3,893 | 1,770 / 1,359 | 2,524 | 212 |
| B | 3,656 | 2,579 | 2,103 | 4,682 | 4,633 | 2,134 / 1,522 | 2,893 | 272 |
| C | 3,742 | 2,666 | 2,149 | 4,815 | 4,765 | 2,196 / 1,546 | 2,938 | 286 |
| D | 3,732 | 2,651 | 2,149 | 4,800 | 4,748 | 2,186 / 1,546 | 2,937 | 287 |

Among labelled clumps, the target-0 shares are 56.57%, 58.37%, 58.69% and 58.57%, respectively, versus 58.47% computed from the paper's 3,552/6,075. The similarity of these proportions does not remove the population discrepancy: the primary reconstructed populated-clump counts are 46.08–54.91% below the paper's 6,940. The comparison is descriptive because the source populations and modelling subset are unresolved. Moreover, 78.51–80.66% of our labelled clumps have only one counted YSO, so their mean equals that single object's class. The support-count requirement is consequential here.

Detailed results are in [per-cell/variant summaries](../Runs/2026-11-02_evo_stats_v1/outputs/cell_variant_summary.csv), [paper comparisons](../Runs/2026-11-02_evo_stats_v1/outputs/paper_comparison.csv), [mean/support distributions](../Runs/2026-11-02_evo_stats_v1/outputs/cell_variant_mean_class_distribution.csv), [counting sensitivity](../Runs/2026-11-02_evo_stats_v1/outputs/cell_variant_sensitivity_comparisons.csv), [verification](../Runs/2026-11-02_evo_stats_v1/outputs/verification.json) and the [upstream diagnostic](../Runs/2026-11-02_evo_stats_v1/diagnostics/maruccia_population_diagnostic.json).

The diagnostic checks all 16 hashes recorded in the v2 execution provenance; they match, including classifier, pipeline, policy, parent table, source associations, native survey tables and matching ledgers. Seven of eight entries in the older G3 `outputs/input_hashes.json` match; its positional-policy entry differs. The updated G3 `provenance_hashes.json` explicitly records post-freeze policy edits and a revised hash, which matches the present file. Eleven relevant entries checked in that updated manifest match. The historical input-hash mismatch is retained as evidence rather than rewritten. This is not a full verification of every entry in the G3 archive manifest. The old v2 provenance does not hash the produced classification/entity outputs; the new run records their present hashes, which does not retroactively prove their historical integrity.

## Acceptance decision

The Evo-Stats arithmetic and its reproduction of the existing aggregation are verified on the saved inputs. The outputs remain provisional aggregate labels. Final scientific acceptance requires the pending individual-classification and positional-policy validation, plus a documented account of sample selection and classification differences sufficient to interpret the large shortfall. Obtaining the detailed M25 method or paper object/sample manifests would permit a direct comparison; otherwise any resulting dataset should be described as this project's reconstruction with explicitly different selection rules. No matching cell is promoted merely because its target proportions resemble the paper.
