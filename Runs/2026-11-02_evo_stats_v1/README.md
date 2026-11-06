# Evo-Stats v1 — independent clump-population statistics

**State:** arithmetic recomputation of the provisional 25 October YSO-classification outputs. Upstream source labels remain explicitly provisional; the scientific validation scheduled for Week 6 is still pending. Matching and classifier choices are unchanged.

This run counts canonical entities through the upstream `entity_clump_links` tables. A source label repeated on member rows in `detection_labels` is never summed. One entity can contribute one link to each of several clumps, so global unique-entity totals and the sum of clump memberships are reported separately.

## Executed result

The full run completed for cells A–D. All **28 serialized cell × variant aggregates** matched the upstream v2 CSVs across class counts, classified/excluded support, means, binary targets and `delta_YSO`. This confirms arithmetic agreement only. Source classifications remain provisional and scientific validation remains pending.

Primary-variant support from those provisional labels:

| Cell | Class I links | Class II links | Total YSO links | Unique linked YSOs | Binary 0 | Binary 1 | Single-YSO clumps | Mean 1.5 ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 2,127 | 1,808 | 3,935 | 3,893 | 1,770 | 1,359 | 2,524 | 212 |
| B | 2,579 | 2,103 | 4,682 | 4,633 | 2,134 | 1,522 | 2,893 | 272 |
| C | 2,666 | 2,149 | 4,815 | 4,765 | 2,196 | 1,546 | 2,938 | 286 |
| D | 2,651 | 2,149 | 4,800 | 4,748 | 2,186 | 1,546 | 2,937 | 287 |

Each cell retains all 17,596 parent clumps. YSO link totals can exceed unique linked YSO entities when an entity links to more than one clump. Binary 0 includes exact 1.5 ties.

## Reproduce

From the Astro x AI project root, with Python, pandas, NumPy and pyarrow installed:

```sh
/Users/vold/opt/anaconda3/bin/python -m unittest discover -s Runs/2026-11-02_evo_stats_v1/tests -v
/Users/vold/opt/anaconda3/bin/python Runs/2026-11-02_evo_stats_v1/scripts/evo_stats.py
```

The default recomputes cells A–D and all seven upstream variants. `--cells A` selects a subset; a subset receipt is not a complete four-cell verification. Outputs are written only under this run’s `outputs/` directory.

## Definitions

- Class I-like labels (`Class I`, `Class I*`, `Class I recovered`) contribute to `N_I`; Class II-like labels (`Class II`, `Class II TD`) contribute to `N_II`.
- `N_YSO = N_I + N_II`. `mean_class = (N_I + 2 N_II) / N_YSO`; it is null for zero YSOs.
- Maruccia’s binary convention is 0 for a mean at or below 1.5 and 1 above 1.5. An exact tie at 1.5 is class 0. Zero-YSO clumps keep a null binary target.
- `N_all_entities` is the number of unique entity-clump links, including entities whose class is unclassified, rejected or not counted by a variant. It is the descriptive denominator for `delta_yso_all_entities = N_YSO / N_all_entities`, analogous in form to Maruccia’s reported YSO share of all source types within a clump. Because upstream identities and labels are provisional, this is not a validated object fraction or a physical surface density.
- `N_classified` follows the v2 operational denominator: counted I/II labels, contaminants and `eligible_non_excess`. `delta_yso_classified` retains the upstream diagnostic `N_YSO / N_classified`; it is deliberately named separately from the all-entity fraction. Both fractions are null when their denominators are zero.
- Counted labels honor each v2 variant’s entity-level `count_eligible` rule, except `held_native` (all entities are eligible) and `held_glimpse` (uses `held_glimpse_eligible`).

## Outputs

- `cell_{A-D}_{variant}_clump_stats.csv`: per-parent I/II support, total YSOs, class mean, binary target, all-entity and classified denominators, class fractions, tie flag, and excluded/contaminant/unclassified support. Every source parent clump is retained, including zero-link and zero-YSO rows.
- `cell_variant_summary.csv`: per-cell/variant class-target distribution, zero/single/multiple-YSO support, tie counts, unique YSO entities, YSO entity-clump links, multi-clump memberships, contaminants, non-excess labels and excluded categories.
- `cell_variant_yso_support_distribution.csv`: number of parent clumps at each `N_YSO` support value.
- `cell_variant_mean_class_distribution.csv`: clump counts by exact `(N_I, N_II)` support, resulting mean and binary target.
- `cell_variant_sensitivity_comparisons.csv`: target availability changes and binary flips against `primary` on the common labelled clump set.
- `paper_comparison.csv`: machine-readable paper-reported counts alongside the closest current counts, raw arithmetic deltas and explicit non-comparability qualifiers. The numbers are diagnostic and do not imply a successful population match.
- `verification.json`: independent comparison against every original v2 clump CSV metric (`N_I`, `N_II`, classified/excluded support, `N_YSO`, mean, binary target and `delta_YSO`) for all selected cells and variants, plus key/label integrity counts.
- `run_summary.json`: arithmetic-run status and inherited source-validation status.
- `provenance.json`: SHA-256 hashes of the parent table, policy, v2 code/config, upstream entity/link tables and reference aggregate CSVs, plus runtime and authorship provenance.

Diagnostic columns describe overlapping filters and labels. For example, `N_unclassified_labels` can overlap `N_counting_rule_excluded`; do not add these columns together. `N_excluded_or_unclassified` is the combined complement of `N_classified` for that clump.

Any duplicate entity or entity-clump key, unknown label, missing entity join, or linked clump outside the source parent table stops the run. A disagreement with an upstream aggregate writes a mismatch receipt and exits with an error; the output is not reported as an accepted reconciliation.

## Comparison to Maruccia et al. (2025)

The local captured paper text reports 6,940 clumps and 10,600 YSOs in §3.4. Section 5 separately reports 6,079 starting clumps, four removed for NaN physical features (6,075 final), and binary target counts 3,552/2,523. These figures define separate paper populations and should not be assumed to share a denominator. This run’s 17,596 source-parent universe and provisional classifications are not automatically like-for-like with either paper population. The arithmetic comparison and explicit population qualifiers are in [`paper_comparison.csv`](outputs/paper_comparison.csv). Consult the [source-population diagnostic](diagnostics/maruccia_population_diagnostic.json) and [Codex Evo-Stats review](../../Reviews/2026-11-02_codex_evo_stats_review.md) before accepting a paper comparison.

## Provenance

Implementation author: `/root/evo_implementation` (Codex agent; `gpt-6-luna`, xhigh reasoning, verified task configuration). Source chat: `01a19cc2-af92-7d00-9f00-450f249f2c6c`. The primary agent supplied the scope and published-paper reconciliation direction. This implementation does not edit the classifier, matching policy, prior run, paper source text or review register.
