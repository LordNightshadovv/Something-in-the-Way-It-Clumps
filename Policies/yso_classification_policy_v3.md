# YSO classification policy v3 — clump presence label (class zero)

Author: Claude (Claude Code, desktop app). Model: Claude Opus 5.5 (`claude-opus-5-5`). Reasoning effort: unknown. Date: 10 November 2026. Source chat/session ID: unknown. Requested and directed by the user in chat; drafted by Claude. Not yet reviewed by Codex or validated scientifically.

**Status: proposed, not executed.** v3 amends [v2](yso_classification_policy_v2.md). Everything in v2 (photometry contract, G09/KL14 prescriptions, reconciliation, counting, A–D cells and named scenarios) stays in force unless this document changes it. No run implements v3 yet. Because it adds a new prediction target after the 11 October methodology freeze, it needs a dated decision record before execution.

> ## What v3 changes
>
> **1. Class zero (new presence label).** Every parent clump gets `has_detected_yso` ∈ {1, 0, null}. The model can then be applied to any clump, without first filtering for clumps known to have YSOs. The v2 `mean_class` and `binary_class` targets are unchanged and stay null for clumps without YSOs: a mean over zero objects is undefined, not 0.
>
> **2. Which unresolved sources exclude a clump (§2).** A clump with no counted YSO gets 0 only when none of its records could have become a counted YSO under a different identity or reconciliation decision. Otherwise its presence label is null: the clump is left out of presence training and evaluation. It never becomes 1. UKIDSS-only detections and mid-IR detections that are ineligible for every branch do **not** exclude a clump. Held, counting-excluded or conflicting records **do** exclude it if any native branch selected them as a YSO.
>
> **3. The cheap check, revised (§4).** The originally proposed strict check (every UKIDSS-only detection excludes a clump that would otherwise be 0) is degenerate: 17,560 of the 17,596 parents contain at least one UKIDSS-only entity, so it leaves only **31** clumps in the zero class in every cell (run `Runs/2026-11-10_presence_label_v3/`). The draft said 0; that was an unverified inference, corrected after the run. It is recorded here and replaced by a bright-orphan UKIDSS check, plus the A–D cell comparison.

## 1. Label columns

| Column | Defined when | Values | Source |
|---|---|---|---|
| `mean_class` | N_YSO ≥ 1 | (N_I + 2N_II)/(N_I + N_II) ∈ [1, 2] | v2 §4, unchanged |
| `binary_class` | N_YSO ≥ 1 | 0 if mean ≤ 1.5, else 1 | v2 §4, unchanged |
| `has_detected_yso` | see §2 | 1 / 0 / null | **new** |
| `presence_null_reason` | `has_detected_yso` null | `possible_yso_unresolved`, `conflict` | **new**, diagnostic |
| `N_possible_yso_unresolved` | always | count | **new**, diagnostic |

Do not combine these into one column with 0 standing in for "no YSOs". Each model part trains only on the rows where its own label is defined.

## 2. Presence rule

Use the v2 **primary** scenario of the positional cell being modelled.

- **1:** N_YSO ≥ 1 in the primary scenario.
- **0:** N_YSO = 0 in the primary scenario, **and** N_YSO = 0 in the `held_native` scenario, **and** the clump has no entity labelled `branch_disagreement`, `discordant_selection`, `classification_conflict_class` or `classification_conflict_yso_vs_contaminant`.
- **null:** every other clump.

**Rationale.** A zero must mean that the scheme found no YSO, not that the pipeline withheld one. A record **excludes** a clump without counted YSOs (0 → null, removed from presence training; never changed to 1) only if a different identity or reconciliation decision could have turned it into a counted YSO:

| Record type | Excludes the clump (0 → null)? | Reason |
|---|---|---|
| Counted contaminant, eligible non-excess | no | Resolved negative outcome |
| UKIDSS-only detection | no | The scheme has no NIR-only classifier (v2 §1), so no matching decision can make it a counted YSO |
| Mid-IR detection unclassified because it is ineligible for every branch, or failed the brightness cut | no | Its photometry, not its identity, prevents classification |
| Held or counting-excluded detection with **no** native YSO selection | no | Not a YSO under any resolution |
| Held or counting-excluded detection with a native YSO selection (`held_native` > 0) | **yes** | Resolution could add a YSO |
| Conflict or discordant entity | **yes** | One branch selected a YSO, or the classes disagree |

This drops the rule discussed in chat before 10 November, under which any unclassified mid-IR source excluded the clump. In cell A that rule leaves 27 zeros, because 203,541 GLIMPSE-only entities are unclassified, mostly from ineligibility.

**Scientific meaning.** `has_detected_yso = 0` means "no Class I/II candidate selectable by the v2 GLIMPSE/AllWISE scheme at its quality thresholds". It does **not** mean starless or prestellar. Distance, extinction, crowding, saturation and survey depth all affect it. Every product that exposes this label must carry that warning.

## 3. Diagnostic counts (existing v2 / Evo-Stats v1 outputs)

These were computed ad hoc on 10 November 2026 from `Runs/2026-10-25_yso_classification_v2/outputs/` (entities and links) and `Runs/2026-11-02_evo_stats_v1/outputs/` (`*_primary_clump_stats.csv`, `*_held_native_clump_stats.csv`). They come from the chat session, not from a versioned run, and must be reproduced by the implementing run.

| Cell | Parents | 1 | 0 | null (held_native > 0) | null (conflict) |
|---|---|---|---|---|---|
| A | 17,596 | 3,129 | 13,366 | 1,053 | 48 |
| B | 17,596 | 3,656 | 13,285 | 404 | 251 |
| C | 17,596 | 3,742 | 13,297 | 332 | 225 |
| D | 17,596 | 3,732 | 13,281 | 317 | 266 |

The cell A exclusion rules compared during drafting:

| Rule | Zeros in cell A |
|---|---|
| Strict: every unresolved record excludes, UKIDSS-only included | 0 |
| UKIDSS-only ignored, all other unresolved mid-IR records exclude | 27 |
| All `unclassified` ignored; held/counting-excluded/conflict always exclude | 905 |
| **v3 (§2): only possible-YSO records exclude** | **13,366** |

The zero class is about four times the size of the populated class, so models must handle class imbalance (§6). No parent has zero entities of any kind, so the "no infrared sources at all" case does not occur in this sample.

## 4. Sensitivity checks

**S0 — strict UKIDSS check (computed as a diagnostic only).** 17,560 of 17,596 parents (99.8%) have at least one UKIDSS-only entity, so letting them exclude clumps leaves 31 zeros in every cell. Those 31 are the same parents in every cell, and almost all lack any UKIDSS row, possibly from a footprint gap (unverified). They are listed in `Runs/2026-11-10_presence_label_v3/outputs/parents_without_ukidss_only_entity.csv`. S0 therefore tests UKIDSS coverage, not YSO presence.

**S1 — bright-orphan UKIDSS check (replacement cheap check).** A UKIDSS-only source bright in Ks should normally also be detected by GLIMPSE at 3.6 µm, whatever its nature. A bright one with no GLIMPSE counterpart therefore indicates local GLIMPSE saturation, confusion or a masked area, where a YSO could also have been missed. In S1, a zero becomes null if the clump contains a UKIDSS-only source with Ks brighter than a threshold.

- Provisional threshold: Ks < 12 mag. Before the run, justify it against GLIMPSE 3.6 µm completeness in the survey area.
- Requires the UKIDSS Ks column from the upstream unique-source table. It is not in the v2 entity outputs.
- Ks definition (user decision, 10 Nov 2026): the brighter of the valid `K_1AperMag3` and `K_2AperMag3` (2" aperture). These are the two GPS K-band epochs (Lucas et al. 2008; the column pair is used the same way by Contreras Peña et al. 2017). Only about 14,600 sources have a second epoch. Taking the brighter epoch can only trigger S1 more often, so it errs toward excluding zeros. Large-amplitude variables are rare, and K_1-only differs by at most 2 zeros per cell and threshold.
- Report the number of zeros removed and the presence-model metrics with and without S1.

This also gives a data-driven answer to "where was GLIMPSE saturated or confused?" without a separate mask product.

**S2 — positional cells.** Report presence counts and presence-model results for A–D (A is the reference, as in v2). The 0 count is stable across cells (13,281–13,366). The null count is not: it is largest in A.

**S3 — conflict exclusion off.** Conflict entities no longer exclude a clump, as a check on how much the 48–266 conflict clumps matter.

If the modelling conclusions hold across S1–S3, report the zero definition as insensitive to these choices. If they do not, report the difference and do not select a variant to match expectations.

## 5. Inputs and leakage

The presence label is derived from point-source classification. Model inputs therefore must not include anything derived from point sources inside the clump ellipse: colours, spectral indices, source counts, `N_all_entities`, `N_classified`, `delta_YSO`, or any v3 diagnostic column. A crowding covariate, if used, must come from an annulus outside the ellipse.

Allowed: Elia 2021 clump-catalogue properties, including the 70 µm protostellar flag, and distance. Confirm from the catalogue column notes whether that flag uses only 70 µm. Treat L/M, and the flag if it uses 21–24 µm, as having partial band overlap with the YSO classification. Run a with/without check.

Validation of the zero class should use information the model never saw: for example, compare predicted zeros with a deeper or independent YSO catalogue such as SPICY (Kuhn et al. 2021), and compare predictions with external evolutionary tracers (masers, radio continuum, ATLASGAL/RMS). A tracer used for validation must not also be an input.

## 6. Modelling implications (guidance, not part of the label rule)

- Use a two-part (hurdle) setup: part A predicts `has_detected_yso`; part B predicts `binary_class` (and optionally `mean_class`) where defined. Report them separately and combined.
- Use the same region-aware split IDs for both parts. Each part uses its own defined rows, so part A sees about 16,500 clumps and part B about 3,100 (cell A).
- No new architecture is needed: two catalogue models or one per part, and two heads on the frozen CNN or fusion embedding.
- Handle the roughly 4:1 imbalance with class weighting and report balanced metrics (PR-AUC, balanced accuracy), not plain accuracy.
- 78–81% of labelled clumps have one counted YSO (Evo-Stats v1), so part B labels are noisy. Keep N_YSO for weighting and analysis.

## 7. Pending

- Dated decision record for adding the target after the freeze.
- Implementation and tests: add the §1 columns to the aggregation; reproduce §3; run S1–S3.
- Codex or independent review of this policy.
- Week 6 scientific validation from v2 §6 still applies. Nothing here validates the classifications or memberships.

## Revision history

- 2026-11-10, Claude: initial v3 draft.
- 2026-11-10, Claude: replaced the term "block a zero" with "exclude the clump (0 → null)" at the user's request for clarity; rename `presence_block_reason` → `presence_null_reason`. No rule changed.
- 2026-11-10, Claude: corrected the S0 premise after the v3 run (31 zeros per cell, not 0). No rule changed.
- 2026-11-10, Claude: recorded the user's Ks definition for S1 (brighter of K_1/K_2), with literature basis.
