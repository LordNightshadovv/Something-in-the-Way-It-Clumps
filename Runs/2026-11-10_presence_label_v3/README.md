# Presence label v3 (class zero)

**State:** executes proposed policy v3 ([`Policies/yso_classification_policy_v3.md`](../../Policies/yso_classification_policy_v3.md)). Policy v3 has not been reviewed by Codex, the added target has no dated decision record yet, and nothing here is scientifically validated. The upstream v2 classifications remain provisional.

Implemented by a Claude Sonnet subagent (model sonnet, effort xhigh) directed by Claude Opus 5.5 in Claude Code; date 2026-11-10; session ID unknown.

> **Warning.** `has_detected_yso = 0` means "no YSO selectable by the v2 GLIMPSE/AllWISE scheme at its quality thresholds". It does **not** mean starless or prestellar. Distance, extinction, crowding, saturation and survey depth all affect it. Every product that exposes this label must carry this warning.

## What this run does

For each positional cell A-D it adds a presence label to every one of the 17,596 parent clumps, using the v2 **primary** scenario, and runs sensitivities S0, S1 and S3 (S2 is the same table for A-D). It reads the v2 entity, link and detection tables, the Evo-Stats v1 `primary` and `held_native` clump statistics, and the upstream UKIDSS unique-source table. It writes only under `outputs/`. It recomputes every expected number in policy v3 section 3 from versioned inputs.

## Definitions

- `has_detected_yso` (nullable integer):
  - **1** if primary `N_YSO >= 1`.
  - **0** if primary `N_YSO == 0`, **and** `held_native` `N_YSO == 0`, **and** the clump links to no entity whose primary `label` is `branch_disagreement`, `discordant_selection`, `classification_conflict_class` or `classification_conflict_yso_vs_contaminant`.
  - **null** otherwise. A null is never promoted to 1.
- `presence_null_reason` (only when null): `possible_yso_unresolved` (`held_native` `N_YSO > 0`), `conflict` (at least one linked conflict entity), or `possible_yso_unresolved;conflict` when both apply. A clump with primary `N_YSO >= 1` is 1 and carries no reason, even if it also has unresolved or conflict entities.
- `N_possible_yso_unresolved` = `held_native` `N_YSO` minus primary `N_YSO`, for every clump (Evo-Stats v1 `*_held_native_clump_stats.csv` minus `*_primary_clump_stats.csv`). The run fails if any value is negative; none is (A max 5, B-D max 3).
- `N_conflict_entities`: linked entities with a conflict label (primary `label` column). `N_ukidss_only_entities`: linked UKIDSS-only entities.
- `N_I`, `N_II`, `N_YSO`, `mean_class`, `binary_class` are carried unchanged from the primary table and match the original v2 `cell_X_primary_clumps.csv` in all 17,596 rows of every cell.
- **UKIDSS-only entity:** `native_ids_json` is null and `entity_id` starts with `UKIDSS GPS DR8:`. The run requires both tests to agree. In the v2 entity tables these are the entities with no GLIMPSE or AllWISE detection, including held UKIDSS singletons, each with exactly one UKIDSS detection (checked directly against `detection_labels` for cells A and B; the run enforces the null-versus-prefix agreement in all four cells).
- `N_YSO_held_native` is an extra column kept for transparency (it makes `N_possible_yso_unresolved` reproducible). Like every v3 diagnostic column it must not be a model input (policy section 5).

### Ks and the bright-orphan rule (S1)

- Source: `Runs/2026-10-22_g3_matching_policy_validation_v1/crossmatch/unique_survey_detections/ukidss.parquet` (the unique-source table behind the v2 ledgers; 2,048,652 rows).
- That table has **no single `kAperMag3` column**. UKIDSS GPS gives two K measurements, `K_1AperMag3` and `K_2AperMag3`, and the retrieval README (`Maps & Catalog/.../ukidss_gps_dr8_wsa_crossid/README.md`) states that both are retained. No project document designates one as Ks.
- **Primary rule: Ks = the brighter (smaller) of the valid `K_1AperMag3` and `K_2AperMag3`.** `K_1` is valid for 1,681,547 rows and `K_2` for only 14,625. Reported alongside: `K_1` only.
- A value is missing if it is non-finite or `<= -99` (the WSA sentinel is -999999488). A missing Ks never triggers S1.
- Join: the UKIDSS-only entity id suffix equals `sourceID` and the `source_id` of the UKIDSS row in `cell_X_detection_labels.parquet`, which supplies `GU_candidate_count_within_radius`.
- Rule: a would-be-zero clump becomes null if it links to a UKIDSS-only entity with `GU_candidate_count_within_radius == 0` and Ks `< threshold` (strict). Primary threshold 12.0 mag, **provisional**. The justification against GLIMPSE 3.6 um completeness that policy v3 asks for **has not been done**. `ks_vs_glimpse_counterpart.csv` is raw material for it, not the justification.

## Results

All 17,596 parents are kept in every cell. Primary v3 presence labels:

| Cell | Parents | 1 | 0 | null | null: held_native>0 | of which also conflict | null: conflict only |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 17,596 | 3,129 | 13,366 | 1,101 | 1,053 | 1 | 48 |
| B | 17,596 | 3,656 | 13,285 | 655 | 404 | 8 | 251 |
| C | 17,596 | 3,742 | 13,297 | 557 | 332 | 5 | 225 |
| D | 17,596 | 3,732 | 13,281 | 583 | 317 | 7 | 266 |

"null: held_native>0" counts every null clump with `held_native` `N_YSO > 0`, including the "also conflict" clumps. "conflict only" is the policy's "null (conflict)" column.

### Reproduction of policy v3 section 3 (`outputs/verification.json`)

All 24 section 3 numbers match (parents, 1, 0, null held_native>0 and null conflict for each cell; plus the cell A rules): strict 0, UKIDSS-only ignored 27, UKIDSS-only and unclassified ignored 905, v3 13,366. Entity/link recomputation of `N_I`, `N_II`, `N_YSO` (primary) and `N_YSO` (`held_native`) reproduces Evo-Stats v1 exactly in all four cells. The comparison-rule definitions are in `config.json`; the 905 rule ignores UKIDSS-only entities and ignores entities that are count-eligible and `unclassified`, while counting-excluded entities and conflict labels still exclude.

### Sensitivities (change versus primary v3; the 1 count never changes)

| Cell | S0 strict UKIDSS: 0 (change) | S1 Ks<12: 0 (change) | S1 Ks<12: null | S3 no conflict exclusion: 0 (change) |
|---|---:|---:|---:|---:|
| A | 31 (-13,335) | 12,324 (-1,042) | 2,143 | 13,414 (+48) |
| B | 31 (-13,254) | 12,245 (-1,040) | 1,695 | 13,536 (+251) |
| C | 31 (-13,266) | 12,256 (-1,041) | 1,598 | 13,522 (+225) |
| D | 31 (-13,250) | 12,242 (-1,039) | 1,622 | 13,547 (+266) |

S2 is the table above. The 0 count is stable across cells (13,281-13,366); the null count is largest in A. Full counts for every variant are in `outputs/presence_summary.csv`.

**S0 does not give 0 zeros.** Policy v3 states that every parent has a UKIDSS-only entity, so S0 leaves 0 zeros. In the versioned inputs 17,560 of 17,596 parents (99.795%) do. The other 36 parents are the same in every cell: 35 have no UKIDSS GPS DR8 row at all in `crossmatch/source_clump_associations.parquet` (34 lie at Galactic longitude 46.96-47.72 degrees and one at 41.95 degrees, presumably a gap in UKIDSS coverage; coverage was not checked), and clump 7133 (longitude 13.9 degrees) has UKIDSS detections that all merged into GLIMPSE/AllWISE entities. 31 of those 36 are would-be zeros, so S0 leaves 31 zeros per cell. The check is recorded as a mismatch in `verification.json` (group `section4_S0_premise`), and the clumps are listed in `parents_without_ukidss_only_entity.csv`. S0 is still degenerate for practical purposes.

### S1 threshold scan (zeros removed, share of primary zeros; `outputs/s1_threshold_scan.csv`)

Ks = min(K_1, K_2):

| Ks < | A | B | C | D |
|---:|---:|---:|---:|---:|
| 10 | 269 (2.0%) | 269 (2.0%) | 269 (2.0%) | 269 (2.0%) |
| 11 | 564 (4.2%) | 563 (4.2%) | 563 (4.2%) | 563 (4.2%) |
| **12** | **1,042 (7.8%)** | **1,040 (7.8%)** | **1,041 (7.8%)** | **1,039 (7.8%)** |
| 13 | 2,647 (19.8%) | 2,641 (19.9%) | 2,644 (19.9%) | 2,639 (19.9%) |
| 14 | 6,028 (45.1%) | 6,004 (45.2%) | 6,012 (45.2%) | 6,001 (45.2%) |

Using `K_1` only changes the removed zeros by at most 2 per cell and threshold. The result depends strongly on the threshold, so the provisional 12.0 needs its justification before S1 is quoted as a conclusion. Presence-model metrics with and without S1 are not computed here (this run has no model).

### UKIDSS join completeness (`run_summary.json`, per cell)

All 2,048,652 UKIDSS detection rows map to the photometry table and the reverse; every UKIDSS-only entity joins to both a detection row and a photometry row (cell A: 1,818,551 of 1,818,551). Among cell A UKIDSS-only entities, 1,460,078 have a valid Ks and 358,473 have none (no K detection), which never triggers S1. Cell A `ks_vs_glimpse_counterpart.csv`: the fraction of UKIDSS detections with a GLIMPSE candidate in radius is 93% for Ks 10-12, 90% for 12-13, 83% for 13-14 and 54% for 14-15. It is not a completeness measurement, because sources outside GLIMPSE coverage and outside the matching radius also have a zero count.

## Reproduce

From the Astro x AI project root:

```sh
/Users/vold/opt/anaconda3/bin/python -m unittest discover -s Runs/2026-11-10_presence_label_v3/tests -v
/Users/vold/opt/anaconda3/bin/python Runs/2026-11-10_presence_label_v3/scripts/presence_label.py
```

The default processes cells A-D (about 4 minutes). `--cells A` selects a subset. The run fails on duplicate keys, unknown or null labels (including `invalid_metadata`, which policy v3 does not define), missing joins, an entity/link recomputation that disagrees with Evo-Stats, or a negative `N_possible_yso_unresolved`. It writes all outputs and exits with an error if any policy v3 section 3 number is not reproduced. A failed S0 premise is reported as a warning and in `verification.json`, not as a failure.

## Outputs

- `cell_{A-D}_presence_labels.csv`: `clump_id`, `has_detected_yso`, `presence_null_reason`, `N_possible_yso_unresolved`, `N_conflict_entities`, `N_ukidss_only_entities`, `N_bright_orphan_ukidss_ks12`, `N_I`, `N_II`, `N_YSO`, `mean_class`, `binary_class`, `has_detected_yso_s0_strict_ukidss`, `has_detected_yso_s1_ks12`, `has_detected_yso_s3_no_conflict_exclusion`, `N_YSO_held_native`. Nulls are empty cells.
- `presence_summary.csv`: counts of 1, 0 and null and change versus primary for primary, S0, S1 (Ks 10-14) and S3, per cell.
- `s1_threshold_scan.csv`: S1 at Ks 10-14 for both Ks rules, per cell.
- `ks_vs_glimpse_counterpart.csv`: GLIMPSE-candidate fraction by Ks bin (diagnostic).
- `parents_without_ukidss_only_entity.csv`: the 36 parents per cell that S0 cannot exclude, with the cross-check against the raw association table.
- `verification.json`: match or mismatch for every expected number, integrity receipts, and the S0 premise diagnostic. `run_summary.json`: all counts above plus join receipts. `provenance.json`: SHA-256 of inputs, code, tests, policy and outputs, with runtime versions. `tests.log`: the unit-test run.
- `config.json`, `scripts/presence_label.py`, `tests/test_presence_label.py` (31 tests on synthetic fixtures).

## Limits

- The S1 threshold is provisional and unjustified; S1 outcomes are sensitive to it.
- The Ks definition (brighter of `K_1` and `K_2`) is a documented choice, not a project-designated column. It matters little here (at most 2 clumps per cell and threshold versus `K_1` only).
- No presence-model metrics exist. Policy v3 section 7 items (decision record, independent review, Week 6 validation) remain open.
- Expected counts in policy v3 section 3 came from an ad hoc chat computation; this run is their first versioned reproduction.

## Provenance

Authorship: see the line near the top. The model, effort and session ID come from the task brief and cannot be verified by the run. This run does not modify any existing file, the upstream run, Evo-Stats, the policies or the review register.
