# Matching and exception policies — review copy

Prepared 22 October 2026 from local code, saved diagnostics and direct G3 Parquet readbacks. This consolidates implemented behavior and remaining scientific choices for discussion with Claude. It is not final paper text or a new scientific approval. No pipeline rules or catalogs were changed.

## 1. Three distinct operations

1. Elia 2021 to Molinari 2016 PMW: recover a candidate 350 μm geometry record for a parent clump.
2. Infrared source to clump: assess projected inclusion in the adopted 350 μm FWHM ellipse.
3. GLIMPSE I / AllWISE / UKIDSS GPS DR8: identify provisional counterparts across infrared catalogs.

Neither projected inclusion nor positional counterpart acceptance establishes physical clump membership or YSO class.

## 2. Parent geometry recovery

In the selected footprint there are 22,824 Elia rows: 677 exact DESIGNATION_350–PMW Name controls and 22,147 without exact matches. The working parent sample contains 677 exact plus 16,919 selected positional candidates = 17,596 clumps.

For positional recovery, query positions come from Galactic coordinates encoded in DESIGNATION_350, not the Elia band-merged centre. Let d1/d2 be nearest/second-nearest PMW separations. The implemented selection is:

- d1 ≤ 5 arcsec; d2 > 5 arcsec.
- d2/d1 ≥ 2 and d2−d1 ≥ 5 arcsec.
- Mutual nearest relative to all valid Elia footprint positions, including exact controls.
- PMW row not claimed by an exact match.
- No other unmatched Elia row anywhere in the analyzed sample shares that nearest PMW row, even if that other row lies outside 5 arcsec.
- d1/[max(FWHMA,FWHMB)/2] ≤ 1 as a circumscribed size-scale check, not an ellipse-membership test.

Why 5 arcsec? It was the largest tested radius with zero within-radius many-to-one collisions and only one case with a second PMW candidate within the radius. The separation distribution has no sharp knee; ratio and gap cuts are operational conservative choices, not calibrated purity thresholds. Exact-name coordinate offsets partly reflect designation rounding and must not be used as independent validation of positional candidates.

Actual exceptions: 52 many-to-one nearest-assignment groups involving 104 rows at unrestricted distance; one nearest PMW row already exact-claimed, at 25.75 arcsec. Within 5 arcsec: zero collision rows, one second-candidate ambiguity. The stricter any-distance collision rule excluded 29 otherwise within-radius rows; near-tie gates referred 13 otherwise eligible rows to review. Do not add overlapping rejection counts without examining row identities.

Final diagnostic categories: 16,919 selected isolated candidates; 5,125 ambiguous/unconfirmed; 103 distant. The latter 5,228 were excluded from the working parent sample, not assigned substitute geometry or declared starless. The accepted table has unique Elia IDs and PMW rowids.

IMPORTANT unresolved provenance issue: the existing parent README and positional diagnostic explicitly state that isolation and proximity do not prove the same extracted-source identity across catalog products. G3 settles how to interpret the adopted Molinari geometry; it does not independently settle which Elia source that geometry belongs to. Review whether the evidence supports the transfer and how to describe its limitations before finalizing the paper.

## 3. Source–clump inclusion and missing geometry

Retrieve within 65 arcsec of the adopted PMW centre, then apply the exact fitted ellipse. The enclosing circle is retrieval preselection, not the final association boundary. In the G3 run, F/G are local Galactic west/north offsets from PMW centre; P is raw PA; a=FWHMA/2 and b=FWHMB/2, preserving stored axis order:

u = F cos(P) + G sin(P)
v = −F sin(P) + G cos(P)
q = (u/a)^2 + (v/b)^2

Keep q ≤ 1, with the implementation's 5e-10 numerical boundary tolerance. The tolerance is numerical, not an astrophysical uncertainty margin. G3 is adopted for this Molinari product, not automatically for another catalog. No circular replacement, axis sorting, or beam-sized substitute is used.

All 17,596 working parents have valid finite positive geometry. All 22,147 nearest PMW candidates in the diagnostic had valid geometry too. No invalid/unmatched-geometry cases occurred among the G3 filtering inputs. Failure to recover a defensible counterpart is distinct from a missing numerical A/B/PA value.

Implemented exception behavior: missing required columns cause an error. Invalid row geometry is flagged; pairings receive invalid_clump_geometry, unmatched_clump_id, missing_source_id or invalid_source_coordinates as applicable, with undefined q and not retained. Status/rejection accounting distinguishes these from computed outside-ellipse rows. Scientifically, such a clump is unassessed, not a clump with zero infrared members. This run does not empirically exercise a real missing-geometry parent.

Missing survey detections/coverage and missing photometric bands are separate issues, not missing geometry. A zero-row coverage_limited_cases output only describes the matcher's downloaded-search-footprint test; it does not establish complete astronomical survey coverage or sensitivity.

## 4. Repeated detections and duplicate handling

Direct readback of retained G3 tables on 22 October:

| Survey | Retained source–clump rows | Unique source IDs | IDs associated with >1 clump | Repeated identical source–clump pairs |
|---|---:|---:|---:|---:|
| GLIMPSE I | 284,690 | 283,213 | 1,476 | 0 |
| AllWISE | 46,079 | 45,801 | 277 | 0 |
| UKIDSS GPS DR8 | 2,059,650 | 2,048,652 | 10,991 | 0 |

These shared IDs are not automatically erroneous duplicate stars: overlapping ellipses can contain the same detection. Preserve every retained source–clump relationship. For cross-survey matching, consolidate to one row per survey/native source ID, taking the stable first occurrence and retaining association counts. Do not deduplicate merely because coordinates are close. The matcher works globally on unique selected detections; it does not require equal clump membership lists.

The consolidation code flags differences in RA/Dec among records sharing an ID. Direct readback finds zero such coordinate conflicts in all three unique-source tables. This is not a check of every photometric field. The flag is not itself an acceptance veto; resolving conflicting metadata should be specified before applying this implementation to new data. Repeated identical pairs would be preserved by consolidate, not automatically removed there; current inputs have zero, so keep the upstream integrity check.

## 5. Infrared counterpart rules (provisional)

| Pair | Radius |
|---|---:|
| GLIMPSE–UKIDSS | 1 arcsec |
| GLIMPSE–AllWISE | 2 arcsec |
| UKIDSS–AllWISE | 1.2 arcsec |

Accept only primary-to-primary pairs within radius, reciprocal nearest, with exactly one candidate per endpoint within that radius, and no possible_blend flag. Competing candidates from outside retained ellipses are included using the original 65-arcsec retrievals; excluding them would manufacture uniqueness at ellipse edges. Auxiliary detections are comparison candidates, not silently promoted into the primary sample.

For WISE pairs, possible_blend means at least two higher-resolution counterparts within 5 arcsec, regardless of the smaller acceptance radius. This is a conservative blend-risk flag, not proof of blended flux. No automatic deblending or dividing WISE photometry is performed.

Radii were held fixed during the G3 rerun, not newly optimized. Selected-radius shifted-control means: GU 4.766%, GA 2.569%, UA 4.900%, with across-shift SD 2.123, 1.120, 1.995 percentage points. These are population control estimates, not source-specific probabilities. Four 30-arcsec shifts are symmetric; the extra two 45-arcsec shifts are east/north only. The older generated crossmatch report's word “balanced” is too broad. Inspect all thresholds, density dependence, coverage and completeness before adopting final radii.

No epoch/proper-motion propagation is applied. Catalog position errors and coordinate conventions have limitations recorded in the crossmatch report, including missing per-source UKIDSS positional uncertainties in this downloaded product.

## 6. Actual ambiguous/unmatched outputs and treatment

Direct G3 readback:

- 268,794 provisionally accepted pair edges.
- 571,362 rows in ambiguous_and_blended_candidates: 137,367 ambiguous_or_possible_blend; 433,995 candidate_only_outside_ellipse_neighbor.
- The latter includes auxiliary boundary neighbours beyond the pair acceptance radius. Thus the total is NOT 571,362 ambiguous stars or plausible within-radius alternatives. Rows are pair edges; distinct-source counts differ.
- 232,934 provisional multiwavelength groups.
- 17,479 unresolved three-survey groups, all missing_pairwise_support; zero unresolved_conflict groups in this run.
- 1,858,910 unmatched primary detections: 1,591,874 no_accepted_counterpart_in_covered_downloaded_search and 267,036 ambiguous_candidate_only.

Unresolved candidate pairs are saved separately, not forced into accepted photometry. A three-survey group requires consistent pairwise support: an accepted G–U and U–A chain does not suffice without an accepted G–A edge. Components with repeated surveys would also be withheld. Accepted individual pair edges can remain in their table even when a three-survey component is withheld; these counts are not disjoint populations to sum.

Unmatched means no accepted counterpart under this search/policy, not no counterpart anywhere or no usable classification. Single-survey detections must remain available to later classification when their bands suffice. Classification and missing-band rules are not finalized by this matching pipeline.

Example already reviewed: U167, UKIDSS 438401607902, has a GLIMPSE neighbour SSTGLMC G012.9838+00.3495 at 4.089185 arcsec. Candidate output record 273084; unmatched record 166241. It is beyond GU's 1-arcsec radius, saved as an outside-ellipse candidate neighbour, not an accepted identity. null possible_blend is unspecified, not false. An entirely empty walkthrough crossmatch object means no records found in these linked output categories, not proof of absence of any counterpart.

## 7. Review questions for Claude and the user

1. Does cross-product provenance adequately justify the 16,919 geometry transfers? Separate this from PA-convention evidence.
2. Is the any-distance parent-collision veto unnecessarily conservative? Are ratio/gap cuts justified for our goal? Quantify resulting selection bias before relaxing anything.
3. What completeness–contamination trade-off justifies each infrared radius? Assess crowding, offsets, epochs and blend assumptions rather than borrowing the FIR beam width.
4. Is the 5-arcsec WISE blend veto appropriate, and is requiring all three pair edges too conservative? Keep alternatives explicit; do not silently relax rules.
5. Define final statuses distinguishing outside-radius auxiliary neighbours, within-radius competitors, blends, coverage-limited and genuinely unmatched-under-policy sources.
6. Confirm future handling of conflicting same-ID metadata and missing geometry; do not interpret unavailable geometry or non-detections as zero population.
7. Decide how shared memberships affect clump aggregation and region-aware train/test splitting to prevent leakage; preserving memberships is not a final physical assignment rule.
8. Complete representative manual checks. No automatic rerun or policy change is authorized by this document alone.

## Evidence and executable sources (paths relative to project root)

- Runs/2026-10-20_g3_v1/RESULTS.md — G3 counts, controls and verification.
- Runs/2026-10-20_g3_v1/DECISION.md — G3 evidence, primary-paper links and coordinate definition.
- Runs/2026-10-20_g3_v1/matching_config_g3.yaml — actual thresholds and paths.
- Runs/2026-10-20_g3_v1/scripts/filter_catalogs_g3.py — geometry validation and q calculation.
- Runs/2026-10-20_g3_v1/scripts/crossmatch_surveys_g3.py — consolidate, candidate competition, grouping and unmatched status behavior.
- Runs/2026-10-20_g3_v1/crossmatch/crossmatch_report.md — radius sweeps, coverage/astrometry caveats and controls; note correction to “balanced” above.
- Runs/2026-10-20_g3_v1/crossmatch/ — actual Parquets and threshold/control CSVs.
- Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/README.md — parent construction and provenance warning.
- Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 unmatched nearest-neighbor diagnostics/outputs/run_report.md — full parent screen and rejected categories.
- Reviews/2026-10-10_preprocessing_pipeline_review.md — earlier Claude critique; historical E0 counts must not be substituted for G3 counts.

The numerical exception counts above were independently re-counted from current G3 Parquets for this review; parent-selection counts are from the saved diagnostic report. No new literature search was performed for this consolidation.
