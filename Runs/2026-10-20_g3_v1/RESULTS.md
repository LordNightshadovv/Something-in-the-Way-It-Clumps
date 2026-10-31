# Completed G3 run — 20 October 2026

G3 filtering and the full downstream provisional cross-survey match were rerun successfully. Original E0 outputs, original scripts/configuration and the accepted parent table remain unchanged, verified by SHA-256.

## Geometry and sample

Same 17,596 accepted parent clumps and 23,039,524 original retrieval pairings. G3 uses Galactic west toward north for stored axis A, preserving A/B order. All parent geometries are finite; no input pairing was assigned an invalid/unmatched-geometry status. See [decision and evidence](DECISION.md).

## Ellipse membership

| survey         |   input_pairings |   E0 retained |   G3 retained |   added |   removed |   unchanged_inside |   G3 unique IDs |
|:---------------|-----------------:|--------------:|--------------:|--------:|----------:|-------------------:|----------------:|
| GLIMPSE I      |          2701972 |        285544 |        284690 |   33999 |     34853 |             250691 |          283213 |
| AllWISE        |           419366 |         46150 |         46079 |    5312 |      5383 |              40767 |           45801 |
| UKIDSS GPS DR8 |         19918186 |       2068488 |       2059650 |  246631 |    255469 |            1813019 |         2048652 |

Total retained G3 pairings: 2,390,419. Added 285,942; removed 295,705; 581,647 pairings change membership. The small net difference conceals many exchanged boundary memberships.
Every original pairing was compared by survey, exact source ID and clump ID. `changed_memberships.parquet` gives both q values and the 1-based record in the combined retrieval index. Pairing counts are not unique-star counts.

## Downstream output comparison

| Product | Historical E0 rows | G3 rows |
|---|---:|---:|
| provisionally_accepted_associations | 269,777 | 268,794 |
| ambiguous_and_blended_candidates | 573,383 | 571,362 |
| provisional_multiwavelength_sources | 233,931 | 232,934 |
| unresolved_three_survey_groups | 17,479 | 17,479 |
| unmatched_detections | 1,868,896 | 1,858,910 |
| coverage_limited_cases | 0 | 0 |

Pair radii and matching logic were held fixed. Candidate-only pools, ambiguity/blend competition and all six shifted controls were recomputed. These outputs remain provisional positional associations, not independently verified identities or physical membership. Multiwavelength group IDs are run-local; compare runs by their survey/source-ID members, not by the MW group number.

| Pair | Fixed radius (arcsec) | Strict primary edges | Shifted-control mean | Across-run SD |
|---|---:|---:|---:|---:|
| GLIMPSE I__UKIDSS GPS DR8 | 1 | 247,558 | 4.766% | 2.123% |
| GLIMPSE I__AllWISE | 2 | 20,741 | 2.569% | 1.120% |
| UKIDSS GPS DR8__AllWISE | 1.2 | 495 | 4.900% | 1.995% |

Shifted-control fractions describe populations under the control assumptions. They are not per-source probabilities. The four 30-arcsec shifts are symmetric; the two 45-arcsec shifts are east/north only, so the full six-shift set is not fully direction-balanced. Full threshold sweeps and caveats are in [crossmatch report](crossmatch/crossmatch_report.md).

## Verification and manual exercise

- 180 independent synthetic geometry cases, a 25,000-row-per-survey pilot, and full filter accounting/readbacks passed.
- Seven existing matching-function tests passed against the versioned matcher. Fifteen exact DataFrame comparisons against historical functions passed for a rank-based second-nearest extraction optimization; 17 other functions remain unchanged. Completed G3 candidate pools were checkpointed and reused after this performance change; pairwise/control diagnostics were recomputed.
- 19 downstream Parquet files read back; unique IDs and accepted pair reciprocity, blend flags, radii and one-to-one constraints checked.
- 60 accepted separations independently recomputed; maximum discrepancy 1.11e-11 arcsec.
- 8 historical files passed unchanged SHA-256 checks.
- Regenerated 16 manual cases with 32 observed cached images. All 21,877 displayed source coordinates/memberships reconcile with saved G3 output; each retained record has an actual file/row locator.
- Original-row spot checks passed for 64 IPAC rows and 25 UKIDSS records; 48 historical counts and 13 parent candidate-distance pairs also passed.
- Calculation answers and new G3 retention/cross-survey results remain reveal-gated. Start with C01, then C07, C09, C11 and C14–C15. Your manual judgments remain to be recorded.
- Web verification uses static link/structure checks, JavaScript interaction checks and localhost HTTP readback. No rendered browser QA is claimed.

The new walkthrough is `Reviews/2026-10-20_g3_manual_clump_review/index.html`; see [server instructions](README.md). The historical walkthrough is preserved. Future G3 work should use this run's configuration and products; historical root entrypoints were not silently switched.
