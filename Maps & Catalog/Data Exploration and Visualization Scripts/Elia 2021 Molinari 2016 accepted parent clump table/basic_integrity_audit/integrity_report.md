# Basic catalog integrity audit

**Status: conditionally ready.**

This audit checks parent-key integrity, repeated source–clump associations, source consistency, coordinates, ellipse membership, query-centre provenance, retrieval row reconciliation, and UKIDSS batch evidence. It performs no cross-survey matching or YSO classification.

## Inputs and field mapping

Parent table: `/Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv` (17,596 rows). It has 17,596 unique clump IDs, 0 rows with duplicate clump IDs, 0 PMW rowid groups assigned to multiple clumps, and 0 PMW name groups assigned to multiple clumps. Exact-name and provisional positional parent match counts: `{"exact_name": 677, "positional_strong": 16919}`. Exact `exact_name` controls and `positional_strong` candidates remain distinct. Source IDs are compared in their native text/integer representation without numeric rounding, trimming, case folding, or suffix rewriting.

| Survey | Source ID | Source coordinates | Uploaded retrieval centre | Parent ellipse fields |
|---|---|---|---|---|
| GLIMPSE I | `designation` | `ra`, `dec` | `ra_01`, `dec_01` | parent `clump_id`, `pmw_ra`/`pmw_dec`, `FWHMA`, `FWHMB`, `PA` |
| AllWISE | `designation` | `ra`, `dec` | `ra_01`, `dec_01` | parent `clump_id`, `pmw_ra`/`pmw_dec`, `FWHMA`, `FWHMB`, `PA` |
| UKIDSS GPS DR8 | `sourceID` | `RA`, `Dec` | `upload_RA`, `upload_Dec` | parent `clump_id`, `pmw_ra`/`pmw_dec`, `FWHMA`, `FWHMB`, `PA` |

IRSA `clump_id_01` is the uploaded clump identifier; the filtered products also carry canonical `clump_id`. UKIDSS carries source `RA`/`Dec` separately from the submitted centre `upload_RA`/`upload_Dec`. Source coordinates were never substituted for upload centres. Parent RA/Dec are J2000 decimal degrees; calculations treat these values as ICRS coordinates. The available documentation and values support that operational interpretation, but do not establish exact J2000/ICRS frame equivalence independently.

## Per-survey counts

| Survey | retrieval associations | ellipse-filtered associations | unique sources | clumps | identical duplicate copies | conflicting duplicate copies | missing parents | invalid source coords | invalid geometry associations | retained q failures | shared source IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLIMPSE I | 2701972 | 285544 | 284309 | 17537 | 0 | 0 | 0 | 0 | 0 | 0 | 1235 |
| AllWISE | 419366 | 46150 | 45911 | 16264 | 0 | 0 | 0 | 0 | 0 | 0 | 239 |
| UKIDSS GPS DR8 | 19918186 | 2068488 | 2059419 | 17561 | 0 | 0 | 0 | 0 | 0 | 0 | 9068 |

The duplicate key is `(survey, source_id, clump_id)`. Exact duplicate copies require identical full association values after excluding only transfer IDs (`batch_id`, `upload_ID`); conflicting keys have differing association values. Only exact duplicate copies would be eligible for a separate versioned working copy. No input was modified and no duplicate was automatically removed. Shared-source counts represent one source ID associated with multiple clumps in the same survey; those associations are retained.

## Coordinate and geometry checks

Independent spherical offsets use Astropy `SkyCoord.spherical_offsets_to` and `separation` with RA wrapping. The audit computes `q=(x_A/(FWHMA/2))²+(y_B/(FWHMB/2))²` with unswapped catalog A/B ordering. The outside-membership tolerance is `q > 1 + 5e-10`; saved-q comparison tolerance is absolute difference `1e-08`. Boundary values within the membership tolerance are snapped to 1. The filter implementation follows PA north through east along axis A, matching the project's existing interpretation; the catalog documentation calls PA the position angle of the fitted ellipse but does not literally verify the PA ray as axis A. Successful synthetic tests therefore test implementation consistency, not independent confirmation of the astronomical convention.

| Synthetic case | q | pass |
|---|---:|---|
| centre | 0 | True |
| interior_nonboundary | 0.249999999937 | True |
| A_boundary | 1 | True |
| B_boundary | 1 | True |
| A_outside | 1.0201 | True |
| B_outside | 1.02009999987 | True |
| A_smaller_east_A_axis | 1 | True |
| A_smaller_north_B_axis | 1 | True |
| RA_wrap_crossing | 0.625000000235 | True |

Retrieval-cone containment uses the saved upload-center tables and requires center separation from PMW center plus the larger semi-axis to be <= 65 arcsec (numerical tolerance 1e-08 arcsec).

| Survey | upload rows | unique clumps | max centre offset (arcsec) | max offset + semi-major (arcsec) | contained |
|---|---:|---:|---:|---:|---|
| GLIMPSE I | 17596 | 17596 | 0 | 59.3300018 | True |
| AllWISE | 17596 | 17596 | 0 | 59.3300018 | True |
| UKIDSS GPS DR8 | 17596 | 17596 | 0 | 59.3300018 | True |

## Retrieval completeness and reconciliation

| Survey | raw retrieval rows | association-index rows | reconcile | file bytes | completeness evidence |
|---|---:|---:|---|---:|---|
| GLIMPSE I | 2701972 | 2701972 | True | 4509604827 | row count/header verified; retrieval service provenance/status remains bounded by saved metadata |
| AllWISE | 419366 | 419366 | True | 384569481 | row count/header verified; retrieval service provenance/status remains bounded by saved metadata |
| UKIDSS GPS DR8 | 19918186 | 19918186 | True | 1212062611 | all 18 batch counts and saved validation report reconciled |

### UKIDSS batch reconciliation

| Batch | input clumps | saved returned pairings | original Parquet rows | validation report | completion manifest |
|---:|---:|---:|---:|---|---|
| 1 | 1000 | 1166740 | 1166740 | validated | True |
| 2 | 1000 | 926572 | 926572 | validated | True |
| 3 | 1000 | 1255848 | 1255848 | validated | True |
| 4 | 1000 | 1452661 | 1452661 | validated | True |
| 5 | 1000 | 1447008 | 1447008 | validated | True |
| 6 | 1000 | 1192560 | 1192560 | validated | True |
| 7 | 1000 | 1275023 | 1275023 | validated | True |
| 8 | 1000 | 1398040 | 1398040 | validated | True |
| 9 | 1000 | 1278260 | 1278260 | validated | True |
| 10 | 1000 | 1393693 | 1393693 | validated | True |
| 11 | 1000 | 993047 | 993047 | validated | True |
| 12 | 1000 | 926271 | 926271 | validated | True |
| 13 | 1000 | 960437 | 960437 | validated | True |
| 14 | 1000 | 878508 | 878508 | validated | True |
| 15 | 1000 | 1012541 | 1012541 | validated | True |
| 16 | 1000 | 990442 | 990442 | validated | True |
| 17 | 1000 | 883304 | 883304 | validated | True |
| 18 | 596 | 487231 | 487231 | validated | True |

The 31 verified UKIDSS zero-match clumps are recorded in batch 15: `24454, 24471, 24476, 24493, 24510, 24515, 24516, 24520, 24523, 24526, 24527, 24541, 24544, 24560, 24569, 24583, 24589, 24600, 24603, 24609, 24612, 24616, 24618, 24624, 24625, 24627, 24647, 24668, 24671, 24674, 24678`. They are distinguished from filtered-table absences. IRSA absence is not treated as a verified zero unless explicitly represented in retrieval status evidence. File row counts/header counts and UKIDSS saved batch checks reconcile the local artifacts; parsing/count agreement alone is not proof of source-side completeness.

## Findings and disposition

- PA is described by Molinari as the fitted ellipse PA, but the available source does not explicitly state that its ray is axis A; this convention remains unconfirmed independently. Positional_strong parent links also remain provisional source-identity matches.

Issue rows: 0. See `issue_records.csv` for row-level diagnostics, `duplicate_associations.csv` for repeated keys (if any), and `shared_source_summary.csv` for same-survey shared IDs and consistency flags.
