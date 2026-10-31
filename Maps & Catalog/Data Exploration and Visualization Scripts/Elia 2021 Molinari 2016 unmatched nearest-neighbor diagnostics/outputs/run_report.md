# Unmatched Elia 2021 to Molinari 2016 PMW position diagnostic

This report measures positional proximity only. It does not assign final counterparts or modify either catalog.

## Interpretation and catalog provenance

Elia `DESIGNATION_350` is Elia's internal cross-band association to a 350 μm detection in its band-merged catalog. The comparison here is a same-band, cross-catalog position search against the separate 2016 Molinari `higalpmw` table. A nearby isolated PMW row is therefore only an isolated positional candidate. Same-band positional proximity alone does not establish that the Elia and PMW entries are the same extracted source, and it does not yet justify transferring the PMW fitted ellipse to the Elia clump. Source identity/provenance must be confirmed before geometry is transferred.

- Local 2016 `higalpmw` FITS rows: 161,946.
- Elia et al. (2017) Paper I reports 160,972 entries in its final single-band 350 μm list. The row-count difference is catalog-product/version evidence that needs reconciliation; it does not establish the cause or identify individual correspondences.
- Sources: [Elia et al. (2017) Paper I](https://academic.oup.com/mnras/article/471/1/100/3868791); [Elia et al. (2021) Paper II](https://academic.oup.com/mnras/article/504/2/2742/6228892); [Molinari et al. (2016)](https://arxiv.org/abs/1604.05911).

## Sample and coordinate audit

- Elia rows read: 94,604
- Elia rows in 10° ≤ l ≤ 60°, |b| ≤ 1°: 22,824
- Exact-name controls: 677
- Exact-name-unmatched rows analyzed: 22,147
- Explicit 350 μm coordinate columns found: none
- Query-coordinate source counts: `{'designation_350_encoded_galactic': 22824}`
- PMW search includes all 161,946 catalog rows before excluding 0 with invalid coordinates.
- Mutual-nearest reverse matching uses all valid Elia footprint positions, including the exact-name controls.

## Control offsets

The designation-encoded coordinate is a partly tautological name/rounding control. The Elia band-merged center offset is reported separately and is the more independent control reference.

- Encoded designation to its exact PMW center: `{'n': 677, 'min': 0.010831650013352994, 'p05': 0.038923359804648464, 'p50': 0.14209716068852346, 'p90': 0.20541648587025058, 'p95': 0.2153440994193648, 'p99': 0.23865464870651945, 'max': 0.26064299777270766}` arcsec.
- Elia band-merged center to exact PMW center: `{'n': 677, 'min': 0.1152000000032323, 'p05': 1.1193856575751795, 'p50': 4.701657536093146, 'p90': 11.370838813804907, 'p95': 14.455578904683058, 'p99': 19.64058034920961, 'max': 35.0826986600879}` arcsec.
- The encoded-name offset is a naming/rounding control because the designation itself includes Galactic coordinates; it does not independently calibrate the unmatched-candidate distances.

## Unmatched nearest-neighbor results

- d1 summary: `{'n': 22147, 'min': 0.17386399240971645, 'p05': 0.4734612021325852, 'p50': 2.519828319832907, 'p90': 7.861345040883012, 'p95': 10.197807954851537, 'p99': 16.304745836960482, 'max': 154.37968959905123}` arcsec.
- Unmatched nearest neighbors landing on exact-name-claimed PMW rows: 1.
- Many-to-one groups among unmatched nearest assignments (any distance): 52 groups containing 104 rows.
- Nearest candidate with valid A/B/PA geometry: 22,147 of 22,147.
- `r_FWHM = max(FWHMA, FWHMB)/2`; `d1/r_FWHM ≤ 1` is only a circumscribed size-scale plausibility check. It does not show the query point lies inside the rotated FWHM ellipse, and no ellipse cut is applied here.
- d1/r_FWHM by distance band: `[{'d1_band': 'd1_le_5_arcsec', 'row_count': 16962, 'valid_fwhm_size_scale_count': 16962, 'd1_over_r_fwhm_le_1_count': 16962, 'd1_over_r_fwhm_le_1_percent_of_band': 100.0, 'd1_over_r_fwhm_summary': {'n': 16962, 'min': 0.004944896305087386, 'p05': 0.0186214815734625, 'p50': 0.07404799755383203, 'p90': 0.14951877690632495, 'p95': 0.17150599871593625, 'p99': 0.2100897442573352, 'max': 0.3530000049812903}}, {'d1_band': '5_lt_d1_le_10_arcsec', 'row_count': 4007, 'valid_fwhm_size_scale_count': 4007, 'd1_over_r_fwhm_le_1_count': 4007, 'd1_over_r_fwhm_le_1_percent_of_band': 100.0, 'd1_over_r_fwhm_summary': {'n': 4007, 'min': 0.08808678853777285, 'p05': 0.1437524095305192, 'p50': 0.222417784798995, 'p90': 0.3172217334888113, 'p95': 0.35326911673612177, 'p99': 0.4535992649576038, 'max': 0.8011996821397773}}, {'d1_band': '10_lt_d1_le_20_arcsec', 'row_count': 1075, 'valid_fwhm_size_scale_count': 1075, 'd1_over_r_fwhm_le_1_count': 1069, 'd1_over_r_fwhm_le_1_percent_of_band': 99.44186046511628, 'd1_over_r_fwhm_summary': {'n': 1075, 'min': 0.17730370279292726, 'p05': 0.24890220268587127, 'p50': 0.3895898380907082, 'p90': 0.5793579921793997, 'p95': 0.6447323478229218, 'p99': 0.7768110204352351, 'max': 1.4293592056900808}}, {'d1_band': 'd1_gt_20_arcsec', 'row_count': 103, 'valid_fwhm_size_scale_count': 103, 'd1_over_r_fwhm_le_1_count': 47, 'd1_over_r_fwhm_le_1_percent_of_band': 45.63106796116505, 'd1_over_r_fwhm_summary': {'n': 103, 'min': 0.35831188512665674, 'p05': 0.5653020369337953, 'p50': 1.0908910325321592, 'p90': 3.172828226877046, 'p95': 3.458834875588998, 'p99': 6.959358291161709, 'max': 7.395629330478635}}]`.
- Exact-claim conflict details: `[{'elia_id': '26168', 'nearest_pmw_rowid': 11934, 'nearest_pmw_name': 'HIGALPM051.0054+0.2388', 'd1_arcsec': 25.75441854289223, 'claimed_by_elia_id': '26171'}]`. The one global conflict is outside every tested radius; each threshold sweep has zero exact-claimed conflicts within R.

### Radius sweep

Categories below are mutually exclusive and sum to all analyzed rows at each radius. `unique_pmw_within_radius` means d1 ≤ R and d2 > R, so the nearest PMW row is isolated from the second PMW candidate within R. `one_to_one_unclaimed_rows_within_radius` separately counts rows within R whose nearest PMW row is not shared by another eligible unmatched Elia row and is not exact-name-claimed. `mutual_nearest_rows_within_radius` counts d1 ≤ R rows for which this Elia position is the nearest among all valid Elia footprint positions, including exact-name controls. A collision means at least two unmatched rows within R share the same nearest PMW row. Exact-claimed conflicts take priority over collisions in the category label; collision and mutual counts are also reported independently.

| R (arcsec) | Within R | % of 22,147 | Mutual NN | 1:1 unclaimed | d1/r≤1 | % within | Unique mutual category | Ambiguous | Collision rows | Exact-claimed | Outside R | No position |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3923 | 17.71% | 3923 | 3923 | 3923 | 100.00% | 3923 | 0 | 0 | 0 | 18224 | 0 |
| 2 | 8988 | 40.58% | 8988 | 8988 | 8988 | 100.00% | 8988 | 0 | 0 | 0 | 13159 | 0 |
| 3 | 12611 | 56.94% | 12611 | 12611 | 12611 | 100.00% | 12610 | 1 | 0 | 0 | 9536 | 0 |
| 5 | 16962 | 76.59% | 16962 | 16962 | 16962 | 100.00% | 16961 | 1 | 0 | 0 | 5185 | 0 |
| 10 | 20969 | 94.68% | 20968 | 20967 | 20969 | 100.00% | 20867 | 100 | 2 | 0 | 1178 | 0 |
| 20 | 22044 | 99.53% | 22024 | 22014 | 22038 | 99.97% | 21386 | 628 | 30 | 0 | 103 | 0 |

## Provisional review lists

- Isolated positional candidate screen (legacy CSV category `very_strong_candidate`): `d1 <= 5 arcsec; d2 > 5 arcsec; d2/d1 >= 2; d2-d1 >= 5 arcsec; mutual nearest to the full Elia footprint; nearest PMW row is not exact-name-claimed; no other exact-name-unmatched Elia row anywhere in this analyzed sample shares that nearest PMW row; d1/r_FWHM <= 1 as a size-scale plausibility check, where r_FWHM=max(FWHMA,FWHMB)/2 is the circumscribed half-FWHM circle. This does not test membership in the rotated ellipse. Diagnostic only, not an assigned counterpart.`
- Selected radius rationale: 5 arcsec is the largest tested radius with zero within-radius unmatched-to-one-PMW collisions and one row whose second PMW neighbor is also within R. The d1 histogram/ECDF has no sharp knee. The added d2/d1 >= 2 and d2-d1 >= 5 arcsec gates send near-tie rows to review. These are conservative operational triage rules, not empirically proven identity or purity boundaries, and do not resolve source identity.
- Ambiguous/unconfirmed: valid d1 ≤ 20 arcsec and at least one isolated-candidate condition fails.
- Distant: d1 > 20 arcsec; invalid positions have their own list.
- Provisional category counts (legacy category labels): `{'ambiguous_or_unconfirmed': 5125, 'distant': 103, 'very_strong_candidate': 16919}`.
- Isolated positional candidate d2−d1 summary: `{'n': 16919, 'min': 5.123603275186105, 'p05': 27.333218048504538, 'p50': 68.00024377953778, 'p90': 125.9656398065599, 'p95': 149.9796840172285, 'p99': 205.68485903186763, 'max': 570.6959454492595}` arcsec; d2/d1 summary: `{'n': 16919, 'min': 2.2362515562135443, 'p05': 9.605809071694237, 'p50': 38.14348258643618, 'p90': 139.52437615039872, 'p95': 205.15187836863524, 'p99': 401.8959870063006, 'max': 1027.1264018007648}`; d2≤5 arcsec: 0; d2≤10 arcsec: 33.
- Near-tie gates (d2/d1 < 2 or d2−d1 < 5 arcsec) moved 13 otherwise-eligible rows to the ambiguous list; details: `[{'elia_id': '27120', 'designation_350': 'HIGALPM053.1100+0.4511', 'd1_arcsec': 1.3983906504017625, 'd2_arcsec': 5.2805183206348625, 'd2_minus_d1_arcsec': 3.8821276702331, 'd2_over_d1': 3.7761396067098643}, {'elia_id': '13397', 'designation_350': 'HIGALPM024.7980+0.3136', 'd1_arcsec': 2.6644940550989604, 'd2_arcsec': 5.351637465291095, 'd2_minus_d1_arcsec': 2.6871434101921343, 'd2_over_d1': 2.008500433712671}, {'elia_id': '15008', 'designation_350': 'HIGALPM027.3300-0.5500', 'd1_arcsec': 4.634616377557278, 'd2_arcsec': 8.019791757893634, 'd2_minus_d1_arcsec': 3.3851753803363556, 'd2_over_d1': 1.7304111288970474}, {'elia_id': '17118', 'designation_350': 'HIGALPM030.8128-0.2425', 'd1_arcsec': 4.900843296322058, 'd2_arcsec': 9.027416830781256, 'd2_minus_d1_arcsec': 4.126573534459198, 'd2_over_d1': 1.8420129526598155}, {'elia_id': '16160', 'designation_350': 'HIGALPM029.3147-0.4828', 'd1_arcsec': 3.969703716788962, 'd2_arcsec': 8.939650782480204, 'd2_minus_d1_arcsec': 4.969947065691242, 'd2_over_d1': 2.2519692703190866}, {'elia_id': '15161', 'designation_350': 'HIGALPM027.5915+0.0203', 'd1_arcsec': 0.7447015150024118, 'd2_arcsec': 5.706824816604727, 'd2_minus_d1_arcsec': 4.962123301602316, 'd2_over_d1': 7.66323782299039}, {'elia_id': '25429', 'designation_350': 'HIGALPM049.4162-0.4881', 'd1_arcsec': 4.727406618774758, 'd2_arcsec': 9.45879448016439, 'd2_minus_d1_arcsec': 4.731387861389631, 'd2_over_d1': 2.0008421620850347}, {'elia_id': '18827', 'designation_350': 'HIGALPM034.0766-0.5118', 'd1_arcsec': 4.66724256298299, 'd2_arcsec': 8.736430160495274, 'd2_minus_d1_arcsec': 4.069187597512284, 'd2_over_d1': 1.8718611776867948}, {'elia_id': '29001', 'designation_350': 'HIGALPM059.6492+0.4821', 'd1_arcsec': 4.779534842028537, 'd2_arcsec': 9.704842689660929, 'd2_minus_d1_arcsec': 4.925307847632392, 'd2_over_d1': 2.030499412688032}, {'elia_id': '8627', 'designation_350': 'HIGALPM016.3479-0.5667', 'd1_arcsec': 3.5873162028498475, 'd2_arcsec': 6.046553928263033, 'd2_minus_d1_arcsec': 2.4592377254131854, 'd2_over_d1': 1.6855369268701514}, {'elia_id': '9806', 'designation_350': 'HIGALPM018.2233-0.3282', 'd1_arcsec': 4.621051125056932, 'd2_arcsec': 6.7206413365533, 'd2_minus_d1_arcsec': 2.099590211496368, 'd2_over_d1': 1.4543533829590558}, {'elia_id': '12336', 'designation_350': 'HIGALPM023.0154-0.1255', 'd1_arcsec': 2.781965833001128, 'd2_arcsec': 7.774622577146268, 'd2_minus_d1_arcsec': 4.9926567441451395, 'd2_over_d1': 2.7946506333469823}, {'elia_id': '8813', 'designation_350': 'HIGALPM016.6653-0.8559', 'd1_arcsec': 2.730835328680124, 'd2_arcsec': 7.284823512535318, 'd2_minus_d1_arcsec': 4.553988183855194, 'd2_over_d1': 2.6676172803346008}]`.
- Strong-rule count breakdown: `{'within_selected_d1_radius': 16962, 'within_radius_mutual_nearest': 16962, 'within_radius_d2_greater_than_radius': 16961, 'within_radius_d2_over_d1_at_least_2': 16956, 'within_radius_d2_minus_d1_at_least_5_arcsec': 16948, 'within_radius_not_exact_name_claimed': 16962, 'within_radius_no_any_distance_unmatched_collision': 16933, 'within_radius_d1_over_r_fwhm_le_1': 16962, 'all_conditions_count': 16919, 'collision_exclusions_within_radius_due_to_other_unmatched_row_at_any_distance': 29, 'near_ties_referred_to_ambiguous_list': 13}`.

The legacy `very_strong_candidate` label means only an isolated positional candidate passing the listed triage cuts. No row is a confirmed same-extracted-source match: same-band positional proximity does not establish source identity or justify transferring PMW ellipse geometry. Every category is provisional; source provenance must be confirmed before geometry is transferred or a final cross-catalog match is assigned.

## Output validation

The diagnostic CSVs preserve PMW FITS `rowid`; the raw `FWHMA`, `FWHMB`, and `PA` of the nearest candidate are not reordered or normalized. Source SHA-256 hashes and runtime versions are in `diagnostics.json`. The d1 histogram covers the complete observed maximum (not a clipped tail); the adjacent panel is explicitly zoomed to 20 arcsec.
