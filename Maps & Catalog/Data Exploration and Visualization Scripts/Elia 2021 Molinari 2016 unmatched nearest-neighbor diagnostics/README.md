# Elia 2021 / Molinari 2016 unmatched-position diagnostic

This reproducible diagnostic examines Elia 2021 clumps in the Maruccia footprint whose `designation_350` has no exact match to a Molinari 2016 `higalpmw.Name`. It measures candidate position offsets and crowding. It does not assign counterparts, change either source catalog, apply an ellipse-membership cut, or query Gator.

## What a positional candidate means

`DESIGNATION_350` is Elia's internal cross-band association to a 350 μm detection in its band-merged catalog. This diagnostic compares that Elia 350 μm position against the separate 2016 Molinari `higalpmw` catalog, so it is a same-band, cross-catalog position comparison. Even an isolated nearby PMW source is only an **isolated positional candidate**: positional proximity alone does not establish that both catalogs refer to the same extracted source, and it does not yet justify transferring the PMW fitted ellipse to the Elia clump. Such a transfer requires source-identity/provenance confirmation first.

The local PMW FITS table has 161,946 rows. Elia et al. (2017) Paper I's final single-band 350 μm list reports 160,972 sources. This count difference is evidence that the catalog products or versions need reconciliation; it does not establish the cause of the difference or an individual source correspondence. See [Elia et al. (2017) Paper I](https://academic.oup.com/mnras/article/471/1/100/3868791), [Elia et al. (2021) Paper II](https://academic.oup.com/mnras/article/504/2/2742/6228892), and [Molinari et al. (2016)](https://arxiv.org/abs/1604.05911).

## Inputs and coordinate audit

The default inputs are the workspace copies of:

- Elia et al. (2021), `higal-elia-2021.csv`.
- Molinari et al. (2016), `J_A+A_591_A149_higalpmw.fits`.

The Elia CSV contains 94,604 rows, corresponding to the paper's high-reliability table; the separate low-reliability table is not present in this input. The footprint is selected inclusively using Elia band-merged Galactic coordinates: `10 <= glon <= 60` degrees and `abs(glat) <= 1` degree.

The script searches for explicit Elia 350 μm coordinate column pairs before parsing names. None are present in this CSV. It then parses Galactic longitude and signed latitude from `designation_350`. All 22,824 footprint rows parse successfully in the current input, including all 22,147 exact-name-unmatched rows. If a future row cannot be parsed, the script uses valid Elia band-merged RA/Dec and labels that fallback in `coordinate_source_used`; if those are invalid, it tries Elia Galactic coordinates and labels that source. This coordinate fallback is only for measuring separation. It never creates an identifier match.

For exact IDs, Elia `designation_350` is compared to Molinari `Name` after removing only FITS fixed-width right padding. Elia key spelling is retained; case and punctuation are not changed. Exact-name matches are retained as controls and as claimed PMW row IDs. The candidate search uses every Molinari row with valid `RAJ2000`/`DEJ2000`; it does not subset the PMW catalog by footprint. `rowid` is preserved in the CSV. Positions are compared as FK5 J2000 sky coordinates in degrees using Astropy spherical matching.

The control table reports two separate offsets:

1. Parsed coordinates encoded in the designation to the exact-name PMW center. This is partly tautological because the name itself encodes position; it is a naming/rounding check, not independent astrometric validation.
2. Elia band-merged RA/Dec to the exact-name PMW center. This is a separate positional reference and is reported with its own distribution.

## Nearest-neighbor and collision definitions

For each unmatched Elia position, `d1_arcsec` and `d2_arcsec` are its nearest and second-nearest spherical separations to the entire valid PMW catalog. Reverse nearest-neighbor searches use every valid Elia footprint query position, including the 677 exact-name controls. The query row is `mutual_nearest` only when it is also the nearest Elia footprint position to that PMW row.

For each tested radius `R` (1, 2, 3, 5, 10, 20 arcsec):

- **Within R:** `d1 <= R`.
- **PMW isolated within R:** `d1 <= R` and `d2 > R`; this tests whether another PMW source also lies inside the same circle.
- **One-to-one unclaimed within R:** `d1 <= R`, no other exact-name-unmatched Elia row within R shares that nearest PMW row, and that PMW row is not already claimed by an exact-name control.
- **Mutual within R:** within R and mutual nearest over the full valid Elia footprint.
- **Within-R collision:** two or more eligible unmatched Elia rows within R share the same nearest PMW row. The threshold table has `collision_flag_within_radius` for this definition.
- **Global collision flag:** `collision_flag` (also named `collision_flag_any_distance`) marks an unmatched Elia row whose nearest PMW row is shared by another unmatched Elia row at any distance. The provisional very-strong list uses this stricter whole-sample flag; therefore 29 of the 16,961 unique-mutual rows within 5 arcsec are excluded because another unmatched row shares their nearest PMW target elsewhere in the sample.
- **Exact-claim conflict:** nearest PMW row is already used by an exact-name Elia match. These conflicts take priority over collisions in the mutually exclusive threshold category; collision and mutual counts are also reported independently.
- **Ambiguous:** within R, but not classified as a claim conflict, collision, or unique mutual candidate. A unique mutual candidate must be PMW-isolated within R and mutual.
- **Outside R / no position:** the nearest separation exceeds R or no valid query coordinate exists.

The `threshold_classifications_all_radii.csv` file has one row per unmatched Elia source and radius, with these indicators and the non-overlapping category. It reports both radius coverage as a count and percentage of the 22,147-row unmatched sample, and the mutual-nearest count separately from the category count.

## Geometry scale and provisional review lists

The script preserves nearest-candidate `FWHMA`, `FWHMB`, and raw `PA`, plus `fitst` and `Constr`. It does not reorder the axes or transform the angle. `r_FWHM = max(FWHMA, FWHMB)/2` is a circumscribed half-FWHM circle. `d1/r_FWHM <= 1` is only a size-scale plausibility check: it is necessary for a point to be inside the ellipse but is not sufficient, and it does not prove membership in the actual rotated ellipse. No exact ellipse cut is applied.

The current provisional review categories are. The first CSV value and filename retain the legacy `very_strong_candidate` label for reproducibility; read that category only as an isolated positional candidate screen, not a source-identity claim:

- **Isolated positional candidate (legacy CSV label `very_strong_candidate`):** `d1 <= 5 arcsec`, `d2 > 5 arcsec`, `d2/d1 >= 2`, `d2 - d1 >= 5 arcsec`, mutual nearest over the full footprint, not claimed by an exact-name control, no other unmatched Elia row anywhere in the candidate sample shares the nearest PMW row, and `d1/r_FWHM <= 1` where geometry is valid.
- **Ambiguous or unconfirmed:** valid position with `d1 <= 20 arcsec` that fails at least one isolated-candidate condition.
- **Distant:** `d1 > 20 arcsec`.
- **Position unavailable:** no valid Elia query coordinate.

The 5 arcsec boundary is an operational triage cutoff, not a data-proven distance break, source-identity assignment, or purity claim. The histogram and ECDF have a smooth tail without a sharp knee. Five arcsec is the largest tested radius with no within-radius many-to-one collisions and only one row whose second PMW neighbor is also within R; ambiguity and collisions increase at 10 arcsec. The exact-name encoded-coordinate control is partly tautological, so it is not used alone to set this cutoff. A further 13 otherwise-eligible rows have either `d2/d1 < 2` or `d2 - d1 < 5 arcsec`; they remain in the ambiguous review list. These relative and absolute separation gates rank positions for follow-up only. They do not establish that an Elia detection and a PMW row are the same extracted source. The reported `d1/r_FWHM` condition is only a size-scale screen, not the later ellipse test, and PMW geometry must not be transferred on positional proximity alone.

Molinari et al. (2016) describe typical residual SPIRE coordinate uncertainty around 1.7 arcsec in Galactic longitude and 1.6 arcsec in latitude after their astrometric correction. This is context for interpreting the distance sweep; it does not validate these cross-version candidates or establish a match threshold.

## Reproduce

From the Astro x AI workspace root, run:

```bash
python3 "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 unmatched nearest-neighbor diagnostics/diagnose_unmatched_positions.py"
```

Optional `--elia-csv`, `--pmw-fits`, and `--output-dir` arguments can point to alternate read-only inputs and a separate output directory. The script writes only its diagnostics `outputs/` directory. It records SHA-256 hashes for both inputs and Python/Astropy/NumPy/Matplotlib versions in `outputs/diagnostics.json`.

## Deliverables

- `outputs/unmatched_nearest_neighbor_diagnostics.csv` — one row for each of the 22,147 unmatched clumps; includes requested aliases (`elia_id`, `elia_ra`, `elia_dec`, `molinari_name_nearest`, `molinari_ra`, `molinari_dec`, `d2_minus_d1`, `collision_flag`, `FWHMA`, `FWHMB`, `r_fwhm`, `d1_over_r_fwhm`, and `coordinate_source_used`) alongside detailed provenance columns.
- `outputs/exact_name_control_offsets.csv` — the 677 exact-name controls and both coordinate-offset measurements.
- `outputs/threshold_classifications_all_radii.csv` — 132,882 rows (22,147 × 6), with one threshold classification per source and radius.
- `outputs/very_strong_provisional_candidates.csv`, `outputs/ambiguous_provisional_candidates.csv`, `outputs/distant_provisional_candidates.csv`, and `outputs/position_unavailable.csv` — review lists only; none assigns a counterpart.
- `outputs/run_report.md` and `outputs/diagnostics.json` — sample flow, thresholds, definitions, source hashes, runtime versions, and summaries.
- PNG plots for separated control offsets, full-range and zoomed d1 histograms, full-range and 0–20 arcsec ECDF panels, d1 versus d2 (explicitly capped at d2 p99.5), and full-range plus zoomed d1/r_FWHM.

## Source references

- Elia et al. (2017), [Hi-GAL single-band catalogs and band-merging paper](https://academic.oup.com/mnras/article/471/1/100/3868791).
- Elia et al. (2021), [Hi-GAL physical properties catalog paper](https://academic.oup.com/mnras/article/504/2/2742/6228892).
- Molinari et al. (2016), [Hi-GAL DR1 catalog paper](https://arxiv.org/abs/1604.05911) and [catalog/astrometric documentation](https://irsa.ipac.caltech.edu/data/Herschel/Hi-GAL/docs/aa26380-15.pdf).
- Molinari et al. catalog schema, [CDS ReadMe](https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/J/A%2BA/591/A149?format=html&tex=true).
