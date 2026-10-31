# Hi-GAL 350 μm ellipse filtering

This folder contains a streaming preprocessing step for the downloaded GLIMPSE I, AllWISE, and UKIDSS GPS DR8 source-to-clump pairings. It retains a pairing when its source position is inside that clump's fitted 350 μm FWHM ellipse. It does not make cross-survey matches or apply photometric quality cuts.

## Geometry used

The parent geometry comes from `higal_parent_clumps_v1.csv`: center `pmw_ra`/`pmw_dec` (the matched Molinari 350 μm position), `FWHMA`, `FWHMB`, and `PA`. The Molinari 2016 Hi-GAL catalog documentation identifies FWHMA and FWHMB as axes *a* and *b* in arcseconds, and describes PA in degrees as “Position angle of the elliptical Gaussian (N E)” ([CDS ReadMe, Hi-GAL PMW columns](https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/J/A%2BA/591/A149?format=html&tex=true), `higalpmw` columns 4–6). The local Molinari FITS metadata and catalog paper give the same axis labels and units. The implementation treats PA as the angle of axis *a*, measured from north toward east. The source material does not literally state “PA is the ray along axis a”; this is the standard interpretation of the catalog's elliptical-Gaussian position angle and its *a/b* axes.

Astropy computes local east and north offsets and the spherical angular separation. For `E`, `N` in arcseconds and `θ=PA`, the coordinates along axes *a* and *b* are:

```text
x_a = E sin(θ) + N cos(θ)
y_b = E cos(θ) - N sin(θ)
a = FWHMA / 2
b = FWHMB / 2
q = (x_a / a)^2 + (y_b / b)^2
```

The table's axis labels are preserved even when FWHMA is numerically smaller than FWHMB. Values within `5e-10` of `q=1` are snapped to exactly 1 to account for floating-point roundoff in spherical coordinate transforms; membership then follows `q <= 1`.

## Input provenance and associations

- Parent geometries: `../higal_parent_clumps_v1.csv`.
- GLIMPSE I: `../../../Catalogs/glimpse_higal_bulk.tbl`. The IPAC table has 2,701,972 pairings and 84 columns. It carries `clump_id_01`, source `designation`, and source `ra`/`dec`.
- AllWISE: `../../../Catalogs/allwise_higal_bulk.tbl`. The IPAC table has 419,366 pairings and 85 columns. It carries `clump_id_01`, source `designation`, and source `ra`/`dec`.
- UKIDSS: `../ukidss_gps_dr8_wsa_crossid/ukidss_gps_dr8_all_pairings.parquet`. This is the validated all-pairings table, with `clump_id`, `sourceID`, `RA`, and `Dec`; its provenance report records all 18 completed batches. The earlier enclosing-circle result is not used here because it has already removed some 65-arcsecond retrieval candidates.

`clump_id_01` in the IRSA files is the original uploaded parent ID, not a reconstructed nearest-neighbor association. A separate audit streamed both full IPAC inputs and confirmed every `clump_id_01` maps to the parent table and every source has a designation and usable coordinates. The UKIDSS all-pairings report validates every batch and records the exact `clump_id` with every source row. Pair rows are never deduplicated; a source associated with two overlapping clumps remains two source-clump rows.

The parent-table README records that 16,919 of 17,596 Molinari associations are `positional_strong` matches and 677 are exact-name controls. The positional matches do not independently prove that Elia and Molinari rows represent the same extracted source or that fitted geometry transfers between them. This stage uses the accepted matched Molinari center and geometry. Filtered rows retain `clump_id`, which can be joined to the parent table to recover `match_method` and other provenance fields.

## Run

Install the Python packages `astropy`, `numpy`, `pandas`, and `pyarrow` in the environment used for processing. Run from any working directory:

```bash
python3 "/path/to/ellipse_footprint_filter/filter_catalogs_by_ellipse.py" --pilot --pilot-rows 25000
python3 "/path/to/ellipse_footprint_filter/filter_catalogs_by_ellipse.py"
python3 "/path/to/ellipse_footprint_filter/validate_output_readback.py"
```

The pilot processes the first 25,000 original pairings per survey. The full run streams the two IPAC files in chunks and UKIDSS in Parquet record batches. Use `--batch-size 50000` to lower per-chunk memory use. `--output-dir PATH` changes the output location. Original catalog files are read-only inputs.

## Outputs

The full run writes to `outputs/full/`:

- `glimpse_ellipse_filtered.parquet`
- `allwise_ellipse_filtered.parquet`
- `ukidss_ellipse_filtered.parquet`
- `combined_association_index.parquet` with one row per original source-clump pairing, survey, source ID, clump ID, separation, ellipse q, membership, and validation status.
- `ellipse_filter_validation_report.json` with input, retained, rejected, invalid, per-clump coverage, shared-source counts, output paths, and reconciliation checks.
- `ellipse_filter_validation_summary.md` with the concise count table and geometry/readback checks.
- A per-survey `*_invalid_or_unmatched.parquet` sidecar only if invalid or unmatched rows are found. These preserve original columns for rows whose membership could not be evaluated.

Filtered files retain all input columns and append canonical `clump_id`, `separation_arcsec`, `ellipse_q`, and `inside_ellipse`. The association index includes rejected and unevaluable pairings as well as retained pairings, so counts can be reconciled. Each output is Parquet and is checked by reading back its row count and a sample of membership values.

The pilot report and files live under `outputs/pilot/`; they are not full-survey results.
