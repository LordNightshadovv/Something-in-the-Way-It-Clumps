# Accepted Elia–Molinari Parent-Clump Table

For numeric 1,000-clump query groups, use
[`query_input_batches/parent_clump_query_input_with_batch_id.tbl`](query_input_batches/parent_clump_query_input_with_batch_id.tbl).
It retains all 17,596 rows and adds `batch_id` values 1–18. The older
per-batch files are archived in `superseded_query_batch_files`.

This folder builds a reproducible table for the user-accepted 17,596-clump sample: 677 exact `DESIGNATION_350`–Molinari `Name` controls plus 16,919 rows from the existing accepted positional-strong list. The script uses those lists as fixed inputs. It does not rerun or relax the positional matching rule, add review/distant rows, edit either catalog, or query Gator.

## Important interpretation

Elia's `DESIGNATION_350` records an internal cross-band association in its band-merged catalog. The 16,919 positional-strong entries are same-band, cross-catalog position candidates against Molinari's 2016 `higalpmw` table. The distance and isolation rules identify candidates for the accepted sample; they do not by themselves prove that an Elia entry and PMW row are the same extracted source. The CSV carries the PMW row's center and geometry for those accepted candidates, but this does not confirm that the geometry belongs to the Elia source. Confirm source provenance before treating positional candidates as same-source matches or applying the PMW ellipse to an Elia clump.

## Deliverables

- `higal_parent_clumps_v1.csv` — one row per accepted Elia clump, with original Elia designations/coordinates, the PMW center, raw fitted geometry and flags, match method and separation, and positional `d1`/`d2` diagnostics.
- `gator_parent_centers_v1.tbl` — IPAC ASCII upload table with lower-case `clump_id`, `ra`, and `dec`. The RA/Dec values are J2000 decimal degrees from the matched Molinari `RAJ2000`/`DEJ2000` columns. `clump_id` is the Elia ID.
- `validation_report.json` — input hashes, sample counts, source-row checks, FITS unit checks, geometry coverage check, IPAC round-trip result, and the first five upload rows.
- `build_parent_clump_table.py` — beginner-readable build and validation script.

The master CSV includes both `elia_id` and `clump_id` as the same stable Elia identifier; `match_method` and `match_type` carry the same values (`exact_name` or `positional_strong`); and `pmw_ra`/`pmw_dec` and `ra`/`dec` are aliases for the PMW center. The aliases keep the table convenient for downstream steps. Geometry columns are the original FITS values: `FWHMA`, `FWHMB`, raw `PA`, `Constr`, and `fitst`. A/B axes are kept in their catalog order and the position angle is not normalized.

For the positional-strong rows, `d1_arcsec`, `d2_arcsec`, `d2_over_d1`, `d2_minus_d1`, `mutual_nearest`, and `collision_flag` are copied from the accepted diagnostic CSV. For exact-name rows those unmatched-candidate diagnostics are blank; they are not written as zero. `match_separation_arcsec` has a method-specific definition:

- For `exact_name`, it is the existing control table's `designation_encoded_to_exact_pmw_arcsec` value. The separate offset from Elia's band-merged center is stored in `elia_bandmerged_center_to_pmw_arcsec`.
- For `positional_strong`, it is the accepted diagnostic's `d1_arcsec`; `d2_arcsec` and the other positional diagnostics are also retained.

All PMW centers and geometry are retrieved from the original FITS table using its unique `rowid`, then checked against the FITS `Name`. The accepted diagnostic positions and geometry are cross-checked against those original rows. The validation also reopens the serialized CSV and verifies PMW centers, geometry, flags, rowid, and name against FITS.

## 65 arcsec Gator preselection

Set the circular preselection radius to **65 arcsec in Gator** when you upload the `.tbl`. The file has no radius column, and the radius is not applied by this script. The largest `max(FWHMA, FWHMB)/2` in the accepted sample is recorded in `validation_report.json`; this is the circumscribed half-FWHM radius of each fitted ellipse. All accepted rows must have this value strictly below 65 arcsec for the reported coverage check to pass. No ellipse-membership cut is applied yet.

## Reproduce

From the Astro x AI workspace root, run:

```bash
python3 "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/build_parent_clump_table.py"
```

The default run reads the original Elia and Molinari files plus `exact_name_control_offsets.csv` and `very_strong_provisional_candidates.csv` from the earlier diagnostics folder. It writes only the four deliverables in this folder. Optional `--elia-csv`, `--pmw-fits`, `--diagnostics-dir`, and `--output-dir` arguments support alternate inputs or a separate output directory.

The script validates the exact 677 + 16,919 sample size, unique Elia IDs and PMW rowids, original rowid/name links, source geometry and centers, finite coordinates and ellipse parameters, FITS units, IPAC syntax and Astropy round-trip, and the 65 arcsec coverage condition. If any accepted half-FWHM radius is 65 arcsec or larger, the script still writes all deliverables but marks the report `FLAGGED_RADIUS_COVERAGE` and lists affected Elia IDs; it does not remove rows or change the radius.
