# Elia 2021 + Molinari 2016 preprocessing

This folder contains a reproducible, read-only preprocessing step for the
Maruccia et al. YSO-labeling reconstruction. Elia (2021) remains the parent
clump list. The script selects the requested Galactic footprint and obtains
350 μm fitted geometry only from a unique identifier match in Molinari's PMW
(`higalpmw`) table.

The script does not query GLIMPSE or AllWISE and does not apply an ellipse cut.
It preserves every selected Elia row in the geometry diagnostics, including
rows that do not match the 2016 PMW catalog.

## Run it

From any directory, run:

```bash
python3 "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 YSO preprocessing/preprocess_catalogs.py"
```

The script uses the two catalog files already in this workspace. It requires
Python 3 with `astropy`, `numpy`, and `matplotlib`. It accepts `--elia-csv`,
`--pmw-fits`, and `--output-dir` arguments when another copy of an input or an
alternate output location is needed. SHA-256 hashes and package versions are
saved in `outputs/diagnostics.json` for reproducibility.

## Join and coordinate choices

The local Elia CSV has the exact columns `id`, `designation`, `glon`, `glat`,
`ra`, `dec`, and `designation_350` among its 72 fields. The PMW FITS table is
extension 1 (`J/A+A/591/A149/higalpmw`); its key is `Name`, its equatorial
coordinates are `RAJ2000`/`DEJ2000`, and the required coordinate and ellipse
units are checked against the FITS metadata before processing.

The join is `designation_350` to `Name`. Only fixed-width trailing padding
from the FITS string storage is stripped. Case and punctuation are kept
unchanged for the actual join. The script also counts case-folded and
alphanumeric-normalized diagnostic matches; those checks do not add any rows
to the join. No nearest-neighbor position fallback is attempted.

The primary Gator upload uses the matched PMW `RAJ2000`/`DEJ2000` center. This
keeps a later ellipse cut centered on the same fitted PMW source. The companion
geometry CSV's `ra`/`dec` columns use those PMW coordinates on matched rows;
`elia_ra`/`elia_dec` separately retain the parent Elia coordinates. Its
`glon`/`glat` columns are from Elia and define footprint membership.

## Geometry conventions and flags

The Molinari ReadMe defines `FWHMA` and `FWHMB` as fitted widths along ellipse
axes `a` and `b`, in arcseconds, and `PA` as the fitted ellipse angle in degrees
with the N-to-E convention. It does not guarantee that A is numerically the
longer width. The script preserves A, B, and PA exactly as stored; it does not
swap the widths, rotate the angle, wrap PA modulo 180°, or impose a 0–180°
range check. The local matched sample includes negative and greater-than-180°
PA values, so finiteness is checked and the raw angle is retained.

The geometry CSV carries the fitted-size uncertainties (`e_FWHMA`,
`e_FWHMB`), angle uncertainty (`e_PA`), `fitst`, `Constr`, `Chi2O`, `Ncomp`,
`NCont`, `Clump`, `Guess`, and `Group` when available. `fitst != 1` and
`Constr == 4` are flagged as suspicious. The source ReadMe defines `Constr=4`
as higher unreliability because the center or size hit a fit limit. A numeric
`FWHMA < FWHMB` is reported in its own column and is not treated as an invalid
fit.

For the proposed 65 arcsecond circular preselection, the script records
`max(FWHMA, FWHMB)/2` and whether the half-maximum ellipse fits inside the
circle. This is a coverage diagnostic only: it neither changes the Gator
radius nor filters rows.

## Current catalog coverage

The input CSV contains 94,604 Elia rows, the count Elia et al. report for the
high-reliability catalog. The paper separately reports 55,619 low-reliability
rows; that table is not present as this input file. This sample-scope
identification is based on the row count.

There are 22,824 Elia rows in the inclusive footprint
`10° ≤ glon ≤ 60°`, `|glat| ≤ 1°`. Of those, 677 have exact `DESIGNATION_350`
matches in the local 2016 PMW table and 22,147 do not. No selected Elia row
has a missing 350 μm designation, and no selected Elia designation is
duplicated. Trimming FITS field padding is enough for all 677 matches; case or
alphanumeric normalization does not add matches. The Molinari table contains
one duplicate `Name` key globally, but it does not create an ambiguous match
among the selected Elia rows.

Elia et al. describe their 2021 SED lists as starting from Molinari photometry
that was then “in preparation.” The low exact-ID overlap with this particular
2016 PMW file is consistent with a catalog-version difference, but this is an
inference from the papers and observed IDs, not a proven cause of each missing
match. The script retains all unmatched parent rows and labels them explicitly.

## Outputs

All generated files are in `outputs/`:

| File | Contents |
|---|---|
| `gator_matched_pmw_centers_65arcsec_preselection.tbl` | Primary IRSA Gator upload: unique, exact-ID-matched rows with PMW J2000 center and `clump_id`, `ra`, `dec`. It has no radius column; set the circular radius to 65 arcsec in Gator. |
| `geometry_all_footprint_clumps.csv` | All 22,824 Elia footprint rows. Matched rows have PMW center and geometry; unmatched rows retain Elia data with blank PMW fields and a `match_status`. |
| `unmatched_or_ambiguous_footprint_clumps.csv` | Explicit list of footprint rows with no unique Molinari geometry. |
| `ambiguous_identifier_matches.csv` | Candidate Molinari rows for any ambiguous identifier joins. It has only its header for this run. |
| `elia_footprint_all_valid_positions_not_ellipse_ready.tbl` | Optional parent-sample position list using Elia centers. It includes unmatched rows and is explicitly not ellipse-ready. |
| `elia_galactic_footprint_and_pmw_matches.png` | Galactic plot of all Elia rows, the selected region, and matched/unmatched footprint clumps. |
| `diagnostics.json` | Input hashes, schema/unit checks, row counts, join audit, geometry diagnostics, and IPAC validation evidence. |
| `run_report.txt` | Compact run summary and first five primary Gator rows. |

The primary `.tbl` was written in IPAC ASCII and read back using Astropy's IPAC
parser. It has the required lowercase `ra` and `dec` coordinate names in
decimal degrees and declares `J2000.0`. IRSA's upload documentation specifies
these columns and units for Multi-Object Search. No remote upload was made, so
recognition is supported by format and documented column names rather than a
live Gator submission.

## Source definitions checked

- Molinari et al. (2016), CDS/VizieR ReadMe for `higalpmw`: [catalog schema and units](https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/J/A%2BA/591/A149?format=html&tex=true)
- Elia et al. (2021), Appendix A: [physical-catalog columns](https://academic.oup.com/mnras/article/504/2/2742/6228892)
- IRSA: [Multi-Object Search upload table requirements](https://irsa.ipac.caltech.edu/applications/Gator/GatorAid/irsa/upload.html)
