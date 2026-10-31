# Hi-GAL ellipse filtering validation

The full run used the Molinari 350 μm PMW center and fitted FWHMA/FWHMB/PA for each of 17,596 parent clumps. All 18 validated UKIDSS batches were present in the source Parquet and observed during processing.

## Pairing counts

| Survey | Input pairings | Kept inside | Rejected outside | Retention | Clumps with sources | Clumps with zero | Shared sources | Invalid or unmatched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GLIMPSE I | 2,701,972 | 285,544 | 2,416,428 | 10.568% | 17,537 | 59 | 1,235 | 0 |
| AllWISE | 419,366 | 46,150 | 373,216 | 11.005% | 16,264 | 1,332 | 239 | 0 |
| UKIDSS GPS DR8 | 19,918,186 | 2,068,488 | 17,849,698 | 10.385% | 17,561 | 35 | 9,068 | 0 |

The combined association index contains 23,039,524 rows (expected 23,039,524); input, retained, rejected, and invalid counts reconcile for all three surveys.

## Geometry and readback checks

- Synthetic PA=0°, 45°, and 90° cases passed, including both rotated ellipse boundaries, points 1% outside, RA wrap at 359.999°, and an A<B case with dimensions left in catalog order.
- All parent rows have usable center coordinates, positive FWHM axes, and finite PA. No source pairings were invalid or unmatched.
- The original input columns were found in each filtered file. Every retained row was read back; all had finite `ellipse_q` ≤ 1 and `inside_ellipse=true`.
- Gator `dist_x` matched Astropy separations for 32 sample rows per IRSA survey to within 4.92e-7 arcsec. UKIDSS `distance` matched separations from `upload_RA`/`upload_Dec` to within 1.93e-10 arcsec, confirming arcseconds empirically; the preserved VOTable/FITS metadata does not state that unit.
- All 18 UKIDSS batch IDs (1–18) were found in the scanned source table.

## Assumptions and scientific caveat

Molinari 2016 labels FWHMA and FWHMB as axes a and b in arcseconds and PA in degrees as position angle of the elliptical Gaussian (N through E); the implementation uses PA along axis a. The catalog documentation does not literally say the PA ray is axis a, so this is the standard interpretation of its fitted ellipse convention. FWHMA/FWHMB are never reordered.

The accepted parent table contains 16,919 positional-strong Molinari matches and 677 exact-name controls. Positional-strong matches do not independently establish source identity or geometry transfer. Filtered rows retain `clump_id`, which can be joined to the parent table to recover `match_method` and other provenance fields.

See `README.md` for input paths, citations, assumptions, and command-line usage. Detailed counts and verification values are in `ellipse_filter_validation_report.json`.
