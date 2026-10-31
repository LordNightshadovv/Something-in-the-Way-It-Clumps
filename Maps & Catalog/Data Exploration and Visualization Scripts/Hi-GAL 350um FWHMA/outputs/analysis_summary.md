# Hi-GAL 350 µm fitted source widths

Source file: `Maps & Catalog/Catalogs/HI-GAL CSC (Molinari 2016)/J_A+A_591_A149_higalpmw.fits` (read-only).
Catalog rows: 161,946; finite positive FWHMA values analyzed: 161,945; invalid FWHMA values: 1.

## Column and unit verification
The exact catalog field analyzed for the requested distribution is `FWHMA` (FITS column 20): `TUNIT20=arcsec`, and its embedded `TCOMM20` defines it as the full width at half maximum along fitted ellipse axis a. The CDS ReadMe gives the same field, unit, and definition for `higalpmw.dat`.
A catalog semantics issue affects the phrase “major axis”: metadata calls the fields axes a and b, but 58,425/161,945 valid sources (36.1%) have FWHMA < FWHMB. So `FWHMA` is the full-width axis-a field, but is not guaranteed to be the numerically longer (major) axis. The requested FWHMA profile is preserved below; the actual numeric longer-axis measure `max(FWHMA,FWHMB)` is profiled separately.
There is a second wording inconsistency in the CDS ReadMe: the SNR-area sentence calls FWHMA/FWHMB “semi-axes,” although their explicit field definitions say full widths. Calculations and nominal search radii follow the explicit full-width field definitions, dividing by 2.

## Requested FWHMA distribution
Quartiles use NumPy `quantile(method='linear')` (Hyndman–Fan type 7). Q1 = 34.770 arcsec; median = 49.180; Q3 = 63.730; IQR = 28.960.
The upper fence is Q3 + 1.5 × IQR = 107.170 arcsec. 769 sources lie above it. Lower fence = -8.670 arcsec; 0 lower outliers. Tukey whiskers end at observed values inside the fences, so the largest non-outlier is 107.170 arcsec (nominal half-FWHM radius 53.585 arcsec).
Minimum = 3.750 arcsec; maximum = 119.790 arcsec. Percentiles: P1=23.750, P5=25.720, P10=28.540, P25=34.770, P50=49.180, P75=63.730, P90=76.110, P95=82.800, P99=99.770, P99.5=106.616, P99.9=114.924, P99.99=118.949 arcsec.
The largest FWHMA values and IDs are listed in `summary.json` and the top-50 `extreme_tail_diagnostics.csv`.

## Numeric longer-axis distribution and search radius
For a literal major-axis width, I used max(FWHMA,FWHMB) row by row (both widths finite and positive for 161,945 sources). Its Q1/median/Q3/IQR are 49.600/52.860/64.320/14.720 arcsec; upper 1.5×IQR fence = 86.400 arcsec with 5,542 values above; largest non-outlier = 86.400 arcsec; maximum = 119.790 arcsec.
FWHMA-only non-outliers reach 107.170/2 = 53.585 arcsec; rounding that alone to 5 arcsec gives 55 arcsec. However, six FWHMA non-outliers have FWHMB above 110 arcsec, so they need >55 arcsec if the longer fitted axis is used. The largest max(FWHMA,FWHMB) among the FWHMA non-outliers is 119.230 arcsec, requiring 59.615 arcsec. Recommend a common radius of 60 arcsec (one arcminute), which covers all valid catalog rows: the largest numeric fitted axis in the catalog is 119.790 arcsec, or 59.895 arcsec radius. Thus 0 upper FWHMA outliers require a larger single-object radius under the nominal half-width rule.

## Tail and data-quality findings
The FWHMA tail contains 15 sources at or above 119 arcsec; the exact maximum 119.790 arcsec occurs 2 times. This repeated near-120 arcsec ceiling is suspicious and worth checking against map images/fit windows, but the catalog does not document a universal 120 arcsec cap, so clipping is not proven.
There are 8 upper outliers with `Constr=4`; the catalog specifically says this value means higher flux unreliability because center/size reached the fit engine's minimum or maximum. Upper-outlier Constr counts are `{'0': 35, '1': 353, '2': 301, '3': 72, '4': 8}`. Constr values 1–3 only count parameters at tolerance limits and are not by themselves treated as pathology. One upper outlier has `fitst=3` (iteration limit); top 50 fit statuses are `{'1': 50}`. Large values with fitst=1 and Constr below 4 are plausible large-source candidates, not automatically defects.
One row has invalid negative widths and was excluded: rowid 91131, source `l347_0681`, designation `HIGALPM347.0663-0.4192`; FWHMA=-52.73 arcsec, FWHMB=-899.58 arcsec, with uncertainties 7.24 and 3217.53 arcsec. Its positive fitst=1 does not make those widths usable.
The upper-outlier CSV keeps all 769 statistical outliers for review. `priority_tail_review.csv` identifies the eight Constr=4 outliers, the one fitst=3 outlier, and the five largest FWHMA rows. `larger_radius_single_object_searches.csv` contains only sources that exceed the recommended 60 arcsec radius; it has a header and zero data rows because the entire valid catalog is within that nominal half-width.


## Files
- `outputs/summary.json`: machine-readable statistics, quantiles, counts, thresholds, fit/axis diagnostics, and radius recommendation.
- `outputs/upper_outliers.csv`: every source above the upper 1.5 × IQR fence, sorted from largest to smallest, including source IDs/designations, coordinates, FWHMA/2 search radius, and review flags.
- `outputs/longest_fitted_axis_upper_outliers.csv`: outliers using max(FWHMA,FWHMB), supplied because the named axes are not numerically ordered consistently.
- `outputs/larger_radius_single_object_searches.csv`: sources needing more than the recommended common radius; header only because the count is zero.
- `outputs/nonoutlier_longer_axis_over_55_arcsec.csv`: six FWHMA non-outliers where FWHMB makes a 55 arcsec radius too small.
- `outputs/priority_tail_review.csv`: fit-status concerns plus the five largest FWHMA entries for targeted review.
- `outputs/extreme_tail_diagnostics.csv`: the 50 largest upper outliers (or all if fewer), with fit and morphology context.
- `outputs/fwhma_boxplot.png` and `.svg`: requested FWHMA box plot with linear zoom and full-range log views; 1.5 × IQR whiskers/fences are computed from linear arcsecond values.
- `outputs/longest_fitted_axis_boxplot.png` and `.svg`: supplemental box plot of max(FWHMA,FWHMB).
- `outputs/analysis_summary.md`: this written interpretation and caveats.
- `analyze_higalpmw_fwhma.py`: reproducible analysis source.

CDS catalog: https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/J/A%2BA/591/A149?format=html&tex=true
