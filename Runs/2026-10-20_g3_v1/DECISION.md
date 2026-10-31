# G3 adoption — 20 October 2026

The user authorized this separately stored rerun after a final contrary-evidence search. G3 is adopted for the local Molinari 2016 PMW geometry. This does not transfer the convention to other catalogs or releases.

## Definition

Preserve the catalog's A, B and PA without sorting the axes. A and B are full fitted FWHM widths. Let E and N be local Galactic east/north offsets in arcseconds, and P the stored PA in degrees:

```
along_A = -E cos(P) + N sin(P)
along_B =  E sin(P) + N cos(P)
q = (along_A / (A/2))² + (along_B / (B/2))²
```

Retain q ≤ 1, with the existing 5e-10 numerical boundary snap. On a Galactic north-up, east-left image, P runs counterclockwise from west to axis A. A can be shorter than B. The conventional Galactic north-through-east position angle of A is P−90° modulo 180°. For the major axis add 90° when B>A.

Equivalently, P is the Galactic north-through-east angle of **axis B**, modulo 180°. Thus the paper's bare “N→E” wording is not necessarily incompatible with G3; ambiguity arises because the angle-bearing axis is not specified there. It conflicts with G3 only if one additionally assumes it means the N→E angle of stored A.

Historical E0 instead applied P north through east in equatorial offsets. G1 would apply that same north-through-east rule in Galactic offsets. Establishing the Galactic frame alone does not distinguish G1 from G3.

## Primary evidence and contrary documentation

- [Molinari et al. 2016, A&A 591 A149](https://doi.org/10.1051/0004-6361/201526380), [PDF](https://irsa.ipac.caltech.edu/data/Herschel/Hi-GAL/docs/aa26380-15.pdf), Appendix A, Table A.1, printed A149 page 22: “Position angle of the elliptical Gaussian (N→E).” This is the directly conflicting shorthand if interpreted literally as PA of stored A from north. Page 24, OVERLAP_FLAG explanation: “east is higher Galactic longitude”. The latter explicitly establishes Galactic east in that explanation, strongly supporting the frame context; it does not itself define the ellipse angle's zero axis or which fitted width carries the angle.
- [Official IRSA column descriptions](https://irsa.ipac.caltech.edu/data/Herschel/Hi-GAL/gator_docs/higal_colDescriptions.html) call FWHMA the major-axis width and FWHMB the minor-axis width. Those labels cannot literally describe the observed local rows where A<B. PA is described only as position angle.
- [CuTEx User Guide](https://herschel.ssdc.asi.it/documents/CuTEx_User_Guide_v1_all.pdf), PDF page 21, §5.2: “is the orientation angle of the major axis of the gaussian respect to the x-axis”. The x-axis reference supports the image-coordinate interpretation; the word “major” requires caution with this catalog's unsorted A/B values.
- [Official CuTEx source archive](https://herschel.ssdc.asi.it/documents/Cutex_v1.tar), `CuTEx_99/Extraction/multi_funct.pro`, line 25: “should be oriented in anticlockwise from x-axis of image”. The implementation preserves the supplied two widths rather than sorting them. This is algorithm evidence; it is not proof that this release is byte-identical to the historical DR1 extraction executable.
- Local empirical check: `Reviews/2026-10-11_pa_convention_resolution/outputs/esa/map_pa_comparison.csv` and its generating `scripts/check_maps.py`. Across 17 deliberately selected ESA 350 μm cutouts, including eight A<B cases, G3 has the smallest angular difference from the freely fitted major-axis orientation in every case; median 1.06°, maximum 7.97°. The separate fixed-template residual criterion favors G3 in 16/17, not 17/17.

“Independent fit” here means the image's elliptical Gaussian orientation was free, with fixed multistart seeds 0°, 45°, 90°, 135°, not forced to the catalog PA. The fitted center and widths were also free within stated bounds, with a quadratic background. It is an independent orientation estimate from image pixels, not a different team's independent dataset or validation of every catalog row. HiPS pixels are reprojected and are not the original extraction pixels.

## Final contrary-evidence search

Queries included Hi-GAL/Molinari PA Galactic FWHMA/FWHMB CuTEx, Hi-GAL position-angle correction/erratum, CuTEx position angle x-axis, and exact Hi-GAL “position angle” with “equatorial” and “Galactic”. Checked official paper, IRSA documentation, CuTEx guide/source, and search results for corrections.

No newly found correction or contrary empirical result overturned G3. Contrary wording does exist and is retained above: “N→E” and “major/minor” labels are not silently discarded. The decision uses their context alongside the source implementation and stronger discriminating map evidence. A web search cannot prove that no contrary evidence exists anywhere.

## Controlled scope and provenance

- Preserve the accepted 17,596-parent table and its existing identity/match policy.
- Reprocess the same original infrared retrievals using G3; retain original IDs and catalog fields.
- Keep cross-survey provisional radii at 1″ GLIMPSE–UKIDSS, 2″ GLIMPSE–AllWISE, 1.2″ UKIDSS–AllWISE, and the same ambiguity/blend/control rules.
- Use the restored local `Maps & Catalog` directory through a new run-specific configuration.
- Write all outputs here, and regenerate the manual exercise separately under `Reviews/2026-10-20_g3_manual_clump_review`.
- `original_sha256.json` records historical scripts, configuration, parent and filtered output hashes before the run. The post-run validation checks they are unchanged.
- This remains a projected association and provisional cross-survey matching product. It does not identify YSOs or establish physical membership.

During matching, second-nearest extraction was optimized to select the already computed rank-2 rows instead of running Python callbacks for each source. Exact DataFrame equality with the historical search and relationship-refresh functions was verified on 15 cases covering ties, crowded/isolated candidates, invalid coordinates, asymmetric lists and RA wrap. The seven applicable existing function tests also passed. This changes computation cost, not the scientific rule. The completed G3 candidate pools were reused through the existing checkpoint option; no historical E0 pools were substituted.
