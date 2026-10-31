# PA convention: documentation and 350 μm map verification

11 October 2026. This investigation changes no production pipeline or accepted catalog.

**Conclusion: the local Molinari 2016 350 μm catalog supports G3.** Its stored PA behaves as the angle of the A axis counter-clockwise from Galactic west toward Galactic north. A and B must retain their catalog order. A is not necessarily the major axis.

Let P be the stored PA, reduced modulo 180° only when treating an unoriented ellipse. The supported sky-angle conversion is:

```
PA_A,Galactic = (P - 90°) mod 180°
PA_major,Galactic = (P - 90° + (90° if B > A else 0°)) mod 180°
PA_A,ICRS = (P - 90° + η) mod 180°
```

Here η is the position angle of Galactic north measured east of ICRS north at that source. It must be computed per source. A simple 90° subtraction applied within the equatorial pipeline would miss this frame rotation. The equivalent image statement is that on a Galactic-north-up, Galactic-east-left map, the A-axis angle from the rightward x-axis is P. FWHM ellipse semiaxes remain A/2 and B/2.

## Documentation that can be checked manually

1. **Molinari et al. (2016), A&A 591, A149, Appendix A, Table A.1, printed and PDF page 22.** The PA entry reads: “Position angle of the elliptical Gaussian (N→E).” The width entries explicitly refer to axes a and b, without asserting major/minor order. This sentence does not identify the coordinate frame or which fitted axis PA follows. Interpreted as an ordinary north-through-east PA of A, it conflicts with the observed catalog behavior. It is not an explicit statement of G3. [Original PDF, page 22](https://irsa.ipac.caltech.edu/data/Herschel/Hi-GAL/docs/aa26380-15.pdf#page=22).

2. **CDS/VizieR ReadMe for J/A+A/591/A149, SPIRE byte descriptions, lines 344–354 in the saved copy.** This repeats the a/b width descriptions and the N E PA notation. It does not independently resolve the ambiguity. [Official ReadMe](https://cdsarc.cds.unistra.fr/ftp/J/A+A/591/A149/ReadMe).

3. **Faustini et al., CuTEx User’s Guide v1.0, §5.2, PDF page 21** (the displayed footer is incorrectly “2”). The PA entry reads: “is the orientation angle of the major axis of the gaussian respect to the x-axis”. The x-axis reference supports a pixel-angle interpretation, but its major-axis wording does not fit the A<B catalog cases. [Guide, PDF page 21](https://herschel.ssdc.asi.it/documents/CuTEx_User_Guide_v1_all.pdf#page=21).

4. **Official CuTEx IDL source distributed by ASI SSDC**, downloaded from the [CuTEx page](https://herschel.ssdc.asi.it/index.php?page=cutex.html) as [Cutex_v1.tar](https://herschel.ssdc.asi.it/documents/Cutex_v1.tar), nested `CuTEx_IDL.tar`, directory `CuTEx_99/Extraction/`:
   - `multi_funct.pro`, line 25, says “should be oriented in anticlockwise from x-axis of image”. More decisively, executable line 47 rotates the first-width coordinate as x cos(P)+y sin(P), so its axis vector is (cos(P), sin(P)). This establishes the direction and sign without relying on the prose comment. The quadratic-background variant uses the same rotation.
   - `mpfit_gaussians.pro`, lines 360–361 and 385, passes the two width parameters and angle into sx, sy and pa without major/minor sorting.
   - `extract_photo.pro`, lines 1580–1581, writes sx-derived FWHM, sy-derived FWHM and pa in that order; line 1627 writes the same order and angle into an image-coordinate ellipse region.

The public package is supporting implementation evidence; I have not proved it is byte-for-byte the historical DR1 processing build. The map measurements below are the independent check against the actual catalog values. The documentation ambiguity should be recorded explicitly rather than presenting G3 as a verbatim paper definition. In fact G3 also implies PA_B,Galactic=P modulo 180°, so the paper's N→E phrase could describe the B axis. The paper never specifies that association; this evidence does not by itself prove that its sentence is erroneous under every interpretation.

## Actual map products and scope

I downloaded numerical FITS maps, not screenshots, for the same 17 sources in two services:

- **ESA/HSA SPIRE350 HiPS**, all public SPIRE 350 μm observations. [Official metadata](https://skies.esac.esa.int/Herschel/SPIRE350/properties) specify numerical FITS, order 6, 512-pixel tiles and a HiPS pixel scale of 0.001789° (6.44 arcsec). These are reprojected archive observations, not an asserted copy of the exact DR1 ROMAGAL pixels. No extra 37-arcsec smoothing is declared in this metadata.
- **IRAP/CADE Hi-GAL 350 μm HiPS**, explicitly smoothed to 37 arcsec, HiPS pixel scale 0.003579° (12.88 arcsec). [CADE product documentation](https://cade.irap.omp.eu/doku.php?id=herschel_hi-gal). The service metadata are preserved locally.

Both were obtained through CDS hips2fits as 6-arcmin Galactic TAN cutouts, 120×120 output pixels. The 3-arcsec output pixels are oversampling, not the angular resolution. FITS WCS centers were checked against the catalog's ICRS positions transformed to Galactic coordinates. All 34 cutouts have finite data over the whole image. URLs and SHA-256 hashes are in the two download manifests. Both products originate in Herschel observations; agreement between them is not an independent astronomical detection.

I could not retrieve the exact original DR1 ROMAGAL tiles through the VIALACTEA endpoint during this check. The paper describes 8-arcsec 350 μm ROMAGAL pixels on page 4; neither reprojected service is labelled here as those native pixels. The conclusion is strongly supported for the sampled local catalog, but it is not an author-issued erratum or an exhaustive validation of every tile/band/release.

## Selection and measurement

The source list was fixed before testing map orientations: positive A/B, axis ratio ≥1.5, SNR≥20, fitst=1, Constr=0, Ncomp=1, nearest other catalog entry >90 arcsec, 10°≤l≤60°, |b|<1°. I took up to three highest-SNR entries in each of three longitude bins and each width ordering. One stratum had only two eligible entries: 17 total, eight A<B and nine A>B. This avoids selecting sources because their PA agrees with a hypothesis. The catalog-neighbor isolation cut does not imply an emission-free background.

The selected entries are directly identified in the original 350 μm catalog. Sixteen also appear in the accepted parent table; their parent provenance is retained in the CSV. Parent associations are not used to decide the PA convention.

For each map I fitted an elliptical Gaussian plus quadratic background, with center, widths and angle free. Four initial angles (0°, 45°, 90°, 135°) were used, independent of catalog PA. The fitting radius was max(70 arcsec, 1.25×largest catalog FWHM); center shifts were limited to ±15 arcsec on each axis. All fits converged. The independently fitted major-axis angle is compared to the major-axis direction predicted by each hypothesis, respecting A/B order. These are morphology checks, not attempts to reproduce CuTEx photometry or formal independent-pixel likelihoods.

The secondary template comparison holds catalog center and widths fixed and refits amplitude/background. CADE templates use approximate circular resolution matching from 25 to 37 arcsec; ESA templates use catalog widths directly. Every fitted template amplitude is positive. Width mismatch and background morphology can affect this secondary ranking, so angular agreement is the primary diagnostic.

All angles below are axial: differences are wrapped to [0°,90°].

| Hypothesis | Meaning of the stored PA for axis A | ESA median angular error | CADE median angular error |
|---|---|---:|---:|
| E0 | ICRS north through east: PA_A,ICRS=P | 27.22° | 28.57° |
| G1 | Galactic north through east: PA_A,Gal=P | 88.94° | 86.45° |
| G2 | Mirrored x-axis interpretation: PA_A,Gal=90°−P | 64.00° | 64.45° |
| G3 | Counter-clockwise from Galactic west: PA_A,Gal=P−90° | 1.06° | 3.55° |

G3 has the smallest independent angular error for all 17 ESA sources, with a maximum error of 7.97°. It also wins 16/17 fixed-template comparisons. The remaining ESA template winner is G2 for HIGALPM056.8949−0.1895, where P=90.6° makes G2 and G3 only 1.2° apart; the free map fit still favors G3. In CADE, G3 wins 16/17 templates; the one E0 winner is HIGALPM012.4822+0.8949, whose ESA map instead favors G3. These exceptions are retained, not dropped.

**A<B is decisive.** Across those eight ESA cases, G3's median error is 0.55°. Treating the raw pixel PA as a major-axis angle instead gives 89.45°. Across the nine A>B cases, G3's median error is 2.26°. This supports keeping PA attached to A, then adding 90° only when explicitly converting to the major-axis direction because B>A.

## All 17 source results

PA values below are reduced modulo 180° for readability. Predicted and fitted major-axis PA are Galactic north through east. Source names and raw negative PA values are retained in the CSV.

| Source | A (arcsec) | B (arcsec) | Stored PA mod 180° | G3 major PA | ESA map major PA | Difference |
|---|---:|---:|---:|---:|---:|---:|
| HIGALPM012.9877+0.3549 | 28.09 | 45.97 | 39.6° | 39.6° | 40.05° | 0.45° |
| HIGALPM011.9790-0.6442 | 31.99 | 49.01 | 102.8° | 102.8° | 101.11° | 1.69° |
| HIGALPM013.7973+0.4258 | 82.00 | 47.07 | 153.9° | 63.9° | 66.16° | 2.26° |
| HIGALPM024.5208-0.5634 | 38.74 | 25.49 | 121.4° | 31.4° | 32.60° | 1.20° |
| HIGALPM012.4822+0.8949 | 66.77 | 41.32 | 15.1° | 105.1° | 97.61° | 7.49° |
| HIGALPM030.9206+0.0918 | 31.51 | 49.19 | 39.8° | 39.8° | 39.15° | 0.65° |
| HIGALPM039.3883+0.3321 | 27.15 | 45.67 | 17.5° | 17.5° | 17.06° | 0.44° |
| HIGALPM033.5369-0.1114 | 33.92 | 52.26 | 146.3° | 146.3° | 146.39° | 0.09° |
| HIGALPM032.7065-0.0596 | 44.35 | 29.56 | 81.6° | 171.6° | 170.54° | 1.06° |
| HIGALPM031.9758-0.9902 | 70.80 | 45.61 | 56.0° | 146.0° | 148.34° | 2.34° |
| HIGALPM037.3211+0.1644 | 46.57 | 29.22 | 130.8° | 40.8° | 41.31° | 0.51° |
| HIGALPM056.8949-0.1895 | 29.25 | 44.00 | 90.6° | 90.6° | 90.47° | 0.13° |
| HIGALPM053.8409+0.5367 | 30.96 | 50.60 | 140.5° | 140.5° | 141.26° | 0.76° |
| HIGALPM045.1842-0.5528 | 29.58 | 47.61 | 95.7° | 95.7° | 98.73° | 3.03° |
| HIGALPM049.6690-0.4560 | 44.26 | 27.73 | 68.1° | 158.1° | 150.13° | 7.97° |
| HIGALPM055.5512-0.2160 | 40.11 | 26.14 | 142.8° | 52.8° | 46.86° | 5.94° |
| HIGALPM043.0364-0.5141 | 42.27 | 27.57 | 124.4° | 34.4° | 33.65° | 0.75° |

## Manual verification and proposed next step

Open the overlays below. Galactic north is up and west is right. Green solid = G3; rust dashed = E0; grey dotted = G1; black line = the free map fit's major-axis direction. Ellipse sizes remain the catalog FWHM. G2 is evaluated numerically in the CSV but omitted from the overlay to keep it legible.

For a simple A<B example, HIGALPM012.9877+0.3549 has A=28.09 arcsec, B=45.97 arcsec, P=39.6°. The map's major PA is 40.05°. Under G3, A points at 129.6° and the longer B axis points at 39.6°: the observed elongation. Calling the stored pixel angle a major-axis angle rotates that ellipse by 90°.

For an A>B example, HIGALPM032.7065−0.0596 has A=44.35 arcsec, B=29.56 arcsec, P=81.6°. G3 predicts a Galactic major PA of 171.6°, compared with 170.54° in the map. A conventional Galactic PA of 81.6° is nearly perpendicular.

I recommend adopting G3 as the documented interpretation for this local 350 μm catalog. Before regenerating scientific outputs, implement the conversion in one explicit adapter, preserve raw PA/A/B, record the convention and source evidence in metadata, and add geometry tests for both A>B and A<B with WCS frame rotation. Then regenerate ellipse membership and compare changes by parent-match provenance. Do not silently relabel existing E0 outputs or treat this as validation of the parent-source association policy. No such pipeline changes were made in this investigation.

If formal catalog-author confirmation is required for a publication, the narrow question is whether the DR1 PA field was exported unchanged from the first-width CuTEx pixel angle, despite Table A.1's N→E label. The present numerical evidence already strongly supports that interpretation.

## Evidence files

- [ESA overlays, sources 1–6](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/outputs/esa/pa_map_overlays_1.png>)
- [ESA overlays, sources 7–12](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/outputs/esa/pa_map_overlays_2.png>)
- [ESA overlays, sources 13–17](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/outputs/esa/pa_map_overlays_3.png>)
- [ESA measurements](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/outputs/esa/map_pa_comparison.csv>)
- [CADE measurements](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/outputs/map_pa_comparison.csv>)
- [Selection and provenance](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/outputs/selected_sources.csv>)
- [ESA download manifest](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/outputs/esa_map_download_manifest.json>)
- [CADE download manifest](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/outputs/map_download_manifest.json>)
- [Molinari page 22 rendered](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/docs/Molinari_2016_page22.png>)
- [CuTEx PDF page 21 rendered](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/docs/CuTEx_page21.png>)
- [VizieR ReadMe](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/docs/VizieR_ReadMe.txt>)
- [CuTEx model source](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/docs/cutex_idl/CuTEx_99/Extraction/multi_funct.pro>)
- [CuTEx output source](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/docs/cutex_idl/CuTEx_99/Extraction/extract_photo.pro>)
- [Selection script](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/scripts/select_sources.py>)
- [Map retrieval script](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/scripts/download_maps.py>)
- [Map analysis and figure script](</Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Reviews/2026-10-11_pa_convention_resolution/scripts/check_maps.py>)

Reproduction: run `select_sources.py`, then `download_maps.py` once without and once with `--esa`, followed by `check_maps.py` without/with `--esa`. Use a Python environment with NumPy, pandas, Astropy, SciPy and Matplotlib. This run used `/Users/vold/opt/anaconda3/bin/python` for scientific analysis. Network access is needed only for map retrieval. `write_report.py` packages the results using the standard library.

The extra `maps/probe.fits` was an early API-coordinate probe, is not a selected-source map, and was excluded from every measurement and figure.
