# Verification report: Hi-GAL / GLIMPSE / AllWISE / UKIDSS pipeline

All work was done in `SCRATCH = /private/tmp/claude-501/.../scratchpad/verify/` (scripts in `scripts/`, outputs in `out/`).
The project folder (ROOT) was only read; Python was run with `-B` and `PYTHONDONTWRITEBYTECODE=1`; a `find -newer` check at the end found no file in ROOT newer than my first script.
Python 3.9.18, astropy 5.3.4, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4. No packages were installed.

"Measured" = directly computed. "Interpretation" = my reading; it is labelled as such.

---------------------------------------------------------------------------------------------------

## Verdict summary

| Task | Verdict |
|---|---|
| T1 PA frame | **E0 (PA from equatorial N through E) is contradicted by the catalog itself.** The PA is an angle in the Galactic map frame, counter-clockwise N to E (+l is east), with axis A as the reference axis. The zero point is +b (G1) or the −l/pixel-x axis (G3); the catalog alone cannot separate these two (90° apart). E0 reproduces the existing counts exactly. Switching convention changes 23–44 % of the memberships and the member set of 41–99 % of clumps. |
| T2 selection bias | Excluded clumps are **not** more protostellar (39.44 % vs 39.44 %, 95 % CI of the difference ±1.5 pts), brighter, or more massive. They are more **crowded** (acceptance 83 % isolated vs 55 % crowded). Small but significant shifts in T, L/M, T_bol. Two small sub-groups (146 clumps) are more protostellar. |
| T3 group accounting | Buckets reconcile exactly; no source in zero or two buckets. No singletons exist in the multiwavelength table. **17.7 % of GLIMPSE, 92.7 % of AllWISE and 88.8 % of UKIDSS unique sources are not in `provisional_multiwavelength_sources`.** 17,479 three-survey groups (97.5 % of all three-survey components) are discarded because the UKIDSS–AllWISE edge is missing, almost always because of the `possible_blend` flag. `coverage_limited_cases` is empty by construction. |
| T4a tests | 8 passed. |
| T4b asymmetric test | Index mapping in `search_candidates` is correct (5 tests pass, incl. NaNs). |
| T4c uncertainties | GLIMPSE `dra`/`ddec` are on-sky (measured: (dra²+ddec²)/(dl²+db²) = 1.0000), so the extra cos(dec) in `uncertainty_metrics` is wrong for GLIMPSE. The AllWISE `sigra` convention is not stated locally and my test is only weakly informative. The cos(dec) effect is confined to diagnostic columns, not to acceptance. |
| T4d UKIDSS | The 31 zero-match clumps form one compact patch (l 46.96–47.72, b 0.15–0.77): a coverage gap, not "no sources". There is no UKIDSS deficit at l<15. |
| T4e IPAC colspecs | No mismatch against astropy (first / middle / last 2,000 rows of both tables, all columns), and no field spills across a bar position in any of the 3.1 M data rows. |

---------------------------------------------------------------------------------------------------

## T1. Position-angle frame

### T1(a) η = equatorial position angle of local Galactic north (script `t1a_eta.py`)

Method: for each of the 17,596 parent centres (`pmw_ra`, `pmw_dec`), convert to Galactic, step 0.01° toward +b (and, for handedness, +l by 0.01°/cos b), convert back to ICRS, take `SkyCoord.position_angle`. Step 0.001° gives the same answer to 3.5e-9°.

| Quantity | min | median | max |
|---|---:|---:|---:|
| η (deg E of N) | 297.111 | 297.601 | 300.265 |
| PA(+l) − PA(+b) (deg) | 89.99991 | 90.000005 | 90.00009 |

- Handedness confirmed: +l lies at η+90° (not η−90°), to better than 1e-4°. At Sgr A* the same code gives η = 301.40°.
- My Galactic coordinates agree with `pmw_glon_deg/pmw_glat_deg` to ≤0.034″.

| glon bin | n | η min | η median | η max |
|---|---:|---:|---:|---:|
| 10–20 | 4,115 | 297.55 | 298.26 | 299.36 |
| 20–30 | 4,198 | 297.11 | 297.34 | 297.86 |
| 30–40 | 3,737 | 297.11 | 297.15 | 297.39 |
| 40–50 | 3,029 | 297.22 | 297.68 | 298.40 |
| 50–60 | 2,517 | 297.96 | 298.77 | 300.27 |

**Measured consequence:** over the whole parent footprint, Galactic north is ≈ −62.4° from equatorial north with only ±1.6° spread. So E0→G1 is, to within about 3°, a *constant* rotation of every ellipse by ≈62°, not an l-dependent scrambling. (Interpretation: E0→G3 is then a ≈28° rotation, which is why G3 changes memberships least in T1c.)

Per-parent η is in `out/t1a_eta_per_parent.csv`.

### T1(b) Empirical convention test (scripts `t1b_pa_convention.py`, `t1b2_gradient_and_tiles.py`, `t1b3_neighbor_alignment.py`, `t1b3b_neighbor_other_bands.py`, `t1b4_major_axis_hist.py`)

Selection: Molinari 350 µm, 161,946 rows → A,B>0 (the raw file contains negative FWHM sentinel values, min −52.7 and −899.6), max/min axis ratio ≥1.3, `fitst`==1, `Constr`<4 → **N = 120,148**. φ = PA if FWHMA≥FWHMB else PA+90 (mod 180). η computed per source from its RAJ2000/DEJ2000 and kept on a continuous branch [100°,460°) (an earlier run that wrapped η at 360° gave a spurious fit; it was caught and fixed). 14 bins of 10° in l from −70 to +70, l wrapped to (−180,180].

**Test 1: stability of bin-mean angle with l.** Axial (doubled-angle) means; figure `out/t1b_pa_vs_l.png`; table `out/t1b_pmw_binned_phiA.csv`.

| l bin | n | η | φ mean | R(φ) | (φ−η) mean | R(φ−η) | (φ+η) mean | σ(φ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| −70..−60 | 7,174 | 375.6 | 121.9 | 0.066 | 104.0 | 0.065 | 139.8 | 3.6 |
| −60..−50 | 8,385 | 355.8 | 106.5 | 0.048 | 110.0 | 0.046 | 102.8 | 4.6 |
| −50..−40 | 8,572 | 338.1 | 119.2 | 0.065 | 143.6 | 0.060 | 95.2 | 3.4 |
| −40..−30 | 9,834 | 323.8 | 123.0 | 0.052 | 159.6 | 0.049 | 86.5 | 3.9 |
| −30..−20 | 10,285 | 314.1 | 130.5 | 0.063 | 177.4 | 0.063 | 83.5 | 3.2 |
| −20..−10 | 10,118 | 307.5 | 147.7 | 0.065 | 20.3 | 0.066 | 95.1 | 3.1 |
| −10..0 | 10,080 | 303.3 | 144.9 | 0.043 | 21.6 | 0.042 | 88.1 | 4.7 |
| 0..10 | 9,062 | 300.0 | 151.9 | 0.059 | 32.1 | 0.060 | 91.7 | 3.6 |
| 10..20 | 9,922 | 298.3 | 137.0 | 0.067 | 18.7 | 0.067 | 75.3 | 3.1 |
| 20..30 | 9,602 | 297.4 | 131.1 | 0.057 | 13.7 | 0.057 | 68.4 | 3.6 |
| 30..40 | 8,893 | 297.2 | 125.2 | 0.062 | 8.0 | 0.062 | 62.3 | 3.5 |
| 40..50 | 7,516 | 297.7 | 140.9 | 0.072 | 23.2 | 0.072 | 78.7 | 3.2 |
| 50..60 | 6,904 | 298.9 | 137.7 | 0.043 | 18.6 | 0.043 | 76.7 | 5.6 |
| 60..70 | 2,996 | 300.5 | 130.7 | 0.037 | 10.2 | 0.037 | 71.2 | 10.1 |

Summary (350 µm; 250/500 µm in `out/t1b_summary.csv` give the same ordering):

| Statistic | φ (raw) | φ−η (equatorial N→E) | φ+η (equatorial N→W) |
|---|---:|---:|---:|
| rms deviation of bin means (deg) | **12.2** | 34.6 | 17.4 |
| peak-to-peak of bin means (deg) | **45** | 108 | 77 |
| χ² about a constant, 13 dof | **137** | 1131 | 353 |
| 250 µm / 500 µm rms (deg) | 12.7 / 9.2 | 34.2 / 32.0 | 19.1 / 15.8 |

Restricting to the strong-gradient region l<−10 (N=54,368, η spans ≈81°): χ² (11 dof) = 83 for φ, 661 for φ−η, 247 for φ+η. WLS slope dφ/dη = −0.29 ± 0.12 (errors scaled by √χ²ᵣ=2.3).
Restricting to l≥10 (the parent-sample range, η span 4.8°): χ² (10 dof) = 31.0 / 29.4 / 33.0, i.e. **no discriminating power from drift inside the parent footprint**.
Profile R(s) of the doubled angle of φ−sη: R(0)=0.054, R(+1)=0.032, R(−1)=0.049; maximum at s = −0.35 [bootstrap 95 %: −0.43, −0.25], R=0.056 (`out/t1b_profile_s.png`).

Measured: φ is far more stable than φ−η, and equatorial N→E is rejected; however φ is *not* perfectly constant (bin means scatter by ≈12° against ≈3–5° statistical error; best-fit s is −0.35, not 0). The residual l-dependence is not explained by either frame hypothesis. Because of it I did not rely on this test alone.

**Test 2 (added): neighbour alignment, independent of the l-trend.** Fitted elongated sources point preferentially at nearby catalog neighbours. For each hypothesis I convert the catalog orientation to a sky orientation and measure the angle Δ between axis A and the sky direction to each neighbour (R = doubled-angle resultant length). Script `t1b3_neighbor_alignment.py`; figure `out/t1b3_neighbor_alignment_vs_l.png`.

Pairs 5–60″ (350 µm, 82,308 pairs):

| Hypothesis | R | mean Δ |
|---|---:|---:|
| Galactic, PA from +b toward +l (G1) | 0.229 | 90.0° |
| Galactic, PA from −l toward +b (G3) (same R; Δ shifted by 90°) | 0.229 | 0.0° |
| Equatorial N→E (E0) | 0.168 | 139° |
| Equatorial N→W | 0.002 | n/a |
| Galactic mirror sense, PA from +l toward +b (G2) | 0.002 | n/a |

By 10° l bins (`out/t1b3_neighbor_alignment_by_l.csv`): the Galactic-frame Δ is **90° ± 1–2° in every bin from l=−70 to +70** (88.8–92.2, σ≈1.0–2.3°), while the equatorial-frame Δ rises from 76° (l=−65) through 94°, 111°, 128°, 136°, 142°, 146° to ≈150° at l≈0 and stays at 148–153° for l>0. Same result in 250 µm (R 0.341, Δ=90.2°) and 500 µm (R 0.228, Δ=90.4°) (`t1b3b`). Treating PA as the *major*-axis angle regardless of axis labelling (φ_PA instead of φ_A) lowers R from 0.30 to 0.10 at 5–25″ (PA follows axis A, as the pipeline assumes). Splitting by A≥B (66 %) and A<B: the *major* axis, in the G1 labelling, is at 90° to the neighbour direction in both subsets.

**Test 3 (added): pixel axes of the 65 PMW tiles** (≥200 sources each, Xpos/Ypos vs GLON/GLAT; `out/t1b2_tile_pixel_axes.csv`): in every tile pixel +y points to +b (90.000° from +l, scatter 0.002°), pixel +x points to −l (180.000°), 8.0″ square pixels, parity −1. So the fit frame is the Galactic map frame with x = −l, y = +b, as assumed in the task.

**Conclusion (with caution).**
- Measured: orientation statistics are tied to the Galactic frame at all l; the equatorial N→E reading would require the preferred neighbour-axis offset to drift by ≈75° across the catalog. The sense of rotation is counter-clockwise on the sky N→E (the mirror sense and N→W give R≈0).
- Interpretation, not measured: Δ(A, neighbours) = 90° (G1) or 0° (G3) are algebraically equivalent in R, so the catalog cannot separate G1 from G3 without a prior. If fitted elongation points toward close neighbours (blends/chains), G3 is preferred; that is also the usual "angle counter-clockwise from the image x-axis" convention and the x-axis is −l. The CDS note gives no support for either. Treat G3 as favoured but unproven; use the map or the CuTEx documentation to settle it.
- The l-trend test cannot be used inside 10<l<60 (η nearly constant), and even outside it leaves unexplained residual structure.

### T1(c) Membership impact on the raw 65″ retrievals (scripts `t1c_membership.py`, `t1c_validate_conventions.py`)

All three surveys in full (GLIMPSE 2,701,972; AllWISE 419,366; UKIDSS 19,918,186 pairings). Offsets come from astropy `spherical_offsets_to` in the ICRS frame (E0) or the Galactic frame (G1–G3), centre = (`pmw_ra`,`pmw_dec`), a=FWHMA/2 along axis A, b=FWHMB/2, same 5e-10 snap as the pipeline.

**E0 reproduces the existing filtered products exactly**: 285,544 / 46,150 / 2,068,488 rows, and the (clump_id, source) pair lists are identical row for row (0 only-mine, 0 only-existing); unique sources 284,309 / 45,911 / 2,059,419. No bug found.

Convention validation: G1 ≡ E0 with PA→PA+η gave 0 differing rows of 419,366 (AllWISE); the wrong-handedness control PA−η differs in 18,328 rows; G2 ≡ G1(90°−PA) and G3 ≡ G1(PA−90°) with 0 differing rows.

| Survey | Conv. | inside rows | rows differing from E0 | E0 rows retained | clumps with changed member set | clumps count Δ≥1 | clumps count Δ≥50 % | unique sources inside | unique only in E0 / only in this conv. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GLIMPSE | E0 | 285,544 | 0 | 100 % | 0 | 0 | 0 | 284,309 | n/a |
| | G1 | 287,761 | 124,919 | 78.5 % | 16,265 | 13,469 | 645 | 286,792 | 60,126 / 62,609 |
| | G2 | 286,399 | 92,639 | 83.9 % | 14,602 | 12,093 | 474 | 285,292 | 44,998 / 45,981 |
| | G3 | 284,690 | 68,852 | 87.8 % | 14,844 | 12,154 | 364 | 283,213 | 34,252 / 33,156 |
| AllWISE | E0 | 46,150 | 0 | 100 % | 0 | 0 | 0 | 45,911 | n/a |
| | G1 | 46,357 | 19,329 | 79.3 % | 10,247 | 8,313 | 4,408 | 46,169 | 9,356 / 9,614 |
| | G2 | 46,252 | 14,196 | 84.7 % | 8,096 | 6,721 | 3,455 | 46,038 | 6,896 / 7,023 |
| | G3 | 46,079 | 10,695 | 88.3 % | 7,177 | 6,184 | 2,909 | 45,801 | 5,273 / 5,163 |
| UKIDSS | E0 | 2,068,488 | 0 | 100 % | 0 | 0 | 0 | 2,059,419 | n/a |
| | G1 | 2,086,997 | 913,963 | 78.4 % | 17,460 | 16,064 | 48 | 2,079,477 | 438,932 / 458,990 |
| | G2 | 2,075,077 | 676,091 | 83.8 % | 17,097 | 15,409 | 24 | 2,066,874 | 328,215 / 335,670 |
| | G3 | 2,059,650 | 502,100 | 87.6 % | 17,370 | 15,490 | 5 | 2,048,652 | 251,174 / 240,407 |

"rows differing" = symmetric difference of (clump, source) membership; "Δ≥50 %" = |ΔN| ≥ 0.5·max(N_E0,1). Out of 17,596 parents. Net inside counts barely move (≤0.9 %), but the *identity* of members changes strongly: 20 % of unique AllWISE sources and 21 % (G1) of unique UKIDSS sources enter or leave the sample. Clumps with zero members: AllWISE 1,332 → 1,272/1,320/1,363; GLIMPSE 59 → 54/57/61; UKIDSS 35 → 35/35/35.
The previously saved `pa_membership_sensitivity.csv` tested a +90° rotation (138,571 / 21,457 / 1,011,977 changed); the numbers above are for the physically motivated alternatives.
Per-clump member counts: `out/t1c_AllWISE_per_clump_counts.csv`, `out/t1c_GLIMPSE_per_clump_counts.csv` (and UKIDSS) with columns `clump_id, n_E0, n_G1, n_G2, n_G3, ndiff_rows_G1..G3`.

**T1 verdict:** E0's frame assumption is not supported. The data indicate a Galactic-frame PA (CCW N→E), referenced to axis A; G1 vs G3 unresolved (G3 favoured by the neighbour-alignment prior). E0 implementation itself is exact.

---------------------------------------------------------------------------------------------------

## T2. Selection bias of the positional parent match (script `t2_selection_bias.py`)

Footprint (10≤glon≤60, |glat|≤1, Elia band-merged coordinates): **22,824**. Accepted 17,596 (parent `elia_id`), excluded 5,228 = 5,125 ambiguous + 103 distant (diagnostics CSVs); accepted ∪ excluded equals the footprint exactly, no overlap.

Excluded by reason: **A** 5<d1≤20″: 5,082; **B** d1≤5″ with near-tie/collision flags: 43 (A+B = the 5,125 ambiguous); **C** d1>20″ ("distant"): 103. So 99.2 % of exclusions (5,185/5,228: groups A and C) simply have a nearest PMW source more than 5″ away (97.2 % at 5–20″, 2.0 % beyond 20″); only 0.8 % are d1≤5″ ties/collisions.

`evol_flag` codes (no documentation in the project; meaning *inferred from the data*): 0 = no 70 µm flux, median M 4.9 M☉ (likely low-mass/unbound starless); 1 = no 70 µm flux, median M 107 M☉ (likely bound/prestellar); 2 = 92 % have f70 (protostellar). "Protostellar" below = evol_flag 2.

| evol_flag | accepted n (%) | excluded n (%) |
|---|---:|---:|
| 0 | 1,028 (5.84) | 246 (4.71) |
| 1 | 9,628 (54.72) | 2,920 (55.85) |
| 2 | 6,940 (39.44) | 2,062 (39.44) |

χ² test of the 3-category distribution: p = 0.006 (the difference is in the 0/1 split). **Protostellar fraction difference (excluded−accepted) = +0.0000, 95 % bootstrap CI [−0.0147, +0.0149]** (5,000 resamples).
By sub-group: A −0.74 pts [−2.3, +0.8] (38.7 %); B +16.4 pts [+2.1, +30.7] (55.8 %, n=43); C +29.5 pts [+20.5, +38.4] (68.9 %, n=103).

Continuous properties (all excluded vs accepted; mass/L_bol logs use positive values only; 13.7 % of footprint clumps have no distance and non-positive mass/L_bol in both groups, 86.3 % vs 86.4 % valid):

| Property | median accepted | median excluded | Δ median | KS p | MWU p | AUC(excl>acc) |
|---|---:|---:|---:|---:|---:|---:|
| log M | 2.677 | 2.663 | −0.014 | 0.11 | 0.85 | 0.499 |
| log L_bol | 2.384 | 2.370 | −0.013 | 3e-3 | 5e-3 | 0.486 |
| log L/M | −0.312 | −0.374 | −0.062 | 6e-8 | 2e-8 | 0.472 |
| T (K) | 12.6 | 12.3 | −0.3 | 4e-10 | 3e-12 | 0.468 |
| dist (kpc) | 8.63 | 8.66 | +0.03 | 0.93 | 0.80 | 0.499 |
| log Σ | −0.770 | −0.796 | −0.026 | 0.01 | 0.016 | 0.489 |
| T_bol (K) | 21.29 | 20.94 | −0.35 | 2e-5 | 7e-5 | 0.482 |
| log lratio | 0.996 | 0.959 | −0.037 | 2e-6 | 2e-6 | 0.478 |
| glon | 31.02 | 30.39 | −0.63 | 2e-3 | 0.037 | 0.491 |
| frac. finite f70 | 34.7 % | 32.2 % | −2.5 pts | 0.011 | 7e-4 | 0.487 |
| # PMW sources within 60″ | 1 | 2 | +1 | 7e-138 | 2e-151 | **0.606** |
| # PMW sources within 120″ | 3 | 4 | +1 | 4e-74 | 2e-102 | 0.596 |
| # Elia clumps within 60″ (mean) | 0.24 | 0.42 | | | | 0.569 |

Acceptance rate vs crowding (# PMW within 60″): 1 → 83.3 % (12,988), 2 → 71.0 % (6,714), 3–4 → 65.3 % (2,910), ≥5 → 54.8 % (199). Acceptance by evol_flag: 80.7 % / 76.7 % / 77.1 %. By glon 76.2–78.0 %. Logistic regression of "excluded" on standardised features: crowding z = +23.7; f70 z = −4.2; log M, T, log L_bol not significant (|z|<1.7).

Group B and C (146 clumps) are brighter (median log L_bol +0.41 and +0.31 dex, T_bol +9 and +11 K), but they are 0.6 % of the footprint.

**T2 verdict:** Measured: no overall protostellar, mass or luminosity bias. The only substantial systematic difference is **crowding**: clumps with several 350 µm neighbours are preferentially excluded (a bias against crowded regions). Very small but statistically significant shifts in T (−0.3 K), L/M (−0.06 dex), T_bol (−0.35 K) go in the "slightly colder/less evolved" direction. Interpretation: the sample is not biased toward protostars; it is biased against crowded fields, which matters for any later YSO-density or clustering statistic.

---------------------------------------------------------------------------------------------------

## T3. Cross-match group accounting (scripts `t3_group_accounting.py`, `t3b_missing_ua_edge.py`)

Unique ellipse-filtered sources: GLIMPSE 284,309, AllWISE 45,911, UKIDSS 2,059,419 (checked against both `unique_survey_detections/` and the ellipse-filtered Parquet: identical ID sets).

| Bucket | GLIMPSE | AllWISE | UKIDSS |
|---|---:|---:|---:|
| multiwavelength, survey_count = 1 | 0 | 0 | 0 |
| multiwavelength, survey_count = 2 | 233,476 | 2,911 | 230,587 |
| multiwavelength, survey_count = 3 | 444 | 444 | 444 |
| unresolved_conflict | 0 | 0 | 0 |
| unresolved, missing_pairwise_support | 17,479 | 17,479 | 17,479 |
| unmatched, ambiguous_candidate_only | 26,417 | 22,191 | 219,972 |
| unmatched, no_accepted_counterpart | 6,493 | 2,886 | 1,590,937 |
| coverage_limited_cases | 0 | 0 | 0 |
| **sum** | **284,309** | **45,911** | **2,059,419** |
| in no bucket / in 2 buckets | 0 / 0 | 0 / 0 | 0 / 0 |
| **Not in provisional_multiwavelength_sources** | **50,389 (17.72 %)** | 42,556 (92.69 %) | 1,828,388 (88.78 %) |

- Group tables: 233,931 provisional groups (G+U 230,576; A+G 2,900; A+U 11; A+G+U 444) + 17,479 unresolved. **No singletons ever appear** (survey_count=1: 0 rows) because groups are connected components of *accepted links* only; a source without an accepted link exists only in `unmatched_detections`. `unresolved_conflict` (duplicate survey in one component) never occurs; all 17,479 unresolved groups are `missing_pairwise_support`, each a 3-member path with one of the three edges absent.
- `coverage_limited_cases.parquet` has 0 rows. This is by construction: the coverage test requires the source to lie within 65−5 = 60″ of a parent centre, but every ellipse-filtered source lies inside an ellipse whose largest half-axis is 59.33″ (validation_report.json), so the test cannot fire. It also cannot flag the UKIDSS gap in T4d, since those clumps have no sources at all.

Accepted links (`provisionally_accepted_associations`, 269,777) by the status of the group they sit in:

| Group status | G–U links | G–A links | U–A links |
|---|---:|---:|---:|
| provisional_unambiguous (kept) | 231,020 | 3,344 | 455 |
| missing_pairwise_support, **missing U–A edge** | **17,452** | 17,452 | 0 |
| missing_pairwise_support, missing G–A edge | **20** | 0 | 20 |
| missing_pairwise_support, missing G–U edge | 0 | 7 | 7 |
| **total accepted** | **248,492** | **20,803** | **482** |

So **17,472 accepted GLIMPSE–UKIDSS links (7.0 %) are discarded only because the group lacks the UKIDSS–AllWISE (17,452) or GLIMPSE–AllWISE (20) edge**, and 17,459 of 20,803 (83.9 %) of the accepted GLIMPSE–AllWISE links are discarded for the same reason. Only 444 of 17,923 three-survey components (2.5 %) survive.

Why the U–A edge is missing (measured): in these 17,452 groups the UKIDSS–AllWISE separation is small: median 0.33″; 16,192 (92.8 %) are ≤1.2″ (the proposed U–A radius), and in **all** 16,192 the U–A edge exists in `ambiguous_and_blended_candidates` flagged `possible_blend = True` with more than one candidate for the WISE source. 1,260 (7.2 %) have U–A > 1.2″. `threshold_diagnostics.csv` shows the same: at 1.2″, U–A has 47,353 candidate edges, of which 46,790 (98.8 %) are blend-flagged, leaving 482 strict links. Interpretation: the WISE blend rule (≥2 higher-resolution sources within 5″) is almost always true for UKIDSS in the Galactic plane, so the U–A pair is effectively switched off, and every G+U+A triple is then dropped. A downstream classifier reading only `provisional_multiwavelength_sources` therefore receives AllWISE photometry for just 3,355 of 45,911 sources.

**T3 verdict:** accounting is internally consistent; the loss of information is large and is dominated by one rule (U–A blend flag → missing edge → whole group discarded).

---------------------------------------------------------------------------------------------------

## T4. Code-level checks

### T4(a) Existing tests
The test file writes only to `tempfile.TemporaryDirectory()`. I still ran it on an md5-identical copy of `crossmatch_surveys.py` and the test file in `SCRATCH/t4a_testcopy` (`python3 -B -m pytest tests/validation -q -p no:cacheprovider`):

```
........                                                                 [100%]
8 passed in 7.97s
```
**Verdict: pass (8/8).** The suite contains no asymmetric (N×M) or NaN-coordinate test.

### T4(b) Asymmetric `search_candidates` test (`scripts/t4b_asymmetric_search_test.py`, output `out/t4b_output.txt`)
5 tests, all OK: 1 left × 5 right with NaN RA/Dec at two right rows; 5 left × 1 right with NaNs at two left rows; random unequal N×M (3×4, 7×40, 60×5, 45×130, three trials each, ~25 % NaN RA, ~15 % NaN Dec) compared with an astropy brute-force pair list; non-default DataFrame indices; `boundary_pair_candidates` with unequal primary/aux frames and NaNs. Checks: `left_row/right_row` pairs equal brute force, `left_source_id/right_source_id` match the rows, separations match astropy to 1e-6″, rank/count/mutual_nearest as expected. **Verdict: index mapping is correct.** (The `ilocal/jlocal` order in `search_candidates`, which is the unbound-method call `SkyCoord.search_around_sky(lc, rc, r)`, is right.)

### T4(c) Uncertainty units (`t4c_uncertainty_units.py`)
Header text (the only documentation in the files):
- GLIMPSE: `dra (arcsec)`: "error in Right ascension"; `ddec (arcsec)`: "error in Declination"; `dl`, `db` (arcsec): "error in Galactic longitude/latitude".
- AllWISE: `sigra (arcsec)`: "uncertainty in RA"; `sigdec`: "uncertainty in DEC"; `sigradec`: "cross-term of RA and Dec uncertainties" (arcsec).
- Neither header says whether the RA quantity includes cos(dec).

**GLIMPSE, measured (540,395 rows):** if dra, ddec, dl, db are on-sky, the trace is rotation invariant: dra²+ddec² = dl²+db². The ratio is 1.0000 (5–95 %: 1.0000–1.0001, max 1.0002) in every declination bin. If dra were a coordinate error needing ×cos(dec), the ratio would be cos²(dec)-like: 0.916–1.000, median 0.985. Since |b|<2°, cos b≈1, so this does not depend on how dl is defined. **GLIMPSE `dra` is already on-sky arcsec; multiplying by cos(dec) in `uncertainty_metrics` is wrong for GLIMPSE** (over the parent sample it understates σ_RA by up to 8.8 %, median 1.6 %, inflating the RA term of χ² by up to ×1.20, median ×1.03).
**AllWISE, not settled:** no second error pair to compare. Median σ_RA/σ_Dec by dec bin (−20°: 0.963, −10°: 0.965, 0°: 0.967, +10°: 0.979, +20°: 0.989) does not rise toward the south as 1/cos(dec) would (+4.8 % at dec −20°); weak evidence against a coordinate-error convention, not proof. I could not verify the AllWISE explanatory-supplement definition offline.
**cos(dec) range of the parent sample:** dec −20.67° to +24.26°, cos(dec) min/median/max = 0.9117/0.9841/1.0000; 13.4 % of parents have cos<0.95, none <0.90.
Scope of the effect: `offset_chi2_2d` exists only for the G–A pair (UKIDSS has no σ) and is not used in the acceptance rule (`mutual_nearest`, degree-one, no blend, no boundary); it only enters diagnostic columns (`offset_chi2_median/q90`).

### T4(d) UKIDSS zero-match clumps and coverage (`t4d_ukidss_zero_clumps.py`, `out/t4d_per_clump_coverage.csv`)
- Parents with zero raw 65″ UKIDSS pairings: 31, identical to the ID list in `integrity_report.md`.
- All 31: **glon 46.960–47.716° (span 0.76°), glat +0.155 to +0.769°**, Elia IDs 24454–24678. The patch has a ragged edge, not a clean box: of the 169 parents in that glon range, 31 are zero-match; the 138 others have 3–1,271 pairings (median 980). Within glat 0.15–0.77 in that glon range, 30 of 69 parents are zero-match and 39 are covered (interleaved); three nearby clumps have only 3, 142 and 161 pairings.
- Clustering: median distance to the nearest other zero-clump 0.042° vs 0.096° expected for 31 random parents in the same glon range (5–95 %: 0.075–0.125). They form one compact patch.
- Interpretation: a UKIDSS GPS coverage gap, i.e. "no coverage", not "no sources". The pipeline records these clumps as zero-member, and `coverage_limited_cases` cannot represent them (T3).
- Four further clumps have zero UKIDSS inside-ellipse members despite non-zero raw pairings (glon 41.96–47.33), for 35 in total.
- glon<15 vs glon≥15: 2,015 vs 15,581 parents. Median raw UKIDSS pairings per clump 1,032 vs 1,100; median inside-ellipse UKIDSS members 91 vs 105; GLIMPSE members 19 vs 13; zero-pairing clumps: 0 vs 31. By 1° bins from l=10 the median raw count is 814–1,209 for 10–15 and 1,304–1,469 for 15–18. **There is no UKIDSS deficit at l<15 in the saved retrievals**, so Maruccia's 15<l<107 statement does not translate into a coverage hole in these data (the number density drops slightly at l=13–14 but is far from zero).

### T4(e) IPAC colspecs vs astropy (`t4e_ipac_colspecs.py`)
Compared `filter_catalogs_by_ellipse.ipac_chunks` (pandas `read_fwf`, first colspec `(0, boundaries[1])`, others `(b_i+1, b_{i+1})`) with `astropy.table.Table.read(format="ascii.ipac")` on header + 2,000 data rows, for the first, middle and last 2,000 rows of **both** AllWISE (85 columns) and GLIMPSE (90 columns): all columns compared (strings and floats exactly; nulls as NaN). **0 mismatches** in `designation`, `ra`, `dec`, `clump_id_01` and in every other column. Additionally, for all 419,366 AllWISE and 2,701,972 GLIMPSE data rows, every header-bar position holds a blank (no value spills across a field boundary), all lines have identical width, and the row count from file size equals the header `RowsRetrieved`. **Verdict: parser is correct.**

---------------------------------------------------------------------------------------------------

## Limitations and notes
- No maps were available; the PA zero point (G1 vs G3) rests on the neighbour-alignment prior, not on documentation.
- The l-binned test leaves unexplained l-dependent structure in φ (≈12° rms, ≈3× the statistical error); the neighbour test shows this does not come from a frame error (Δ constant to ±2°).
- `evol_flag` meaning is inferred from data.
- Elia mass/L_bol have non-positive values for 13.7 % of footprint clumps (treated as missing for logs).
- The AllWISE `sigra` convention could not be verified locally.

## Files
`scripts/` (all code), `out/` (all tables and figures). Key outputs: `out/t1b_pa_vs_l.png`, `out/t1b3_neighbor_alignment_vs_l.png`, `out/t1b_profile_s.png`, `out/t1c_*_summary.csv`, `out/t1c_*_per_clump_counts.csv`, `out/t2_*.csv`, `out/t3_*.csv`, `out/t4*_stdout.txt`.
