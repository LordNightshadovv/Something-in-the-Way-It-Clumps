# Preprocessing Pipeline Review — Hi-GAL Clump YSO Labelling (2026-10-10)

| | |
|---|---|
| **What this is** | A scientific and software review of the data-preprocessing pipeline that builds the Hi-GAL parent-clump sample and the GLIMPSE / AllWISE / UKIDSS source lists used to compute each clump's aggregate YSO evolutionary class. |
| **Date** | 10 October 2026 (one day before the workflow plan's 11 Oct "methodology frozen" milestone) |
| **Requested by** | Project owner (cao.x.yang@gmail.com) |
| **Reviewed by** | Claude Opus 5.5 (code reading, scientific reasoning, test design). Two Claude Sonnet 5.5 subagents at extra-high effort ran every script and test (PDF text extraction, then verification tasks T1–T4). |
| **Scope** | Every script from the Elia footprint selection through `crossmatch_surveys.py`. Nothing downstream exists yet (YSO colour classification, aggregation, ML), so none was reviewed. |
| **Data touched** | Read-only. No project input or output was modified. A `find -newer` check after the runs confirmed this. |
| **Status** | Open. Two blocking findings (F1, F2) must be resolved before YSO classification. |
| **Evidence** | [`2026-10-10_preprocessing_pipeline_review_evidence/`](2026-10-10_preprocessing_pipeline_review_evidence/), which holds the subagent's full report, its scripts and its outputs. |

---

## 1. TL;DR

1. **The code is careful, and no correctness bug that changes results was found.**
   - The tests pass (8/8).
   - The ellipse filter reproduces its own outputs row for row.
   - IPAC parsing matches astropy.
   - UKIDSS `clump_id` assignment is checked against the uploaded coordinates.
2. **Blocker F1: the ellipse orientation is in the wrong frame.**
   - The pipeline reads Molinari's `PA` as measured from *equatorial* north. The evidence says it is measured in the *Galactic* frame.
   - In the 10°–60° footprint this is a near-constant rotation of about 62° of every ellipse.
   - About 20% of the sources assigned to clumps change, which directly changes the target label.
3. **Blocker F2: the cross-match discards most multi-survey information.**
   - A whole three-survey group is dropped if any one of its three links is missing.
   - The WISE blend rule removes almost every UKIDSS–AllWISE link.
   - Result: only 444 of 17,923 three-survey groups survive, and 17,472 good GLIMPSE–UKIDSS matches are discarded.
4. **Major F3: the geometry source is not Maruccia's.**
   - Only 677 of 22,824 clumps match Molinari (2016) exactly; 16,919 rely on positional matching.
   - Maruccia et al. used the VIALACTEA `HiGAL_360_clump_catalogue`, which probably carries 350 µm geometry matching Elia's `DESIGNATION_350`.
5. **Sample bias (F4):** the accepted 17,596-clump sample is **not** biased in evolutionary state. It **is** biased against crowded fields.

---

## 2. Project context (for a reader arriving cold)

- **Goal.** For Hi-GAL clumps (Elia et al. 2021) in 10° ≤ l ≤ 60°, |b| ≤ 1°:
  - Find the YSOs inside each clump's 350 µm FWHM ellipse.
  - Classify them (Gutermuth et al. 2009; Koenig & Leisawitz 2014).
  - Compute the clump class as the **mean YSO class** (Class I = 1, Class II = 2), following Maruccia et al. 2025 §3.3. Maruccia then thresholds it at 1.5.
  - Test whether clump properties predict this label. The project plans a continuous target, a region-aware split, ablations, and label-reliability statistics (see the proposal docx §3.6).
- **Outdated documents.** `Astro x AI High Mass Clump Initial Research Proposal.docx` still describes MALT90 as the first-choice dataset. The project has since moved to the Hi-GAL + YSO route described in `Astro_x_AI_End_of_Year_Workflow_2026.docx`.
- **Reference method.** Maruccia et al. (2025, Astronomy and Computing 53, 100985) defers its colour cuts and clump-class details to a companion paper ("M25", submitted at the time) that is not in `Useful Past Literature/`. The method facts used in this review are:
  - §3.1: each clump is an ellipse "centered on its Galactic coordinates", with axes from the 350 µm FWHM.
  - §3.4: 6,940 clumps hold 10,600 YSOs.
  - §5: 6,075 clumps, threshold at 1.5, random 70/30 split.
  - Footnote 1: the clump catalogue is the VIALACTEA `HiGAL_360_clump_catalogue`.

### Pipeline map (in run order)

All paths below are relative to the project root. `SCRIPTS` = `Maps & Catalog/Data Exploration and Visualization Scripts`; `PARENT` = `SCRIPTS/Elia 2021 Molinari 2016 accepted parent clump table`.

| # | Stage | Script | Key output |
|---|---|---|---|
| 1 | Footprint + exact ID join (Elia `designation_350` → Molinari `Name`) | `SCRIPTS/Elia 2021 Molinari 2016 YSO preprocessing/preprocess_catalogs.py` | 22,824 footprint clumps, 677 exact matches |
| 2 | Positional nearest-neighbour candidates for the unmatched clumps | `SCRIPTS/Elia 2021 Molinari 2016 unmatched nearest-neighbor diagnostics/diagnose_unmatched_positions.py` | 16,919 "very_strong" (isolated positional) candidates |
| 3 | Accepted parent table | `PARENT/build_parent_clump_table.py` | `higal_parent_clumps_v1.csv` (17,596 rows), `gator_parent_centers_v1.tbl` |
| 4 | Batch IDs for queries | `PARENT/query_input_batches/build_query_input_with_batch_id.py` | `parent_clump_query_input_with_batch_id.tbl` |
| 5 | GLIMPSE I and AllWISE 65″ cone retrieval | done manually in IRSA Gator | `Maps & Catalog/Catalogs/{glimpse,allwise}_higal_bulk.tbl` |
| 6 | UKIDSS GPS DR8 65″ cone retrieval | `PARENT/ukidss_gps_dr8_wsa_crossid/run_all_batches.py`, `run_batch.py`, `merge_batches.py` | `ukidss_gps_dr8_all_pairings.parquet` (19.9 M pairings) |
| 7 | 350 µm ellipse membership | `PARENT/ellipse_footprint_filter/filter_catalogs_by_ellipse.py` | `outputs/full/*_ellipse_filtered.parquet` |
| 8 | Integrity audit | `PARENT/basic_integrity_audit/audit_basic_integrity.py` | `integrity_report.md` |
| 9 | Cross-survey positional matching | `crossmatch_surveys.py` + `matching_config.yaml` (project root); tests in `tests/validation/` | `PARENT/crossmatch_outputs/` |
| — | Superseded, do not use | `PARENT/superseded_query_batch_files/`, `PARENT/ukidss_gps_dr8_astroquery_phase1/` (Astroquery 0.4.11 cannot return CrossID results) | — |
| — | Side analysis | `SCRIPTS/Hi-GAL 350um FWHMA/analyze_higalpmw_fwhma.py`; `ukidss_gps_dr8_wsa_crossid/filter_by_350um_enclosing_circle.py` (a circle cut that does not use PA, superseded by stage 7) | — |

---

## 3. Findings

Severity levels:
- **Blocker:** fix before YSO classification.
- **Major:** decide and document before the methods freeze.
- **Minor:** cosmetic, or affects diagnostics only.

Each finding gives: evidence, where it lives, impact, recommended fix, and how to verify the fix.

### F1 — Blocker — The ellipse PA is applied in the equatorial frame; it is a Galactic-frame angle

- **Where.**
  - [`filter_catalogs_by_ellipse.py:195-203`](Maps%20&%20Catalog/Data%20Exploration%20and%20Visualization%20Scripts/Elia%202021%20Molinari%202016%20accepted%20parent%20clump%20table/ellipse_footprint_filter/filter_catalogs_by_ellipse.py) (`ellipse_values`).
  - The same formula is duplicated in `basic_integrity_audit/audit_basic_integrity.py:162` and `:361`, and in `crossmatch_surveys.py` `pa_sensitivity` (line 961 onward).
  - Current rule: offsets `(E, N)` from `SkyCoord(..., frame="icrs").spherical_offsets_to`, then `along_a = E·sinθ + N·cosθ`, with θ = `PA`.
- **Evidence.**
  1. The Molinari CDS ReadMe defines `PA` only as "Position angle of the elliptical Gaussian (N E)". Its own note G10 states "east is higher Galactic longitude". Sources were fitted on Galactic-projected tiles: in all 65 PMW tiles, pixel +x = −l and +y = +b, with 8″ pixels.
  2. Maruccia §3.1 centres each ellipse "on its Galactic coordinates".
  3. **Neighbour-alignment test** (subagent, `scripts/t1b3_neighbor_alignment.py`). It used 82,308 pairs of nearby Molinari sources and measured the angle between each ellipse's axis A and the direction to its neighbour. Interpreted in the Galactic frame, that angle is **90.0° ± 1–2° in every 10° bin from l = −70° to +70°** (resultant R = 0.229), and the result is the same at 250 and 500 µm. Interpreted in the equatorial frame, it drifts from 76° to about 150° across l. This rules out the equatorial reading.
  4. The PA follows the catalogue's axis A, not the numerically longer axis. Using the major axis instead drops R from 0.30 to 0.10. So the pipeline is right to keep A/B unswapped.
- **Size of the error.** Galactic north lies at η = 297.1°–300.3° east of equatorial north for every parent clump (median 297.6°). The equatorial reading therefore rotates every ellipse by a near-constant ~62°.
- **Impact.** The subagent recomputed membership on the raw 65″ retrievals under each convention (`outputs/t1c_*`). The current convention (E0) reproduces the existing products exactly. Each cell shows the number of clumps that change member count under that alternative convention.

  | Survey | Member rows that differ from E0 (G1 / G3) | Unique sources entering or leaving (G1) | Clumps whose count changes (G1 / G3) |
  |---|---|---|---|
  | GLIMPSE I | 124,919 / 68,852 | 60,126 out, 62,609 in (of 284,309) | 13,469 / 12,154 |
  | AllWISE | 19,329 / 10,695 | 9,356 out, 9,614 in (of 45,911) | 8,313 / 6,184 (4,408 / 2,909 change by ≥50%) |
  | UKIDSS | 913,963 / 502,100 | 438,932 out, 458,990 in | 16,064 / 15,490 |

  Total inside counts move by under 1%, so a count-only sanity check will not catch this error.
- **Still open.** The two Galactic conventions differ by 90° and cannot be told apart from the catalogue alone (they give identical R):
  - **G1:** PA measured from +b toward +l. This is the literal "N→E" reading.
  - **G3:** PA measured from −l (pixel +x) toward +b. This is the usual image-fitter convention, and it is favoured if fitted elongations point toward close neighbours. That is a prior, not a measurement.
  - **G2** (from +l toward +b) is ruled out (R ≈ 0).
- **Recommended fix.**
  1. Settle G1 vs G3 using either of:
     - (a) A few Hi-GAL 350 µm cutouts of bright, elongated, isolated sources, overlaying the ellipse under each convention. This needs the user's approval to download.
     - (b) The CuTEx documentation (Molinari et al. 2011) or the Hi-GAL team.
  2. Compute offsets in the **Galactic** frame, e.g. `SkyCoord(ra, dec, frame="icrs").galactic` for both centre and sources, then `spherical_offsets_to`, which gives (Δl·cos b, Δb). Then:
     - G1: `along_a = dl*sinθ + db*cosθ`, `along_b = dl*cosθ − db*sinθ`
     - G3: `along_a = −dl*cosθ + db*sinθ`, `along_b = dl*sinθ + db*cosθ`
  3. Make the convention a single named constant shared by the filter, the audit and the sensitivity code; it is currently copied in three places.
  4. Update both README files that currently state the equatorial interpretation.
- **How to verify the fix.**
  - Re-running the filter under G1 must reproduce the subagent's G1 inside counts exactly: 287,761 / 46,357 / 2,086,997.
  - Add a synthetic test with a known Galactic-frame ellipse placed at l = 30°, b = 0°, where equatorial and Galactic north differ by ~62°.

### F2 — Blocker — The cross-match graph discards valid two-survey matches

- **Where.**
  - `crossmatch_surveys.py:879-906`: a component with three surveys becomes `missing_pairwise_support` if any one pair link is absent, and is then written only to `unresolved_three_survey_groups.parquet`.
  - `crossmatch_surveys.py:640-651` and `:846-851`: the WISE `possible_blend` flag (≥ 2 higher-resolution sources within 5″ of one WISE source) blocks link acceptance.
  - The test `test_pairwise_chain_without_endpoint_match_is_not_a_single_source` locks this behaviour in.
- **Evidence** (`outputs/t3_*`; all buckets reconcile exactly).
  - At 1.2″, 98.8% of UKIDSS–AllWISE candidate links are blend-flagged, so only 482 such links are accepted.
  - 17,452 groups have accepted G–U and G–A links but no accepted U–A link. In 92.8% of them, U and A are within 1.2″ (median 0.33″) and the link was rejected only by the blend flag.
  - Only 444 of 17,923 three-survey components survive.
  - 17,472 accepted GLIMPSE–UKIDSS links (7.0%) and 17,459 of 20,803 GLIMPSE–AllWISE links (83.9%) are discarded.
  - A downstream classifier reading only `provisional_multiwavelength_sources.parquet` would get AllWISE photometry for 3,355 of 45,911 AllWISE sources.
- **Also check.** The multiwavelength table contains **no single-survey sources**. 50,389 GLIMPSE sources (17.7%) are absent from it, even though four IRAC bands are enough for Gutermuth Phase 1 classification. These sources do appear in `unmatched_detections.parquet`, so the classifier must read that file too.
- **Recommended fix.**
  1. When a triple lacks one link, keep the strongest consistent pair, normally the GLIMPSE–UKIDSS pair (sub-arcsecond, both high resolution). Attach WISE only if it is consistent with that pair, or attach it with a flag.
  2. Treat the WISE blend flag as a photometry-quality warning that the classification step uses, for example by down-weighting or excluding WISE fluxes for that source. It should not decide whether two positions match.
  3. Feed single-survey sources (at least GLIMPSE-only) into classification explicitly.
  4. Update the chain test to reflect the new policy.
- **How to verify the fix.**
  - The number of GLIMPSE sources reaching the classifier input should rise from 233,920 to about 284,000.
  - Three-survey groups should no longer be dropped solely because of the WISE blend flag.

### F3 — Major — The 350 µm geometry comes from a different catalogue version than Maruccia's

- **Where.** Stages 1–3. Only 677 of 22,824 footprint clumps match Molinari (2016) `higalpmw.Name` exactly. Case or punctuation normalisation adds none. The other 16,919 accepted clumps use the nearest PMW source within 5″, with isolation and mutual-nearest gates.
- **Assessment.**
  - The positional rule is implemented correctly and is conservative:
    - At 5″, no unmatched clump collides with another on the same PMW source.
    - The median d2 − d1 margin is 68″.
    - 5″ is about 1/5 of the 24″ SPIRE 350 µm beam.
  - But proximity does not prove that the PMW fitted ellipse is the same object's ellipse. Elia's 2021 photometry came from a newer Hi-GAL extraction than Molinari (2016).
  - Maruccia used the VIALACTEA `HiGAL_360_clump_catalogue` (http://vialactea.iaps.inaf.it/vialactea/public/HiGAL_360_clump_catalogue.tar.gz, per their footnote 1), which probably contains 350 µm geometry keyed to the same `DESIGNATION_350`.
- **Recommended fix.** Obtain that catalogue (download needs the user's approval) and check whether it provides FWHM and PA per `DESIGNATION_350`. If it does, rebuild the parent table from it. That would remove the positional matching, the geometry-transfer caveat, and the F4 sample loss, and align the sample with the reference paper. If it does not, keep the current parent table and state the limitation in Methods.

### F4 — Major (document it) — The accepted sample is biased against crowded fields, not toward any evolutionary state

Evidence: `outputs/t2_*`.

- The 5,228 excluded footprint clumps are mostly clumps whose nearest PMW source is 5″–20″ away (5,082). Another 43 are near-ties or collisions, and 103 have no PMW source within 20″.
- The protostellar fraction (`evol_flag` = 2) is **39.44% in both groups**: difference 0.000, 95% CI ±1.5 points.
- Mass, L_bol and distance are not different. T, L/M and T_bol shift slightly (−0.3 K, −0.06 dex, −0.35 K).
- **Crowding is the real effect.** Acceptance is 83% for clumps with one PMW source within 60″, and 55% with five or more. In a logistic model, crowding has z = +23.7; physical properties have |z| < 1.7.
- The 146 near-tie and distant clumps are more protostellar (56% and 69%), but they are only 0.6% of the footprint.
- **Action.** State this in Methods. Watch for it in any statistic on YSO density or clustering, and in the regional split (crowded complexes are under-represented).
- **Note.** The meaning of the `evol_flag` codes was inferred from the data: 2 = protostellar (92% have 70 µm flux); 0 and 1 = starless. Confirm the mapping against Elia et al. (2021).

### F5 — Major (design) — Label leakage risks for the ML stage

- Maruccia's "enriched" features (summed YSO fluxes and colours, and the YSO density δ_YSO) come from the same photometry and classification that define the label. Including them makes the task partly a reproduction of the labelling rule.
- Elia's `f21`, `f22` and `f24` columns (MSX 21 µm, WISE 22 µm, MIPS 24 µm) overlap the WISE W4 (22 µm) band used by the Koenig & Leisawitz cuts. Treat them as label-proximal.
- **Action.** For the question "do clump properties predict the YSO label?", exclude these from the main feature set, or ablate them explicitly as a separate block (proposal A3/A4 ablations).

### F6 — Minor — Maruccia's photometric conventions to adopt knowingly at the classification step

- **Extinction.** Maruccia de-reddens with 1 A_V per kpc of clump distance, which ignores the clump's own embedded extinction. The Gutermuth scheme instead de-reddens each source from its own colours.
- **Non-detections.** Maruccia fills missing bands with survey sensitivity limits: GLIMPSE 15.5/15.0/13.0/13.0 mag; WISE 16.9/16.0/11.5/8.0; UKIDSS 19.8/19.0/18.1.
- **UKIDSS sentinels.** UKIDSS uses numeric missing-value sentinels (for example −9.99995e8); these must be masked before any colour cut.
- **GLIMPSE product.** The retrieval used the GLIMPSE I Spring '07 highly reliable *Catalog*, not the more complete *Archive*. Faint embedded sources in bright nebulosity may be missing.
- **Label noise.** Maruccia's clump-class histogram peaks at exactly 1.0 and 2.0, which suggests many clumps hold only one or two YSOs. The planned label-reliability analysis (proposal N4/RQ8) is well motivated.

### F7 — Minor — UKIDSS coverage gap

- All 31 clumps with zero UKIDSS sources lie in one patch: l 46.96°–47.72°, b 0.15°–0.77° (IDs 24454–24678). This is a GPS coverage hole.
- Encode these clumps as "no UKIDSS coverage" (missing), never as "zero sources".
- There is no deficit at l < 15° (median raw pairings 1,032 there vs 1,100 elsewhere).
- `coverage_limited_cases.parquet` is empty by construction and cannot detect this gap: the largest half-axis (59.33″) is below the 60″ coverage radius.

### F8 — Minor — Code-level issues (no effect on accepted results)

| Location | Issue | Fix |
|---|---|---|
| `crossmatch_surveys.py:364` (`uncertainty_metrics`) | GLIMPSE `dra` is already an on-sky error (measured: (dra²+ddec²)/(dl²+db²) = 1.0000), so multiplying it by cos(dec) is wrong. The AllWISE `sigra` convention is not documented locally. cos(dec) is 0.912–1.000 over the sample. | Remove the cos(dec) factor for GLIMPSE and confirm the AllWISE convention. This only affects the descriptive `offset_chi2_2d` column. |
| `crossmatch_surveys.py:292-295` (`search_candidates`) | The comment about the order of `search_around_sky`'s return values is confusingly worded. The code is **correct**: asymmetric 1×N and N×1 tests with NaN coordinates pass (`scripts/t4b_asymmetric_search_test.py`). | Reword the comment: the first returned index refers to the argument catalogue (`rc`), the second to `self` (`lc`). |
| `crossmatch_outputs/pa_membership_sensitivity.csv` | Tests only a +90° rotation, not the physically likely alternatives. | Replace it with the G1/G3 comparison from F1. |
| Proposal docx | Describes the MALT90 route. | Mark it as superseded by the workflow docx. |

---

## 4. Verified correct (no need to re-investigate)

- Stage-1 ID join, footprint selection, FITS unit checks, and IPAC output round-trips.
- Positional diagnostics: first and second nearest neighbours plus reverse nearest neighbour against all valid PMW rows; collision and exact-claim handling.
- Parent table: rowid-based lookup with a name cross-check, uniqueness of Elia IDs and PMW rowids, and serialisation re-checked against the FITS file.
- UKIDSS retrieval:
  - `upload_ID` is mapped back to clump IDs only after checking `upload_RA/Dec` (to 1e-6°).
  - WSA `distance` is checked against astropy separations (to 0.1″; the measured agreement is ~1e-10″).
  - No-match placeholder rows are excluded.
  - Duplicate (clump, source) pairs are rejected.
  - Merges are atomic and reruns are idempotent.
  - The live-form choices are documented with saved probes: multipart body, radius in arcseconds, `nearest=0`.
- Ellipse filter: the arithmetic is exact for the convention it assumes. E0 reproduces 285,544 / 46,150 / 2,068,488 rows, identical pair lists. IPAC fixed-width column spans match astropy's reader on the first, middle and last 2,000 rows of both tables.
- `crossmatch_surveys.py`:
  - Bucket accounting is complete: every unique source falls in exactly one bucket.
  - The shifted-position chance-match controls are sensible and conservative.
  - 8 of 8 tests pass.
- Known catalogue quirks that are already handled correctly:
  - FWHMA < FWHMB in 36% of Molinari rows. A/B are the fit's axes, not major/minor, so do not swap them.
  - Raw PA values outside 0–180° (e.g. −214.7°). Do not wrap them before the frame is fixed; it doesn't matter mathematically.
  - One Molinari row has negative FWHM sentinels (rowid 91131); it lies outside the footprint.

---

## 5. Decisions needed from the project owner

1. Approve downloading a handful of Hi-GAL 350 µm cutouts, and/or the VIALACTEA `HiGAL_360_clump_catalogue`, to settle F1 (G1 vs G3) and F3.
2. Choose the cross-match policy for incomplete triples and for WISE blends (F2).
3. Confirm the feature-leakage policy (F5) before the catalog baseline (workflow Week 4, 12–18 Oct).

## 6. Recommended order of work

1. F3 lookup (VIALACTEA catalogue). If it provides matching geometry, rebuild stages 1–3 from it.
2. F1: settle G1 vs G3, then re-run stage 7 (ellipse filter) and stage 8 (audit). The UKIDSS and IRSA retrievals do **not** need re-running: the 65″ cones already contain every ellipse (largest half-axis 59.33″).
3. F2: revise the cross-match policy and tests, then re-run stage 9.
4. Only then build YSO classification (Gutermuth 2009 Appendix A; Koenig & Leisawitz 2014 eqs. 5–37), keeping the F6 conventions explicit.

---

## 7. Notes for agents working on this project

- **Working rules set by the owner:**
  - Delegate any test-running or code-writing to a subagent with `model=sonnet`, `effort=xhigh`.
  - Treat catalogue inputs and earlier outputs as read-only unless the owner asks for changes.
  - Run Python with `-B` so no `__pycache__` is written into the project tree.
- **Reproducing this review's checks.** The scripts in `2026-10-10_preprocessing_pipeline_review_evidence/scripts/` import `common.py`. Its `SCRATCH` path points to a temporary session directory that no longer exists. Change `SCRATCH`/`OUT` to a writable location before running. `ROOT` and all input paths are correct.
- **Convention definitions** (used in F1 and in the evidence files):
  - **E0:** equatorial N→E. This is the current pipeline.
  - **G1:** Galactic, from +b toward +l.
  - **G2:** Galactic, from +l toward +b. Ruled out.
  - **G3:** Galactic, from −l toward +b.
  - **η:** the position angle of local Galactic north, measured east of equatorial north.
- **Pitfalls hit during this review:**
  - η sits near 297°–300°. Wrapping it at 360° produces spurious fits; keep it on a continuous branch.
  - Inside counts are nearly convention-invariant, so validate membership by pair identity, not by totals.
  - `coverage_limited_cases` cannot fire for the current geometry; use per-clump zero counts to detect coverage holes.
- **Reference text.** Plain-text extractions of the papers were made during the review but kept only in temporary storage. Re-extract from `Useful Past Literature/` if needed. Gutermuth 2009 Appendix A's stacked fractions extract badly; check pages 27, 29, 30 and 31 against the PDF images.
- **How this review was produced.** Opus 5.5 read the documents, papers and code, formed the hypotheses, and wrote the test specifications (tasks T1–T4). A Sonnet 5.5 subagent implemented and ran the checks. It also contributed the neighbour-alignment test and the tile pixel-axis check, and caught its own η-wrap error. The reviewer then read the subagent's T1 method in full before adopting it. The subagent's own report, `verification_report_subagent.md`, has the full tables.
