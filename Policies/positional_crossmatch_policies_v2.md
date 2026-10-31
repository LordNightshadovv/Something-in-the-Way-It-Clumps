# Positional cross-matching policies v2: baseline and agreed validation policy

> **Authorship note (added 25 October 2026).** Original author: Codex (derived v2 from Claude's v1 in session `01a12a1d-5180-7f52-93a1-1a85e9484fe1`, 22 Oct 2026 15:25Z; further Codex edits on 24 Oct). Edited by Claude Opus 5.5 (session `66f43f79-42ae-4882-b1de-bd5eb11bcba2`, edits on 23 Oct 2026 01:32Z and 16:17Z). Evidence: saved Codex and Claude Code session write records. Exact Codex model unverified. File renamed with author prefix in the Reviews copy; Policies master keeps its name.

Last updated 24 October 2026 (duplicates, geometry and ambiguity code references verified).

There are two identical copies of this file:
- `Policies/positional_crossmatch_policies_v2.md`
- `Reviews/2026-10-22_codex_positional_crossmatch_policies_v2.md`

**Master:** the Policies copy. Replace the Reviews copy from the master after edits and verify byte equality.

**Version status (22 October 2026):** this v2 supersedes the earlier document as guidance for future work. It does not change the executed G3 baseline. Sections 1–7 describe that baseline; §8 replaces the earlier premature decision to adopt the hub/proxy outright with an agreed validation protocol. The previous files remain historical records. No new pipeline run is claimed. User requested this version after the Codex–Claude discussion.

This record covers every positional rule used to (1) give each Hi-GAL clump a 350 μm shape, (2) decide which infrared sources sit inside it, and (3) match sources across GLIMPSE, AllWISE and UKIDSS. It runs from the first downloads (3 October 2026) to the revised validation decision (22 October 2026). Baseline code references come from the 22 October code audit, which read the code that produced the G3 outputs. The duplicate, missing/invalid-geometry and ambiguous-association references in §6 were rechecked against the scripts on 24 October 2026. Other baseline File:line references retain the scope of the 22 October audit.

**Status labels**
- **IN EFFECT**: used by the current G3 products.
- **SUPERSEDED**: used earlier, since replaced. Kept for the history.
- **AGREED REQUIREMENT, NOT YET IMPLEMENTED**: a requirement for future runs, not a claim about existing outputs.
- **EXPERIMENTAL**: a candidate rule to test; not adopted for scientific production.
- **OPEN**: flagged in review, no decision yet.

**Script abbreviations** (paths relative to the project root)
- **P** = `Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 unmatched nearest-neighbor diagnostics/diagnose_unmatched_positions.py`
- **B** = `Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/build_parent_clump_table.py`
- **E0F** = `Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/ellipse_footprint_filter/filter_catalogs_by_ellipse.py`
- **F** = `Runs/2026-10-20_g3_v1/scripts/filter_catalogs_g3.py`
- **V** = `Runs/2026-10-22_g3_matching_policy_validation_v1/analyze_saved_g3.py` (saved-baseline diagnostic audit).
- **L** = `Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/build_four_way_detection_ledgers.py` (experimental A–D detection accounting).
- **X** = `Runs/2026-10-20_g3_v1/scripts/crossmatch_surveys_g3.py`. The historical version is `crossmatch_surveys.py` at the project root, with the same matching logic.

---

## 0. Timeline

| Date | Event |
|---|---|
| 3 Oct 2026 | GLIMPSE I and AllWISE downloaded from IRSA as 65″ cones around every parent clump centre. UKIDSS GPS DR8 downloaded through WSA CrossID. |
| early Oct | Elia→Molinari parent table built: 677 exact plus 16,919 positional = 17,596 clumps. |
| early Oct | **E0 run**: ellipse filter treating PA as equatorial north-through-east, then the first cross-match. Pair radii chosen in this run. |
| 10 Oct | First Claude pipeline review. It flagged the PA frame, the three-survey group losses and sample bias. |
| 11–20 Oct | PA convention investigated against 17 ESA 350 μm map cutouts. **G3 convention adopted 20 Oct.** |
| 20 Oct | **G3 run** (`Runs/2026-10-20_g3_v1/`): same parents, same downloads and same matching rules, with the G3 ellipse. |
| 22 Oct | Policy review and code walkthrough, followed by a literature-backed decision to test replacements for grouping and the WISE blend veto (§8). |

---

## 1. Parent clumps: giving each Elia clump a 350 μm shape (IN EFFECT)

**Goal.** Elia 2021 gives clump properties but no 350 μm ellipse. Molinari 2016 (PMW, the 350 μm single-band catalog) gives ellipses. Each Elia clump has to be paired with the right Molinari source.

| # | Rule | Where | Why |
|---|---|---|---|
| 1.1 | Footprint 10° ≤ l ≤ 60°, \|b\| ≤ 1° | P:60–62 | Project footprint. Leaves 22,824 Elia rows |
| 1.2 | **Exact name match first:** Elia `designation_350` = PMW `Name`, with exactly one PMW row | P:569–585 | The safest identity. 677 matches, and those PMW rows are then "claimed" |
| 1.3 | Search from the l, b encoded in `designation_350`, not Elia's band-merged centre | P:249–320 | That name records where the 350 μm source is. The band-merged centre is off by a median of 4.7″ for exact matches, so it would add noise |
| 1.4 | Find the nearest (d1) and second-nearest (d2) PMW source, searching the whole PMW catalog | P:636–650 | d2 measures how crowded the choice is |
| 1.5 | **Mutual nearest:** the PMW source's own closest Elia position, exact matches included, must be this Elia row | P:655–666 | Stops one PMW source serving two clumps |
| 1.6 | d1 ≤ 5″ | P:71, 1007 | Largest tested radius with zero within-radius collisions. The distance distribution has no natural break, so this is an operational cut, not a measured purity |
| 1.7 | d2 > 5″ | P:1008 | No second candidate within the radius |
| 1.8 | d2/d1 ≥ 2 and d2 − d1 ≥ 5″ | P:1009–1010 | Sends near-ties to review. Affected 13 rows |
| 1.9 | PMW row not already claimed by an exact match | P:1011 | No reuse |
| 1.10 | No other unmatched Elia row has the same nearest PMW row, **at any distance** | P:1012 | Conservative. Excluded 29 rows that were otherwise within the radius |
| 1.11 | d1 ≤ max(FWHMA, FWHMB)/2 | P:1013–1015 | Size sanity check. Never removes anything at 5″ |
| 1.12 | Categories: passes all gates → accepted. d1 > 20″ → `distant`. Anything else → `ambiguous_or_unconfirmed` | P:1032–1045 | 16,919 accepted, 5,125 ambiguous, 103 distant |
| 1.13 | Assembly stops with an error if any Elia ID or PMW row repeats, or if a positional match reuses an exact-match PMW row | B:313–441 | Integrity |
| 1.14 | **Clump centre from here on = the PMW position.** FWHMA, FWHMB and PA are copied unchanged from the FITS file, with axes not reordered | B:267–307 | We use Molinari's geometry, so we use Molinari's centre |
| 1.15 | Excluded rows (5,228) get no substitute shape and are **not** declared starless | — | We can't measure them, which is different from them having nothing |

**Known limitations (OPEN, see §9):**
- Positional proximity doesn't prove that the Elia and PMW entries come from the same extraction. The offsets (median 2.5″, against ≤ 0.26″ for exact matches) suggest a re-extraction.
- The 23% exclusion may bias the sample toward uncrowded clumps.

---

## 2. Downloading infrared sources (IN EFFECT)

| # | Rule | Evidence | Note |
|---|---|---|---|
| 2.1 | A 65″ cone around every PMW centre, for all three surveys | IRSA headers (`radius=65 unit=arcsec`), UKIDSS README | The largest clump half-axis is 59.3″, so every ellipse fits inside its cone |
| 2.2 | GLIMPSE I Spring '07 **Catalog** ("highly reliable", `glimpse_s07`) | `glimpse_higal_bulk.tbl` header | Not the more complete *Archive*. More reliable, less complete |
| 2.3 | AllWISE Source Catalog (`allwise_p3as_psd`), no extra filter | `allwise_higal_bulk.tbl` header | |
| 2.4 | UKIDSS GPS DR8 through WSA CrossID, "all nearby objects", with `(priOrSec<=0 OR priOrSec=frameSetID)` | `ukidss_gps_dr8_wsa_crossid/README.md`:19–27 | Keeps one primary measurement per star where survey frames overlap |
| 2.5 | Every source–clump link is preserved. A star in two cones appears twice | READMEs | |
| 2.6 | No epoch or proper-motion correction. Catalog positions are used as delivered | X report text | Epochs span about 2004–2013. Expected shifts are mostly under 0.4″ |

**Not yet explained (OPEN):** 31 clumps returned zero UKIDSS sources, all in download batch 15.

---

## 3. Which sources are inside a clump's ellipse

### 3a. UKIDSS enclosing-circle pre-filter (SUPERSEDED)

An early step kept UKIDSS sources within max(FWHMA, FWHMB)/2 of the centre (`ukidss_gps_dr8_wsa_crossid/filter_by_350um_enclosing_circle.py`). It was replaced by the exact ellipse test on the full 65″ download, because the circle had already thrown away some candidates.

### 3b. E0 ellipse convention (SUPERSEDED, 20 Oct)

E0F treated PA as **equatorial**, measured north through east, applied to axis A:
`x_a = E sinθ + N cosθ`, `y_b = E cosθ − N sinθ`, with E and N the RA/Dec offsets.

The PA investigation found that the PA is defined in the **Galactic** frame. With G3, about 20% of source memberships changed: 581,647 pairings were exchanged between inside and outside.

### 3c. G3 ellipse convention (IN EFFECT)

| # | Rule | Where |
|---|---|---|
| 3.1 | Offsets of each source from the PMW centre are computed in **Galactic** coordinates | F:197 |
| 3.2 | along_A = −E cos P + N sin P; along_B = E sin P + N cos P. P is measured from Galactic west toward north, and axes are not reordered | F:200–202 |
| 3.3 | q = (along_A/(FWHMA/2))² + (along_B/(FWHMB/2))²; **keep q ≤ 1** | F:203, 211 |
| 3.4 | Values within 5 × 10⁻¹⁰ of 1 are set to 1. This only corrects rounding | F:207 |
| 3.5 | Each row gets exactly one status: `inside_ellipse`, `outside_ellipse`, `missing_source_id`, `invalid_clump_geometry`, `invalid_source_coordinates` or `unmatched_clump_id`. The counts must add up or the script stops | F:166–214, 414 |
| 3.6 | No circle fallback, no beam-sized replacement, no reordering of the axes | F:94–96 |

Evidence for G3: `Runs/2026-10-20_g3_v1/DECISION.md`. In 17 of 17 ESA map cutouts, G3 came closest to the orientation fitted freely from the image (median difference 1.06°). The convention applies to this Molinari product only.

---

## 4. Pairwise infrared matching (IN EFFECT)

| # | Rule | Where | Why |
|---|---|---|---|
| 4.1 | One row per star for matching (first copy kept). Every source–clump link is saved separately | X:132–148 | Matching is about stars, not clumps |
| 4.2 | Same-ID rows with different RA/Dec get a flag, but nothing is blocked | X:144–147 | Zero conflicts found |
| 4.3 | **Outside-ellipse competitors:** detections from the full 65″ download that lie outside every ellipse but within 5″ of a kept source from another survey | X:217–263 | Without them, a star near an ellipse edge looks "unique" only because its neighbour was cut off |
| 4.4 | Candidate pairs = every pair within 5″, competitors included, with distance ranks for each source | X:291–356 | |
| 4.5 | **WISE blend flag:** a WISE source with ≥ 2 distinct sharper-survey sources within 5″ (its own partner included, competitors included) gets `possible_blend`. Applies to GLIMPSE–AllWISE and UKIDSS–AllWISE only | X:652–665 | WISE's ~6″ blur can merge several stars. **Replacement under test, see §8** |
| 4.6 | **Acceptance**, all required: separation ≤ the pair radius; mutual nearest; exactly one candidate on each side within the radius (competitors included); not `possible_blend`; neither source is an outside-ellipse competitor | X:852–869 | |
| 4.7 | Radii: **GLIMPSE–UKIDSS 1.0″, GLIMPSE–AllWISE 2.0″, UKIDSS–AllWISE 1.2″** | config `proposed_pair_policy` | See the evidence below |
| 4.8 | Pairs within the radius that fail → `ambiguous_or_possible_blend`. Competitor pairs beyond the radius → `candidate_only_outside_ellipse_neighbor` | X:864, 871–877 | Saved, not discarded |

**Where the radii came from** (E0-era evidence notes in `matching_config.yaml`):
- **GLIMPSE–UKIDSS 1.0″ rather than 1.2″:** more strict matches (248,492 vs 239,959) and a lower shifted-control chance rate (4.77% vs 6.53%).
- **GLIMPSE–AllWISE 2.0″ rather than 1.2″:** 20,803 vs 19,492 matches, at the cost of a chance rate rising from 0.99% to 2.50%.
- **UKIDSS–AllWISE 1.2″ rather than 2.0″:** chance rate 4.72% vs 12.76%, for 482 vs 523 matches.

G3 kept these radii fixed. G3 values: GLIMPSE–UKIDSS 247,558 matches with chance rate 4.8% (range 2.0–6.3%); GLIMPSE–AllWISE 20,741 with 2.6% (1.1–3.4%); UKIDSS–AllWISE 495 with 4.9% (2.3–8.3%). The chance rates are population estimates from six position-shift tests, not probabilities for individual matches.

---

## 5. Joining pairs into multiwavelength sources (IN EFFECT; alternatives under test in §8)

| # | Rule | Where |
|---|---|---|
| 5.1 | Accepted pairs link stars. Stars connected by links form a group | X:893–901 |
| 5.2 | A group with one source from each of **two** surveys → kept as `provisional_unambiguous` | X:910–920 |
| 5.3 | A group with one source from each of **three** surveys → kept only if **all three pairs** are accepted. Otherwise the whole group is held back as `missing_pairwise_support` | X:908–918 |
| 5.4 | A group with two sources from the same survey → held back as `unresolved_conflict` (zero cases) | X:915–917 |
| 5.5 | Stars in no group: `ambiguous_candidate_only` if they appear in any ambiguous pair, otherwise `no_accepted_counterpart_in_covered_downloaded_search` | X:946–954 |
| 5.6 | `coverage_limited` if a star is more than 60″ (65 − 5) from every clump centre (zero cases) | X:941–951 |
| 5.7 | **Stars in held-back groups appear in neither the merged table nor the unmatched table.** They are only in `unresolved_three_survey_groups.parquet` | X:935 |

**G3 outcome:**
- Kept groups: 229,636 GLIMPSE+UKIDSS, 2,833 GLIMPSE+AllWISE, 14 UKIDSS+AllWISE, and **451** with all three surveys.
- **17,479** three-survey groups held back. In 17,449 of them, GLIMPSE matched both UKIDSS and WISE, but the UKIDSS–WISE pair failed.
- That is **84%** of the GLIMPSE sources with an accepted WISE partner.

---

## 6. Duplicates, missing geometry and ambiguous associations

The baseline treatments below are **IN EFFECT**; the separately labelled validation audit/ledgers implement parts of §8.2 without promoting the experimental matching policy. References were checked on 24 October 2026; script abbreviations resolve to the full paths above.

| Situation | Treatment | Exact implementation |
|---|---|---|
| Duplicate parent identity or reused PMW row | Stop assembly rather than assign one PMW shape to multiple accepted Elia IDs. Exact/positional list overlap also stops assembly | B:313–329 (exact controls), B:362–383 (positional list and exact-row reuse), B:435–441 (final uniqueness checks) |
| Repeated survey source ID, including repeat cone results and sources shared by clumps | Keep the first occurrence as the unique survey detection; preserve every retained source–clump row separately and record its association count. This is ID-based consolidation, not positional deduplication of different IDs | X:132–143 (`consolidate`); F:388–399 preserves the pairing-level index |
| Same ID with conflicting metadata, baseline | Flag disagreements in RA/Dec only as `_source_metadata_conflict`; the flag does not block matching or replace the first retained row | X:144–148; the acceptance gates at X:852–865 do not inspect this flag |
| Same ID with conflicting intrinsic fields, validation audit | Compare repeated-ID fields including available photometry/flags after excluding the explicit query/clump-field list; `nunique(dropna=False)` counts nulls, with no numeric tolerance applied. Write conflicts for review. The saved conflict report is empty | V:92–106; `Runs/2026-10-22_g3_matching_policy_validation_v1/outputs/repeated_id_intrinsic_conflicts.json` |
| A required column is missing | Stop rather than invent a value | F:70–74 (required parent geometry columns); X:133–135 (required source/clump IDs). These are explicit checks for these columns, not a claim of one universal schema validator |
| Invalid geometry during parent-table assembly | Non-numeric/non-finite geometry raises an error; final geometry validation also rejects invalid axes | B:94–102, B:267–271, B:547–563 |
| Missing/invalid geometry during ellipse filtering | Non-numeric/non-finite values, an out-of-range centre, or non-positive axes are registered as invalid. Pairings receive `invalid_clump_geometry`; an unknown parent ID stays `unmatched_clump_id`. q remains undefined and no replacement circle/beam shape is created | F:68–97 (geometry validation), F:166–185 (initial values and status precedence), F:187–214 (compute q only for eligible rows) |
| Accounting for invalid/unassessed geometry | Retain invalid pairings in the invalid-output table and the association index; index `inside_ellipse` is null for invalid rows. Only `inside_ellipse` rows enter the kept catalogue, and retained + rejected + invalid must equal input | F:357–386, F:390–399, F:414–415; F:468–483 reports invalid parents and reconciled counts |
| Parent association not accepted | Parent candidates failing the identity gates remain `ambiguous_or_unconfirmed`, `distant`, or `position_unavailable`; they are not given a substitute shape. Parent assembly uses the accepted exact/positional lists | P:1007–1045 (gates, all recorded failure reasons and categories); B:313–418 (accepted-list assembly) |
| Missing source ID or bad coordinates | Flag and exclude from retained ellipse pairings. Status precedence is missing source ID, then invalid geometry, then coordinate validation for known valid parents; otherwise unmatched parent ID | F:166–185, F:357–386 |
| Ambiguous infrared pair | Within the pair radius, require mutual nearest, one candidate on each side, no WISE blend flag and neither endpoint an outside-ellipse competitor. Failed candidates are saved as `ambiguous_or_possible_blend`; more distant boundary competitors have their own candidate-only status | X:852–877 (decisions), X:888–889 (accepted and ambiguous output tables) |
| Ambiguous multi-survey group | A repeated survey in a component is `unresolved_conflict`; a three-survey component lacking an accepted pair is `missing_pairwise_support`. Hold these groups rather than merge their measurements | X:903–920 (group decisions), X:929–932 (separate merged and held outputs) |
| Detections in held groups | Baseline: excluded from the unmatched table because every graph-component member enters `matched_ids`; recover them from the held-group table. Validation: every unique detection receives one terminal status, including `held_unresolved`, plus group/candidate diagnostics | X:934–954 (baseline limitation); L:59–81 (component status, complete detection iteration, uniqueness/count assertion) |
| Unmatched detections | Baseline distinguishes `ambiguous_candidate_only` from `no_accepted_counterpart_in_covered_downloaded_search`, with a separate coverage-limited output. These mean unmatched under the rules, not absent at other wavelengths | X:937–957 |
| Survey non-detection or a missing band | Not missing geometry; interpretation belongs to downstream classification. No classification rule is implemented by the cited positional scripts | Scope boundary, not an executable positional gate |

**Implementation limits.** “Unassessed, not zero members/starless” is the scientific interpretation required by §§1.15 and 8.2. The ellipse code implements it through invalid statuses, undefined q, nullable index membership and separate outputs; it does not create a literal clump-level `unassessed` classification. Its retained-row counters must not be interpreted as evidence of zero physical members for an invalid clump. Likewise, V:92–106 is an audit/report, not an automatic conflict-resolution or promotion-stop mechanism: resolving future intrinsic conflicts remains a §8.2 requirement. Its exclusions are an explicit column list, not a general `upload_*` wildcard.

The A–D ledger in L accounts for the already ellipse-filtered unique detection inventory. It does not reintroduce raw invalid-geometry/source rows or implement a general `invalid_input`/coverage-to-`unassessed` branch; those broader §8.2 requirements must not be inferred from its exhaustive accounting of that inventory. Blend assessment remains a separate diagnostic (L:28–36, 78).

---

## 7. What all this does and doesn't establish

- **Inside the ellipse** means the star overlaps the clump on the sky. It does not mean the star belongs to the clump physically.
- **An accepted pair** is a likely positional match. It is not a verified identity.
- No YSO colour cuts, labels or clump ownership are produced at this stage.

---

## 8. Decision record DR-2026-10-22-02: validate grouping and blending separately

**Status: validation protocol agreed; hub grouping and flux-proxy acceptance remain EXPERIMENTAL.** This replaces DR-2026-10-22-01 for future work. Agreement between reviewers is not empirical validation. G = GLIMPSE Catalog, U = UKIDSS GPS DR8, W = AllWISE.

### 8.1 What is established, and what was corrected

The saved baseline retains 451 three-survey groups and holds 17,479. Of the latter, 17,449 lack an accepted U–W edge. This is a bottleneck, but the count alone does not establish why each edge failed or prove those associations should be accepted.

Withdraw the inference that UKIDSS neighbours absent from the reliable GLIMPSE Catalog must be too faint to affect WISE. The Catalog deliberately removes some close neighbours and sources near saturated stars and nulls some bright fluxes. Archive coverage is needed to assess this proposed neighbour-based proxy, but the Archive also has incompleteness and artifacts [L1–L2].

A GLIMPSE flux ratio is a **GLIMPSE neighbour-flux dominance proxy**, not an actual fraction of WISE light. Published prior-based methods fit image pixels and instrumental responses; a catalogue sum is not equivalent [L5–L6]. A fixed 80%/50% division has no established validation here.

### 8.2 Requirements for new outputs (AGREED REQUIREMENT, NOT YET IMPLEMENTED)

- Preserve G3 inputs, results and provenance. New analyses get a separate dated run directory, config, input hashes, script versions and policy-version reference.
- Retain each source–clump association separately from the unique survey detection. Matching and final accounting use unique `(survey, source_id)` keys. Never double-count repeated cone results or the Catalog and Archive representation of one source.
- Validate repeated-ID intrinsic catalogue fields, including photometry and flags. Exclude query/clump fields such as `clump_id_01`, `cntr_01`, `dist_x`, `pang_x` and `upload_*`. Compare nulls/types consistently and document any numeric tolerance. Resolve unexplained intrinsic conflicts before promoting the affected results; do not silently choose the first conflicting row. Ordinary repeated associations are not conflicts.
- Produce a detection-level accounting ledger with exactly one terminal status per unique detection, plus nullable group ID and separate diagnostic flags/reason lists. Suggested schema: `accepted_multi`, `accepted_pair`, `held_unresolved`, `unmatched_under_policy`, `unassessed`, `invalid_input`. The baseline `coverage_limited` status (rule 5.6: the search neighbourhood isn't fully covered by the downloaded cones) maps to `unassessed`, with `coverage_limited` recorded as its reason. Freeze the exact schema and deterministic precedence in the run config before execution. Every held group must be represented in this ledger; retain candidate/ambiguity tables for traceability. Multiple failure reasons can coexist without becoming multiple terminal statuses.
- Missing geometry means unassessed, never zero members; no replacement circle or beam-sized geometry. Keep the existing G3 ellipse interpretation for this Molinari product only.
- Missing/invalid relevant photometry, uncertain counterpart mapping, or inadequate neighbour coverage yields `blend_unassessed` for that proxy. It must not silently pass as clean or count as zero contaminating flux. Store this as a blend-assessment flag, distinct from the detection's terminal accounting status; retain valid identity information even where photometry cannot be used.
- Record all applicable pair failure reasons, not just the first failing gate. Optional primary-reason counts must state the priority order.
- Keep overlap, cross-survey identity, photometric usability, YSO classification and physical clump membership as distinct claims.

### 8.3 Auxiliary Archive policy

Keep reliable Catalog detections as baseline matching anchors. Obtain Archive neighbours over the relevant footprint, starting with a bounded representative sample. A whole-Archive download is not required. Verify product coverage, row-limit/truncation behaviour, completeness of responses, source flags and spatial margins around every assessed WISE position. The existing 65″ cones may be reused only where they fully cover the required neighbourhoods; check actual positions, not merely nominal clump coverage.

Document the Catalog–Archive correspondence, coordinate/photometry discrepancies and handling of close sources. Numerator and denominator must use a consistent documented photometric realization of the nominated source; do not add the Catalog source again to an Archive sum. Preserve screened and unscreened inventories for sensitivity checks. Invalid, saturated or missing flux is unknown. Removing a flagged neighbour does not prove its flux contribution is zero.

### 8.4 Experimental proxy and grouping definitions

For each nominated `(WISE ID, GLIMPSE ID)` pair, compute separately at 3.6 and 4.5 μm:

`share_band = nominated_source_flux_band / total_flux_band`

where `total_flux_band` is the summed flux of **all** valid GLIMPSE sources in the neighbourhood, **including the nominated source itself**, counted once. The share therefore lies between 0 and 1. A share of 1 means no other valid flux was found, not that no contamination is present.

A 5″ neighbourhood centred on WISE is the initial experimental aperture. Specify the coordinate system, angular-distance calculation, inventory, quality rules and valid-flux requirements in the config. Store both band shares and their uncertainties/limitations; the smaller share can be explored as a conservative summary when both bands are assessed. No result is a calibrated WISE contamination fraction. Treat W3/W4 usability separately; W1/W2 evidence cannot establish unblended 12/22 μm photometry.

A share belongs to the **nominated G counterpart**, not WISE alone. A triplet must use the same G anchor for U and W. Do not give competing G counterparts a shared clean label. U–W cases without a usable G anchor remain proxy-unassessed and retain their baseline information for comparison.

The hub hypothesis accepts a triplet when G–U and G–W pass the applicable experiment's gates. U–W separation and failures are reported but are not additional hub acceptance gates. Do **not** introduce a ~2″ U–W gate: it is uncalibrated. The existing 1″ G–U and 2″ G–W bounds already imply U–W ≤3″ geometrically. This does not itself prove identity.

The 80%/50% cutoffs, alternative 70%/80%/90% cuts, flux-residual thresholds, and any image-review pass marks are exploratory. The run config must explicitly define each experimental treatment of intermediate shares and unassessed cases. No unstated default acceptance is allowed. Assess colour terms, PSF weighting, variability, diffuse emission and uncertain flux; do not assume all YSOs have W1−[3.6] or W2−[4.5] near zero.

### 8.5 Controlled four-way comparison

| Grouping | Existing WISE neighbour-count veto | Experimental anchored proxy |
|---|---|---|
| All three accepted pairs required | A: reproduce G3 baseline | B: change blend handling only |
| G-centred hub | C: change grouping only | D: change both |

Reuse saved positional candidates only after confirming their completeness for the unchanged matching inventory. Archive sources are initially neighbour evidence, not newly admitted matching anchors. Proxy cells replace **both** WISE-related count vetoes with the same nominated-G assessment where defined. Existing pair radii (G–U 1″, G–W 2″, U–W 1.2″), reciprocal-nearest, degree/uniqueness and outside-ellipse competitor calculations remain fixed. In hub cells, the U–W gate results are diagnostic, not a triplet veto. Two-survey outcomes and proxy-unassessed cases must also be reported, not silently dropped.

**Interpreting cell B.** Changing the blend rule doesn't touch the U–W positional and uniqueness gates. Cell B can therefore recover only groups whose U–W edge failed on the blend veto, and it must be read together with the per-group failure reasons from §8.6 step 1. In the validation run `Runs/2026-10-22_g3_matching_policy_validation_v1`, the U–W failure reasons among the 17,449 held groups overlapped as follows:
- count-blend veto: 16,190
- separation above 1.2″: 1,259
- more than one candidate within 1.2″: 643
- not mutual nearest: 113

Cell B accepted 19,127 triplets at the 0.80 threshold.

*Correction, 24 Oct:* an earlier wording of this note predicted only a small gain in cell B. That prediction used the 5,208 WISE sources with more than one UKIDSS candidate across the whole sample, which is the wrong population, so it has been withdrawn.

Reproduce the baseline counts first. Keep terminal accounting exhaustive in all cells so accounting corrections are not confused with scientific recovery. Recompute shifted-position controls through each full experimental selection, including grouping and blend assessment; old pairwise rates cannot be reused as the new triplet contamination rate. Controls provide population estimates, not per-object membership probabilities.

### 8.6 Validation and promotion sequence

1. Tabulate failure reasons for held groups, especially the 17,449 missing U–W edges. Reconcile groups, accepted edges, unique detections and output accounting.
2. Check repeated-ID intrinsic metadata and query coverage; collect scoped Archive neighbours and quantify what the Catalog misses or nulls.
3. Compute diagnostic shares and perform the four-way comparison with explicit versioned configurations. Report retained, held and unassessed counts by crowding, brightness, background and available bands.
4. Compare WISE/IRAC photometric residuals against isolated-source baselines and colours. Inspect a bounded stratified image sample, preferably blinded to proxy bins. Choose sample sizes for the precision needed; do not impose arbitrary fixed homework counts. Report uncertainty on review success rates. Image appearance and flux closure alone are not proof.
5. Measure sensitivity to proxy cuts, aperture/quality choices and matching selection. When classification products exist, assess downstream class fractions and scientific conclusions, including the selection of unassessed cases. Mark that check pending until those products exist.
6. Decide whether a proxy is fit for a clearly specified screened use. Record evidence, uncertainty, remaining limitations and the actual calibrated rule. Full forced photometry is an established alternative if the proxy fails, not a mandatory implementation before any bounded validation.
7. Only then promote a selected replacement policy and generate final merged products and updated walkthrough pages in a new run. Do not label experimental outputs validated simply because the counts increase.

### 8.7 What needs rerunning

**Not a wholesale restart.** The immediate work is diagnostic analysis of saved outputs, followed by controlled reruns of blend assessment and infrared grouping/merging and their controls. Existing G3 geometry, ellipse memberships and parent table can be reused while those inputs remain unchanged. The new Archive query adds neighbour information; it does not require redownloading all existing surveys.

If parent-identity audits change the parent sample/geometry, rerun ellipse membership and all dependent stages. If the matching anchor inventory, coverage or candidate radius changes, regenerate the affected candidates. Once a revised infrared policy is selected, refresh downstream classifications/features and validation pages that depend on those associations. Their need for recomputation does not imply they already exist or have been validated.

---

## 9. Other open items from the 22 October review

| Item | Severity | Proposed action |
|---|---|---|
| Identity of the 16,919 positional parents (rule 1.6 onward) | Major | Compare Elia `f350` with PMW `Fint`, using the 677 exact matches as the reference. Look at the scatter against d1 |
| Bias from excluding 5,228 parents | Major | Compare accepted and excluded clumps on `evol_flag`, L/M, T, Σ, mass, distance and l. Quantify differences and selection limits first; reweight only if a defensible selection model supports it, otherwise narrow the claims |
| How chance rates are reported | Minor | Quote ranges. Add −45″ shifts to balance the tests. Report by crowding level |
| Fixed vs position-error-scaled radius for GLIMPSE–WISE | Minor | Explore uncertainty-aware matching only with justified positional uncertainties/covariances and assumptions; previous χ²/floor values remain proposals, not validated rules |
| Same-ID conflicting metadata | Minor | Compare intrinsic catalogue fields excluding query/clump metadata; apply §8.2 conflict handling |
| Retrieval-cone margin | Minor | Assert the full required neighbourhood around each assessed source is covered; max half-axis + 5″ ≤ 65″ is a useful sufficient check for inside-ellipse sources |
| Stars shared between clumps, and leakage between training and test sets | Minor now, major at the ML stage | Split by connected groups of clumps that share stars. Run both ways of attributing shared stars |
| 31 clumps with no UKIDSS sources (batch 15) | Minor | Check survey coverage against a failed download |

---

## 10. Sources

- Code: P, B, E0F, F, X (see the top of this file). Configs: `matching_config.yaml` (E0) and `Runs/2026-10-20_g3_v1/matching_config_g3.yaml` (G3).
- `Runs/2026-10-20_g3_v1/DECISION.md`, `RESULTS.md`, `crossmatch/crossmatch_report.md`.
- `Reviews/2026-10-10_preprocessing_pipeline_review.md`, `Reviews/2026-10-11_pa_convention_resolution/`.
- `Reviews/2026-10-22_codex_matching_and_exception_policy_review.md` (policy summary), `Reviews/2026-10-22_matching_policy_claude_review.md` (critique), `Reviews/2026-10-22_claude_matching_code_walkthrough.md` (code-level walkthrough).
- The G3 output counts in §5 and §8 were recounted read-only from the G3 Parquet files on 22 October 2026.


## 11. Literature basis and decision provenance

- **[L1] IRSA GLIMPSE documentation**, section “Catalog vs Archive (More Reliable vs More Complete)”. The Catalog removes neighbours closer than 2 arcsec, whereas the Archive permits separations down to 0.5 arcsec; saturation, nonlinear-flux nulling and acceptance thresholds also differ. Consequently, a reliable detection list is not necessarily a complete inventory of contaminating light. Use quality flags and compare screening choices; Archive is not ground truth. [Official documentation](https://irsa.ipac.caltech.edu/data/SPITZER/GLIMPSE/gator_docs/GLIMPSE_colDescriptions.html).
- **[L2] Kobulnicky et al. (2013)**, “Effects of diffuse background emission and source crowding on photometric completeness…”, accepted for *ApJS* in the inspected preprint. The abstract describes artificial-star addition/recovery tests and crowding analysis: structured background and source density affect completeness of both Catalogs and Archives. This supports checks stratified by crowding and background, not an assumption of complete Archive recovery. [Author preprint, abstract](https://arxiv.org/abs/1305.6585).
- **[L3] Pineau et al. (2017), A&A 597, A89**, “Probabilistic multi-catalogue positional cross-match”. The abstract describes a joint chi-square candidate test, competing association hypotheses, spurious-match estimates, and synthetic-catalogue validation. This supports joint uncertainty-aware association reasoning. It does not establish our GLIMPSE hub or any fixed angular threshold as optimal. [Paper and journal DOI](https://arxiv.org/abs/1609.00818), [DOI](https://doi.org/10.1051/0004-6361/201629219).
- **[L4] Budavári & Szalay (2008), ApJ 679, 301–309**, “Probabilistic Cross-Identification of Astronomical Sources”. Sections II–V describe evidence, astrometric likelihoods and priors. This is precedent for probabilistic cross-identification, not a requirement to implement a new Bayesian pipeline immediately. [Full text](https://arxiv.org/html/0707.1611v3), [DOI](https://doi.org/10.1086/587156).
- **[L5] Lang, Hogg & Schlegel (2016), AJ 151, 36**, “WISE photometry for 400 million SDSS sources”. Section II uses higher-resolution SDSS positions/profiles and Tractor fitting of WISE pixels. It demonstrates prior-based photometry for blended lower-resolution images. Our unweighted IRAC catalogue-flux sum does not perform that fit and cannot inherit its validation. [Full text, §II](https://arxiv.org/html/1410.7397v1), [DOI](https://doi.org/10.3847/0004-6256/151/2/36).
- **[L6] Hurley et al. (2017), MNRAS 464, 885–896**, “HELP: XID+, the probabilistic de-blender for Herschel SPIRE maps”. The abstract describes position priors, posterior flux distributions and simulation tests. It supports uncertainty-aware image deblending. Its SPIRE/extragalactic setting is not direct validation of crowded Galactic WISE photometry. [Abstract](https://arxiv.org/abs/1606.05770), [DOI](https://doi.org/10.1093/mnras/stw2375).

Anchors above are sections or abstracts actually inspected; no unverified PDF page numbers are asserted. None of these sources establishes 80%, 50%, a 2 arcsec U–W gate, or the new validation cutoffs proposed during discussion.


Discussion records: `Reviews/2026-10-22_codex_claude_matching_debate.md` and `Reviews/2026-10-22_claude_matching_debate_conclusions.md`. Those records explain the initial positions, concessions and remaining empirical questions. Literature supports the methodological principles, not our exact experimental thresholds.

### 8.7 Code map for the validation implementation (23 October 2026)

The references below point to the separately versioned validation run. They identify where each protocol rule is implemented; they do not change the experimental status in §8. The baseline pairwise rules remain in the October 20 matcher, with the copied matcher in the new run retaining those sections.

| Policy rule | Implementation to inspect |
|---|---|
| §8.2 repeated-ID audit, unique detections, retained memberships and exhaustive terminal accounting | X:132–148 (unique detections and memberships); V:92–106 (intrinsic-field audit); L:59–81 (terminal status and traceable groups within the filtered inventory; limits in §6). Ledger output in `four_way/cell_[A-D]_detection_accounting.parquet` |
| §8.4 nominated Catalog–Archive counterpart, same-product neighborhood sums, invalid/saturated flux as unassessed, conditional SQF=0 sensitivity | `scripts/compute_archive_proxy.py:9–75`; full anchor inventory correspondence is in `scripts/audit_archive_proxy_sensitivity.py` and retrieval scripts `fetch_glimpse_archive.py`, `fetch_glimpse_anchor_archive.py` |
| §8.5 pair radii and fixed positional gates; A exact baseline reproduction; B/C/D grouping and blend alternatives; U–W diagnostic for hubs; 50/70/80/90% sensitivity | `scripts/compare_four_cells.py:11–80` (gate definitions, cell membership and A membership assertion); cell outputs are in `four_way/cell_[A-D]_triplets.parquet` |
| §8.6 shifted controls through each changed grouping and proxy rule, with unassessed cases retained | `scripts/run_hub_shift_controls.py:1–end` and `scripts/run_triplet_shift_controls.py:1–87`; outputs `four_way/A_D_triplet_shift_control_runs.csv` and `...summary.csv` |
| §8.6 brightness, crowding, background and available-band stratification of accepted triplets | `scripts/stratify_accepted_triplets.py:1–end`; output `four_way/accepted_triplet_stratification.csv` |
| §8.6 residual, color, proxy-threshold and quality-screen diagnostics | `scripts/audit_archive_proxy_sensitivity.py:1–143`; outputs in `outputs/` and `four_way/` |
| §8.6 blinded image-review preparation; no automatic human judgment | `scripts/prepare_blinded_image_review.py:1–end`; review page `Reviews/2026-10-23_g3_matching_policy_validation_review/index.html`; category key is a separate file in that review directory |

For the underlying G3 positional rules in §§4–5, inspect `Runs/2026-10-20_g3_v1/scripts/crossmatch_surveys_g3.py` (also copied to the new run as `scripts/crossmatch_surveys_g3_v1.py`): unique detections and source–clump links at lines 132–149; outside-ellipse competitor retrieval at 217–290; pair candidate search and reciprocal-nearest/degree gates at 291–356; WISE blend/acceptance logic at 652–665 and 850–878; connected-component group support at 886–920; unmatched and coverage statuses at 934–957. Pair radii are configured in `matching_config_g3.yaml` under `proposed_pair_policy`.
