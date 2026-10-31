# Claude's review of the matching and exception policies

Reviewed 22 October 2026. Reviewed document: `Reviews/2026-10-22_codex_matching_and_exception_policy_review.md`.
Evidence read: `Runs/2026-10-20_g3_v1/matching_config_g3.yaml`, `Runs/2026-10-20_g3_v1/crossmatch/crossmatch_report.md` (threshold, boundary, policy and shifted-control tables), the Elia–Molinari unmatched nearest-neighbour `run_report.md`, and the column lists of `higal-elia-2021.csv` and `J_A+A_591_A149_higalpmw.fits`. I ran one direct check: the largest adopted half-width in `higal_parent_clumps_v1.csv` (`r_fwhm_arcsec` max = 59.3″) against the 65″ retrieval radius. I did not rerun or change any pipeline step or catalog.

---

## 1. Bottom line

The policies are careful. They are honest about what they do and do not prove, and most of them I agree with. The main disagreement is with one combination of rules in the infrared cross-match: the WISE blend veto plus the requirement that all three pairs agree. Together they make three-survey sources almost impossible to get. I also think the parent-geometry provenance question can be answered with a test that hasn't been run yet, rather than left open.

| # | Topic | Verdict | Severity |
|---|---|---|---|
| A1 | Querying with the DESIGNATION_350 position instead of the band-merged centre | Agree | — |
| A2 | 5″ radius, isolation, ratio/gap and any-distance collision cuts | Agree (they're conservative but cost almost nothing) | Minor note |
| A3 | Transferring PMW geometry to Elia clumps: provenance unresolved | Agree it's a real gap. Disagree that it has to stay open: it can be tested | **Major** |
| A4 | Dropping 5,228 rows (23%) from the parent sample | Agree they shouldn't be given substitute geometry. The bias still needs measuring on evolution-related columns | **Major** |
| B1 | Exact G3 ellipse, q ≤ 1, no circular fallback, a numerical tolerance only | Agree | — |
| B2 | Missing geometry means "unassessed", not "zero members" | Strongly agree | — |
| B3 | Retrieval-cone margin | Agree (verified) | Minor note |
| C1 | Keep every source–clump link; one row per native ID for cross-matching | Agree | — |
| C2 | No rule yet for same-ID records that disagree | Partly disagree: it should fail loudly | Minor |
| C3 | Sources shared by several clumps, and train/test leakage | Agree it is open. A concrete rule is proposed below | Minor (becomes major at the ML stage) |
| D1 | Pair radii 1″ / 2″ / 1.2″ | Agree for G–U and G–A as working values. U–A doesn't matter if E1 is adopted | Minor |
| D2 | How the shifted-control chance rates are reported | Partly disagree: quote a range, not a mean ± SD | Minor |
| D3 | Fixed radius instead of position-error-scaled radius for G–A | Mild disagreement | Minor |
| D4 | No proper-motion propagation | Agree | — |
| E1 | Three-survey group needs all three accepted pair edges | **Disagree** (now decided, see §10) | **Major** |
| E2 | WISE `possible_blend` = ≥2 higher-resolution sources within 5″ → veto | **Disagree as a hard veto** (now decided, see §10) | **Major** |
| E3 | Outside-ellipse neighbours count as competitors | Strongly agree | — |
| F1 | "Unmatched" means unmatched under this policy, not absent; single-survey sources are kept | Strongly agree | — |
| F2 | Final status vocabulary | Open. A proposal is below | Minor |

"Major" means it could change the science sample or a claim in the paper. "Minor" means it is a wording, reporting or robustness issue that won't change the main result.

---

## 2. Part A: Recovering parent geometry (Elia 2021 → Molinari 2016 PMW)

### A1. Using the DESIGNATION_350 position: agree

**Plain-language reason.** We want the ellipse that Molinari measured at 350 μm, so we should search from where Elia's catalog says the 350 μm source is. The "band-merged centre" can be pulled several arcseconds toward the shorter-wavelength detections. The exact-name controls show this clearly: their designation positions agree with PMW to within 0.26″ every time, but their band-merged centres are off by a median of 4.7″, and up to 35″. Searching from the band-merged centre would have mixed up unrelated offsets with the real ones.

### A2. The 5″ radius and the extra safety cuts: agree

**Plain-language reason.** Each cut costs very little and removes a specific kind of mistake:

- *Mutual nearest and no shared PMW row.* These stop one Molinari clump being handed to two Elia clumps.
- *d2 > 5″, d2/d1 ≥ 2, d2 − d1 ≥ 5″.* These reject cases where a second Molinari clump is almost as close, so we'd be guessing which one is right.
- *Any-distance collision veto.* This removed 29 rows, and the near-tie gates sent 13 to review. Out of 16,962 rows within 5″, that is 0.25%.

The doc asks whether these are "unnecessarily conservative" (review question 2). My answer: yes, a little. But relaxing them would recover about 40 clumps, which isn't worth the extra explanation in a paper. **Keep them.**

One wording fix. "5″ was the largest tested radius with zero collisions" is a fair way to describe the triage. It should not be presented as a measured purity. The separation histogram has no clear break, as the doc already says.

### A3. Is it valid to transfer the geometry? **Major, but answerable**

**What the evidence says.** For the 677 exact-name matches, the designation position sits 0.01–0.26″ from the PMW position. That is just rounding in the name. For the 22,147 rows without an exact match, the nearest PMW source is a median **2.5″** away. That is about ten times the rounding error. So most of these Elia rows are **not** the same catalog entry under a slightly different name. They come from a *different extraction run* of the same Herschel data. The row-count mismatch fits this too: Elia et al. 2017 reports 160,972 entries in its 350 μm list, while the local PMW table has 161,946 rows.

**Why I still lean toward accepting the transfer.**

1. *Chance coincidence is negligible.* PMW has about 162,000 sources over roughly 720 deg² of Hi-GAL, around 225 per deg². The chance that an unrelated PMW source lands within 5″ of a random point is about 225 × π × (5″/3600)² ≈ 0.1%. Even if the inner plane is several times denser, it stays well under 1%.
2. *The offsets are tiny compared with the clumps.* For the selected rows, d1 divided by the clump half-width has a median of 0.07 and a 99th percentile of 0.21. Two extractions of the same blob of 350 μm emission will put the peak in slightly different places, and that is what we see.
3. *The isolation cuts deal with the realistic failure.* The real risk isn't a random coincidence. It's that one extraction split a blob into two sources while the other kept it as one. Requiring d2 > 5″ and a median d2 − d1 of 68″ makes that unlikely.

**Why it still counts as major.** Arguments 1–3 show the two entries describe *the same patch of sky*. They don't show the PMW ellipse has *the right size* for Elia's source. If one extraction split a source and the other didn't, the positions can agree while the sizes differ by a large factor. Our membership counts depend directly on ellipse size, so this has to be checked, not assumed.

**Proposed alternative: a photometric identity test.** Both catalogs carry an independent 350 μm flux: Elia has `f350` and PMW has `Fint`. If two entries describe the same emission with the same decomposition, their fluxes should agree.

How to run it (a small read-only script, ~1 hour):

1. Join Elia `f350` to PMW `Fint` and `Fpeak` for (a) the 677 exact controls, (b) the 16,919 selected candidates and (c) the 5,125 ambiguous rows, using each row's nearest PMW source. First confirm both are in the same units (Jy).
2. Compute R = log10(f350 / Fint). Use the exact controls to set the **reference spread**. Same extraction should give R ≈ 0 with a narrow spread.
3. Compare the candidates' R distribution with the controls'. Plot R against d1 in bins of 0–1″, 1–2″, 2–3″ and 3–5″.
4. Interpret:
   - Candidates look like the controls at every d1 → the transfer is supported. Write that into the paper.
   - Agreement gets worse as d1 grows → shrink the radius to the point where it still holds.
   - A minority of outliers with |R| > 0.3 (more than a factor of 2) → flag them as `geometry_identity_suspect` and leave them out of the primary sample.
5. Optional second check: compare Elia's `dfwhm250` (deconvolved size at 250 μm) with PMW's FWHM. Treat this as a trend check only, since the bands are different.

This answers review question 1 with data and keeps it separate from the PA-convention evidence, as the doc asks.

A longer-term option: the earlier review noted that Maruccia et al. used the VIALACTEA HiGAL_360 catalog. That catalog probably comes from the same extraction as Elia 2021. If it can be obtained, it would replace the positional transfer with a name match. It is worth asking for even if the flux test passes.

### A4. Selection bias from dropping 5,228 rows: **Major**

**Agreement.** Not inventing geometry for these rows, and not calling them starless, is the right call.

**The concern.** The 2026-10-10 review found that accepted clumps sit in uncrowded areas far more often than excluded ones (83% vs 55% acceptance). Crowded 350 μm regions are often active star-forming complexes. Our target variable is evolutionary class. If the 23% we dropped are more often protostellar, the training sample is skewed toward the label we predict.

**How to execute.** Elia 2021 already has the columns needed. Compare accepted (n = 17,596) against excluded (n = 5,228) on `evol_flag` (protostellar vs prestellar), `l_bol/mass` (`lratio`), `temp`, `surf_dens`, `mass`, `dist` and Galactic longitude. Report the fraction protostellar in each group with a binomial confidence interval. If they differ, either (i) weight the training data by inverse acceptance probability, modelled from crowding plus those properties, or (ii) state the bias and restrict the paper's claims to "isolated Hi-GAL clumps". Do this **before** relaxing any matching rule, as the doc already says.

---

## 3. Part B: Is a source inside a clump's ellipse?

### B1. Exact ellipse with q ≤ 1: agree

**Plain-language reason.** The clump's size and shape at 350 μm is the most direct definition of "where the clump is" that we have. Swapping in a circle or a beam-sized disk would add or remove sources depending on how elongated the clump is, which would add noise to every derived count. Infrared positions are uncertain by under 1″, while the ellipses are about 25–60″ across. So a hard edge is fine, and the 5 × 10⁻¹⁰ tolerance is rightly described as numerical only.

### B2. Missing geometry means "unassessed": strongly agree

A clump we couldn't measure has *no answer*, not *zero YSOs*. Mixing those up would quietly create false "starless" clumps, and that would bias the class labels directly. The code already enforces this with separate statuses. Keep it.

### B3. Retrieval margin: minor note

I checked that the largest adopted half-width is 59.3″. The 65″ retrieval cone therefore contains every ellipse, and leaves 5.7″ beyond the edge of the biggest one. The competitor search uses 5″, so this works, but only just. **Execution:** add an assertion to the filter script, `max(FWHMA, FWHMB)/2 + blend_neighbor_radius ≤ retrieval_radius`. Then a future catalog with bigger clumps fails loudly instead of losing edge competitors without anyone noticing.

---

## 4. Part C: Repeated detections

### C1. Keep every source–clump link and make one row per ID for matching: agree

**Plain-language reason.** Neighbouring ellipses can overlap, so one star can sit inside two clumps on the sky. That is a real fact about projection, not a duplicate to delete. Cross-matching, on the other hand, is about *the star*, so it should happen once per star. Separating these two levels is the right design.

### C2. Same-ID records that disagree: minor, partial disagreement

Two rows with the same native ID come from the *same catalog row*, fetched twice through overlapping cones. They should be identical in every field. If they aren't, the download has gone wrong somewhere. That calls for a stop, not a judgement call. **Proposed rule:** compare *all* delivered columns (not just RA/Dec) across rows that share an ID, treating NaN as equal to NaN. Any difference raises an error that names the ID and the columns. Today's count is zero, so adopting this changes nothing now. It only protects future runs.

### C3. Shared memberships and train/test leakage: minor now, major at the ML stage

**Proposed rule.**

1. Build a graph with one node per clump. Join two clumps whenever they share any retained infrared source in any survey.
2. Treat each connected component as a single indivisible group for splitting, for example with `GroupKFold`. It can sit inside your region-aware split: a component must not cross a region boundary, and if one does, assign the whole component to a single region.
3. For aggregation features such as mean YSO class, report two versions: (a) shared sources count fully toward every clump that contains them (the current behaviour), and (b) each shared source goes only to the clump where its q is smallest. If the model's results don't change between the two, shared membership doesn't matter. If they do, that finding goes in the paper.

**Reason, in plain terms.** If two clumps share stars and one lands in training while the other lands in testing, the model has partly seen the test answer. That makes test scores look better than they really are.

---

## 5. Part D: Infrared pair radii

### D1. Radii of 1″ (G–U), 2″ (G–A), 1.2″ (U–A): agree as working values

**Plain-language reason.** A matching radius should be a few times the combined position error of the two catalogs, and smaller than the typical distance to the next star. GLIMPSE positions are good to about 0.3″ and UKIDSS to about 0.1″, so 1″ for G–U is about 3σ. AllWISE positions are worse, especially for faint sources, so 2″ for G–A makes sense. The threshold table supports these choices. For G–U, going from 1″ to 2″ adds only ~11,000 sources matched on the GLIMPSE side, while the number of ambiguous sources rises from 24,663 to 112,332. So 1″ sits close to the point where widening the radius stops helping. The U–A radius doesn't matter much if E1 is adopted, because U–A becomes a check rather than a gate.

### D2. Reporting the chance-match rates: minor disagreement

The ±30″ shifts and the +45″ shifts give consistently different answers. For G–U at 0.3″, the four 30″ runs all give about 1.0% and both 45″ runs give about 0.35%. That gap is a **systematic** difference, probably because the 45″ shifts keep only sources near clump centres (eligible fraction 0.88 vs 0.99) and density changes across the clump. So the across-shift SD isn't random scatter, and "mean ± SD" understates how uncertain the rate is. **Proposed:** in the paper, report the chance rate as the **range** across shifts (for G–U at 1″, that is 2.0–6.3%). Better still, add the missing −45″ east and −45″ north shifts so both shift sizes are symmetric. Then report the 30″ and 45″ results separately, along with the explanation for the gap.

Also report the chance rate **split by local crowding bin** (0, 1, 2+ neighbours within 5″). `crowding_diagnostics.csv` already holds this information. A single average hides the fact that crowded clumps, often the youngest ones, have much higher contamination.

### D3. Fixed radius vs position-error-scaled radius for G–A: minor

GLIMPSE and AllWISE both report per-source position errors. The report shows the normalised offset χ² has a 90th percentile of 21 at 2″, which means either the quoted errors are underestimated or the 2″ radius accepts some poor matches. **Proposed sensitivity run** (it should *not* replace the main rule): accept G–A when χ² ≤ 9.21 (99% for 2 degrees of freedom) after adding a systematic floor of about 0.2″ in quadrature, still capped at 2″. Report how many edges change. If almost none do, say so and keep the fixed radius. UKIDSS has no per-source errors in this download, so G–U stays fixed-radius.

### D4. No proper-motion propagation: agree

The catalog epochs span about 2004–2013. A typical foreground disk star moves under 0.05″ per year, so it shifts at most about 0.4″ over that time. That is mostly inside the radii. Distant YSOs barely move at all. It's fine to leave this out. Say so in one sentence in the paper.

---

## 6. Part E: Blend veto and three-survey groups (main disagreement)

### What the numbers show

| Pair at adopted radius | Candidate edges | Flagged `possible_blend` | Accepted strict edges |
|---|---:|---:|---:|
| GLIMPSE–UKIDSS (1″) | 316,958 | 0 (rule not applied) | 247,558 |
| GLIMPSE–AllWISE (2″) | 41,950 | **20,268 (48%)** | 20,741 |
| UKIDSS–AllWISE (1.2″) | 47,253 | **46,676 (99%)** | **495** |

A three-survey group needs an accepted U–A edge, and there are only 495 of those. So there can be **at most ~495** G+U+A sources from the whole 17,596-clump sample, and the report finds **17,479** three-survey groups left unresolved for "missing pairwise support". The 2026-10-10 review already flagged this (444 survivors at the time). The G3 rerun didn't change it, because the rule itself causes the loss, not the geometry.

### E1. Requiring all three pair edges: **Major, disagree**

**Why the rule fails here (plain language).** The three surveys see the sky at very different sharpness. UKIDSS resolves stars about 1″ apart, GLIMPSE about 2″, and WISE about 6″. In the crowded Galactic plane, almost every WISE source has two or more UKIDSS stars within 5″. Those stars are *real*, just too close together for WISE to separate. Asking UKIDSS and WISE to agree directly is like asking for a one-to-one match between a sharp photo and a blurry one. The blurry one will almost always seem to have "too many" candidates. That doesn't mean the WISE source is wrong. It means UKIDSS is the wrong survey to compare it with directly.

**Proposed alternative: match along a resolution ladder with GLIMPSE as the hub.**

GLIMPSE sits between the other two in sharpness, and its bands overlap both: GLIMPSE's 3.6/4.5 μm are close to WISE W1/W2, and the GLIMPSE catalog already carries 2MASS JHK, which overlaps UKIDSS. So:

1. **Gate edges:** G–U (1″, current rules) and G–A (2″, current rules apart from the E2 change below).
2. **Build groups** by joining every GLIMPSE source to its accepted UKIDSS partner and its accepted AllWISE partner. Neither UKIDSS nor AllWISE may appear in more than one group. That is already true by the degree-one rule.
3. **Use U–A as a consistency check, not a gate.** In each G+U+A group, measure the UKIDSS-to-AllWISE separation. If it is ≤ 2″ (WISE's position error plus the 1″ G–U radius), keep the group. If it is larger, label it `chain_inconsistent` and hold it back, as happens now.
4. **Keep two-survey groups** (G+U only, or G+A only) as first-class outputs, as the current code already does for components that span only two surveys. The change is that a G–U + G–A chain is no longer *demoted* because U–A is missing. *(Corrected 22 Oct after reading `crossmatch_surveys_g3.py`: two-survey groups were never rejected. Only components that span all three surveys need all three edges.)*
5. **Leave UKIDSS–AllWISE matches with no GLIMPSE source** (very red or very faint sources) out of the primary sample at first. Report how many there are, and decide later whether the classification step needs them.

**Rationale.** GLIMPSE is the only survey that can be compared with *both* of the others on fairly equal terms. This is the standard way to match surveys of different resolution: match neighbouring steps of the ladder and use the long jump only as a check. It removes almost all of the artificial loss while keeping a safety net (step 3).

**How to execute.**
- The pairwise edges already exist in `pairwise_match_candidates/`. Only the grouping logic in `crossmatch_surveys_g3.py` changes. Make it a new versioned run (for example `Runs/<date>_g3_hub_v1`). Do not edit G3.
- Report three things side by side: the old triangle-rule count, the hub-rule count, and how many hub groups fail the step 3 check. Run shifted controls on the *groups*, not just the edges, so the chance rate for triples is measured too.
- Check 50 hub-only groups by eye, especially in crowded clumps, before adopting the rule.

### E2. WISE blend flag as a hard veto: **Major, disagree**

**Agreement first.** Flagging WISE sources that might include light from more than one star is right. Not splitting WISE fluxes automatically is also right.

**Disagreement.** "Two or more higher-resolution sources within 5″" counts neighbours without asking **how bright** they are. A WISE source with one bright GLIMPSE star and one faint one 4″ away gets thrown out, even though the faint star might add 5% of the light. This currently removes **48% of G–A edges**. The loss falls hardest on crowded fields, which are also where the youngest clumps are, so it adds the same kind of bias as A4.

**Proposed alternative: a brightness-aware blend test that uses overlapping bands.** W1 (3.4 μm) is close to IRAC [3.6], and W2 (4.6 μm) is close to IRAC [4.5]. So:

1. For each WISE source, add up the [3.6] and [4.5] fluxes of *all* GLIMPSE sources within 5″, and separately take the flux of the matched GLIMPSE source.
2. Contamination fraction f_c = 1 − (matched flux / total flux within 5″), computed for each band.
3. Keep as **clean** if f_c < 0.2 in both bands (the neighbours add less than 20%). Mark as **mild blend** if 0.2 ≤ f_c < 0.5: keep it with a flag and exclude it in a sensitivity run. Veto as a **severe blend** if f_c ≥ 0.5.
4. Extra check: W1 − [3.6] and W2 − [4.5] for clean matches should cluster near 0 (within a few tenths of a magnitude). Matches far from that cluster show that something is wrong. Use their distribution to sanity-check the 0.2 and 0.5 cut-offs.
5. W3/W4 (12/22 μm) have bigger beams and no IRAC counterpart. Their fluxes keep a `long_wavelength_blend_risk` flag whenever there is more than one GLIMPSE neighbour, so the classification step can decide whether to trust them.

**Rationale.** This flags blends based on whether they actually affect the photometry, not just on a neighbour count. It also uses data we already have in the boundary columns (`f3_6`, `f4_5`, `w1mpro`, `w2mpro`).

**How to execute.** Same versioned run as E1. Report the old veto count alongside the clean / mild / severe counts, and show the W1 − [3.6] histogram for each category.

### E3. Outside-ellipse neighbours as competitors: strongly agree

If you cut off competitors at the ellipse edge, a star at the edge looks "unique" only because its neighbour was thrown away. Keeping the 65″ pool avoids this. It's a subtle point that the doc handles correctly.

---

## 7. Part F: Unmatched sources and final statuses

### F1. Treating "unmatched" as policy-conditional: strongly agree

"No accepted partner" means the rules didn't accept a partner. It doesn't mean the star is invisible at other wavelengths. Keeping single-survey sources available for classification is correct. It matters most for GLIMPSE-only sources, because the four IRAC bands are enough for an IRAC-colour YSO classification on their own.

### F2. Proposed status vocabulary (answers review question 5)

Give each primary detection exactly one status, applied in this order (first match wins):

| Status | Meaning |
|---|---|
| `accepted_multi` | Part of an accepted G+U+A group (hub rule) |
| `accepted_pair` | Part of an accepted two-survey group |
| `chain_inconsistent` | Hub group failed the U–A consistency check |
| `severe_blend` | WISE source with f_c ≥ 0.5 |
| `within_radius_competitor` | ≥2 candidates inside the pair radius, so the identity is ambiguous |
| `outside_radius_neighbour_only` | Only neighbours lie beyond the pair radius. Treat as unmatched for photometry |
| `coverage_limited` | The search cone of the other survey wasn't fully inside the downloaded footprint |
| `unmatched_under_policy` | Searched with full coverage and nothing was accepted |

Add a separate `mild_blend` *flag* (not a status) so it can sit alongside `accepted_*`. Store the counts as one row per detection so they never overlap. That stops the "don't add these numbers" problem the doc warns about from coming up again.

---

## 8. Short answers to the doc's eight review questions

1. **Does provenance justify the 16,919 transfers?** Position alone makes it likely. It isn't proven. Run the flux test in A3 to settle it.
2. **Is the collision veto too conservative?** Slightly, but it costs about 40 clumps. Keep it. The bigger bias is the 23% exclusion overall (A4), so measure that.
3. **What justifies each radius?** G–U at 1″ and G–A at 2″ are defensible from the threshold table. Report chance rates as a range and by crowding bin (D2), and add a sensitivity run with error-scaled radii (D3).
4. **Is the 5″ WISE veto appropriate? Is requiring all three edges too conservative?** No to the first, yes to the second. Switch to the brightness-aware blend test (E2) and the GLIMPSE-hub grouping (E1).
5. **Final statuses?** See F2.
6. **Conflicting metadata and missing geometry?** Conflicting metadata stops the run with an error (C2). Missing geometry means unassessed (B2, already right).
7. **Shared memberships and leakage?** Split by connected components and run both aggregation versions (C3).
8. **Manual checks?** 50 hub-only groups, 30 `mild_blend` WISE sources, and the 20 largest flux-ratio outliers from A3.

---

## 9. Suggested order of work

1. **A3 flux-identity test.** Read-only and cheap. It decides whether the parent sample stands.
2. **A4 bias check on `evol_flag` and friends.** Read-only and cheap. It shapes what the paper can claim.
3. **E1 + E2 in one new versioned run.** This is the largest effect on the multiwavelength sample.
4. **D2 / D3 reporting fixes, plus the B3 and C2 assertions.** Small.
5. **C3 group-aware splitting.** Needed before any model is trained.

None of these changes is authorised by this review alone, and no pipeline output has been modified.

---

## 10. Addendum (later on 22 Oct): findings from reading the code and recounting the outputs

Sections 1–9 above were written from the policy document and the run reports. I then read the scripts that produced the G3 outputs and had the G3 Parquet files recounted, read-only. This addendum adds what that turned up and corrects two points.

Full rule-by-rule detail: `Reviews/2026-10-22_claude_matching_code_walkthrough.md`. The resulting decision: §8 of `Policies/positional_crossmatch_policies.md`, which has an identical copy at `Reviews/2026-10-22_claude_positional_crossmatch_policies.md`.

### 10.1 Corrections to this report

- **Two-survey groups.** §6 E1, step 4, originally suggested "allowing" two-survey groups. The code already keeps them (`crossmatch_surveys_g3.py:910–920`). Only groups spanning all three surveys need all three pairs. That line is corrected above.
- **Number of three-survey groups.** §6 estimated "at most ~495". The actual count is **451**.

### 10.2 E1 confirmed in the code and measured (Major)

The rule is at `crossmatch_surveys_g3.py:908–918`. Recounted from the outputs:

| Output | Count |
|---|---:|
| Kept groups: GLIMPSE+UKIDSS / GLIMPSE+AllWISE / UKIDSS+AllWISE / all three | 229,636 / 2,833 / 14 / **451** |
| Held-back three-survey groups | **17,479** |
| … GLIMPSE–UKIDSS and GLIMPSE–WISE accepted, UKIDSS–WISE not | 17,449 |
| GLIMPSE sources with an accepted WISE partner that are held back | 17,457 of 20,741 (**84%**) |
| Accepted pairs kept out of the merged table | 34,958 |

### 10.3 New finding: held-back stars appear in neither the merged table nor the unmatched table (Major)

The unmatched list leaves out every star that sits in *any* group, including held-back ones (`crossmatch_surveys_g3.py:935`). So 17,479 detections from each survey appear only in `unresolved_three_survey_groups.parquet`.

Nothing is lost from the books: per-survey totals add up exactly. But any later step that reads only the merged and unmatched tables will silently miss them, and they are the stars with the most complete infrared data.

**Fix:** give every detection exactly one final status (F2). This is part of the decision record.

### 10.4 New evidence for E2: the two blend tests contradict each other (Major)

In all 17,449 held-back groups, the GLIMPSE–WISE pair passed the blend test: GLIMPSE found only one star within 5″ of the WISE source. The UKIDSS–WISE pair failed the same test because UKIDSS found extra stars in that circle.

Those extra stars are too faint for GLIMPSE to detect at 3.6 μm, so they can't be adding much light to WISE, whose W1 band is at 3.4 μm. The UKIDSS test is overruling the survey whose wavelengths actually match WISE's.

### 10.5 Why the brightness test must use GLIMPSE, not UKIDSS (refines E2)

A brightness threshold applied to the UKIDSS neighbours would measure light at 2 μm, the wrong wavelength. Young stars wrapped in dust are faint at 2 μm but bright at 3–5 μm. A test based on UKIDSS brightness would therefore reject exactly the objects we're looking for.

GLIMPSE 3.6/4.5 μm match WISE W1/W2 at 3.4/4.6 μm, so the light share must be computed there. UKIDSS still has a role: it helps identify which star we're looking at, through the GLIMPSE–UKIDSS match and the UKIDSS–WISE position check. It doesn't measure how much each star contributes.

### 10.6 New minor findings: selection choices made before any matching

| Finding | Where | Verdict | Severity |
|---|---|---|---|
| GLIMPSE came from the "highly reliable" **Catalog** (`glimpse_s07`), not the more complete **Archive** | `glimpse_higal_bulk.tbl` header | Fine for matching. For **counting neighbours** in the blend test, the Archive is better, so a moderately bright neighbour isn't missed. Document the choice either way | Minor |
| The UKIDSS download keeps only one measurement per star where survey frames overlap: `(priOrSec<=0 OR priOrSec=frameSetID)` | UKIDSS README | Agree. Standard. Document it | Minor (documentation only) |
| **31 clumps returned zero UKIDSS sources, all in download batch 15** | UKIDSS README, `full_validation_report.json` | Could be a real gap in coverage or a quiet download failure. Check before relying on UKIDSS counts for those clumps | Minor |
| Outside-ellipse competitors also count in the one-candidate-per-side test, not only in blend counts and nearest-neighbour ranks | `crossmatch_surveys_g3.py:852–863` | Agree. Same reasoning as E3 | — |
| The parent-stage d2 is the second-nearest PMW source anywhere in the catalog, not just within 5″ | `diagnose_unmatched_positions.py:636–650` | Agree | — |

### 10.7 Status of E1, E2 and F2 after discussion

**Decided, not yet implemented**, as decision record DR-2026-10-22-01 (policy record §8):

- **Grouping.** Accept a three-survey group when GLIMPSE–UKIDSS and GLIMPSE–WISE both pass. UKIDSS–WISE becomes a position check of about 2″, and groups that fail it get `chain_inconsistent`.
- **WISE blend test.** Our star's share of the GLIMPSE 3.6 and 4.5 μm flux within 5″, using the lower of the two bands:
  - **80% or more:** clean.
  - **50–80%:** accept with the `mild_blend` warning.
  - **Under 50%:** reject.
- **Extra checks.**
  - `wise_excess` flag: WISE much brighter than all the GLIMPSE stars in the circle combined.
  - `long_wavelength_blend_risk` flag: for W3/W4.
- **Statuses.** Every detection gets exactly one final status.
- **Implementation.** A new versioned run, with G3 left unchanged.

The other issues in this report (A3, A4, B3, C2, C3, D2, D3) are unchanged and remain **OPEN**. They are listed with proposed actions in §9 of the policy record.
