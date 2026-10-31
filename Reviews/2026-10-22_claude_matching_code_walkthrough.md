# What the matching code actually does: every positional rule, from the source

Written 22 October 2026. Read directly from the scripts that produced the current G3 products, plus the download headers and READMEs. Output counts come from a read-only recount of the G3 Parquet files (script: scratchpad `accounting_check.py`). No code or data was changed.

Paths are relative to the project root:

- **P** = `Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 unmatched nearest-neighbor diagnostics/diagnose_unmatched_positions.py`
- **B** = `Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/build_parent_clump_table.py`
- **F** = `Runs/2026-10-20_g3_v1/scripts/filter_catalogs_g3.py`
- **X** = `Runs/2026-10-20_g3_v1/scripts/crossmatch_surveys_g3.py`

The pipeline has five stages. Every rule that decides whether something is kept or rejected is listed below. ★ marks rules that are easy to miss, because they are not one of the headline radii.

---

## Stage 1: Which Elia clumps get a Molinari 350 μm ellipse (P, then B)

**1a. Footprint.** Only Elia rows with 10° ≤ l ≤ 60° and |b| ≤ 1° are used (P:60–62, 559). That leaves 22,824 rows.

**1b. Exact name match first.** Elia's `designation_350` is compared, as a text string, with Molinari's `Name` (P:569–585). If exactly one PMW row has that name, it is an exact match. That gives 677 rows. Each of those PMW rows is then "claimed" and cannot be handed to anyone else.

**1c. Where to search from.** P:249–320 checks three options in order. First, explicit 350 μm coordinate columns, but Elia has none. Second, the l, b encoded in `designation_350`, such as `HIGALPM012.9838+0.3495`. Third, the Elia RA/Dec. In practice all 22,824 rows used the second option.

**1d. Nearest and second-nearest PMW source.** For every footprint row, the code finds the closest (d1) and second-closest (d2) PMW source in the **whole** 161,946-row PMW catalog (P:636–650). d2 is the next PMW source wherever it is, not just within 5″.

**1e. ★ Reverse nearest neighbour.** For every PMW source, the code also finds its closest Elia footprint position, exact-match rows included (P:655–666). "Mutual nearest" means the Elia row picks the PMW source *and* that PMW source picks the Elia row back.

**1f. The gates (P:1005–1046).** An unmatched row is accepted only if **all** of these hold:

| Gate | What it means |
|---|---|
| d1 ≤ 5″ | The nearest Molinari source is within 5″ |
| d2 > 5″ | No second Molinari source is within 5″ |
| d2/d1 ≥ 2 ★ | The runner-up is at least twice as far away |
| d2 − d1 ≥ 5″ ★ | The runner-up is at least 5″ further away |
| mutual nearest ★ | Step 1e agrees |
| PMW row not claimed by an exact match ★ | No stealing from step 1b |
| ★ No other unmatched Elia row shares this nearest PMW row, **at any distance** | Even if the other Elia row is 30″ away, both are rejected |
| d1 ≤ max(FWHMA, FWHMB)/2 | A size sanity check. Every row passes it at 5″, so it never actually removes anything |

Rows with d1 > 20″ are labelled `distant`. Everything else that fails a gate is `ambiguous_or_unconfirmed`. The result: 16,919 accepted, 5,125 ambiguous, 103 distant.

**1g. Assembly (B:313–441).** The builder joins the 677 exact rows and the 16,919 positional rows. It raises an error if any Elia ID or PMW row appears twice, or if a positional row reuses an exact-match PMW row. **The clump centre used from here on is the PMW centre (`pmw_ra`/`pmw_dec`), not Elia's.** FWHMA, FWHMB and PA are copied unchanged from the FITS file.

---

## Stage 2: Downloading infrared sources (download headers and READMEs)

**2a. A 65″ cone around every PMW centre**, for all three surveys. The largest clump half-axis is 59.3″, so every ellipse fits inside its cone.

**2b. ★ GLIMPSE used the "highly reliable" *Catalog*** (`glimpse_s07`), not the GLIMPSE *Archive*. The Catalog has stricter detection requirements, so it is more reliable but less complete. That is a quiet completeness choice made before any matching happens.

**2c. AllWISE Source Catalog** (`allwise_p3as_psd`). No extra filter was applied.

**2d. ★ UKIDSS GPS DR8 was downloaded through WSA CrossID with `(priOrSec<=0 OR priOrSec=frameSetID)`.** Where survey frames overlap, the same star can be measured more than once. This filter keeps only the primary measurement. It is standard and sensible, but it is a selection rule.

**2e. ★ 31 clumps returned zero UKIDSS sources**, all in download batch 15 (UKIDSS README). The README lists them but doesn't say why. It could be a real gap in survey coverage or a quiet download failure. Worth checking.

---

## Stage 3: Is a source inside the clump's ellipse? (F)

**3a. Geometry validation (F:68–97).** Clumps with non-numeric, non-finite or non-positive FWHM values, or a centre outside the valid range, are flagged. None were flagged.

**3b. The ellipse test (F:195–213).**
- The offsets of each source from the PMW centre are computed in **Galactic** coordinates.
- They are rotated by PA using the G3 convention (axis A measured from Galactic west toward north).
- The code then computes q = (x_A / (FWHMA/2))² + (y_B / (FWHMB/2))². The source is kept if q ≤ 1.
- Values within 5 × 10⁻¹⁰ of 1 are set to exactly 1, which only fixes rounding.

**3c. Every row gets one status:** `inside_ellipse`, `outside_ellipse`, `missing_source_id`, `invalid_clump_geometry`, `invalid_source_coordinates` or `unmatched_clump_id`. Only `inside_ellipse` rows continue. The counts must add up exactly, or the script stops (F:414).

---

## Stage 4: Pairwise infrared matching (X)

**4a. One row per star (X:132–148).** A star inside two ellipses appears twice. The code keeps the first copy for matching and stores how many clumps it belongs to. All source–clump links are saved separately.

**4b. ★ Outside-ellipse competitors (X:217–263).**
- The code goes back to the full 65″ downloads and pulls out any detection that lies **outside** every ellipse but within 5″ of a kept source from another survey.
- These detections are never accepted themselves.
- They count as competitors in 4c–4e, so a star near an ellipse edge can lose its match because of a neighbour just outside the edge.

**4c. Candidate pairs (X:291–356).** For each survey pair, the code lists every pair of sources within 5″, the largest radius it tests, outside-ellipse competitors included. For each source it records:
- how many candidates it has,
- the rank of each candidate by distance,
- whether each pair is **mutual nearest**: the two sources are each other's closest candidate within 5″.

**4d. ★ The WISE blend flag (X:652–665).** This only applies to pairs that include AllWISE.
- For each WISE source, count the distinct sources from the sharper survey (GLIMPSE, or UKIDSS) within **5″**, outside-ellipse ones included.
- If there are **2 or more**, every pair involving that WISE source is flagged `possible_blend`. The count includes the WISE source's own partner, so "2 or more" means one partner plus at least one other star.
- This uses 5″ no matter what the pair's acceptance radius is.
- GLIMPSE–UKIDSS has no blend flag.

**4e. Acceptance (X:852–869).** A pair is **accepted** only if **all** of these hold:

| Condition | G–U | G–A | U–A |
|---|---|---|---|
| Separation ≤ radius | 1.0″ | 2.0″ | 1.2″ |
| Mutual nearest (from 4c, over the full 5″ pool, outside-ellipse competitors included) | ✓ | ✓ | ✓ |
| ★ Each side has exactly one candidate **within the radius**, outside-ellipse ones included | ✓ | ✓ | ✓ |
| Not `possible_blend` (4d) | not applied | ✓ | ✓ |
| Neither source is an outside-ellipse competitor | ✓ | ✓ | ✓ |

Everything else within the radius goes into `ambiguous_and_blended_candidates` as `ambiguous_or_possible_blend`. Outside-ellipse pairs beyond the radius are saved as `candidate_only_outside_ellipse_neighbor` (X:871–877).

Accepted pair counts: **G–U 247,558, G–A 20,741, U–A 495.**

---

## Stage 5: Joining pairs into multiwavelength sources (X:893–920)

**5a.** Accepted pairs are treated as links between stars. Stars connected by links form a group.

**5b. ★ The three-survey rule (X:908–918).** For each group:
- **One survey from each of two surveys** (G+U, G+A or U+A): kept, as `provisional_unambiguous`.
- **One source from each of all three surveys:** kept *only if all three pairs (G–U, G–A, U–A) are accepted*. Otherwise the **whole group** is held back as `missing_pairwise_support`.
- **Two sources from the same survey:** held back as `unresolved_conflict`. This happened zero times.

The code comment at X:892 states this directly: groups that span three surveys but don't form a complete triangle "are held".

**5c. Unmatched statuses (X:934–957).** Any star not in *any* group, accepted or held back, is labelled `ambiguous_candidate_only` (it appears in some ambiguous pair) or `no_accepted_counterpart_in_covered_downloaded_search`. A star is `coverage_limited` instead if it lies more than 60″ (65 − 5) from every clump centre. That happened zero times.

### What the three-survey rule did, recounted from the outputs

| Output | Count |
|---|---:|
| Kept groups: G+U | 229,636 |
| Kept groups: G+A | 2,833 |
| Kept groups: U+A | 14 |
| Kept groups: G+U+A | **451** |
| Held-back three-survey groups | **17,479** |
|   with G–U + G–A accepted but no U–A | 17,449 |
|   with G–U + U–A accepted but no G–A | 22 |
|   with G–A + U–A accepted but no G–U | 8 |

**★ Where the held-back stars end up.** Stars in held-back groups appear in *neither* the multiwavelength table *nor* the unmatched table. They exist only in `unresolved_three_survey_groups.parquet`. Every star is accounted for (the per-survey totals add up exactly), but 17,479 GLIMPSE, 17,479 AllWISE and 17,479 UKIDSS detections are left in that holding table. Their accepted pairs, 34,958 of them, are still listed in `provisionally_accepted_associations.parquet`, but they are never merged into photometry.

**Why this matters.** 20,741 GLIMPSE sources have an accepted WISE partner. **17,457 of them (84%) are held back** by this rule. Nearly every one also has an accepted UKIDSS partner, so the chain is G–U ✓ and G–A ✓, but U–A failed. That U–A pair failed because 99% of U–A candidates carry the 5″ blend flag. So:

- Only **3,284** GLIMPSE+WISE sources reach the multiwavelength table (451 triples plus 2,833 G+A pairs).
- A star *with* a UKIDSS detection is much more likely to be held back than one without. The rule therefore keeps fewer WISE-detected stars precisely where the data is richest.

---

## Rules that are easy to miss (★ summary)

1. Mutual nearest at the parent stage is checked against all Elia positions, exact matches included (1e).
2. The any-distance shared-PMW veto at the parent stage (1f).
3. The d2/d1 ≥ 2 and d2 − d1 ≥ 5″ gates at the parent stage (1f).
4. Clump centre = PMW centre, not the Elia position (1g).
5. GLIMPSE *Catalog*, not Archive (2b).
6. UKIDSS keeps only the primary measurement (`priOrSec`) (2d).
7. 31 clumps with no UKIDSS sources at all, all in one batch (2e).
8. Outside-ellipse detections compete for nearest-neighbour status, the one-candidate test and blend counts (4b–4e).
9. The one-candidate test counts competitors **within the pair radius** on both sides (4e).
10. The WISE blend flag uses a fixed 5″ circle and counts neighbours without regard to brightness. It applies to G–A and U–A only (4d).
11. Three-survey groups need all three pairs accepted, otherwise the whole group is held back. Held-back stars appear in neither the merged nor the unmatched table (5b–5c).
