# Review of GPT6Astra's YSO classification v1 (Claude), 25 October 2026

**What was reviewed**
- `Policies/yso_classification_policy_v1.md` (Astra's master policy)
- `Runs/2026-10-25_yso_classification_v1/scripts/yso_classifier.py`
- `scripts/validate_representative_sources.py`
- the tests, README and `outputs/VALIDATION.md`

**Compared against** my independent policy, `Reviews/2026-10-25_claude_yso_class_independent_policy.md`. I wrote it before opening Astra's files.

**Evidence.** A Sonnet subagent ran Astra's unit tests (**19/19 pass**, Python 3.9.18) and seven behaviour probes on hand-checked synthetic records. Nothing in the run folder was modified. The probe script and output are in the session scratchpad (`.../scratchpad/probe/probe.py`, `probe_output.txt`). Probe IDs (A–G) are cited below.

---

## 1. Where we agree (no action needed)

- **G09 Phase 1:** all seven rules, their order and strict/inclusive signs match my transcription line by line (`yso_classifier.py:63–112`).
- **KL14:** the final §3.2 quality cuts, eqs 5–37, and their order, including TD not overwriting earlier I/II labels and the AGN→protostar W4 recovery.
- **No W4 substitute for MIPS 24 µm** in the primary policy.
- **No upper-limit or sensitivity-limit substitution** into colour cuts.
- **Unusable band = missing** for branch routing (with Astra's one edge case, D9).
- **Native per-survey classification**, and **no merging of photometry inside ambiguous groups**.
- **Repeated clump memberships** are one detection with many links.
- **The G09 C ratio**, E([3.6]−[4.5])/E(H−K) = 0.18356. We both found the inverse printed in the extracted equation and reached the same algebraic value.
- **G09 Phase 3 order** (Astra implements it for real MIPS data; I only use it as a variant).
- **Labels are photometric candidates**, not physical membership or spectroscopic types.

## 2. Where Astra was right and I have changed my policy

1. **Absolute [3.6] extinction for the Phase 2 brightness cut.** Astra correctly says colour-excess ratios alone do not fix A₃.₆. My formula needed A_H/A_K, which I had not specified. **Change:** my policy now requires one named extinction law (A_H/A_K and A₃.₆/A_K), recorded in the run config, with a law-swap sensitivity check. The law enters *only* the [3.6]₀ < 14.5 / 15 cuts.
2. **UKIDSS in the 2MASS slots.** I had made UKIDSS the primary NIR when an accepted G–U match exists. That makes Phase 2 depend on the G–U match, which is still experimental, and breaks my own §1 principle (labels should be almost independent of the matching cell). **Change:** 2MASS band-merged photometry is primary. UKIDSS (Hodgkin 2009 transform) becomes required variant V-ukidss, because it adds red, K-faint embedded sources that 2MASS misses.
3. **Naming.** "Photosphere" overstates what a no-excess result shows (diskless YSOs exist). **Change:** I adopt Astra's "eligible, non-excess", while still treating it as a decisive branch outcome (see D2).

## 3. Disagreements, ranked by effect on the clump-class target

### D1. G09 Phase 2 is effectively switched off (high impact)
**Astra:** P2 runs only on externally precomputed, provenance-tagged dereddened colours (`g09_phase2` payload). No such payload exists, and no code produces one. The real-catalog adapter passes no 2MASS and no P2 input for GLIMPSE (§3 of the probe report; `validate_representative_sources.py:44–47`).

**Why it matters:** only **20.3%** of G3 GLIMPSE detections have both 5.8 and 8.0 µm. Astra's own 8,000-row sample has 6,940/8,000 rows P1-ineligible. As shipped, ~80% of IRAC sources can never get a G09 class. Most of the classifiable population would then come from WISE alone, which is the less reliable instrument in the plane.

**My position:** the reason for deferring is now resolved:
- the C ratio is settled algebraically, as both of us agree;
- the only open input is the absolute-extinction law for [3.6]₀ (my §2 item 1).

Implement raw P2 dereddening with:
- one named law;
- E(H−K) clipped at ≥ 0;
- the dwarf floors as in my policy §2.2;
- unit tests that recover a locus star reddened by E(H−K) = 0, 1 and 3.

Keep the precomputed-input path as an override.

### D2. "No winner" reconciliation is in practice a WISE-wins rule (high impact)
**Astra:** conflicting branch labels are withheld, and no survey has priority. But an *eligible* P1 result with no excess is `label=None`, and `None` labels are dropped before the conflict test (`classify`, line 261).

**Probe B:**
- input: four-band IRAC, all colours ≈ 0 (eligible, no rule fires), plus WISE colours that meet KL14 Class I;
- result: `final_label = "Class I"`, with no disagreement flag.

So in exactly the case I consider most suspect, the WISE label goes through unchallenged. In that case a 6″ W3 measurement on bright nebulosity contradicts a 2″ IRAC four-band SED that shows no excess. KL14 §2.3 shows most W3 detections in high-background fields are spurious.

**My position:**
- At minimum, an eligible-non-excess P1 result must count as a vote, so that this case becomes `classification_conflict_yso_vs_non`, not a YSO.
- Preferably, adopt my precedence P1 > P2 > W3/w4 > HW, with every conflict flagged.
- Run both as a declared variant, because the I/II mix in crowded clumps depends on it.

### D3. AGB/CBe veto never touches IRAC-selected YSOs (medium impact)
**Astra:** eqs 34–37 run only on KL14's own YSO labels.

**Probes:**
- **C1/C2:** G09 Class II plus an accepted WISE counterpart with w1 = 7, w1−w2 = 0. That passes eq 34 (bright, AGB-like), but KL14 gives no YSO label, so the veto is not applied and the result is `Class II`.
- **C3:** when KL14 also calls it Class I, the veto produces `AGB_CBe`, and the final result is `classification_conflict_yso_vs_contaminant`.

So the AGB test applies to WISE-classified YSOs only.

**Why it matters:** Maruccia lists AGB/CBe as an output category, and GLIMPSE red-source samples in the inner plane are known to contain AGB stars. G09 has no AGB filter because its fields are within 1 kpc.

**My position:** apply eqs 34–37 to any YSO candidate with an *accepted* WISE counterpart that passes w1/w2 quality. Variant V-agb restricts it to KL14-branch YSOs (Astra's behaviour).

### D4. Reconcile quarantines legitimate data (medium impact, implementation)
- **Probe E:** a native GLIMPSE record and an accepted G+W group that contains the same GLIMPSE ID are *both* quarantined (`shared_source_identity_quarantined`). Order makes no difference, and the accepted group is lost.
- **Probe D:** two rows for one detection in two clumps are deduplicated only if every non-`clump_*`/`association_*` key is identical. The GLIMPSE table's own per-association columns (`dist_x`, `pang_x`, `separation_arcsec`, at top level or nested in `glimpse`) turn every multi-clump source into `photometry_conflict_quarantined`.

**Why it matters:** with a naive adapter from the G3 parquet files, sources in overlapping ellipses (the crowded clumps) and every accepted multi-survey source could vanish into the sidecar. This would happen without notice and would bias the sample toward isolated clumps. The pipeline already has that bias from matching (memory F-review: 83% vs 55% acceptance).

**Fix:**
- State the input contract as **one record per terminal ledger entry** (positional policy v2 §8.2): a detection that belongs to an accepted group appears *only* in that group.
- Strip per-association fields through an explicit allow-list of intrinsic photometry and flag keys. This is what positional policy v2 §8.2 already prescribes ("exclude query/clump fields such as `clump_id_01`, `cntr_01`, `dist_x`, `pang_x`").
- Add tests for D and E.

### D5. No clump aggregation or counting rules (high impact on the deliverable)
Astra stops at per-source labels. Neither the policy nor the code defines:
- the clump class (mean with I = 1 and II = 2);
- the value of I*, II*/TD, recovered protostars and HW I/II in that mean (Astra keeps subtypes "reversible" but never maps them);
- zero-YSO clumps;
- the ≤ 1.5 / > 1.5 binary split and the exact-1.5 edge;
- the δ_YSO denominator;
- **how a held or ambiguous G+W group is counted.** Native labels for both members are computed, so counting per native detection double-counts the classic WISE-over-IRAC blend.

These are the outputs Maruccia's target depends on. My policy §5 R3–R5 and §6 give one complete proposal: the GLIMPSE member represents a held group, a null class for zero-YSO clumps, and δ_YSO over classified sources. Whatever is chosen, it needs to be frozen before any full-catalog run, and **δ_YSO must not be used as a predictor** (it is computed from the target).

### D6. Under-specification ledger misses two Maruccia-specific items (medium)
1. **The 1 A_V/kpc × clump-distance extinction correction.** Maruccia §3.4 states it, and the sentence can be read as applying *before* the colour diagnostics. Astra's U05 discusses dereddening laws in general but not this statement. It needs its own entry and a required variant V-dered: deredden P1/W3/HW inputs, but not P2 (which dereddens itself) and not the extragalactic magnitude cuts.
2. **Bias from not running Phase 3.** The project has no MIPS data, so G3-CHECK never runs. Every P1 Class I is therefore unchecked for being a heavily reddened Class II, and this pushes clump classes toward 1. Astra's U06 records "no W4 substitution" but not the direction of the bias. I recommend variant V-24 (w4 under KL14 w4 quality as a stand-in for [24]), reported as a sensitivity result, never as the primary.

### D7. "native_only" with both GLIMPSE and WISE blocks always withholds (low; contract)
**Probe C4:** any `native_only` record carrying both blocks gets `merged_label_withheld_identity`. That is right if such records shouldn't exist, but the contract should forbid them outright instead of producing a silent non-result.

### D8. Recovered-protostar subtype is lost (low; contradicts Astra's own §5)
**Probe F:** the KL14 AGN→W4 recovery returns plain `"Class I"`. The provenance survives only in trace text. `"Class I recovered"` is in the YSO set at line 262 but is never produced (dead code). HW-branch I/II are likewise unmarked, apart from an `identity_sensitive` flag. Emit subtype labels (or a `route` field) so the aggregation mapping in D5 can be applied and reversed, as Astra's policy says it should be.

### D9. Edge case: four IRAC bands present but [3.6] or [4.5] poor (low)
**Probe G:** [3.6] σ = 0.25 with 5.8 and 8.0 good gives P1 ineligible and P2 `not_phase2_missing_bands`, so no G09 route exists. The message is misleading, and the outcome is right in substance (P2 also needs [3.6]/[4.5]). Rename the status and count it in the funnel. W3/HW can still classify such a source.

### D10. Smoke sample is not the analysis population (low)
The real-source sample reads the raw 65″ cone tables (`*_higal_bulk.tbl`), not the G3 ellipse-filtered parquet files, and never runs GLIMPSE P2. That's fine as plumbing, but the next validation should use `Runs/2026-10-20_g3_v1/ellipse_full/*.parquet` and the four-way cell ledgers, and report the full branch funnel.

### Minor
- **Saturation:** WISE `w?sat` and UKIDSS saturation flags are unchecked. Astra defers this as a versioned sensitivity policy; I add "saturated = unusable" in primary. This is low impact either way.
- **G3-TD vs AFGL 490 I\*:** Astra's discrepancy note is honest and well handled; no disagreement.

## 4. Recommended order of fixes before any full-catalog run
1. D4: input contract and allow-list stripping, with tests D and E.
2. D1: raw P2 dereddening with a named law, and wire GLIMPSE's band-merged 2MASS into the adapter.
3. D2: count eligible-non-excess as a vote, and decide between precedence and conflict-withholding.
4. D5: freeze the aggregation, subtype mapping and held-group counting.
5. D3 and D8.
6. Then run the variants: V-dered, V-24, V-agb, V-ukidss, the reconciliation variant, and matching cells A–D. For each, report label-flip rates of the binary clump target.
