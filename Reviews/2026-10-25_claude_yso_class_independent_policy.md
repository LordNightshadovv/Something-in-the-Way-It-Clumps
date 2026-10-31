# YSO-Class: independent policy (Claude), 25 October 2026

Status: **independent reference, not the project's official policy.** I wrote it without reading GPT6Astra's YSO policy or code, so the two can be compared. Disagreements go in a separate review next to Astra's policy file.

Sources read: Maruccia et al. 2025 (Astron. Comput. 53, 100985; "M25-AC" below), Gutermuth et al. 2009 Appendix A ("G09"), Koenig & Leisawitz 2014 §§3–4 ("KL14"). Maruccia's detailed workflow paper (Maruccia et al. 2025, "submitted", called M25 in their text) is **not available**. So everything Maruccia "refers to M25" for is under-specified (see §7). Gutermuth et al. 2008b is cited but not in the folder; G09 Appendix A says it supersedes 2008b, so G09 is used as written.

Data facts checked on 25 Oct (G3 ellipse-filtered inputs, `Runs/2026-10-20_g3_v1/ellipse_full/`):
- GLIMPSE rows are all GLIMPSE I **Catalog** (`SSTGLMC`). Only **20.3%** have both 5.8 and 8.0 µm magnitudes. So G09 Phase 1 can reach at most about a fifth of IRAC sources, and Phase 2 carries most of the classification.
- GLIMPSE rows carry band-merged 2MASS J/H/Ks (`mag_j…dks_m`). AllWISE rows carry their 2MASS association (`j_m_2mass…`). So each survey can be classified on its own photometry, without the cross-survey match.
- UKIDSS: 18% of K_1 values are the −9.99e8 null sentinel. 16% are `mergedClass=+1` (extended). 2.8% have `k_1ppErrBits ≥ 256`. UKIDSS GPS starts at l = 15°, so **10° ≤ l < 15° has no UKIDSS at all**.
- AllWISE: 60% have non-null w3/w4 sigmpro. KL14 shows most w3/w4 detections in bright-background fields are spurious, so the w3/w4 quality cuts matter.

---

## 1. Design principle: classify detections first, reconcile sources second

1. Each survey detection is classified **only with the photometry that survey's own catalogue provides**: GLIMPSE + its band-merged 2MASS, and AllWISE + its 2MASS association. UKIDSS only adds JHK (§4.3).
2. Branch outcomes are then reconciled at the level of the cross-matched source (§5), and only after that aggregated to clumps (§6).

Why: the cross-survey grouping is still experimental (positional policy v2, DR-2026-10-22-02, cells A–D). Classifying per survey makes the labels almost independent of which matching cell is chosen. Matching then affects only reconciliation and counting, which is where it belongs. It also stops a held or ambiguous group from silently merging photometry from two different stars.

## 2. Branches and their exact rules

Notation: [3.6]…[8.0] are GLIMPSE Vega magnitudes. w1…w4 are AllWISE `w?mpro`. σ(c) for a colour c is the quadrature sum of the two band uncertainties. All inequalities are copied from the papers; I corrected garbled fractions in the PDF text extraction against the original layout (e.g. "1.051.2" = 1.05/1.2).

### 2.1 G09 Phase 1: IRAC four-band (branch `P1`)
**Eligibility:** all four IRAC magnitudes non-null **and** each σ < 0.2 mag.

The rules run in this order. The first rule a source meets is its terminal label, except that the AGN flag is also terminal in the primary policy because no 24 µm rescue exists (§3).

1. **PAH galaxy (SFG)** if **all** of: [4.5]−[5.8] < (1.05/1.2)·([5.8]−[8.0] − 1); [4.5]−[5.8] < 1.05; [5.8]−[8.0] > 1; [4.5] > 11.5.
   **or all** of: [3.6]−[5.8] < (1.5/2)·([4.5]−[8.0] − 1); [3.6]−[5.8] < 1.5; [4.5]−[8.0] > 1; [4.5] > 11.5.
2. **AGN** if **all** of: [4.5]−[8.0] > 0.5; [4.5] > 13.5 + ([4.5]−[8.0] − 2.3)/0.4; [4.5] > 13.5.
   **and any** of: [4.5] > 14 + ([4.5]−[8.0] − 0.5); [4.5] > 14.5 − ([4.5]−[8.0] − 1.2)/0.3; [4.5] > 14.5.
3. **Shock knot** if **all** of: [3.6]−[4.5] > (1.2/0.55)·([4.5]−[5.8] − 0.3) + 0.8; [4.5]−[5.8] ≤ 0.85; [3.6]−[4.5] > 1.05.
4. **PAH-contaminated aperture**, with σ4 = σ([4.5]−[5.8]) and σ5 = σ([3.6]−[4.5]), if **all** of: [3.6]−[4.5] − σ5 ≤ 1.4·([4.5]−[5.8] + σ4 − 0.7) + 0.15; [3.6]−[4.5] − σ5 ≤ 1.65.
5. **Class I** if [4.5]−[5.8] > 0.7 **and** [3.6]−[4.5] > 0.7. No σ terms.
6. **Class II** if **all** of, where each σ is the uncertainty of the colour it modifies:
   [4.5]−[8.0] − σ > 0.5; [3.6]−[5.8] − σ > 0.35; [3.6]−[5.8] + σ ≤ (0.14/0.04)·(([4.5]−[8.0] − σ) − 0.5) + 0.5; [3.6]−[4.5] − σ > 0.15.
7. Otherwise **eligible, non-excess** (field star, Class III or diskless YSO; not counted as a YSO). It remains a decisive P1 outcome for reconciliation. Renamed from "photosphere" on 25 Oct, following Astra.

### 2.2 G09 Phase 2: J H Ks [3.6] [4.5] (branch `P2`)
**Eligibility:** the detection is not `P1`-eligible; [3.6] and [4.5] are non-null with σ < 0.2 (σ < 0.2 is my choice; G09 does not state an IRAC σ for Phase 2); H and Ks have σ < 0.1. J is used if σ < 0.1.

**Dereddening** (Flaherty 2007 ratios: E(J−H)/E(H−K) = 1.73, E(H−K)/E(K−[3.6]) = 1.49, E(H−K)/E(K−[4.5]) = 1.17).
- **With J:** intrinsic locus [J−H]₀ = 0.58·[H−K]₀ + 0.52 for [H−K]₀ > 0.14, else [J−H]₀ = 0.6. This solves to [H−K]₀ = (1.73·[H−K]ₘ − [J−H]ₘ + 0.52)/1.15. If the result is ≤ 0.14, use [H−K]₀ = [H−K]ₘ − ([J−H]ₘ − 0.6)/1.73.
- **Without J:** [H−K]₀ = 1.33·[[3.6]−[4.5]]₀ + 0.133 for [[3.6]−[4.5]]₀ > 0.06, else 0.2. With C = E([3.6]−[4.5])/E(H−K) = 1/1.17 − 1/1.49 = **0.1836**, this gives [H−K]₀ = (1.33·(C·[H−K]ₘ − [[3.6]−[4.5]]ₘ) − 0.133)/(1.33·C − 1), floored at 0.2.
  I checked the C value numerically: a star on the locus reddened by E(H−K) = 1 is recovered exactly. The `{…}⁻¹` expression for C as extracted from the PDF gives the inverse ratio (≈ 5.45). Use 0.1836 and check the printed journal page once.
- E(H−K) = [H−K]ₘ − [H−K]₀ is **clipped at ≥ 0** (my choice; G09 is silent). Then [K−[3.6]]₀ = [K−[3.6]]ₘ − 0.671·E(H−K), [[3.6]−[4.5]]₀ = [[3.6]−[4.5]]ₘ − 0.1836·E(H−K), and [3.6]₀ = [3.6]ₘ − A₃.₆, with A_K = E(H−K)/(A_H/A_K − 1) and A₃.₆ = (A₃.₆/A_K)·A_K. The colour-excess ratios do **not** fix these absolute ratios (point raised by Astra). One named law must be chosen and recorded in the run config, with a law-swap sensitivity check. [3.6]₀ is used only for the brightness limits.

**Rules**, with σ1 = σ([3.6]−[4.5])ₘ and σ2 = σ(K−[3.6])ₘ:
- **YSO** if all of: [[3.6]−[4.5]]₀ − σ1 > 0.101; [K−[3.6]]₀ − σ2 > 0; [K−[3.6]]₀ − σ2 > −2.85714·([[3.6]−[4.5]]₀ − σ1 − 0.101) + 0.5.
- Among YSOs, **Class I** if [K−[3.6]]₀ − σ2 > −2.85714·([[3.6]−[4.5]]₀ − σ1 − 0.401) + 1.7. Otherwise **Class II**.
- Brightness limits: Class II needs [3.6]₀ < 14.5 and Class I needs [3.6]₀ < 15. A YSO that fails its limit becomes **faint-excess / possible extragalactic**. This is a contaminant bucket: not a YSO, and counted in the δ_YSO denominator.
- Otherwise **photosphere**.

### 2.3 KL14 WISE three-band (branch `W3`)
**Photometric requirements** (KL14 §3.2):
- w1: non-null w1sigmpro and w1rchi2 < (w1snr − 3)/7.
- w2: non-null w2sigmpro.
- w3: w3snr ≥ 5 and [w3rchi2 < (w3snr − 8)/8 **or** 0.45 < w3rchi2 < 1.15].
- w4: non-null w4sigmpro and w4rchi2 < (2·w4snr − 20)/10.

The w1 and w2 requirements gate **every** KL14 branch. No nb/na, cc_flags, ph_qual or |w?mag−w?mpro| cuts are added: KL14 tested these and rejected them as poor discriminators. Saturated bands (`w?sat` > 0.05) are treated as unusable (my addition).

**Eligibility:** passes w1, w2 and w3. Rules, in order:
1. **SFG** if all of: w2−w3 > 2.3; w1−w2 < 1.0; w1−w2 < 0.46·(w2−w3) − 0.78; w1 > 13.0.
2. **AGN** if [w1 > 1.8·(w1−w3) + 4.1 **and** w1 > 13.0] **or** w1 > (w1−w3) + 11.0.
3. **Class I** if all of: w2−w3 > 2.0; w1−w2 > −0.42·(w2−w3) + 2.2; w1−w2 > 0.46·(w2−w3) − 0.9; w2−w3 < 4.5.
4. **Class II** if all of: w1−w2 > 0.25; w1−w2 < 0.9·(w2−w3) − 0.25; w1−w2 > −1.5·(w2−w3) + 2.1; w1−w2 > 0.46·(w2−w3) − 0.9; w2−w3 < 4.5.
5. Otherwise **unexcessed / no WISE YSO colours**. This is *not* a decisive photosphere call, because w3 is unreliable in the plane (§5).

### 2.4 KL14 H/Ks + WISE (branch `HW`)
**Eligibility:** not otherwise classified; passes w1 and w2; **fails** the w3 requirement; non-null H and Ks errors (NIR source per §4.3).
- **YSO, initially Class II**, if all of: H−Ks > 0.0; H−Ks > −1.76·(w1−w2) + 0.9; H−Ks < (0.55/0.16)·(w1−w2) − 0.85; w1 ≤ 13.0.
- **Class I** if, in addition, H−Ks > −1.76·(w1−w2) + 2.55.
- No dereddening (KL14 §4.2.1 is explicit).

### 2.5 KL14 w4 steps
- **Transition disk (→ Class II)**, from sources not yet classified that pass all four WISE requirements: w3−w4 > 1.5; 0.15 < w1−w2 < 0.8; w1−w2 > 0.46·(w2−w3) − 0.9; w1 ≤ 13.0.
- **Protostar retrieved from AGN (→ Class I)**, from `W3` AGN candidates that pass the w4 requirement: w4 < 5.0; 4.5 < w2−w4 < 8.0; w1−w2 > 1.0; w3−w4 > 2.0.

### 2.6 KL14 AGB / CBe rejection (final veto)
Applies to any YSO candidate that has usable w1/w2. In the primary policy this includes IRAC-branch YSOs that have an *accepted* AllWISE counterpart (§5).
- Reject if w1 < (−10/3)·(w1−w2) + 9 **or** w1 < (6/7)·(w1−w2) + 5.5.
- **Or**, if all four WISE bands pass: w3−w4 < 1.9 **and** w1−w2 < (w3−w4) − 0.45.
- Label: **AGB/CBe**.

## 3. What is *not* run in the primary policy, and why

- **G09 Phase 3 (MIPS 24 µm).** There is no MIPS data, and substituting W4 for [24] is not published. W4 has a 12″ beam and the worst fake rate in the plane. So in the primary policy there is no transition-disk search from IRAC, no deeply-embedded-protostar search, no AGN/shock rescue, and **no reddened-Class-II check on P1 Class I**.
  Consequence: in this high-extinction field, P1 Class I is biased toward heavily reddened Class II. This bias pushes the clump-class target toward 1. **Mandatory sensitivity variant V-24** runs Phase 3 with w4 (passing the KL14 w4 requirement) standing in for [24] and the G09 thresholds unchanged.
- **No per-source dereddening before P1, W3 or HW.** This follows the papers (G09 Phase 1 and KL14 use raw colours; Phase 2 dereddens itself). See §7 U4 for Maruccia's 1 A_V/kpc correction.
- **No sensitivity-limit substitution in classification.** Maruccia's limits (GLIMPSE 15.5/15.0/13.0/13.0; WISE 16.9/16.0/11.5/8.0; UKIDSS 19.8/19.0/18.1) are for the *aggregated flux features*. Feeding an upper limit into a colour cut would invent colours: e.g. a missing [8.0] set to 13.0 would push many faint sources into the PAH-galaxy or Class II regions. Missing bands only change **which branch** a detection is eligible for.

## 4. Quality, missing bands, within-survey duplicates

### 4.1 Missing-band routing
| Usable bands (after quality) | Branch |
|---|---|
| all four IRAC | P1 |
| [3.6], [4.5] and H, Ks (σ < 0.1) | P2 |
| w1, w2, w3 | W3 (plus w4 steps if w4 passes) |
| w1, w2 and H, Ks; w3 fails | HW |
| none of the above | **unclassifiable** |

A band that is present but fails quality is treated as missing. Example: [5.8] with σ ≥ 0.2 sends the source to P2, not to "P1 failed".

### 4.2 GLIMPSE
- Catalog only (as already downloaded). Non-null magnitudes and σ < 0.2 per band.
- No `sqf` or `csf` cuts in the primary policy (G09 used its own photometry). Recorded as a variant (§8).

### 4.3 UKIDSS and the NIR photometry choice
- **Quality:** `priOrSec ∈ {0, framesetID}` (all rows already pass); `mergedClass ∈ {−1, −2}` (star or probable star); `ppErrBits < 256` per band; non-sentinel magnitudes; σ < 0.1 for use in P2. Use K_1; use K_2 only if K_1 is unusable. Convert UKIDSS JHK to the 2MASS system (Hodgkin et al. 2009) before applying any G09/KL14 cut, because those cuts were calibrated on 2MASS.
- **Which NIR goes into P2 and HW (revised 25 Oct, after reviewing Astra):** the survey's own band-merged 2MASS (σ < 0.1) is **primary**, so labels do not depend on the experimental G–U match (§1). Required variant **V-ukidss**: use UKIDSS when an accepted G–U (or W–U) match exists and passes quality. It adds K-faint embedded sources. Record `nir_source ∈ {ukidss, 2mass}`.
  Previous primary was UKIDSS-first; see `Reviews/2026-10-25_claude_review_of_astra_yso_classification_v1.md` §2.

### 4.4 Within-survey duplicates
- One detection that falls in several clump ellipses is an **ordinary repeated association** (0.53% of UKIDSS rows). It is classified once, keyed on the survey identifier.
- Repeated identifiers with conflicting intrinsic photometry or flags are held as `invalid_input`, following positional policy v2 §8.2. The saved audit found none.

## 5. Cross-survey reconciliation (duplicates, conflicts, ambiguous matches)

Input: the detection-level ledger of positional policy v2 §8.2 (`accepted_multi`, `accepted_pair`, `held_unresolved`, `unmatched_under_policy`, `unassessed`, `invalid_input`).

**R1. Accepted groups get one label.** Each branch result is either *decisive* or *weak*:
- Decisive: P1 (any outcome), P2 (any outcome), W3 YSO or contaminant, HW YSO, w4-step YSO.
- Weak: W3 "unexcessed", HW non-YSO.

The final label is the first decisive result in the order **P1 > P2 > W3/w4 > HW**. After that, the §2.6 AGB/CBe veto is applied using the group's AllWISE member.

Reasons for IRAC precedence: IRAC has a 1.7–2″ beam against WISE's 6″ (w1–w3) and 12″ (w4); GLIMPSE is deeper; and KL14 shows WISE w3 is mostly spurious in high-background fields.

**R2. Cross-branch conflicts are recorded, not silently resolved.**
- `conflict_class`: two decisive branches give different YSO classes (I vs II).
- `conflict_yso_vs_non`: one branch says YSO and another decisive branch says contaminant or photosphere.

The R1 winner is still the label. Variant V-conf drops conflicted sources from the clump mean.

**R3. Held, ambiguous or blended groups are never merged.** Each member detection keeps its own survey-internal label. For **counting**:
- If a held group contains a GLIMPSE detection with a usable label, that detection represents the group.
- AllWISE and UKIDSS members of that group are **not counted as additional sources**: a 6″ WISE beam that overlaps an IRAC source is the classic double-count.
- Without a GLIMPSE member, the AllWISE member represents the group and is flagged `blend_suspect`.
- No branch result inside a held group can trigger a cross-survey veto.

**R4. Unmatched single-survey detections** count as independent sources with their own label.
- GLIMPSE-only: normal.
- AllWISE-only YSOs inside GLIMPSE coverage are flagged `wise_only`, because a real compact 3–5 µm source should normally appear in GLIMPSE. They are kept in the primary policy and dropped in variant V-wo.
- UKIDSS-only detections cannot be classified (§4.1). They are `unclassifiable` and kept out of every count except variant V-den.

**R5. Unassessed (coverage-limited) and invalid-input detections** are not classified and not counted. The clump records how many it has, so missing data is never read as "no YSO".

## 6. Clump aggregation

- **Membership.** A reconciled source belongs to every clump whose G3 ellipse contains its reference position. The reference position is the representing detection (R1/R3), with priority UKIDSS > GLIMPSE > AllWISE by astrometric precision when several accepted members exist. If members disagree on `inside_ellipse`, record it as `boundary_disagreement`. Overlapping ellipses therefore share a source (Maruccia gives no exclusivity rule; variant V-excl assigns it to the clump with the smallest normalised elliptical radius).
- **Class values.** Class I = 1 (this includes flat-spectrum, P2 protostars, KL14 HW Class I and AGN-retrieved protostars). Class II = 2 (this includes KL14 transition disks). Photospheres, Class III and all contaminants are excluded from the mean.
- **Clump class** = arithmetic mean over member YSOs. Clumps with zero YSOs get **no class** (not 0, not 2). Maruccia's sample contains only YSO-populated clumps.
- **Binary target** (Maruccia §5): label "0" if mean ≤ 1.5 and "1" if mean > 1.5. A mean of exactly 1.5 goes to "0".
- **δ_YSO** = N_YSO / N_classified. N_classified counts reconciled sources with any terminal label (YSO, contaminant, AGB/CBe, photosphere, faint-excess) and excludes unclassifiable, unassessed and invalid. Maruccia says "all source types and including potential contaminants" but never says whether non-classifiable detections count.
  **Leakage warning:** δ_YSO is computed by YSO-Class, so it must not be a predictor in the clump-only model.
- Also store per clump: N_I, N_II, N_contaminant by type, N_unclassifiable, N_held, N_conflict, N_unassessed and nir_source mix. These let the sensitivity analysis show *why* a clump's class moved.

## 7. Choices Maruccia's paper leaves under-specified

| # | Under-specified point | Where it bites | My primary choice |
|---|---|---|---|
| U1 | Which Gutermuth version (2008b vs 2009) and which phases; how Phase 3 works without MIPS | Class I purity in high-extinction clumps | G09 Phases 1–2 as written; Phase 3 only as variant V-24 |
| U2 | Whether W4 stands in for MIPS 24 µm | Reddened-Class-II check, embedded protostars, AGN rescue | Not in primary; V-24 |
| U3 | **Precedence when GLIMPSE, WISE and UKIDSS rules disagree**; whether one scheme's contaminant call vetoes another's YSO | Every multi-survey source | IRAC > WISE precedence; AGB/CBe veto from WISE; conflicts flagged (R1–R2) |
| U4 | **Whether the 1 A_V/kpc × clump-distance correction is applied before classification** or only to the features. The text ("to reliably apply color–magnitude diagnostics… necessary to correct") can be read as before. | Shifts colours near the cuts (A_V ≈ 10 at 10 kpc gives E(H−K) ≈ 0.6) and double-dereddens in P2. Extragalactic contaminants sit behind the whole disk, so their cuts should never be dereddened | Primary: raw photometry as published. **Mandatory variant V-dered**: deredden by clump distance (RL85 for JHK, Xue 2016 for IRAC/WISE) before P1/W3/HW, but not before P2 (which dereddens itself) and not for the contaminant magnitude cuts |
| U5 | Whether sensitivity-limit substitution feeds the colour cuts | Spurious excess colours | Features only (§3) |
| U6 | NIR source for G09 Phase 2 and KL14 HW (UKIDSS or 2MASS); photometric-system conversion; K_1 vs K_2 | P2 and HW eligibility; saturation; l < 15° | §4.3 |
| U7 | UKIDSS and GLIMPSE quality cuts (ErrBits, mergedClass, sqf, Catalog vs Archive) | Fake/blended NIR inputs | §4.2–4.3 |
| U8 | Cross-match algorithm (C3 parameters, radii, ambiguity handling) | Duplicates and double counting | Inherited from positional policy v2; classification is survey-internal (§1) |
| U9 | How ambiguous or blended cross-survey groups are treated | Double counting in crowded clumps | R3 |
| U10 | Numeric value of I\*, II\*, flat spectrum, transition disk; treatment of Class III | Target mean | §6 |
| U11 | δ_YSO denominator | δ_YSO feature | §6 |
| U12 | Sources inside overlapping ellipses | Shared YSOs | Count in all; V-excl |
| U13 | Whether the KL14 AGB/CBe veto applies to IRAC-classified YSOs | Bright massive YSOs at kpc distances | Yes if an accepted WISE counterpart exists; variant: KL14-branch only |
| U14 | Whether thresholds tuned for < 1 kpc clusters (G09) and the outer Galaxy (KL14) were adjusted for 10° ≤ l ≤ 60°. KL14 itself says a region-specific compromise AGB cut may be needed | Faint distant YSOs land in the "AGN"/faint-excess boxes; luminous ones in the AGB box | Published cuts unchanged; report the counts removed by each magnitude-based cut per distance bin |
| U15 | Sample-size bookkeeping: 6940 clumps / 10,600 YSOs (§3.4) vs 6079 → 6075 objects (§5) | Cannot reproduce the sample definition | Report our own funnel; do not tune to their numbers |
| U16 | Mean of exactly 1.5; zero-YSO clumps | Target edges | ≤ 1.5 → "0"; zero-YSO clumps get no class |
| U17 | Saturation handling (UKIDSS K ≲ 10–11; WISE w?sat) | Bright YSOs | Saturated band = unusable, then 2MASS fallback |
| U18 | Whether Phase 2 uses an IRAC σ cut | P2 eligibility | σ < 0.2 |
| U19 | Phase 2 negative colour excess | Bluer-than-locus sources | Clip E(H−K) at ≥ 0 |

## 8. Sensitivity variants to run once outputs exist
V-24 (W4 as MIPS 24), V-dered (U4), V-conf (drop conflicts), V-wo (drop WISE-only YSOs), V-excl (exclusive clump assignment), V-den (all detections in the δ_YSO denominator), V-agb (AGB veto only on KL14-branch YSOs), V-nir (2MASS only, no UKIDSS), V-sqf (GLIMPSE sqf cuts), plus the matching cells A–D from positional policy v2.

For each variant, report: clump-class distribution; the binary label fraction; the share of clumps whose binary label flips against the primary policy; and the YSO funnel by branch.

## 9. Tests an implementation should pass (to check Astra's code against)
1. One synthetic source per rule, sitting just inside and just outside every boundary (strict vs non-strict inequalities as written above).
2. P2 dereddening: a locus star reddened by E(H−K) = 0, 1 and 3 is recovered and classified as a photosphere.
3. Branch routing for every missing-band pattern in §4.1, including "present but σ ≥ 0.2".
4. A held G+W group is counted once; an accepted G+W group with W3 Class I and P1 Class II gets label II and the `conflict_class` flag.
5. Sensitivity limits never appear in classifier inputs.
6. A zero-YSO clump has a null class; a mean of 1.5 maps to "0".
