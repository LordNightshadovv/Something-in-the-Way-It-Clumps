# YSO classification policy v2 — provisional full-inventory run

Author: Codex. Date: 25 October 2026 (Asia/Singapore). Source chat: 01a16c36-b8b1-7cf2-8733-b6c3d32c9012. Exact model/reasoning: unknown.

**Current execution policy.** Supersedes v1 for the new run `Runs/2026-10-25_yso_classification_v2/`. The user authorized policy updating and pipeline execution after the Claude review; scientific review and validation are scheduled by the user for Week 6. This is authorization to execute provisional choices, not evidence that those choices have been validated. Preserve v1 and all positional outputs.

## 1. Scope and frozen operational choices

Classify the existing ellipse-selected unique inventory: 283,213 GLIMPSE, 45,801 AllWISE and 2,048,652 UKIDSS detections. UKIDSS-only detections receive explicit unclassified status; no undocumented conversion to 2MASS or NIR-only classifier. Reuse A–D identity ledgers without promoting an experimental positional policy. Report all four cells; A is the historical positional reference, not a newly established scientific optimum. All 17,596 parents remain in aggregation tables, including zero-YSO/null-target parents.

Use native survey branches with their own catalogue-associated 2MASS data. GLIMPSE requires a nonempty 2MASS designation and counter; AllWISE requires a key and n_2mass=1. These are catalogue-supplied associations, not a new cross-match or proof of identity. A G–W accepted identity does not authorize borrowing one branch's 2MASS photometry for the other. Group acceptance does not certify unblended W3/W4 flux.

Primary provisional choices: withhold discordant/conflicting branch selections from the unambiguous clump score; exclude held components and unmatched detections having in-radius alternatives from primary counting. Preserve all native labels. Accepted groups count once; accepted members are not separately added as native sources. An unmatched detection with no in-radius candidate can count once. Run named alternatives below. No full-catalogue colour-class results are ground truth or physical membership.

## 2. Photometry and input contract

Use finite measured Vega magnitudes and finite nonnegative errors. Never substitute upper limits, thresholds or sentinels. Adapter masks numeric values <= -99. WISE ph_qual A/B/C are detections; U is an upper limit; other/missing codes are unusable. As an explicit conservative project choice, w?sat>0 makes that band unusable. Missing classification-required metadata cannot pass.

GLIMPSE IRAC SQF must be present. Bits 19/20 (values 262144/524288) mark predicted saturation/saturated wings and make the affected band unusable. Other IRAC SQF bits remain diagnostics, not a blanket SQF=0 cut. Embedded 2MASS SQF must be present; persistence/confusion/electronic-stripe/diffraction-spike bits 3,4,9,20 make that NIR band unusable. Band quality and a positive identity assessment are both required for mixed-band routes. The full upstream tables retain unselected flags. WISE cc_flags remain diagnostic under the KL14 prescription. Saturation cuts are local conservative decisions, not attributed as mandatory KL14 rules.

Canonical objects: one record per accepted entity, otherwise one per native detection. Preserve an exhaustive detection-to-entity ledger and a separate entity-to-clump relation. Known intrinsic photometry/quality fields define duplicate equality; per-clump/query metadata must not affect it. Conflicting intrinsic values quarantine the detection. The new full run consumes the previously audited unique-source tables and checks their uniqueness and coordinate-conflict flags; it does not claim a new raw-table all-column integrity audit. Generic JSONL reconciliation preserves true conflict quarantine and deliberately rejects overlapping native-plus-group representations rather than guessing which is authoritative.

## 3. Raw Phase 2 dereddening

Eligibility: at least one long IRAC band (5.8/8.0) is unusable, usable 3.6/4.5 errors <0.2, and associated 2MASS H/Ks errors <0.1. Use J only if its error <0.1 and its measurement is usable. Otherwise use the no-J locus. Good long bands with poor short bands cannot enter P2.

Let h=H-Ks, j=J-H and x=[3.6]-[4.5]. With J, h0=(j-1.73h-0.52)/(0.58-1.73); if h0<=0.14 use h0=h-(j-0.6)/1.73. Without J, set C=1/1.17-1/1.49 and h0=[1.33(x-C h)+0.133]/(1-1.33 C); use the dwarf h0=0.2 when the implied intrinsic x0<=0.06. Set E=max(0,h-h0). The nonnegative clipping is a project choice.

X=x-C E; Y=(Ks-[3.6])-E/1.49. For the absolute brightness cut only, A_K=E/(A_H/A_K-1), A_3.6=(A_3.6/A_K) A_K and a0=[3.6]-A_3.6. Primary absolute ratios are Indebetouw et al. (2005), Table 1 average: (1.55,0.56). Alternatives use RCW49 (1.56,0.53) and l=42 (1.54,0.57). These are **normalization sensitivity choices within one paper**, not an independent extinction-law validation. Retaining G09/Flaherty colour ratios with I05 absolute normalization is an explicitly hybrid operational prescription; it is not an internally identical single-law fit. A broader law swap remains Week 6 work.

Use measured-error s1=hypot(sigma36,sigma45), s2=hypot(sigmaKs,sigma36), without claiming propagated extinction/locus uncertainty. Require X-s1>0.101, Y-s2>0, and Y-s2>-2.85714(X-s1-0.101)+0.5. Class I additionally requires Y-s2>-2.85714(X-s1-0.401)+1.7 and a0<15. Otherwise Class II requires a0<14.5. A brightness failure remains unclassified with a reason, not automatically an extragalactic diagnosis. Externally precomputed inputs retain the v1 provenance requirement; production explicitly calls the raw derivation. Record E, locus route, corrected values, normalization and branch result.

The printed inverse inconsistency discussed in v1 remains acknowledged; the algebraic C follows subtraction of the two stated colour-excess ratios. Synthetic locus recovery checks at E=0,1,3 test implementation, not calibration.

## 4. Reconciliation and counting

Preserve native branches and stable route/subtype metadata, including KL14 AGN-W4 recovery and H/K fallback. G09's terminal result is P1 or P2 followed by genuine MIPS if supplied. This run has no MIPS and makes no W4 substitution. Missing Phase 3 has no established net bias direction.

Primary: differing I/II classes, YSO/contaminant outcomes, or a YSO versus eligible non-selection produce explicit conflict/discordant-selection labels and are excluded from the score. Ineligibility is not a negative vote. A single selecting branch can supply a candidate if the other is ineligible. WISE eligible non-selection here requires valid W1/W2/W3; an ineligible W3 fallback non-selection is not a decisive non-excess label. All decisions remain photometric. An AGB diagnostic on an accepted G/W entity requires usable WISE bands; it is not a global primary veto. G09 alone does not screen every AGB contaminant.

Membership is explicitly the union of all preserved accepted-member links; boundary disagreement is flagged. Held members retain their own native links. This preserves provenance but is an operational aggregation choice, not physical ownership. No source is assigned exclusively to one overlapping clump.

For every clump: I/I*/recovered I map to 1; II/TD map to 2. Mean=(N_I+2N_II)/(N_I+N_II); no selected YSOs gives null. Binary target is 0 for mean<=1.5 and 1 for mean>1.5; null stays null. N_classified includes counted I/II, contaminant labels and eligible non-excess; excludes invalid, unclassified, conflicts and counting-ineligible records. delta_YSO=N_YSO/N_classified with null for zero denominator; retain only as diagnostic in this run, no model training. Shared clump memberships produce multiple links but not multiple detections within one clump.

## 5. Executed sensitivity scenarios

- primary: rules above.
- g_precedence: same counting eligibility, but use the first informative G then W result in accepted entities. Not the default.
- held_native: count every native held/unmatched candidate selection, preserving accepted entities once. This can double-count unresolved counterparts; it is not an upper bound on true counts or mean class.
- held_glimpse: within a held component retain all native G members if any G member exists; otherwise retain non-G members. Other uncertain unmatched sources remain excluded. No claim that components represent one object or that this is a lower bound.
- global_agb: extend a usable WISE AGB-like diagnostic to veto otherwise accepted G/W YSO labels. No modification to native labels.
- ext_RCW49 / ext_l42: replace only the P2 absolute normalization above. These do not vary the G09 colour-ratio model.

For each cell/scenario report class counts, target availability changes and binary flips on the common labelled subset. Keep source-level native outputs, entity decisions, exhaustive detection accounting, all memberships and parent-level counts.

## 6. Week 6 scientific validation remains pending

Human image validation, source purity/completeness, physical membership, selection biases and the scientific primary cell/variant remain unvalidated. Also pending: a broader extinction-law swap, a separately specified Maruccia clump-distance extinction scenario, validated UKIDSS-to-2MASS variant, genuine MIPS scope, uncertainty propagation and membership-rule sensitivity beyond the primary union diagnostic. No delayed automation is implied by Week 6. No models or deployment are part of this run.

Maruccia's clump-distance correction assumes physical membership; do not apply it as truth to all projected sources. delta_YSO is label-derived but not algebraically identical to the target; any future use depends on the prediction objective and deployment availability.

## 7. Sources, execution and provenance

Baseline colour equations below are copied from v1; its local source extracts/PDF equation images remain the transcription record. Review decisions: `Reviews/2026-10-25_codex_yso_review_and_claude_debate.md`. Executable entry: `Runs/2026-10-25_yso_classification_v2/scripts/run_pipeline.py`; core rules: `scripts/yso_classifier.py`; operational settings: `config.json`; tests: `tests/`. Output provenance records input/code/policy SHA-256 values and runtime.

Absolute normalization source: [Indebetouw et al. 2005 Table 1](https://people.bu.edu/clemens/publications/indebetouw_et_al_2005.pdf), PDF page 6. Flag meanings: [GLIMPSE I release documentation](https://irsa.ipac.caltech.edu/data/SPITZER/GLIMPSE/doc/glimpse1_dataprod_v2.0.pdf), Table 4 and Appendix B. Saturation/flag masking is our operational choice. Other primary papers: [G09](https://arxiv.org/abs/0906.0201), [KL14](https://arxiv.org/abs/1407.2262).

## 8. Unchanged detailed colour prescriptions inherited from v1

### 3.1 Phase 1: four usable IRAC bands (Appendix A.1, PDF pp. 27–30)

Eligibility: all four IRAC bands have measured magnitudes and uncertainties `<0.2 mag`. Apply in this order:

| Rule | Conditions | Result |
|---|---|---|
| G1-SFG-A | `b-c < (1.05/1.2)*(c-d-1)` AND `b-c<1.05` AND `c-d>1` AND `b>11.5` | PAH/SFG candidate |
| G1-SFG-B | `a-c < (1.5/2)*(b-d-1)` AND `a-c<1.5` AND `b-d>1` AND `b>11.5` | Same; either SFG set suffices |
| G1-AGN | `b-d>0.5` AND `b>13.5+(b-d-2.3)/0.4` AND `b>13.5`, AND at least one of `b>14+(b-d-0.5)`, `b>14.5-(b-d-1.2)/0.3`, `b>14.5` | AGN candidate |
| G1-SHOCK | `a-b>(1.2/0.55)*(b-c-0.3)+0.8` AND `b-c<=0.85` AND `a-b>1.05` | Shock-knot candidate |
| G1-PAH | `a-b-s_ab<=1.4*(b-c+s_bc-0.7)+0.15` AND `a-b-s_ab<=1.65` | PAH-aperture contamination candidate |
| G1-I | `b-c>0.7` AND `a-b>0.7` | Class I candidate |
| G1-II | `b-d-s_bd>0.5` AND `a-c-s_ac>0.35` AND `a-c+s_ac<=(0.14/0.04)*(b-d-s_bd-0.5)+0.5` AND `a-b-s_ab>0.15` | Class II candidate |

Remove each selected class from the pool before applying the next row. G1-SFG is terminal; AGN/shock can be reconsidered only by the explicit Phase 3 recovery below. Remaining eligible objects are non-excess/unclassified, not confirmed field stars. G09 Class I includes the paper's protostar convention and is not a separately derived Class 0 determination.

G08 difference: §4.1 used `b-c>1` OR (`0.7<b-c<=1` AND `a-b>0.7`) for protostars, and its Class II conditions omitted G09's error margins and additional `a-b` cut. G09 replaces those earlier tests here. G08 also used a cloud extinction map for AGN rejection; it is not silently imported into this G09 branch.

### 3.3 Phase 3: optional MIPS 24 µm (Appendix A.3, pp. 32–33)

Require a detected MIPS magnitude with `sigma<0.2`. This stage is unavailable for a source lacking genuine MIPS data; W4 is no substitute.

| Rule | Conditions | Result |
|---|---|---|
| G3-TD | Previously photospheric/non-excess, `(c-m>2.5 OR b-m>2.5)`, and `a<14` | Transition-disk candidate, paper's II* |
| G3-EMBEDDED | Missing at least one IRAC band, `m<7`, and `X-m>4.5`, where X is the longest-wavelength usable IRAC detection | Embedded protostar candidate, paper's I* |
| G3-RECOVER | Previously AGN or shock, `m<7`, `a-c>0.5`, `b-m>4.5`, `d-m>4` | Recovered Class I candidate |
| G3-CHECK | Previously identified protostar with usable 24 µm: require `c-m>4` when c is usable, otherwise `b-m>4` | If the evaluable check fails, reclassify II |

If neither c nor b is available, the last check cannot be evaluated: retain an explicit unchecked status, not an invented pass/fail. Preserve subtype and recovery provenance. Implementation order is terminal SFG guard, TD, embedded/recovery selection, then the final protostar check (including newly selected embedded/recovered objects). Usable IRAC measurements in this phase require errors `<0.2`, an explicit conservative extension of the Phase 1 standard. A missing-band source that already met the TD condition keeps TD; this overlap precedence follows the stated processing order and is a project choice.

## 4. KL14 AllWISE prescription

Notation: `u=W1`, `v=W2`, `w=W3`, `z=W4`, `x=u-v`, `y=v-w`. Use raw magnitudes: KL14 §4.2.1 explicitly avoids dereddening.

### 4.1 Final quality gates (§3.2, PDF p.12)

| Band | Required paper quality gate, in addition to a usable magnitude |
|---|---|
| W1 | non-null `w1sigmpro` AND `w1rchi2<(w1snr-3)/7` |
| W2 | non-null `w2sigmpro` |
| W3 | `w3snr>=5` AND (`w3rchi2<(w3snr-8)/8` OR `0.45<w3rchi2<1.15`) |
| W4 | non-null `w4sigmpro` AND `w4rchi2<(2*w4snr-20)/10` |

W1/W2 are required throughout. W3/W4 gates apply only when their bands are used. Do not impose the exploratory W2 chi-square cut from §3.1.1. §3.2's final W3 `>=5` controls, despite preceding prose using `>5`. KL14 does not use `cc_flags` as a blanket veto; retain those flags diagnostically. Additional artifact/saturation flags can be a separately versioned sensitivity policy, not attributed to KL14.

### 4.2 Order and equations (§4.1–4.2.3, Fig.3)

1. With good W1/W2/W3, identify **SFG** if `y>2.3`, `x<1`, `x<0.46*y-0.78`, `u>13` (eqs.5–8). Terminal removal.
2. On remaining W1/W2/W3 sources, identify **AGN** if `(u>1.8*(u-w)+4.1 AND u>13) OR u>(u-w)+11` (eqs.9–11). AGN can enter only the explicit W4 recovery branch.
3. Remaining good W1/W2/W3: **Class I** if `y>2`, `x>-0.42*y+2.2`, `x>0.46*y-0.9`, `y<4.5` (eqs.12–15).
4. Remaining good W1/W2/W3: **Class II** if `x>0.25`, `x<0.9*y-0.25`, `x>-1.5*y+2.1`, `x>0.46*y-0.9`, `y<4.5` (eqs.16–20).
5. **2MASS fallback** (§4.2.1): previously unclassified, pass W1/W2 and fail W3 quality, non-null H/Ks errors, genuine 2MASS data and accepted cross-survey identity. Put `h=H-Ks`. Require `h>0`, `h>-1.76*x+0.9`, `h<(0.55/0.16)*x-0.85`, `u<=13` (eqs.21–24). These are II unless `h>-1.76*x+2.55` (eq.25), then I. This branch does not require J, W3 or W4.
6. **Transition disks**: remaining unclassified sources with all four good WISE bands require `w-z>1.5`, `0.15<x<0.8`, `x>0.46*y-0.9`, `u<=13` (eqs.26–29). Fig.3 sets the precedence: do not overwrite an earlier Class I/II label with TD merely because this box also matches.
7. **AGN recovery**: previously AGN plus good W4, `z<5`, `4.5<v-z<8`, `x>1`, `w-z>2` (eqs.30–33) becomes recovered Class I. W3 was already required by AGN selection.
8. **Final AGB-like veto on every selected YSO subtype**, including recovered and fallback sources: reject if `u<(-10/3)*x+9` OR `u<(6/7)*x+5.5` (eqs.34–35). Also reject if all four bands pass quality AND `w-z<1.9` AND `x<w-z-0.45` (eqs.36–37).

The final veto is an AGB-like candidate flag; it does not distinguish spectroscopic AGB versus CBe. KL14 discusses CBe overlap/exclusion but supplies no complete independent CBe classifier. §4.3 explicitly makes no planetary-nebula rejection cut. Unselected sources and residual contaminants remain possible; absence of a flag does not certify purity.

