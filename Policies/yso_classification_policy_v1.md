# YSO classification policy v1

Date: 25 October 2026. Master policy for this chat's YSO-Class work.

Status: literature-grounded v1 implemented and checked on rule fixtures and a bounded catalog sample. Raw G09 Phase 2 extinction derivation remains deferred; provenance-tagged dereddened inputs are supported. This is a transparent project implementation, not a claim to reproduce Maruccia's unpublished YSO-Class software or its full catalog. Existing positional matching products remain unchanged.

## 1. Sources and interpretation

- **M25-main:** Maruccia et al. (2025), *The evolutionary path of star-forming clumps in Hi-GAL*, Astronomy and Computing 53, 100985, [DOI](https://doi.org/10.1016/j.ascom.2025.100985), §3.2. The local published PDF is in `Useful Past Literature/`. It names SFG, AGN, shock knots, PAH-contaminated apertures, Class I/II, AGB/CBe and field stars, citing G08/G09/KL14; it does not specify the executable rules or reconciliation order.
- **G08:** Gutermuth et al. (2008), ApJ 674, 336–356, [DOI](https://doi.org/10.1086/524722), [arXiv](https://arxiv.org/abs/0710.1860), §4. Read as historical context. Its Class I cut and extinction treatment differ from G09. Do not combine the two versions into an unnamed hybrid.
- **G09:** Gutermuth et al. (2009), ApJS 184, 18–83, [DOI](https://doi.org/10.1088/0067-0049/184/1/18), [arXiv:0906.0201v1](https://arxiv.org/abs/0906.0201v1), Appendix A. The local file is the 207-page preprint; page numbers below refer to that PDF. Appendix A explicitly updates G08 and is the selected IRAC prescription.
- **KL14:** Koenig & Leisawitz (2014), ApJ 791, 131, [arXiv](https://arxiv.org/abs/1407.2262), §§3.2, 4.1–4.3 and Fig. 3. The local 53-page manuscript is the source for equation numbers below. Use the final §3.2 quality cuts, not the exploratory §3.1.1 cuts.
- M25-main refers readers to a separate **M25 companion**, *Characterisation of the evolutionary stage of the Hi-GAL clumps in the Galactic plane region 10° ≤ l ≤ 60°*, listed as submitted in its references. That companion was not located by the targeted search in this session. Statements about under-specification here concern the available main paper, not proof that no fuller specification exists elsewhere.

Text extractions and inspected equation/flowchart images are retained under `Runs/2026-10-25_yso_classification_v1/sources/`. These aid audit; the PDFs control equation transcription.

## 2. Data contract and meaning of labels

All colors below are differences of Vega magnitudes in the named instrument's bands. IRAC [3.6]/[4.5] are not interchangeable with WISE W1/W2; MIPS [24] is not WISE W4. Near-infrared prescriptions use 2MASS J/H/Ks. UKIDSS measurements must not enter those slots without a separately documented and validated transformation.

A required magnitude must be finite and a detection, not an upper limit. Missing, nonfinite, sentinel and explicitly invalid measurements are unavailable. Uncertainty values must be finite and nonnegative; zero is permitted as a mathematical boundary/test value but should be flagged if it appears in real catalog data. Missing quality metadata never counts as passing. Catalog-specific sentinel parsing belongs in the input adapter. Colors use their own paired uncertainties, `s_ab = sqrt(s_a²+s_b²)`, assuming independent band errors; this assumption is a project choice.

Each output retains input survey IDs, branch, quality/eligibility results, applied rule IDs, intermediate labels, final branch label and any reconciliation/identity flags. A rule that cannot be evaluated is different from an evaluated rule that fails. No imputation, zero-filling of absent bands, fitted SED substitution, or conversion of an upper limit into a measured color.

All evolutionary labels mean **photometric candidates**. A source inside a Hi-GAL ellipse has a projected association, not established physical membership. Failure to select an infrared-excess YSO does not establish that the object is a field star; diskless YSOs can have photospheric colors. Use an unclassified/non-excess label, with eligibility attached. Contaminant labels are likewise color-selected candidates, not spectroscopic diagnoses.

## 3. G09 IRAC prescription

Notation: `a=[3.6]`, `b=[4.5]`, `c=[5.8]`, `d=[8.0]`, `m=[24]`; `s_ab` is the uncertainty of `a-b`. Every conjunction in a row is AND unless OR is explicit. Preserve strict versus inclusive inequalities.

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

### 3.2 Phase 2: missing long-IRAC bands (Appendix A.2, pp. 30–32)

The paper applies this branch when 5.8 or 8.0 µm detections are absent, with high-quality 2MASS H and Ks (`sigma<0.1`); J is used where available. Usable 3.6/4.5 measurements are necessary. In this implementation, unusable long-band data may be treated as missing, explicitly as an operational extension. Require `<0.2` errors on the two IRAC bands as a conservative implementation choice because A.2 does not restate that threshold explicitly.

Let `h=(H-Ks)meas`, `j=(J-H)meas`, `x=(a-b)meas`. With J, the CTTS solution is `h0=(j-1.73*h-0.52)/(0.58-1.73)`; if that solution has `h0<=0.14`, use the dwarf branch `(J-H)0=0.6`, hence `h0=h-(j-0.6)/1.73`. Without J, use the intersection with `h0=1.33*x0+0.133`, subject to the dwarf floor `h0=0.2` for `x0<=0.06`. The paper supplies `E(H-K)/E(K-a)=1.49` and `E(H-K)/E(K-b)=1.17`.

**Formula caveat:** the local preprint p.31 visibly prints an outer inverse in the equation for `C=E(a-b)/E(H-K)`. Algebraically, since `a-b=(K-b)-(K-a)`, the preceding ratios imply `C=1/1.17-1/1.49≈0.18356`, not its reciprocal. This is a documented inconsistency, not a verified author erratum. A journal-appendix mirror could not be retrieved in this session. Raw dereddening must not silently choose between these expressions. The initial implementation accepts externally derived, provenance-tagged dereddened colors and `[3.6]0`; raw extinction derivation remains gated pending an explicit calibrated extinction policy. In particular, color excess ratios alone do not set the absolute `[3.6]` extinction needed for the brightness cut.

For valid dereddened inputs let `X=(a-b)0`, `Y=(Ks-a)0`, `s1=s_ab`, `s2=s_Ka` from measured errors. YSO selection requires:

- `X-s1>0.101`;
- `Y-s2>0`;
- `Y-s2>-2.85714*(X-s1-0.101)+0.5`.

Among these, Class I requires `Y-s2>-2.85714*(X-s1-0.401)+1.7`; the rest are Class II. Then require `a0<15` for Class I, `a0<14.5` for Class II. Missing extinction provenance/required data gives a deferred or ineligible branch, not a negative YSO result.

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

## 5. Duplicates, competing identities and conflicting labels

These are project decisions, not attributed to Maruccia or the color-cut papers. They implement the user's request to decide how conflicts are handled, without replacing the existing positional policy.

| Situation | Action |
|---|---|
| Same `(survey, source_id)` repeated only because it belongs to multiple clumps | One photometric detection/classification; preserve every distinct clump association in a separate relation. |
| Same survey ID, identical photometry and quality metadata | Collapse identical measurements, retain occurrence/provenance information. |
| Same survey ID, conflicting magnitudes, errors or quality fields | Quarantine as duplicate-measurement conflict; do not silently choose first, average epochs or pick the more favorable class. |
| Different IDs close on sky | Not an exact duplicate. Use the existing positional identity decision; color agreement does not establish identity. |
| Ambiguous, blended or held-back cross-survey match | Native IRAC-only or WISE-only diagnostics may still be calculated for the native detection. Suppress mixed-survey photometry and a definitive merged-source label. |
| One WISE ID nominated for distinct stellar entities | Retain a shared/blended measurement flag; no copying that flux into independent accepted stellar SEDs. |
| Two eligible prescriptions agree on I or II with accepted identity | Candidate consensus label, retaining both branch outputs. Agreement is not physical validation. |
| I versus II | Explicit classification conflict, no forced youngest-class or survey-priority choice. |
| YSO versus contaminant | Explicit classification conflict; exclude from an unambiguous YSO subset. Do not discard the evidence from either branch. |
| One branch selects YSO, another is ineligible or non-selecting | Keep the branch-specific candidate and non-selection/coverage status; do not call it two-survey confirmation. |
| TD/embedded/recovered subtype | Preserve subtype; any later I/II aggregation must be explicit and reversible. |

Use the saved baseline identity statuses for initial representative tests. A/B/C/D matching experiments remain separately labeled; do not adopt the hub/proxy alternative just to increase classifiable counts. Repeated memberships in overlapping clumps are allowed; unique-object counts and per-clump counts have different denominators.

## 6. Under-specified choices and implementation ledger

| ID | What is not specified by M25-main | Decision/status in this implementation |
|---|---|---|
| U01 | Exact combination/version of G08, G09 and KL14 | G09 Appendix A plus KL14 final scheme; G08 historical, no hybrid. |
| U02 | Photometric quality, upper-limit and artifact handling | Exact branch quality above plus finite/detection guards; additional quality cuts must be named as project choices. |
| U03 | UKIDSS substitution for 2MASS | Disabled; transformation, calibration range and propagated uncertainty remain open. |
| U04 | Which missing bands trigger fallback; poor-quality versus absent data | Treat unusable as unavailable, document this extension; preserve reason. |
| U05 | Dereddening map/law, negative extinction, absolute magnitude correction | No silent raw G09 Phase 2 dereddening; require provenance-tagged derived inputs pending a calibrated policy. Preprint formula inconsistency also unresolved. |
| U06 | MIPS availability or W4 substitution | Genuine MIPS only for G09 Phase 3. No W4 substitution. |
| U07 | Prescription precedence and disagreements | Preserve branches; conflict status, no arbitrary winner. |
| U08 | Duplicate measurements/epoch variability | Exact duplicates collapse; conflicting same-ID photometry quarantined. |
| U09 | Ambiguous/blended cross-survey matches | Native diagnostics retained; mixed colors/merged definitive class blocked. |
| U10 | Shared WISE photometry and overlapping clumps | Measurement identity separate from clump associations; prohibit independent reuse in accepted stellar SEDs. |
| U11 | Meaning of field stars, AGB/CBe, Class III | No claimed complete field-star, Class III or CBe separation from these rules. |
| U12 | Transition disk/recovered/embedded label mapping | Retain subtypes and route; no silent loss in Class I/II counts. |
| U13 | Uncertainty covariance and boundary treatment | Independent errors; literal inequalities; no unreported boundary tolerance or Monte Carlo probability. |
| U14 | Transfer from nearby/outer-Galaxy calibrations to inner-plane sample | Applicability/purity remain unvalidated; representative rule checks are not an inner-Galaxy completeness or contamination calibration. |
| U15 | Exact YSO-Class software/catalog and companion-paper detail | Unavailable in this session; no exact-reproduction claim. |
| U16 | Fully reproducing individual author-table decisions from rounded photometry | G09 AFGL490 Table5 index1 disagrees with the literal port (published I*, port II TD); retain discrepancy. Cause is unresolved, not presumed to be rounding. |

## 7. Implementation and validation

Implementation delegated, as requested, to a GPT-6 Luna subagent at high reasoning effort. Work directory: `Runs/2026-10-25_yso_classification_v1/`. Parent review checked the equations against rendered PDF pages and requested corrections before validation. The original PDFs, extracted text and inspected page images remain available for audit.

Required validation distinguishes: (a) independently calculated synthetic examples and strict/inclusive boundaries; (b) missing-quality, fallback, contaminant recovery, precedence, duplicate and identity invariants; (c) representative real catalog sources with reproducible IDs and numerical rule traces. Real-source classifications are rule outputs, not ground truth unless independently labeled evidence is supplied. Do not infer survey completeness, purity or physical clump membership from passing tests.

### 7.1 Code map and use

Paths below are relative to the run directory. Function names are stable anchors; line numbers were checked on 25 October 2026.

| Policy | Implementation |
|---|---|
| §2 finite values, status/upper limits, uncertainty | `scripts/yso_classifier.py:26` (`number`), `:36` (`mag`), `:52` (`good_error`) |
| §3.1 all G09 Phase 1 rules | `scripts/yso_classifier.py:63` (`g09_phase1`) |
| §3.2 precomputed dereddened fallback | `scripts/yso_classifier.py:115` (`g09_phase2`) |
| §4.1 final WISE quality | `scripts/yso_classifier.py:148` (`wise_quality`) |
| §4.2 KL14 main/fallback/recovery/TD | `scripts/yso_classifier.py:159` (`_kl14_rules`) |
| §4.2 final AGB-like veto | `scripts/yso_classifier.py:193` (`kl14`); output spelling `AGB_CBe` denotes this candidate veto, not a separated CBe diagnosis |
| §3.3 MIPS selection and final check | `scripts/yso_classifier.py:207` (`g09_phase3`) |
| §5 branch reconciliation and mixed-identity gate | `scripts/yso_classifier.py:238` (`classify`) |
| §5 duplicate/source-reuse quarantine | `scripts/yso_classifier.py:283` (`reconcile`); shared IDs from any survey are withheld, not only WISE |
| Actual-source adapter/sample | `scripts/validate_representative_sources.py:38` (`process_glimpse`), `:55` (`process_wise`) |

The JSONL input contract is documented in `README.md` and `input_schema.json`. The schema file is descriptive; input normalization and truthful photometric-system provenance are caller responsibilities. Supply 2MASS only in `twomass`, IRAC only in `glimpse`, and genuine MIPS only in `mips`. The classifier does not transform UKIDSS, fetch counterparts or decide positional identity. `identity_status="accepted"` is an explicit caller assertion, not a status inferred from color agreement. Map upstream provisional identities deliberately rather than silently treating every merged row as accepted.

From the run directory:

```sh
python3 scripts/yso_classifier.py input.jsonl outputs/classification.jsonl
python3 -m unittest discover -s tests -v
python3 scripts/validate_representative_sources.py --max-rows 8000 --per-label 2
```

The classifier writes a conflict JSONL sidecar by default. Conflicted groups do not enter the accepted classification stream; their original records remain in the sidecar. When identifiable clump links are supplied, `association_count` is the number of unique clump IDs, distinct from input-row occurrence counts. This interface does not yet replace the existing G3 catalog pipeline or perform full-population classification.

### 7.2 Observed validation and limits

The test suite exercises contaminant/Class I/Class II rules, quality/upper-limit boundaries, missing-band and extinction-provenance behavior, MIPS recovery/final-check order, WISE recovery/TD/AGB veto, identity ambiguity, duplicate conflicts and preservation of clump links. Test execution and the final count are recorded in the run's validation report; passing software tests is not astrophysical validation.

Four hand-transcribed G09 table probes (visually checked in PDF Tables 4–5):

| Source | Published label | Literal-rule result | Interpretation |
|---|---|---|---|
| S171 Table4 index18, 00:03:55.66 +68:41:05.2 | II | II | Phase 1 consistency |
| S171 Table4 index25, 00:03:59.80 +68:35:06.1 | II | I in Phase 1, then II | `[5.8]-[24]=3.71` fails the protostar `>4` check |
| AFGL490 Table5 index10, 03:26:49.35 +58:45:23.8 | I | I | Retained after MIPS check |
| AFGL490 Table5 index1, 03:27:15.47 +58:50:00.5 | I* | II TD | Known unresolved discrepancy; do not alter the published rules to force agreement |

These selected cases test internal agreement with the paper's own labels, not independent astrophysical truth or a measured accuracy rate.

The actual-project smoke sample scans the **first 8,000 distinct native IDs from each raw cone-download catalog**, retaining up to two examples for each observed output label. It does not apply the G3 ellipse mask; outside-ellipse sources remain eligible for this code check. It is deliberately not a representative statistical sample of the full footprint.

| Catalog sample | I | II | PAH aperture | AGB-like veto | Unclassified, including ineligible | Total |
|---|---:|---:|---:|---:|---:|---:|
| GLIMPSE | 6 | 11 | 106 | 0 | 7,877 | 8,000 |
| AllWISE | 16 | 17 | 0 | 15 | 7,952 | 8,000 |

GLIMPSE: 1,060 pass Phase 1 eligibility; 6,940 fail its required photometry/quality. Thus 937 eligible sources select no Phase 1 category. These are distinct from ineligible sources. AllWISE quality combinations are counted separately in `outputs/representative_source_validation.json`; the 7,952 unclassified count must not be called a field-star count.

The adapter maps AllWISE `ph_qual=U` to an upper limit and `X` to unavailable. Its 2MASS fallback trusts the existing AllWISE catalog association only when `tmass_key` is present and `n_2mass=1`; this is a documented project input choice, not a new independent crossmatch. Other ambiguity is held out of the mixed-band branch. Native WISE diagnostics remain possible. No UKIDSS conversion or MIPS crossmatch is performed in this sample.

Inspect the saved report for actual IDs, source-row photometry, colors, quality results, rule traces, separate eligibility counts and input/code SHA-256 hashes. No survey completeness/purity, exact Maruccia replication, full-catalog counts or physical Hi-GAL membership has been established.
