# YSO label policy v3.1 — minimum mid-infrared detection evidence

Authoring agent/tool: Codex primary assistant.
Model / reasoning effort: unknown / unknown.
Date: 2026-11-21 (Asia/Singapore).
Source chat/session: 01a1dee8-befe-7b92-b92e-fa9887ad9cc9.
Contributors and roles: user selected the scientific scope and authorized execution; Codex primary recorded this amendment and supervises implementation verification. Implementation authors are credited in the new run documentation.
Independence: policy/decision record, not an independent scientific validation.
Attribution evidence: current user instructions and write record.
Revision history: 2026-11-21, Codex primary: initial dated amendment; original v2/v3 author credits and historical files retained.

## Decision and scope

This amendment authorizes execution for positional cells A–D. It supersedes the presence eligibility rule of [v3](yso_classification_policy_v3.md) only as stated below. [V2](yso_classification_policy_v2.md) source classification, matching/reconciliation and evolutionary aggregation remain unchanged. The original v3 run was executed on 10 November and independently reviewed; its old proposed/not-executed status text is historical and is not the status of this revision. The current v3 policy bytes include post-run amendments and differ from its original execution receipt. Preserve that receipt; do not replace its recorded policy hash or backdate this decision.

The scientific target is photometrically selected Class I/II candidates positionally associated with the adopted clump ellipses. Physical membership and physical age are not established by these labels. The user does not require physical-membership confirmation as a prerequisite for this operational task. Classification and selection limitations still apply.

## Primary presence rule

For each clump and positional cell, use the primary accepted, count-eligible YSO counts and the existing held-native/conflict diagnostics:

1. **Presence 1:** primary `N_YSO >= 1`. Other unresolved or unclassified detections do not overturn an accepted positive.
2. **Presence null, insufficient evidence:** no recorded GLIMPSE I or AllWISE detection is associated with the clump. This includes a UKIDSS-only inventory, whether it contains one or many sources, and the hypothetical completely empty inventory. Use reason `insufficient_evidence_no_glimpse_wise`.
3. **Presence null, unresolved evidence:** no primary accepted YSO and either held-native `N_YSO > 0` or an existing qualifying conflict. Preserve reasons `possible_yso_unresolved` and `conflict`, including both when applicable. Conflicts are `branch_disagreement`, `discordant_selection`, `classification_conflict_class`, and `classification_conflict_yso_vs_contaminant`.
4. **Presence 0:** primary `N_YSO == 0`, held-native `N_YSO == 0`, no qualifying conflict, and at least one recorded GLIMPSE I or AllWISE detection.

Recorded detection availability is a minimum eligibility criterion, not a photometric-quality, coverage or completeness certificate. An unclassified GLIMPSE/WISE detection failing all branch eligibility conditions does not itself trigger null under this amendment. Zero therefore means no accepted Class I/II candidate under this scheme and minimum detection criterion, not confirmed absence or starlessness. Resolved non-YSO outcomes (including contaminant selections such as SFG/PAH-related categories) are compatible with zero.

Source availability must be derived from the recorded source–clump associations and independently checked against entity/link content. Unknown surveys, invalid keys, incomplete joins or inconsistent representations must fail verification. A recorded accepted YSO without any GLIMPSE/WISE source is an inconsistent input, not an ordinary insufficient-evidence case.

UKIDSS photometry does not enter the implemented YSO classification branches. Their near-infrared inputs come from their respective catalogue-associated 2MASS measurements. UKIDSS-only sources stay unclassified; they do not contribute to `N_I`, `N_II`, `N_YSO`, or mean class. Their presence alongside GLIMPSE/WISE detections never independently excludes a clump. A multi-survey entity can still contribute through an accepted GLIMPSE/WISE classification.

## Rationale and literature claim boundary

Dutta et al. (2015), *The young cluster NGC 2282: a multiwavelength perspective*, §3.5.2, selected additional YSO candidates from JHK colours but did not assign Class I/II from those colours alone: https://doi.org/10.1093/mnras/stv2190 . This supports distinguishing candidate presence from evolutionary-class assignment. It does **not** prescribe our presence-null rule or establish that JHK cannot identify candidate YSOs.

The presence exclusion is our study decision: no NIR-only candidate-selection route is implemented or adopted for this study, and a clump with no GLIMPSE/WISE detections offers no source for either implemented branch to assess. We withhold that presence label rather than treating the missing assessment as a negative. Gutermuth's Phase 2 still requires IRAC 3.6/4.5 µm, alongside near-infrared measurements. Maruccia's published workflow does not establish an explicit UKIDSS-only branch; this amendment does not claim to reproduce such a branch.

## Mean class, masks and counting

`mean_class = (N_I + 2*N_II)/(N_I + N_II)` is carried unchanged from Evo-Stats primary outputs. `binary_class` is 0 when mean <= 1.5 and 1 otherwise. Both stay null when `N_YSO == 0`. An intermediate mean describes accepted class composition, not an uncertain individual class. Presence-null and undefined-composition reasons must not be conflated.

Excluded clumps remain in the 17,596-row master tables and spatial partitions. Only task eligibility changes: null presence is excluded from presence training, validation and testing; mean and binary tasks retain their own masks. Do not delete source inventory rows, remove clumps globally, alter source counting, or impute undefined labels.

## Expected impact and verification requirements

Independent pre-implementation counts identify the same 13 no-GLIMPSE/WISE clumps in every cell: `5044, 5095, 7882, 7930, 7934, 8468, 21187, 23031, 25525, 26470, 27181, 28191, 29136`. All previously had presence zero and undefined evolutionary labels. No parent has an entirely empty source inventory; none has exactly one UKIDSS-only source as its entire inventory.

| Cell | Presence 1 | Presence 0 | Presence null |
|---|---:|---:|---:|
| A | 3,129 | 13,353 | 1,114 |
| B | 3,656 | 13,272 | 668 |
| C | 3,742 | 13,284 | 570 |
| D | 3,732 | 13,268 | 596 |

For each existing training buffer (0, 1, 5 arcmin), presence eligibility decreases by 2 training, 6 validation and 5 test clumps. All features, split IDs, cutouts and evolutionary labels must remain unchanged. These are expected readback checks, not substitutes for deriving the rule from source associations.

The new run must fail on any evolutionary-target preservation mismatch, even when aggregate presence counts agree. It must record input/code/output fingerprints, old-to-new ID-level changes and test results. New outputs live in `Runs/2026-11-21_presence_label_v3_1/`; the revised model-ready entry point is `Runs/2026-11-21_model_ready_assembly_v2/`. Historical v3, ML and spatial snapshots remain unchanged and retain their historical labels.

## Exploratory sensitivities and remaining limits

S0/S1 are not primary eligibility rules. S0 excludes zeros with any UKIDSS-only entity. The implemented S1 additionally requires no GLIMPSE candidate within radius and brighter valid UKIDSS K epoch < 12; the broader historical wording is not its executable definition. UKIDSS K is not 2MASS Ks, notwithstanding legacy column names. S1 is an exploratory exclusion, not a validated saturation/confusion or coverage mask; the threshold has no established completeness justification. S0 historically leaves 31 zeros, not the obsolete expected zero. A recomputed S3 removes conflict exclusion only and must retain the new minimum-detection criterion and held-native exclusion.

SPICY is an alternative selection comparison with overlapping observations, not fully independent observational validation. Existing scientific feature decisions and deferred ablations are not reopened by this amendment. No model training, performance claim, source purity/completeness certification or physical-membership validation is implied by successful execution.
