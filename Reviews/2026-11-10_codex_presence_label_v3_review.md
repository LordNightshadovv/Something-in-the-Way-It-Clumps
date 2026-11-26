# Review of presence-label policy v3 and its executed pipeline

Authoring agent/tool: Codex, primary assistant using filesystem and execution tools.
Model / reasoning effort: unknown / unknown (exact identifiers not verified).
Date: 10 November 2026 (Asia/Singapore).
Source chat/session: unknown (not independently verified).
Contributors and roles: Codex inspected policy/code, executed tests, wrote independent verification scripts and this review. Claude authored the reviewed policy and implementation according to their explicit credits; those model credits were not independently verified.
Independence: independent of the reviewed implementation; this Codex chat previously contributed conceptual advice about presence versus evolutionary targets. No implementation changes were made during review.
Attribution evidence: current chat and saved write/execution records for this review and its evidence directory.
Revision history: 2026-11-10, Codex: initial review.

## Assessment

The primary label arithmetic implements v3 §2 correctly on the current inputs. Evolutionary targets were preserved, with null means and null evolutionary binary labels wherever N_YSO=0. The implementation adds a presence-label aggregation layer; it does not rerun the upstream photometric classifier or fit a hurdle model. No evidence of corrupted primary outputs was found.

I would retain the primary outputs as provisional results, resolve the S1 specification mismatch and scientific overstatements, and clarify the prediction target before model training. The findings below distinguish errors from defensible choices requiring explicit interpretation.

## Findings

### 1. P2 — S1 policy and implementation exclude substantially different clump sets

Policy v3 §4, lines 76–80, specifies turning a zero into null when it contains a UKIDSS-only source brighter than the Ks threshold. The implementation (`scripts/presence_label.py`, `bright_orphan_mask`, lines 137–144) adds `GU_candidate_count_within_radius == 0`. A source can remain a UKIDSS-only entity even when a GLIMPSE candidate exists, because an association was held or rejected. Therefore UKIDSS-only is not equivalent to having no candidate.

Independent reconstruction using the UKIDSS photometry, detection ledger and entity/clump links gives:

| Cell | Implemented S1: zeros removed | Literal bright-UKIDSS-only rule: zeros removed | Difference |
|---|---:|---:|---:|
| A | 1,042 | 7,113 | 6,071 |
| B | 1,040 | 3,429 | 2,389 |
| C | 1,041 | 3,082 | 2,041 |
| D | 1,039 | 3,074 | 2,035 |

These use the same Ks<12 and brighter-valid-epoch convention. The saved implemented S1 counts are correct. The narrower implementation is defensible for a missing-candidate diagnostic; the requested fix is to state that exact rule in the policy and explain why ambiguous/rejected candidates are excluded from this diagnostic. Do not present the current numbers as implementing the broader written rule. Evidence: `2026-11-10_codex_presence_v3_evidence/check_s1.py` and `s1_results.json`.

### 2. P2 — The bright-orphan check does not identify saturation/confusion or replace a coverage mask

Policy lines 76 and 83 assert that bright Ks orphans indicate local GLIMPSE saturation/confusion/masking and provide an answer without a separate mask product. The run README itself acknowledges that zero candidate counts also arise outside survey coverage or outside the matching radius. The Ks<12 threshold has not received the completeness justification explicitly required by line 78. The implementation's definition of valid Ks checks finite values and sentinels, not a photometric quality assessment.

A missing counterpart can flag a location worth investigating; it does not determine the cause. Matching, coverage, source quality, and epoch-dependent properties need consideration before interpreting it as survey incompleteness. Official GLIMPSE documentation also distinguishes reliable Catalog products from more complete Archive products: https://irsa.ipac.caltech.edu/data/SPITZER/GLIMPSE/overview.html .

Keep S1 as an explicitly exploratory sample-exclusion sensitivity, narrow the causal wording, and do not substitute it for verified coverage/quality information. No objection to calculating provisional threshold scans, provided they are not described as validated diagnostics. No objection to the user's brighter-K-epoch choice itself.

### 3. P2 — SPICY is an alternative selection comparison, not independent observational validation

Policy line 97 proposes a deeper or independent catalogue “such as SPICY.” SPICY uses Spitzer/IRAC observations including GLIMPSE I, II and 3D, augmented by near-infrared surveys. Its source data overlap the observations generating our labels. This is documented by the archive: https://irsa.ipac.caltech.edu/data/SPITZER/SPICY/overview.html and https://irsa.ipac.caltech.edu/data/SPITZER/SPICY/gator_docs/spicy_colDescriptions.html .

SPICY can reveal disagreement between selection procedures and additional candidates; it is useful for that purpose. Agreement cannot independently establish completeness, physical membership or true absence, and being a different catalogue does not by itself mean deeper imaging. Distinguish algorithmic cross-checks on overlapping data from validation using independent observational evidence. Merely withholding SPICY from model inputs does not remove its dependence on the target-generating observations.

### 4. P2 — A failed evolutionary-target preservation check does not fail the run

`carried_columns_check` compares the new table against original v2 targets and can return `status: mismatch`. `verify_against_expected` stores that result under `per_cell_integrity` (lines 666–673), but calculates `reproduction_status` only from expected aggregate counts. `run()` raises only when that latter status fails. Consequently an altered mean or binary evolutionary target could be reported as a mismatch while the run still completes successfully if the presence counts agree.

A synthetic probe changed only the recorded preservation-check result to a one-row mean mismatch; `reproduction_status` remained `all_match`. Evidence: `check_gate.py` and `gate_result.json`. This is a validation-gate defect, not a claim that the present targets are wrong: my independent comparison found all current carried targets unchanged. Make failed carried-column checks part of the fatal integrity condition and add a regression test for it.

### 5. P2 — The current policy is not the policy bytes recorded by the executed run

Of 40 input hashes checked, only `Policies/yso_classification_policy_v3.md` differs from the provenance receipt. All 11 recorded output hashes match. The current policy explicitly records post-run revisions, so a mismatch is understandable, but the run cannot be described as provenance-verified against the current policy without a revision link.

The current policy still says “proposed, not executed” and “No run implements v3 yet,” while referring to executed results elsewhere. Config and README still describe the superseded S0 expectation of zero remaining zeros, whereas the revised policy correctly says 31. Thus verification continues to report a historical-premise mismatch rather than a test of the current specification.

Preserve the original run receipt. Record the executed-policy version and subsequent amendments, update current status/expectations, and regenerate affected verification in a dated revision if needed. Do not simply overwrite the historical hash to make it agree. The policy's requested pre-execution decision record also remains listed as missing; execution has already occurred, so record the actual chronology rather than backdating it. Evidence: `results.json` contains both policy hashes.

## Scientific choices to settle before training

**Raw detection outcome versus screened presence target.** The user's observational question can be represented by `has_accepted_yso = (N_YSO > 0)` for all processed clumps. Claude's v3 additionally masks zero-count clumps with held-native YSO selections or conflicts. This is a reasonable conservative target-quality rule, but is not mathematically required by hurdle modeling and changes the evaluated population. In A it removes 1,101 of the 14,467 observed accepted-zero clumps, leaving 13,366 zeros. Across B–D it removes 655, 557 and 583 respectively. I recommend preserving the raw outcome alongside a separate training-eligibility flag/reason, or equivalently retaining both raw and screened labels. Evaluate the effect of this screening; current S3 only removes conflict exclusion and still masks held-native cases. Do not assume performance on the screened subset establishes performance for all parents.

**Prediction scope.** Excluding within-clump source colors/counts from the clump-only models is appropriate. Apply the restriction to both presence and evolution components and to image channels: forbidding catalogue colors does not prevent an infrared image embedding from seeing the same target-generating point sources. The policy does not demonstrate that the CNN inputs have been audited. This is a pre-training check, not evidence of an existing trained-model leak. Clump far-infrared measurements are not automatically leakage; assess their derivation and the scientific claim. The proposed with/without checks for derived evolutionary indicators are sensible.

**Average evolution versus majority class.** Policy §6 makes binary_class primary and mean_class optional. If the intended question remains prediction of average Class I/II composition, retain a continuous/composition outcome as a primary scientific endpoint; the thresholded outcome answers which class dominates. Both can be reported, but their meaning should be explicit.

**Model guidance.** A 4:1 imbalance does not alone require class weighting; compare against an unweighted baseline and assess probability calibration if presence probabilities are reported or combined. PR-AUC is useful but prevalence-dependent, so compare sensitivity variants on a common held-out cohort as well as their own eligible cohorts. N_YSO is useful for uncertainty analysis; weighting by it changes the emphasis from equal clumps toward larger populations and should be intentional. Shared-source clumps must not straddle train/test boundaries merely because the split is called region-aware.

## Verification performed

- All 31 existing unit tests passed in this review. PyArrow emitted sandbox CPU-information warnings; tests exited successfully.
- Independently recomputed primary and held-native counts and conflict counts from entity/link tables for all four cells, without importing the implementation's aggregation functions.
- Reconstructed all four primary presence vectors and checked saved S0/S1/S3 label transformations.
- Compared N_I, N_II, N_YSO, mean_class and binary_class against original v2 aggregates for every parent in A–D; all agree, including null evolutionary scores at zero YSOs.
- Independently recomputed implemented S1 Ks<12 counts from UKIDSS photometry and ledgers for A–D; all agree. Also quantified the alternative literal policy rule.
- Checked all 40 recorded input hashes and 11 recorded output hashes; only the policy input differs.
- Probed the preservation-check failure gate synthetically; no production files were changed.

Scripts and machine-readable receipts are in [the evidence directory](2026-11-10_codex_presence_v3_evidence/). This review did not rerun the full production driver into its original output directory, rerun photometric classification, train any model, or establish astrophysical ground truth. Only review artifacts and the authorship register were added/updated.
