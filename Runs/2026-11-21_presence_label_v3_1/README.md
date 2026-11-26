# Presence labels v3.1

Implementation and regression tests by Codex subagent `/root/presence_revision`, explicitly configured as `gpt-6.2-sol` with high reasoning effort on 21 November 2026. The parent assistant recorded the policy and supervises verification in chat `01a1dee8-befe-7b92-b92e-fa9887ad9cc9`. The original v3 implementation credit remains in the [frozen run](../2026-11-10_presence_label_v3/README.md).

[Policy v3.1](../../Policies/yso_classification_policy_v3_1.md) defines presence as a nullable task label for photometrically selected Class I/II candidates. An accepted YSO yields 1. The previous v3 zero conditions now also require at least one associated GLIMPSE I or AllWISE detection. The new null reason is `insufficient_evidence_no_glimpse_wise`; prior unresolved and conflict reasons retain their v3 values. UKIDSS-only sources lack an implemented classification route. UKIDSS sources alongside GLIMPSE/WISE never independently exclude the primary label. Zero means no accepted Class I/II candidate under this selection scheme and the stated eligibility criteria. It does not establish starlessness, physical membership or completeness.

The direct association ledger supplies survey-specific clump counts. Each cell reconciles its exact native source keys and full entity–clump membership against those associations. The set of clumps without GLIMPSE/WISE agrees with the independent count of clumps without linked GLIMPSE/WISE entities. An accepted YSO with zero associated GLIMPSE/WISE detections is an input error. Carried counts and evolutionary values are compared by clump ID and null mask against v2 primary and frozen v3. Any mismatch fails before new outputs are published. The v3 recorded policy hash and the current historical policy hash are recorded separately.

Legacy S0/S1 columns and the bright-orphan count are copied by clump ID from frozen v3 for historical exploratory use. They refer to the old baseline, and the S1 threshold lacks a completeness justification. S3 is recalculated by allowing conflicts while retaining the held-native exclusion and the new detection requirement.

## Outputs

- `cell_{A-D}_presence_labels.csv` preserves the 17,596 parent rows per cell, including those with null labels. The additional columns count direct GLIMPSE I, AllWISE, UKIDSS and combined GLIMPSE/AllWISE associations, plus linked GLIMPSE/AllWISE entities. The counts and sensitivities are diagnostics.
- `zero_to_null_by_clump.csv` records the primary zero-to-null changes and corresponding S3 changes in each cell.
- `presence_summary.csv` reports counts by cell for v3.1 primary, revised S3 and historical v3 S0/S1.
- `run_summary.json` and `verification.json` record the source inventory, expected readback and integrity checks. `provenance.json` records SHA-256 fingerprints, historical ancestry and runtime versions. `tests.log` records the regression test result.

## Reproduce

Run from the project root.

```sh
test_log=$(mktemp /private/tmp/astro-presence-v3-1-tests.XXXXXX)
PYTHONDONTWRITEBYTECODE=1 /Users/vold/opt/anaconda3/bin/python -m unittest discover -s Runs/2026-11-21_presence_label_v3_1/tests -v > "$test_log" 2>&1 &&
/Users/vold/opt/anaconda3/bin/python Runs/2026-11-21_presence_label_v3_1/scripts/presence_label.py --tests-log "$test_log"
```
