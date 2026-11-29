# YSO label policy v3.2 — class-conflict entities count as presence-positive (SIGNED OFF 2026-11-29)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-28.
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session).
Contributors and roles: Claude Sonnet subagent drafted this amendment and implemented and ran the supporting run `Runs/2026-11-28_presence_label_v3_2/`. The user directed the P3 direction (class-conflict entities count as presence-positive; mean and binary class untouched; the UKIDSS-only null rule preserved) in the 2026-11-28 remediation prompt, which Antigravity drafted from its independent audit at the user's request (Antigravity session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e). The Claude primary assistant (session above) relayed the task brief.
Independence: same-agent drafting and implementation; not an independent review and not a scientific validation.
Attribution evidence: spawn brief and write records of the current session; model identifier taken from the subagent's own environment statement, not independently verified.
Revision history: 2026-11-28, Claude Sonnet subagent: initial draft. 2026-11-29, Claude Code primary assistant (claude-opus-5-5, session 0e292da3-fc25-47b4-8541-9c6bec4d61b9): recorded the user's sign-off; rule text unchanged.

> **Status: SIGNED OFF by the user on 2026-11-29** (in Claude Code session `0e292da3-fc25-47b4-8541-9c6bec4d61b9`: "sign off version 3.2"). Authorized for downstream use: a model-ready assembly v3 and the round-3 training runs consume these labels. Round 2 (and its save-run) stays on v3.1, because it is a re-run of a v3.1 analysis. The run outputs are frozen by a hash record written after sign-off (see the run README). The rule text below is unchanged from the 2026-11-28 draft.
>
> Original draft status (kept for the record): DRAFT — AWAITING USER SIGN-OFF.
> Nothing in `Runs/2026-11-28_presence_label_v3_2/` replaces v3.1 outputs or any frozen file. Until the user signs off, the model-ready assembly and every model run keep using the v3.1 labels. No model has been trained or scored on the v3.2 labels.

## Decision requested

[V3.1](yso_classification_policy_v3_1.md) withholds the presence label (null, reason `conflict`) from a clump whose only evidence of a YSO is an entity labelled `classification_conflict_class`. That label arises when the GLIMPSE I branch and the AllWISE branch both select the same entity as a YSO and disagree only on the evolutionary class (one says Class I, the other says Class II). For the question the presence task asks, *"is a Class I/II candidate detected in this clump?"*, both branches answer yes. Withholding the label discards a positive on the grounds of an ambiguity that affects only the class composition, not presence. In the S3 sensitivity column it also flips such clumps to 0 ("no YSO"), which contradicts both branches.

v3.2 therefore changes the **presence** rule only, as follows. The user is asked to approve or reject it before anything is frozen.

## Definitions (per clump, per positional cell A–D)

An entity is counted once per linked clump, exactly as `N_I`, `N_II` and the existing conflict counts are counted. Entity labels and `count_eligible` come from `Runs/2026-10-25_yso_classification_v2/outputs/cell_{A-D}_entities.parquet`.

| Symbol | Definition |
|---|---|
| `N_I`, `N_II`, `N_YSO` | Evo-Stats primary counts, **unchanged** (count-eligible entities labelled Class I / Class II; `N_YSO = N_I + N_II`) |
| `N_CC_eligible` | linked entities with label `classification_conflict_class` and `count_eligible == True` |
| `N_CC_all` | linked entities with label `classification_conflict_class`, whatever `count_eligible` |
| `N_conflict_other` | linked entities with label `branch_disagreement`, `discordant_selection` or `classification_conflict_yso_vs_contaminant` |
| `N_YSO_presence` | `N_YSO + N_CC_eligible` (used for the presence label only) |
| `N_YSO_held_native_presence` | `N_YSO_held_native + N_CC_all` (the held-native scenario counts every entity as count-eligible) |
| `N_possible_yso_unresolved` | `N_YSO_held_native_presence − N_YSO_presence` (≥ 0) |

`N_YSO` itself does **not** change. Only the presence rule reads `N_YSO_presence`.

## Presence rule (replaces the four rules of v3.1 §Primary presence rule)

1. **Presence 1:** `N_YSO_presence >= 1`. An accepted class-conflict entity is a positive. Other unresolved or unclassified detections, and any other conflict entity, do not overturn an accepted positive.
2. **Presence null, insufficient evidence:** no recorded GLIMPSE I or AllWISE detection is associated with the clump. **Unchanged from v3.1**: this includes a UKIDSS-only inventory, whether it contains one or many sources. Reason `insufficient_evidence_no_glimpse_wise`. The 13 clumps `5044, 5095, 7882, 7930, 7934, 8468, 21187, 23031, 25525, 26470, 27181, 28191, 29136` stay null in every cell. A class-conflict entity is by construction a GLIMPSE/AllWISE entity, so a clump with one cannot fall under this rule; an input in which it did would be inconsistent and must fail verification, as an accepted YSO without any GLIMPSE/AllWISE detection already does in v3.1.
3. **Presence null, unresolved evidence:** `N_YSO_presence == 0` and either `N_possible_yso_unresolved > 0` (reason `possible_yso_unresolved`) or `N_conflict_other > 0` (reason `conflict`), with both reasons combined as in v3.1 when both apply. A class-conflict entity that is **not** count-eligible (identity uncertain: held or unmatched with an in-radius candidate) is treated like any other held-native YSO: it feeds `N_possible_yso_unresolved`, not the positive. No such entity exists in the current inputs (all 72 Cell D class-conflict entities are accepted and count-eligible), so this clause changes no label. It is stated so that the rule is complete.
4. **Presence 0:** `N_YSO_presence == 0`, `N_possible_yso_unresolved == 0`, `N_conflict_other == 0`, and at least one recorded GLIMPSE I or AllWISE detection.

Everything else in v3.1 (the meaning of zero, the limits of the minimum-detection criterion, the role of UKIDSS, the exclusion of null rows from presence training only) is unchanged. In particular, `discordant_selection`, `branch_disagreement` and `classification_conflict_yso_vs_contaminant` still withhold a clump that has no accepted positive. This amendment does not touch the discordant-selection veto of transition disks; the audit raises that separately and it is not decided here.

## What does not change

- `mean_class`, `binary_class`, `N_I`, `N_II`, `N_YSO` and their eligibility masks. A class-conflict entity is still excluded from `(N_I + 2·N_II)/(N_I + N_II)`, because Class I versus Class II is genuinely ambiguous for it. A clump whose only YSO evidence is a class-conflict entity therefore has presence 1 with `mean_class` and `binary_class` null. The `binary_class` and `mean_class` tasks keep their own masks and do not gain those rows.
- The UKIDSS-only rule: `N_glimpse + N_allwise == 0` stays presence null (the 13 parents above). This is an intentional v3.1 choice and the user has asked that it be preserved.
- The held-native exclusion, the minimum-detection criterion, the feature tables, the split IDs and the cutouts.
- Historical S0/S1 columns, which remain copies of the frozen v3 values (they describe the v3 baseline, not v3.2).

## S3 sensitivity (`has_detected_yso_s3_no_conflict_exclusion`)

v3.1 recomputed S3 by dropping the conflict exclusion for all four conflict labels while keeping the held-native exclusion and the minimum-detection criterion. That flipped every conflict-only clump to 0, including clumps whose conflict is `classification_conflict_class`.

v3.2 defines S3 as the v3.2 primary rule with the exclusion by `N_conflict_other` removed. Class-conflict entities count as positives in S3 exactly as in the primary label. Consequences:

- S3 is never 0 for a clump that has a count-eligible class-conflict entity, and `S3 >= primary` wherever the primary label is 1.
- S3 still flips clumps whose only conflict is one of the other three labels to 0. That is what the sensitivity measures; it is not a defect for those labels, because those entities do not establish that both branches agree on a YSO.

Interpretation to confirm at sign-off: the remediation prompt says S3 "must never flip conflict-only clumps to 0". This draft reads that as applying to class-conflict clumps, which is the subject of P3. The stricter reading (never 0 for any conflict-only clump) would make S3 identical to the primary label and remove its purpose; it is not implemented.

## Expected impact (verified by the run, not assumed)

Class-conflict entities, all accepted and count-eligible: A 8, B 69, C 65, D 72 entities, linked to 8, 70, 66 and 73 clumps (8, 71, 67 and 74 entity–clump links).

| Cell | Presence 1 (v3.1 → v3.2) | Presence 0 | Presence null (v3.1 → v3.2) | Null → 1 | Already 1, unchanged |
|---|---:|---:|---:|---:|---:|
| A | 3,129 → 3,134 | 13,353 | 1,114 → 1,109 | 5 | 3 |
| B | 3,656 → 3,704 | 13,272 | 668 → 620 | 48 | 22 |
| C | 3,742 → 3,789 | 13,284 | 570 → 523 | 47 | 19 |
| D | 3,732 → 3,782 | 13,268 | 596 → 546 | 50 | 23 |

The zero class does not change. Null → 1 clumps in Cell D split into 47 with reason `conflict` only and 3 with `possible_yso_unresolved;conflict` in v3.1. S3 changes: 0 → 1 for A 5, B 44, C 45, D 47 clumps, and null → 1 for A 0, B 4, C 2, D 3 clumps (the held-native clumps). Only clumps that contain at least one class-conflict entity can change; the run fails otherwise.

Reconciliation with the audit's figures (Cell D): the audit counts 72 accepted class-conflict entities (reproduced) and 266 conflict-only clumps flipped to 0 in S3 (also reproduced as a count of v3.1 clumps with null reason `conflict`). Only **47 of those 266** contain a class-conflict entity (one of the 47 also carries another conflict label). The other 219 carry only `discordant_selection`, `branch_disagreement` or `classification_conflict_yso_vs_contaminant`; v3.2 does not change them. The audit's attribution of all 266 to P3 is therefore too broad: P3 moves 47 of the 266 clumps in S3 (0 → 1), plus 3 held-native clumps (null → 1), and 50 clumps in the primary label (null → 1).

Downstream consequence, if signed off: the presence-eligible row count rises by the null → 1 counts above (a different number in each split and buffer, to be derived by the assembly step from the ID files). The model-ready assembly would need a new version consuming the v3.2 labels. Existing models, scores and frozen runs are not retrained or altered by this document.

## Verification the run must pass

1. Reproduce v3.1 columns: every v3.1 output column other than `has_detected_yso`, `presence_null_reason` and the S3 column is identical to v3.1 as text, in every cell, and those three columns are identical for every clump without a class-conflict entity.
2. `mean_class`, `binary_class`, `N_I`, `N_II`, `N_YSO` are byte-identical to v3.1 (compared as text, and by hash of the column).
3. The 13 UKIDSS-only clumps are null with reason `insufficient_evidence_no_glimpse_wise` in primary and S3, in every cell.
4. A clump changes only if it has at least one linked class-conflict entity, derived independently of the code path that applies the rule.
5. The observed counts in the table above, the per-clump transition table and the audit reconciliation are written to `verification.json`.
6. Regression tests: class-conflict-only positive, S3 never 0 for it, other conflicts unchanged, held-native plus class-conflict, non-eligible class-conflict not positive, UKIDSS-only null preserved, and the 11 existing v3.1 tests run unchanged against the v3.2 code.

## Sign-off checklist for the user

- [x] Approve counting count-eligible `classification_conflict_class` entities as presence-positive (rule 1).
- [x] Confirm the S3 reading above (class-conflict clumps never 0; other conflict-only clumps still flipped by S3).
- [x] Confirm that `N_YSO`, `mean_class` and `binary_class` stay untouched.
- [x] Decide whether to authorize a model-ready assembly v3 consuming these labels: authorized 2026-11-29 (the user asked for the training pipelines to move to v3.2).

## Limits

No physical-membership claim, completeness claim or model result is implied. Both branches selecting a YSO is agreement between two selections that share 2MASS-linked inputs; it is not independent confirmation. The `global_agb` sensitivity (cross-survey AGB flag) is not applied to the primary label in v2 and is not applied here.

## Revision history

- 2026-11-28, Claude Sonnet subagent: initial v3.2 draft.
- 2026-11-29, Claude Code primary assistant: user sign-off recorded (status, checklist); no rule changed. The user approved the policy as a whole in one instruction; the four checklist items were ticked on that basis.
