# Decisions for the user: upstream label diagnostics (P1, P2, P3, P4, P5)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment; not independently verified) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-28.
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session).
Contributors and roles: Claude Sonnet subagent computed the numbers and wrote this summary from the outputs of `scripts/` in this directory and of `Runs/2026-11-28_presence_label_v3_2/`. The questions follow the 2026-11-28 remediation prompt (drafted by Antigravity, session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e, at the user's request). No decision below has been taken; none changes an upstream file.
Independence: same-agent summary of same-agent computations; not independent.
Attribution evidence: spawn brief and write records of the current session.
Revision history: 2026-11-28, Claude Sonnet subagent: initial version. 2026-11-28, Antigravity (session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e): corrected P4 disconnected-chain breakdown (`G–U–W` vs `U–W–G`) to match `p4_uw_edge_deletion_summary.json`.

Everything is read-only or hypothetical. Whole-catalogue counts are split-agnostic. Train and validation counts are label counts only; the test partition was not read, and no model was fitted. Figures are Cell D unless stated; other cells are in [README.md](README.md) and `outputs/`.

## 1. P3: class-conflict entities count as presence-positive (draft v3.2): needs your sign-off

Built: [Policy v3.2 draft](../../Policies/yso_classification_policy_v3_2.md) and [`Runs/2026-11-28_presence_label_v3_2/`](../2026-11-28_presence_label_v3_2/README.md) (DRAFT, not frozen). 24 tests pass; every claim in the policy's verification list passes on the real inputs.

| Cell | Presence 1 (v3.1 → v3.2) | Null (v3.1 → v3.2) | Null → 1 | S3 0 → 1 | S3 null → 1 |
|---|---:|---:|---:|---:|---:|
| A | 3,129 → 3,134 | 1,114 → 1,109 | 5 | 5 | 0 |
| B | 3,656 → 3,704 | 668 → 620 | 48 | 44 | 4 |
| C | 3,742 → 3,789 | 570 → 523 | 47 | 45 | 2 |
| D | 3,732 → 3,782 | 596 → 546 | 50 | 47 | 3 |

- The zero class, `mean_class`, `binary_class`, `N_I`, `N_II`, `N_YSO` and the 13 UKIDSS-only nulls are unchanged (verified, byte-identical as text).
- Audit: 72 accepted Cell D class-conflict entities reproduced. The audit's 266 "conflict-only clumps flipped to 0 in S3" is a correct count of v3.1 clumps with null reason `conflict`, but only 47 of the 266 contain a class-conflict entity (the other 219 carry `discordant_selection`, `branch_disagreement` or `classification_conflict_yso_vs_contaminant`).
- Presence rows added (Cell D, buffer 0): train +28 (10,851 → 10,879; base rate 21.19% → 21.39%), validation +5 (2,774 → 2,779; 20.58% → 20.73%). Other cells and buffers: `outputs/p3_v3_2_presence_rows_train_validation.csv`.

Decisions:
1. **Approve counting count-eligible `classification_conflict_class` entities as presence-positive?** yes / no.
2. **S3 reading.** The prompt says S3 "must never flip conflict-only clumps to 0". This draft applies that to class-conflict clumps, and S3 still flips clumps whose only conflict is one of the other three labels (219 in Cell D), because otherwise S3 equals the primary label. Confirm, or ask for the stricter reading (S3 never 0 for any conflict-only clump): yes (as drafted) / stricter.
3. **Authorize a model-ready assembly v3 that consumes the v3.2 labels** (not built; presence rows would change in train and validation): yes / no / later.

## 2. P2: restrict `has_in_radius_candidate` to GLIMPSE–AllWISE candidates?

548 native Class I/II detections are excluded from counting because they are `unmatched_under_policy` with an in-radius candidate. They split into:

| Group | Entities | Clumps | Meaning |
|---|---:|---:|---|
| (i) `GW_candidate_count_within_radius > 0` | **321** (182 GLIMPSE, 139 AllWISE) | 312 | cross-survey G–W ambiguity within 2.0″; unaffected by any UKIDSS question |
| (ii) `GW == 0` and `GU > 0` | **218** (all GLIMPSE; 152 Class II, 66 Class I) | 217 | vetoed only by a UKIDSS star within 1.0″ |
| (iii) `GW == 0`, `GU == 0`, `UW > 0` | **9** (all AllWISE) | 9 | vetoed only by a UKIDSS star within 1.2″ |
| remainder | 0 | | |

Only 227 of the 548 (41%) are UKIDSS-only vetoes (218 + 9, identical in all four cells); the audit's "547–622" are the totals across cells (A 621, B 547, C 622, D 548).

Hypothetical effect of restricting the flag to GW (not applied): 226 clumps contain a freed entity. Against v3.1, **151 clumps go presence null → 1** (150 against the draft v3.2), 75 are already 1, and none is 0. For the class tasks, 151 clumps gain a defined `mean_class` and `binary_class`, 15 existing `binary_class` values and 42 `mean_class` values change.

Decision: **restrict `has_in_radius_candidate` to GW?** yes (both (ii) and (iii)) / yes for (ii) only / no (keep as is). Needs a new upstream run (new classification and Evo-Stats outputs, then a new presence run); the UKIDSS-only null rule is not touched either way. Consideration for you: UKIDSS has no classification branch, so a UKIDSS neighbour does not change a source's class, but the in-radius flag was designed to mark possible match ambiguity, which UKIDSS neighbours can also indicate.

## 3. P1: should unclassifiable zeros be masked to null?

Presence-zero clumps with at least one GLIMPSE/AllWISE detection but nothing classified:

| Cell | Zeros | `N_classified == 0` | `N_eligible_non_excess == 0` |
|---|---:|---:|---:|
| A | 13,353 | **1,678** (12.6%) | 1,835 |
| D | 13,268 | **1,007** (7.6%) | **1,122** (8.5%; 115 have only classified contaminants) |

Both match the audit. B and C: 1,051 / 1,170 and 1,023 / 1,142.

In the model-ready assembly v2 (train and validation only), Cell D, buffer 0:

| Split | Presence rows | Zeros | Zeros with `N_classified == 0` | with `N_eligible_non_excess == 0` | Base rate / without the `N_classified == 0` zeros |
|---|---:|---:|---:|---:|---|
| train | 10,851 | 8,552 | 598 | 661 | 21.19% / 22.42% |
| validation | 2,774 | 2,203 | 181 | 201 | 20.58% / 22.02% |

Cell A, buffer 0: train 921 and validation 250 zeros with `N_classified == 0`. Buffers 1 and 5 differ by a handful (`p1_train_validation_label_counts.csv`). The flagged clump lists with train/validation flags are in `outputs/p1_unclassifiable_zero_clumps.csv`, so the later rerun can compute the with-and-without metric sensitivity. No metric was computed here.

Decision: **mask these zeros to null?** no (keep) / mask `N_classified == 0` (D: 1,007; A: 1,678) / mask the broader `N_eligible_non_excess == 0` (D: 1,122; A: 1,835) / report as a sensitivity column only. Masking removes presence rows from train and validation (Cell D buffer 0: 598 and 181 for the narrower rule), changes the base rate by about 1.2 to 1.4 points, and would need a v3.3 policy amendment. Note this is separate from the preserved 13-clump UKIDSS-only rule, which is not touched.

## 4. P4: restore the deleted U–W edges in cells C and D?

The hub rule deletes 481 (C) and 480 (D) of the 495 gated U–W edges. Most (451 C, 431 D) sit in triangles and change nothing. The rest disconnect a chain: **30 components in C and 49 in D**, all three-member chains (no four-member G1–U1–W1–G2 chains occur): **22 (C) / 42 (D)** are G–U–W chains whose G–W edge failed or is absent (splitting into an accepted G–U pair plus an AllWISE singleton), and **8 (C) / 7 (D)** are U–W–G chains whose G–U edge failed or is absent (splitting into an accepted G–W pair plus a UKIDSS singleton). Without the deletion they would be `held_unresolved` (as in cells A and B), with each member a separate non-counted native entity.

Affected native Class I/II detections: C 9 (8 now count-eligible, in 8 clumps), D 7 (6 count-eligible, in 6 clumps). The reconstruction reproduces the frozen accounting exactly. Restoring the edges (hypothetical) would turn the Cell D count-eligible YSOs into held ones: **6 clumps would go presence 1 → null in D** (4 of 8 in C).

Decision: **restore the U–W edges?** no (keep; effect is 6 clumps in D) / yes (needs a new upstream run). The effect is small either way.

## 5. P5: overlays and chi-square

The frozen October blinded-review ellipse overlay is drawn along ICRS axes and with PA mirrored, so it is rotated by about 60° to 63° from the Galactic-frame ellipse the filter actually used (the filter itself is correct). The offset chi-square multiplies an already on-sky east sigma by cos(dec) again (inflation at most 1.20 for the parent-clump declinations). Corrected helpers with astropy-based tests are in `scripts/p5_geometry.py`; the frozen scripts and outputs are untouched.

Decisions: **(a)** regenerate the blinded-review overlays with the corrected helper? Only needed if those review images are used again. **(b)** Confirm from the AllWISE and GLIMPSE column documentation that `sigra` and `dra` are on-sky arcsec (assumed); if they are coordinate-RA arcsec, the frozen code was correct and `sigma_east_in_ra_coordinate_units=True` is the right switch.
