# Presence labels v3.2 (SIGNED OFF 2026-11-29; frozen)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment; not independently verified) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-28.
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session).
Contributors and roles: Claude Sonnet subagent wrote the policy draft, the builder (copied from the v3.1 builder and modified), the tests, this README and ran everything in this directory. The user directed P3 (class-conflict entities count as presence-positive; mean and binary class untouched; UKIDSS-only null rule preserved) in the 2026-11-28 remediation prompt, drafted by Antigravity (session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e) from its independent audit at the user's request. The Claude primary assistant relayed the brief. The v3.1 implementation credit (Codex subagent `/root/presence_revision`, gpt-6.2-sol, high) stays with the [frozen v3.1 run](../2026-11-21_presence_label_v3_1/README.md), from which `scripts/presence_label_v3_2.py` is derived.
Independence: same-agent drafting, implementation, tests and verification. Not an independent review and not a scientific validation.
Attribution evidence: spawn brief and write records of the current session. Model identifier from the subagent's own environment statement. `Reviews/AUTHORSHIP.md` was not edited (this task may write only inside the new run, policy and diagnostics paths); the supervisor should add the index entry.
Revision history: 2026-11-28, Claude Sonnet subagent: initial version. 2026-11-29, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; requested xhigh, not verified), spawned by the Claude Code primary assistant (claude-opus-5-5, session `0e292da3-fc25-47b4-8541-9c6bec4d61b9`): recorded the user's sign-off (decision: "sign off version 3.2", same session), re-ran this run's test suite (24 passed), recomputed every output from the frozen inputs and confirmed all ten files byte-identical to the published ones, and wrote `FROZEN.json` (SHA-256 of `outputs/`, `scripts/`, `tests/`, `config.json` and the signed-off policy). Edited in this README only: the title status, the status banner, this revision entry, the "DRAFT" notice in the Files section and an update note in the last Limits bullet. **No output, script, test or config byte changed.**

> **Status: SIGNED OFF by the user on 2026-11-29 and FROZEN** (`FROZEN.json`, recorded 2026-11-29, reason "user sign-off"). [Policy v3.2](../../Policies/yso_classification_policy_v3_2.md) was signed off in session `0e292da3-fc25-47b4-8541-9c6bec4d61b9`; its rule text is unchanged from the draft (the sections "Decision requested" to the sign-off checklist, and "Limits", are byte-identical to the committed draft). Round 3 consumes these labels (model-ready assembly v3: `Runs/2026-11-29_model_ready_assembly_v3/`; image catalogue inputs: `Runs/2026-11-29_image_catalogue_inputs_v3_2/`). Round 2 and its save-run stay on v3.1.
> The outputs below are exactly the 2026-11-28 outputs (re-verified on 2026-11-29). No v3.1 file, frozen run or model was changed, and no model was trained or scored on these labels at the time of freezing.
> `outputs/provenance.json` records the draft-time SHA-256 of the policy and of this README; both were edited on 2026-11-29 (status text only) and `FROZEN.json` holds the post-sign-off hashes. Every other hash in `provenance.json` was re-checked on 2026-11-29 and matches.
>
> Original draft status (kept for the record): DRAFT. Not frozen. Awaiting user sign-off.

## What changed, and what did not

For the **presence task only**, a clump whose evidence of a YSO is a count-eligible `classification_conflict_class` entity (the GLIMPSE I and AllWISE branches both select the entity as a YSO and disagree only on Class I versus Class II) now gets `has_detected_yso = 1` instead of null. `has_detected_yso_s3_no_conflict_exclusion` is 1 for those clumps and is never 0 for them.

Unchanged and verified: `mean_class`, `binary_class`, `N_I`, `N_II`, `N_YSO` (byte-identical to v3.1 as text, in every cell); the zero class; the three other conflict labels (`branch_disagreement`, `discordant_selection`, `classification_conflict_yso_vs_contaminant`), which still withhold a clump with no accepted positive; the held-native exclusion; the historical S0/S1 columns; and **the v3.1 rule that clumps with no GLIMPSE I and no AllWISE detection (13 UKIDSS-only parents) get `has_detected_yso = null`** (`5044, 5095, 7882, 7930, 7934, 8468, 21187, 23031, 25525, 26470, 27181, 28191, 29136`, null with reason `insufficient_evidence_no_glimpse_wise` in primary and S3, every cell).

The builder was copied from the v3.1 builder (`Runs/2026-11-21_presence_label_v3_1/scripts/presence_label.py`, SHA-256 `f4dfbfd30cf23429dea818fdf7f6c4326291ef1e596d453eb1a29b6c76d81666`, re-verified against the v3.1 receipt at run time) and modified: new per-clump counts (`N_conflict_class_entities`, `N_conflict_class_eligible_entities`, `N_conflict_other_entities`, `N_YSO_presence`), the amended rule, a v3.1-versus-v3.2 comparison and a transition table. It still reproduces the frozen v3 baseline, every carried count and the v2 and Evo-Stats statistics before applying the rule, and publishes only if every check passes.

## Results (verified by the run)

| Cell | Presence 1 (v3.1 → v3.2) | Presence 0 | Presence null (v3.1 → v3.2) | Null → 1 | S3 0 → 1 | S3 null → 1 | Class-conflict entities (clumps) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 3,129 → 3,134 | 13,353 | 1,114 → 1,109 | 5 | 5 | 0 | 8 (8) |
| B | 3,656 → 3,704 | 13,272 | 668 → 620 | 48 | 44 | 4 | 69 (70) |
| C | 3,742 → 3,789 | 13,284 | 570 → 523 | 47 | 45 | 2 | 65 (66) |
| D | 3,732 → 3,782 | 13,268 | 596 → 546 | 50 | 47 | 3 | 72 (73) |

- Only clumps with at least one linked class-conflict entity change (checked against an inventory taken straight from the v2 entity and link tables, sharing no code with the rule). Every change is null → 1 in the primary label. The zero class is identical to v3.1.
- Cell D null → 1: 47 had reason `conflict` and 3 `possible_yso_unresolved;conflict`. Another 23 clumps with a class-conflict entity were already 1.
- Null reasons after v3.2, Cell D: possible-YSO unresolved only 310, conflict only 219, both 4, no GLIMPSE/AllWISE 13.
- All class-conflict entities in all four cells are accepted and count-eligible, so the clause that treats a non-eligible one as unresolved changes no label here (it is covered by a synthetic test).
- S3 changes (v3.1 → v3.2), Cell D: 1 3,732 → 3,782; 0 13,534 → 13,487; null 330 → 327. S3 is never 0 for a clump with a count-eligible class-conflict entity and is never below the primary label.

### Reconciliation with the audit (Cell D)

- **72 accepted class-conflict entities: reproduced** (72 entities, all accepted and count-eligible, linked to 73 clumps through 74 entity–clump links).
- **266 conflict-only clumps flipped to 0 in S3: reproduced as a count, but not attributable to P3.** 266 is the number of v3.1 clumps with null reason `conflict`, all of which v3.1 S3 sets to 0. Only 47 of them contain a class-conflict entity (one of the 47 also carries another conflict label); 219 carry only `discordant_selection`, `branch_disagreement` or `classification_conflict_yso_vs_contaminant`. v3.2 changes the 47 (S3 0 → 1) plus 3 held-native clumps (S3 null → 1), and leaves the 219 as they were. The audit's wording folds all four conflict labels into P3.

## Files

- `scripts/presence_label_v3_2.py`, `config.json` (expected counts, audit figures, authorship, v3.1 script hash), `tests/`.
- `outputs/cell_{A-D}_presence_labels.csv`: 17,596 rows per cell. All v3.1 columns in the v3.1 order, then `N_conflict_class_entities`, `N_conflict_class_eligible_entities`, `N_conflict_other_entities`, `N_YSO_presence`. Signed off 2026-11-29; these are the presence labels for round 3 (frozen, see `FROZEN.json`).
- `outputs/v3_1_to_v3_2_transitions_by_clump.csv`: every clump whose primary label, S3 label or null reason differs from v3.1 (cell, clump, v3.1 and v3.2 label, reason and S3, `primary_transition`, `s3_transition`, class-conflict and other-conflict counts). `outputs/transition_summary.csv` groups them.
- `outputs/presence_summary.csv` (v3.2 and v3.1 counts side by side, plus the historical S0/S1), `outputs/zero_to_null_by_clump.csv` (the 13 UKIDSS-only clumps, as in v3.1), `outputs/verification.json`, `outputs/run_summary.json`, `outputs/provenance.json` (SHA-256 of every input, script, test and output, and of the v3.1 files), `outputs/tests.log`.

## Tests

`tests/test_presence_label_v3_2.py` has 13 tests: every branch of the amended rule, S3 never 0 for a class-conflict clump, other conflicts unchanged, held-native plus class-conflict, a non-eligible class-conflict entity not counted, mean and binary class untouched, the UKIDSS-only null guardrail, config consistency, and a read-only recomputation of all four cells from the frozen inputs against the full verification list. `tests/test_v3_1_suite_against_v3_2.py` runs the **11 existing v3.1 tests unchanged** against the v3.2 code (the frozen test file is read from its own location and hash-checked; only its `SCRIPT = ...` line is substituted at run time). 24 tests, no skips; the log is `outputs/tests.log`. With no class-conflict entity the v3.2 code reproduces v3.1 exactly, which the v3.1 suite confirms.

## Reproduce

Run from the project root (a few minutes; the run fingerprints about 0.4 GB of inputs).

```sh
export PYTHONDONTWRITEBYTECODE=1
log=$(mktemp)
nice -n 10 /Users/vold/opt/anaconda3/bin/python3 -m pytest -p no:cacheprovider -v -rA --no-header Runs/2026-11-28_presence_label_v3_2/tests > "$log" 2>&1 &&
nice -n 10 /Users/vold/opt/anaconda3/bin/python3 Runs/2026-11-28_presence_label_v3_2/scripts/presence_label_v3_2.py --tests-log "$log"
```

## Limits and open questions

- The S3 definition is an interpretation: the remediation prompt says S3 must never flip conflict-only clumps to 0; this run applies that to class-conflict clumps and leaves S3's flipping of the other three conflict labels intact, because otherwise S3 would equal the primary label. The policy lists this as a sign-off item.
- A presence 1 from a class-conflict entity has null `mean_class` and `binary_class`, so those rows stay out of the class tasks. Counting the extra positives raises the presence base rate slightly (Cell D training rows, buffer 0: 21.19% → 21.39%; validation: 20.58% → 20.73%; see `../2026-11-28_upstream_label_diagnostics_v1/outputs/p3_v3_2_presence_rows_train_validation.csv`).
- No scientific validation, completeness, physical-membership or model-performance claim is made. The class-conflict positives are two selections that share 2MASS-linked inputs agreeing, not independent confirmation.
- The model-ready assembly would need a new version to consume these labels. That was not built in this run. [Update 2026-11-29: built as `Runs/2026-11-29_model_ready_assembly_v3/`.]
