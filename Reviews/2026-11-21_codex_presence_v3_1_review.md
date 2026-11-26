# Presence v3.1 and downstream assembly implementation review

Authoring agent/tool: Codex primary assistant.
Model / reasoning effort: unknown / unknown.
Date: 2026-11-21 (Asia/Singapore).
Source chat/session: 01a1dee8-befe-7b92-b92e-fa9887ad9cc9.
Contributors and roles: user authorized the scientific amendment; primary assistant recorded the policy, directed implementation, reviewed code and wrote the independent readback checks. Codex subagent `/root/presence_revision` implemented the revised label builder and tests; `/root/downstream_revision` implemented the revised model-ready builder and tests. Both subagents were explicitly configured as `gpt-6.2-sol`, reasoning `high`; the previously requested GPT-6 Luna model was unavailable in this session and the substitution was disclosed.
Independence: internal supervising implementation review. Primary did not author the production builders, but specified their scope and returned corrections. Not independent scientific validation of classifications, completeness or physical association.
Attribution evidence: current chat, explicit spawn configuration and tool/write records. Historical implementation authors remain separately credited in the original artifacts.
Revision history: 2026-11-21, Codex primary: initial review and completed independent label/export readback; corrections returned to implementation authors before acceptance.

## Scope and rationale

The user approved a minimum source-availability requirement: no associated GLIMPSE I or AllWISE detection means null presence. UKIDSS-only sources alongside mid-infrared detections do not cause exclusion. Existing accepted-positive and held-native/conflict rules remain; mean class, binary class and source counts remain unchanged. Null is a task-specific exclusion, not deletion from the catalogue or spatial partition.

The corrected scientific wording is in [policy v3.1](../Policies/yso_classification_policy_v3_1.md). Dutta et al.'s inability to separate Class I/II from JHK does not imply inability to identify any candidate YSO. No NIR-only selection route is adopted here; the new presence exclusion is our study choice. Recorded GLIMPSE/WISE detections do not guarantee branch eligibility, coverage or completeness. Therefore zero remains an operational non-detection rather than a confirmed negative.

## Implementation design

- [Presence revision](../Runs/2026-11-21_presence_label_v3_1/README.md) reconstructs source availability from raw source–clump associations and checks it against the native detection ledgers and entity links. It reproduces the historical primary label baseline before applying the amendment.
- Carried counts and evolutionary targets are checked against both v2 and historical v3, with fatal failures before publishing new outputs. The old gate-defective script remains unchanged as historical evidence; the revised execution path enforces the repaired gate.
- S0/S1 columns are retained as explicitly historical exploratory outputs, not newly imposed eligibility criteria. S3 is revised to retain the new minimum-detection requirement.
- [Assembly v2](../Runs/2026-11-21_model_ready_assembly_v2/README.md) verifies and reproduces the historical assembly into a separate staging location, then applies only the authorized label/eligibility changes. It consumes the revised label authority without pretending that frozen ML/spatial label snapshots were updated.
- Historical policy/run hashes are preserved. The old executed-policy hash and the current amended historical-policy hash are recorded separately; neither is rewritten to conceal the difference.

## Review and verification

Status: accepted for this implementation scope. Full primary readback passed for every cell and all nine partition/buffer exports.

| Cell | Presence 1 | Presence 0 | Null |
|---|---:|---:|---:|
| A | 3,129 | 13,353 | 1,114 |
| B | 3,656 | 13,272 | 668 |
| C | 3,742 | 13,284 | 570 |
| D | 3,732 | 13,268 | 596 |

Exactly the same 13 primary zeros become null in each cell, as independently derived from the raw association table. Training loses two presence-eligible rows (`21187`, `23031`), validation six (`5044`, `5095`, `7882`, `7930`, `7934`, `8468`), and test five (`25525`, `26470`, `27181`, `28191`, `29136`) at each of the three buffers. All parent/partition rows remain. Source inventory contains no completely empty parents and no exactly-singleton UKIDSS-only parents.

The 42 existing v3/assembly-v1 tests passed before the new execution. Early review returned a Python 3.9 hashing compatibility issue and incomplete revised-provenance validation to the downstream author for correction. The primary also required the presence run date to follow the client-approved date and a regression proving failed integrity checks prevent publication.

Both corrections were inspected in the final code. The primary reran the revised suites together: **29 passed** (11 label tests, 18 assembly tests). This includes the public-run regression where a carried mean mismatch leaves prior published bytes intact, despite unchanged presence counts. The current execution path now rejects the previously nonfatal preservation defect.

The primary independently compared all four full label vectors and every inherited column, including null reasons, S3, counts and evolutionary targets. New survey-specific association counts were recomputed from the raw association table. Every target and eligibility mask in all nine exports was compared by ID to the revised authority. The 36 feature, ID and cutout-reference exports are byte-identical to v1. All 124 fingerprinted historical files remained unchanged. Primary separately verified all 56 revised presence input hashes and nine output hashes. The implementation author also reported an isolated repeat with byte-identical 54 CSVs and summary; primary repeat verification is recorded separately in the evidence directory.

Primary readback script: [verify_revision.py](2026-11-21_codex_presence_v3_1_evidence/verify_revision.py). It imports neither new builder. Historical baseline fingerprints cover 124 relevant code, configuration, documentation, CSV and JSON files; large image cutouts are not rehashed by that inventory.

The primary's own isolated repeat build also passed: all 54 CSVs and the assembly summary were byte-identical, with summary SHA-256 `93ab5cc9952fdafa8d4d4f95c4742b303f4da57126a0f0c1615628b63ad618de`. All 66 revised-lineage fingerprints recorded by the assembly matched current files.

Machine-readable results: [independent_readback.json](2026-11-21_codex_presence_v3_1_evidence/independent_readback.json), [test_results.json](2026-11-21_codex_presence_v3_1_evidence/test_results.json), and [repeat_build.json](2026-11-21_codex_presence_v3_1_evidence/repeat_build.json).

## Claim limits

This revision does not retrain models, reclassify photometry, select a primary positional cell or buffer, or settle all upstream scientific validation. It implements the user-approved target definition and verifies its propagation. Original ML/spatial/v1 assembly files intentionally retain their old labels. Use the new model-ready assembly for this amended presence task.
