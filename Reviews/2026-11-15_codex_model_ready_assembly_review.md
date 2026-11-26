# Feature and regional split integration: implementation review

Authoring agent/tool: Codex primary assistant, local scientific Python and API tools.
Model / reasoning effort: unknown / unknown for primary reviewer.
Date: 2026-11-15 (Asia/Singapore).
Source chat/session: unknown.
Contributors and roles: Codex subagent `/root/integration_builder`, explicitly configured `gpt-6-luna` with `high` reasoning, implemented the builder, tests, exports and README. Primary assistant specified scope, inspected code, returned corrections and performed independent output readback.
Independence: supervising implementation review by a separate agent from the code author; not independent of the design and not scientific label validation.
Attribution evidence: current chat, explicit spawn configuration, tool execution and write records.
Revision history: 2026-11-15, Codex primary, initial implementation review.

## Scope

The new [assembly](../Runs/2026-11-15_model_ready_assembly_v1/README.md) joins the existing cleaned 27-feature matrix and nine-feature core subset to the accepted spatial partitions by clump ID. It retains all four label cells, three buffer settings, nullable primary and alternate presence labels, task eligibility masks, separate diagnostics and image pointers. It neither chooses a primary scientific configuration nor fits a model or data-dependent preprocessing.

## Corrections returned to the implementation author

- Replaced feature columns inferred from current file headers with an explicit allowlist; checked core schema and values against the corresponding eligible predictors.
- Rejected malformed numeric labels and fractional/nonfinite counts instead of silently coercing them to missing values.
- Required exact parent/master membership and order, exact partition membership against master include flags, and complete ID-based source comparisons.
- Compared all label and diagnostic fields across original v3 tables, aligned labels, master and partitions; checked primary class statistics against Evo-Stats.
- Checked actual image file existence and image-pointer equality by ID.
- Distinguished verified historical hashes from newly fingerprinted inputs and supported repeat builds outside the workspace.
- Required deterministic provenance-summary ordering after the repeat build exposed set-iteration ordering differences.

## Verification

Primary preflight verified all 20 ML output hashes, six ML source hashes and all 21 spatial provenance input hashes. The ML and spatial outputs share exactly 17,596 accepted parent IDs. All five Evo-Stats primary support/target fields match the original presence tables for A–D.

Primary output readback did not import the new builder. Across every exported partition it reconstructed feature row selection from the original row index and checked every cleaned X/core value, all 15 original label/diagnostic fields per cell, all three task masks, exact IDs/order, image pointers and actual file existence. All passed. Counts are saved in [primary readback evidence](2026-11-15_codex_model_ready_assembly_evidence/primary_readback.json).

Final acceptance: passed for the integration scope. The primary reviewer reran all 11 synthetic tests after the final correction ([test log](2026-11-15_codex_model_ready_assembly_evidence/pytest_final.txt)). An independent CLI rebuild into a temporary directory produced byte-identical copies of all 54 CSV exports and the summary JSON. All recorded current input, code, test and output hashes verified ([final receipt](2026-11-15_codex_model_ready_assembly_evidence/final_verification.json)).

| Training buffer | Train | Validation | Test |
|---|---:|---:|---:|
| 0 arcmin | 11,217 | 2,855 | 3,433 |
| 1 arcmin | 11,199 | 2,855 | 3,433 |
| 5 arcmin | 11,144 | 2,855 | 3,433 |

These are shared export counts before target masks. Null labels are not imputed. Validation/test membership remains fixed and training membership is nested across buffers. Each configuration has one row per retained clump, not one row per cell variant.

## Interpretation and limits

This is a provisional modeling assembly using the existing initial feature allowlist. Feature availability for a particular scientific task still requires the corresponding experiment definition. `evol_flag` is a categorical predictor in the inherited matrix, not the YSO target. Missing features remain missing; future imputation, scaling and learned feature selection must be fitted within training folds.

Presence zero means no selected YSO under the provisional scheme, not physical starlessness. Average class is the composition statistic `(N_I + 2*N_II)/N_YSO`, undefined at zero support; it is not a measured age. Upstream label-policy issues and scientific validation remain unresolved. This integration verifies preservation and arithmetic, not the truth of source classifications or physical membership. The geographic holdout retains its existing construction and interpretation limits.
