# Week 8 progress reconciliation

Authoring agent/tool: Codex primary assistant.
Model / reasoning effort: unknown / unknown.
Date: 2026-11-20 (Asia/Singapore).
Source chat/session: 01a1dee8-befe-7b92-b92e-fa9887ad9cc9.
Contributors and roles: primary assistant inspected project files, saved decision chats and live ClickUp tasks; no new implementation contributor.
Independence: progress reconciliation by the supervising integration reviewer, not independent scientific validation.
Attribution evidence: current tool/read/write records; saved user and assistant messages in the named chats below.
Revision history: 2026-11-20, Codex primary, initial reconciliation correcting the prior seven-item outstanding-work list.

## Corrected assessment

The previous answer overstated the backlog by listing broad workstreams as though their decisions and implementation were all still outstanding. Several are complete for the provisional baseline. Old status prose also predates newer artifacts: the ML assembly review's outstanding-splits note is superseded by the accepted spatial construction, and the v3 README's claim of no Codex review is superseded by the 10 November review.

| Previously listed workstream | Supported current status |
|---|---|
| Label validity | Substantial software/arithmetic and bounded representative-source checks exist; scientific acceptance is still pending in the v2 documentation and Week 6 task. Current v3 code retains the preservation-gate defect. S1 policy/provenance issues remain documented. Do not restart all validation or claim existing targets were found wrong. |
| Prediction tasks | Presence and conditional mean-class definitions, zero/null semantics, secondary binary target and task masks are already implemented. The primary cell/label variant for a training experiment is not selected by the assembly. This is a narrow configuration decision, not a need to invent the tasks again. |
| Scientific feature audit | Main information-family decisions were made in the Feature audit chat and implemented in the reviewed 27-column allowlist. Exclude YSO-derived counts/fractions/photometric summaries and target-construction diagnostics; retain agreed clump photometry and SED quantities. Elia evol_flag was investigated and retained as a categorical predictor. Missingness and sentinel cleaning are recorded. A separate empirical test of regional missingness shortcuts was not located; this does not erase the completed provenance/inclusion work. |
| Cold-material ablation | No dedicated cold-material matrix was located, but the user explicitly said information-family testing belongs to ablations in later weeks. Treat as deferred study scope, not a fresh immediate prerequisite. The old ClickUp text still includes it; X_core is not a cold-only set. |
| Sample and split | Complete for the versioned provisional baseline: accepted 17,596 parents, explicit image/support exclusions, chosen geographic sections, three training-side buffers, shared-identity screen, fixed held-out memberships, cutouts and joined feature/label exports. Selecting a headline buffer for an experiment is separate from having completed the split design and implementation. |
| Partition assessment | Descriptive label distributions and coverage/exclusion counts already exist in spatial outputs/summary_counts.json for each buffer, section and cell. Mean-class and support distributions are included. The assembly additionally reports target eligibility. A readable interpretation or additional distribution-shift/missingness analysis would extend this work, not establish that class balance was never checked. |
| Manuscript | Partial notes exist, including parent selection and matching. Catalog Features and Image Inputs, Label Uncertainty and Input–Target Dependence, Region-Aware Training/Validation/Test Splits, and Leakage Controls still contain placeholders in the located draft. These sections remain incomplete. |

## Evidence inspected

- Saved chat **Feature audit**, ID `01a1da71-938a-7703-a5b0-3d697e36a602`: user exclusions and inclusion preferences; research on evol_flag and SED inputs; approval to assemble the dataset; explicit statement that information-family ablations belong to later weeks; decision to compare all eligible features with training-fold Boruta and discard SHAP.
- Saved chat **Review region-aware data splits**, ID `01a1c915-5f15-7922-a078-f91846d2d04d`: user chose layout A, approved construction and training-side buffers; final construction verification and counts.
- Saved chat **Assess zero-YSO clumps and leakage**, ID `01a1c4cc-61ba-7cb1-885a-d57702e2fd93`: operational presence versus undefined zero-support mean, plus executed v3 review.
- [ML assembly review](2026-11-15_codex_ml_dataset_v1_review.md), [spatial construction review](2026-11-15_codex_spatial_dataset_construction_review.md), [integration review](2026-11-15_codex_model_ready_assembly_review.md), and [v3 review](2026-11-10_codex_presence_label_v3_review.md).
- [Spatial summary](../Runs/2026-11-15_spatial_datasets_v1/outputs/summary_counts.json), [assembly summary](../Runs/2026-11-15_model_ready_assembly_v1/outputs/assembly_summary.json), and the existing v1 representative-source validation report. All 54 current assembly CSV hashes matched their recorded hashes in this inspection; full scientific validation and model training were not rerun.
- `Paper/Drafts/Oct-26-2026 (notes draft).tex`, especially the methods and evaluation placeholders.
- Live [Week 8 task](https://app.clickup.com/t/123jdbamvkr): **in progress**, not the formerly observed not-started status; description unchanged and no comments/checklists/subtasks. Live [Week 6 task](https://app.clickup.com/t/123jdbamvkf): **just begun**, with scientific-validation items unchecked in its description. ClickUp alone is not proof of scientific completion or incompletion; the code/docs above supply corroborating evidence.

## Actual next work

Reconcile the specific unresolved label-policy/validation issues, select the primary label configuration when configuring training, and finish the corresponding manuscript prose. Consolidate existing decisions and partition summaries instead of asking the user to repeat settled choices or rebuilding the data. Keep deferred ablations separate. No task status, historical review, scientific policy, data output or implementation was changed by this reconciliation.
