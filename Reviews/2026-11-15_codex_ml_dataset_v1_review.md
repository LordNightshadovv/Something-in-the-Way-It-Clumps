# ML dataset v1 implementation review

Authoring agent/tool: Codex, primary assistant.
Model / reasoning effort: unknown / unknown.
Date: 2026-11-15 (Asia/Singapore).
Source chat/session: unknown.
Contributors and roles: Codex subagent `/root/dataset_builder`, explicitly configured `gpt-6-luna`, reasoning `high`, implemented the builder, tests, outputs and documentation. Primary assistant specified the task, reviewed code, requested corrections, independently reconstructed outputs and authored this report.
Independence: separate reviewing agent from code author, but directed internal implementation review; not independent scientific validation.
Attribution evidence: current chat, explicit spawn configuration, tool execution and write records.
Revision history: initial review, 2026-11-15.

## Result and scope

The [catalogue assembly](../Runs/2026-11-15_ml_dataset_v1/README.md) passes the checks below. It preserves the accepted 17,596 parents and produces an explicit 27-column initial predictor matrix: eight catalogue physical/classification fields, derived Lbol/M, and eighteen photometry fields. It is not a final multimodal training dataset. No model, feature selection, imputation, scaling or train/test assignment has been performed.

YSO-derived counts, targets and diagnostics are outside the predictor matrix. All four source label files are byte-preserved, with separate ID-aligned copies. Morphology, quality flags, errors, upper limits and other descriptors are preserved separately; their absence from this initial matrix does not establish scientific ineligibility.

## Corrections requested and completed

- Included the agreed photometry in the baseline matrix rather than silently limiting it to physical properties.
- Required rowwise parent/Elia ID agreement; set equality alone could associate the wrong feature row with a label.
- Aligned labels by ID and retained original bytes separately.
- Corrected nullable label-count serialization and rerun provenance bookkeeping; output hashing now uses an explicit list without hashing a stale manifest into itself.
- Added finite-value and sentinel handling, and a documented rule for distance-independent Lbol/M from paired negative 1 kpc fiducial values only when no valid distance exists.
- Recorded the inconsistent row 23534 (listed distance, negative mass/luminosity) and withheld its mass, luminosity, diameter and ratio from physical predictors.
- Corrected emitted metadata schema descriptions and documented categorical fields and pending features.

## Verification executed by primary assistant

Eight tests passed, including join rejection, sentinel/ratio handling, shuffled labels and repeat-build output stability. Separately, without importing the builder, the primary assistant reconstructed all 27 predictor columns from the original Elia rows and compared them with the saved matrix, including missing values. All matched. There are 17,579 usable Lbol/M ratios and no infinities in the matrix.

All 17,596 raw catalogue joins matched by ID. All four aligned label tables matched their sources field by field, including nulls. Original label-copy hashes matched. All 20 listed output hashes, six source-input hashes, and builder/test hashes verified. The metadata manifest schema matched the actual CSV header.

Presence counts (zero / one / null): A 13,366 / 3,129 / 1,101; B 13,285 / 3,656 / 655; C 13,297 / 3,742 / 557; D 13,281 / 3,732 / 583.

## Remaining limits

Upstream classifications and projected associations remain provisional. This assembly does not resolve the existing v3 policy/S1/provenance issues or establish astrophysical truth. Presence zero means no selected candidate under the scheme, not physical starlessness. Source uncertainties and upper limits remain separate, not modeled as detections. Missing-data treatment must be learned only on training folds.

Gini measurements, CNN image preparation and frozen spatial partitions are outstanding. The dfwhm250 documentation discrepancy is retained as a limitation; that raw field is not a predictor. Existing catalogue diameters remain provided catalogue estimates. PMW morphology remains separate with its cross-catalogue association caveat. The initial feature matrix is therefore suitable for the next assembly/validation stage, not a claim of a finalized scientific benchmark.
