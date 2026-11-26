# Provisional model-ready assembly v1

**Implementation attribution**

- Authoring agent/tool: OpenAI Codex subagent `/root/integration_builder`
- Model and reasoning effort: GPT-6 Luna, high (assigned for this task)
- Date: 2026-11-15
- Source chat/session ID: unknown
- Contributor roles: Codex subagent implemented builder and synthetic checks; parent Codex assistant directed scope and performed primary implementation inspection
- Independence from implementation being reviewed: implementation documentation; no independent scientific review is claimed

This run combines the previously audited 27-column `X_eligible` table, its 9-column `X_core` subset, provisional target labels, and the existing spatial partitions. It prepares aligned files for modeling; it does not approve a scientific target or feature family, train a model, or resolve provisional label semantics.

## Outputs

For each of train, validation, and test, and for each spatial training buffer (0, 1, 5 arcmin), the run writes:

- `X_<partition>_buffer_<n>arcmin.csv`: 27 existing eligible feature columns, in the audited order.
- `X_core_<partition>_buffer_<n>arcmin.csv`: the physical-property subset of nine features.
- `ids_<partition>_buffer_<n>arcmin.csv`: `clump_id` and original `parent_order`, aligned row for row to both X matrices.
- `y_<partition>_buffer_<n>arcmin.csv`: all four cells’ primary labels (`has_detected_yso`, `mean_class`, `binary_class`), three alternate presence labels, and separate Boolean eligibility masks for each primary task. Labels remain nullable.
- `diagnostics_<partition>_buffer_<n>arcmin.csv`: count support and presence null reasons, kept out of X and y.
- `cutouts_<partition>_buffer_<n>arcmin.csv`: IDs, cutout paths and coverage metadata. Cutouts remain separate metadata and are not duplicated into training rows.

The files contain one row per clump per partition export. The same validation/test IDs recur at each buffer because only training membership changes; this does not duplicate rows within any individual export. Buffer 0/1/5 and cell A/B/C/D remain parallel choices. This run makes no primary scientific cell or buffer selection.

## Alignment and label contract

`row_index.csv` is the row-order authority for `X_eligible` and `X_core`. The builder joins each feature row to its `clump_id`, then indexes by the spatial partition’s IDs. It verifies the parent table and spatial master have the same 17,596 IDs in the same order; each partition’s ID order exactly matches its master include flag; all joins are complete; and no split overlaps or identity-screened component is exported. It also verifies the 0/1/5 training sets are nested and validation/test IDs stay fixed.

Each cell’s masks mean only that the corresponding saved value is non-null:

- `eligible_presence`: non-null `has_detected_yso` under provisional presence-label v3.
- `eligible_mean_class_regression`: non-null `mean_class`.
- `eligible_binary_class`: non-null `binary_class`.

The masks do not certify that a target is scientifically validated. A zero presence label means no YSO is selectable under that cell’s provisional scheme; it does not mean starless. Counts and null reasons are diagnostics only. No null is filled and no label is repaired. The builder rejects invalid domains, nonnumeric target values, fractional/negative counts, disagreement between `N_YSO` and `N_I + N_II`, invalid mean/binary-class relationships, and disagreement between v3, the ML run, the spatial master, and upstream Evo-Stats primary fields.

Features are copied from the audited cleaned matrices without further transformation. In particular, `evol_flag` remains a categorical predictor within the existing feature allowlist; this assembly does not endorse its scientific use for any target. No imputation, scaling, feature selection, leakage-derived feature creation, or training occurs. If a later model pipeline fits transformations or selects features, it must fit those steps on the training partition only and apply the fitted result to validation and test.

`cutout_file` values are paths relative to the spatial run directory `Runs/2026-11-15_spatial_datasets_v1/`; for example, `outputs/cutouts/clump_05036.fits`.

## Rebuild and verify

From the workspace root:

```bash
/Users/vold/opt/anaconda3/bin/python Runs/2026-11-15_model_ready_assembly_v1/scripts/build_assembly.py
/Users/vold/opt/anaconda3/bin/python -m pytest -q Runs/2026-11-15_model_ready_assembly_v1/tests
```

The builder checks the recorded source and output hashes from ML dataset v1 and relevant hashes in the spatial run, verifies the current Evo-Stats/v3/spatial target readbacks, checks all partition invariants, and checks actual cutout paths. `outputs/assembly_summary.json` records partition/task counts and verified input, implementation, test, and emitted CSV hashes. A changed upstream artifact requires the upstream run and its review to be refreshed before this assembly can proceed.

## Loading one task without losing alignment

```python
import pandas as pd

stem = "train_buffer_0arcmin"
ids = pd.read_csv(f"Runs/2026-11-15_model_ready_assembly_v1/outputs/ids_{stem}.csv")
X = pd.read_csv(f"Runs/2026-11-15_model_ready_assembly_v1/outputs/X_core_{stem}.csv")
y = pd.read_csv(f"Runs/2026-11-15_model_ready_assembly_v1/outputs/y_{stem}.csv")
cell = "A"
mask = y[f"cell_{cell}__eligible_presence"].astype(bool)
assert ids.clump_id.tolist() == y.clump_id.tolist() and len(ids) == len(X) == len(y)
X_task = X.loc[mask].reset_index(drop=True)
y_task = y.loc[mask, f"cell_{cell}__has_detected_yso"].reset_index(drop=True)
ids_task = ids.loc[mask, "clump_id"].reset_index(drop=True)
```
