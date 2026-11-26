# Model-ready assembly v2 with v3.1 presence labels

Codex subagent `/root/downstream_revision` implemented the assembly and its regression tests with `gpt-6.2-sol` at high reasoning effort on 21 November 2026 in chat `01a1dee8-befe-7b92-b92e-fa9887ad9cc9`. The user selected the label policy and the parent Codex assistant directed implementation and separately reviews it. The [frozen assembly v1](../2026-11-15_model_ready_assembly_v1/README.md) retains its original attribution.

Use these exports when applying [presence policy v3.1](../../Policies/yso_classification_policy_v3_1.md) to the existing spatial partitions. All 13 affected clumps stay in the partition rows and change from presence zero to null in each of cells A–D. The presence mask excludes those rows for the presence task only. Mean class, binary class and their eligibility masks are preserved. The v1 assembly, the ML dataset v1 and the spatial dataset v1 retain their historical v3 labels.

## Outputs

Each train, validation and test partition has six aligned CSVs at each of the 0, 1 and 5 arcmin training buffers. The 36 `X`, `X_core`, `ids` and `cutouts` CSVs match the frozen v1 assembly byte-for-byte. The nine `y` files retain the v1 schema and add the revised primary presence, revised S3 sensitivity and updated primary presence mask. S0 and S1 remain historical v3 scenarios. The nine `diagnostics` files carry the new null reason `insufficient_evidence_no_glimpse_wise` and five per-cell detection/entity counts from v3.1. The observed-detection counts describe the source inventory in the adopted ellipse. They do not measure completeness, and should remain outside predictor matrices.

The presence eligibility change is −2 training, −6 validation and −5 test per cell at every buffer. A presence zero means the clump met the v3.1 minimum recorded detection and ambiguity criteria, and had no accepted Class I/II candidate under the implemented selection scheme. The mean and binary labels describe the class composition of accepted candidates. Assembly prepares aligned inputs and targets. Scientific validation and model fitting are separate work.

Cutout pointers remain relative to [the spatial run](../2026-11-15_spatial_datasets_v1/). Buffer and cell choices are kept as separate configurations.

## Rebuild and verify

Run from the workspace root with the same Python environment as the frozen assembly.

```bash
/Users/vold/opt/anaconda3/bin/python Runs/2026-11-21_model_ready_assembly_v2/scripts/build_assembly_v2.py
/Users/vold/opt/anaconda3/bin/python -m pytest -q Runs/2026-11-21_model_ready_assembly_v2/tests
```

The builder validates the pinned v1 summary and its recorded input, code and output hashes. It stages a full v1 rebuild to rerun the checks for the original feature, split, v3 label and cutout ancestry, then requires its summary and every CSV to reproduce v1. It verifies the v3.1 run’s source, code, policy and output hashes and successful verification receipt, checks the revised CSVs against frozen v3 by ID, then overlays the allowed presence changes. It preserves the frozen assembly’s original target precision and checks that no row or feature changes. Publication occurs after every validation succeeds. The optional `--output-dir` permits an independent rebuild. A complete existing output is accepted if every file matches the fresh build.

`outputs/assembly_summary.json` records both lineages, all 54 output hashes, the exact affected IDs in each partition and v1/v2 task counts for all four cells.

## Loading the presence task for one partition and cell

```python
from pathlib import Path

import pandas as pd

outputs = Path("Runs/2026-11-21_model_ready_assembly_v2/outputs")
stem = "train_buffer_0arcmin"
labels = pd.read_csv(outputs / f"y_{stem}.csv", dtype={"clump_id": "string"})
ids = pd.read_csv(outputs / f"ids_{stem}.csv", dtype={"clump_id": "string"})
features = pd.read_csv(outputs / f"X_core_{stem}.csv")
assert len(features) == len(ids) and ids.clump_id.equals(labels.clump_id)

mask = labels["cell_A__eligible_presence"]
X_task = features.loc[mask].reset_index(drop=True)
y_task = labels.loc[mask, "cell_A__has_detected_yso"].reset_index(drop=True)
ids_task = ids.loc[mask, "clump_id"].reset_index(drop=True)
```
