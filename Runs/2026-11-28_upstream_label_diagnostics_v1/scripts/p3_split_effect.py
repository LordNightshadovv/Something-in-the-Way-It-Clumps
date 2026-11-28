#!/usr/bin/env python3
"""Read-only: how many presence rows the DRAFT v3.2 labels would add in the train and validation partitions.

Uses the published v3.1 and the draft v3.2 label tables (whole-catalogue, per clump) and the model-ready
assembly v2 train and validation ID files only. No test-partition file is read, no model is fitted and no
model metric is computed; the outputs are label counts and the label base rate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_p1_diagnostics as base  # noqa: E402  (shared paths, split file tables, sha256)

OUT = base.OUT


def effect_rows(cell: str, v31: pd.DataFrame, v32: pd.DataFrame, ids: dict) -> list[dict]:
    rows = []
    for (split, buffer), index in ids.items():
        old = v31.reindex(index)["has_detected_yso"]
        new = v32.reindex(index)["has_detected_yso"]
        added = old.isna() & new.notna()
        if (old.notna() & ~(old.eq(new).fillna(False))).any():
            raise ValueError("v3.2 changes a label that v3.1 had defined")
        rows.append({
            "cell": cell, "split": split, "buffer_arcmin": buffer,
            "presence_rows_v3_1": int(old.notna().sum()), "presence_rows_v3_2": int(new.notna().sum()),
            "presence_rows_added": int(added.sum()), "added_rows_all_positive": bool(new[added].eq(1).all()),
            "positives_v3_1": int(old.eq(1).sum()), "positives_v3_2": int(new.eq(1).sum()),
            "zeros_v3_1": int(old.eq(0).sum()), "zeros_v3_2": int(new.eq(0).sum()),
            "base_rate_v3_1": float(old.eq(1).sum() / old.notna().sum()), "base_rate_v3_2": float(new.eq(1).sum() / new.notna().sum()),
        })
    return rows


def main() -> None:
    ids = base.read_split_ids()
    rows = []
    for cell in base.CELLS:
        v31 = pd.read_csv(base.V31_OUT / f"cell_{cell}_presence_labels.csv", dtype={"clump_id": "string"}).assign(
            clump_id=lambda d: d["clump_id"].astype(str)).set_index("clump_id")
        v32 = pd.read_csv(base.V32_OUT / f"cell_{cell}_presence_labels.csv", dtype={"clump_id": "string"}).assign(
            clump_id=lambda d: d["clump_id"].astype(str)).set_index("clump_id")
        rows += effect_rows(cell, v31, v32, ids)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "p3_v3_2_presence_rows_train_validation.csv", index=False, float_format="%.17g")
    receipt = {
        "scope": "label counts only; train and validation ID files only; no test file read; no model fitted",
        "inputs_sha256": {str(p.relative_to(base.ROOT)): base.sha256(p) for p in sorted(
            [base.V31_OUT / f"cell_{c}_presence_labels.csv" for c in base.CELLS]
            + [base.V32_OUT / f"cell_{c}_presence_labels.csv" for c in base.CELLS]
            + [base.ASSEMBLY_OUT / n for n in base.SPLIT_FILES.values()])},
        "test_partition_files_read": [],
        "cell_D": frame.loc[frame["cell"].eq("D")].to_dict("records"),
    }
    base.write_json(receipt, OUT / "p3_split_effect_provenance.json")
    print(frame.loc[frame["cell"].eq("D")].to_string(index=False))


if __name__ == "__main__":
    main()
