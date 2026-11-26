#!/usr/bin/env python3
"""Verify split export invariants against source catalogues and label tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "Runs/2026-11-15_spatial_datasets_v1"
PARENT = ROOT / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv"
ELIA = ROOT / "Maps & Catalog/Catalogs/Hi-GAL 360º physical properties (Elia 2021)/higal-elia-2021.csv"
LABELS = ROOT / "Runs/2026-11-10_presence_label_v3/outputs"
BUFFERS = (0, 1, 5)
SECTIONS = ("train", "validation", "test")


def _same_values(actual: pd.Series, expected: pd.Series) -> bool:
    a, b = actual.reset_index(drop=True), expected.reset_index(drop=True)
    if len(a) != len(b):
        return False
    an, bn = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    numeric = an.notna() | bn.notna()
    if numeric.any():
        if not np.allclose(an[numeric].to_numpy(float), bn[numeric].to_numpy(float), rtol=1e-12, atol=1e-12, equal_nan=True):
            return False
    nonnumeric = ~numeric
    for x, y in zip(a[nonnumeric], b[nonnumeric]):
        if pd.isna(x) and pd.isna(y):
            continue
        if pd.isna(x) or pd.isna(y) or str(x) != str(y):
            return False
    return True


def _export_sets(output: Path) -> dict[int, dict[str, set[str]]]:
    results = {}
    for buffer in BUFFERS:
        results[buffer] = {}
        for section in SECTIONS:
            path = output / f"{section}_buffer_{buffer}arcmin.csv"
            frame = pd.read_csv(path, dtype={"clump_id": "string"})
            if frame.clump_id.duplicated().any():
                raise AssertionError(f"Duplicate clump_id in {path.name}")
            results[buffer][section] = set(frame.clump_id.astype(str))
    return results


def verify_exports(output: Path = RUN / "outputs") -> dict:
    master = pd.read_csv(output / "master_spatial_catalogue.csv", dtype={"clump_id": "string", "elia_id": "string"})
    parent = pd.read_csv(PARENT, dtype={"clump_id": "string", "elia_id": "string"})
    if master.clump_id.duplicated().any() or set(master.clump_id.astype(str)) != set(parent.clump_id.astype(str)):
        raise AssertionError("Master parent clump IDs do not exactly match the accepted parent table")
    if len(master) != 17596:
        raise AssertionError(f"Master must retain 17,596 parent rows; got {len(master)}")
    if not master.elia_physical_row_matched.all():
        raise AssertionError("At least one accepted Elia physical-property row did not match")

    # Exact Elia id mapping and all namespaced Elia physical values.
    physical = pd.read_csv(ELIA, dtype={"id": "Int64"})
    physical["id"] = physical.id.astype("string")
    expected = parent[["clump_id", "elia_id"]].merge(physical, left_on="elia_id", right_on="id", validate="one_to_one")
    expected = expected.set_index("clump_id").loc[master.clump_id.astype(str)]
    physical_columns = [f"elia__{c}" for c in physical.columns if c != "id"]
    for col in physical_columns:
        if col not in master or not _same_values(master[col], expected[col.removeprefix("elia__")]):
            raise AssertionError(f"Elia physical field failed source readback: {col}")

    # Read back every provisional label column and preserve null/value semantics.
    label_columns = []
    for cell in "ABCD":
        labels = pd.read_csv(LABELS / f"cell_{cell}_presence_labels.csv", dtype={"clump_id": "string"})
        if labels.clump_id.duplicated().any() or set(labels.clump_id.astype(str)) != set(master.clump_id.astype(str)):
            raise AssertionError(f"Cell {cell} source labels do not exactly cover the master IDs")
        labels = labels.set_index("clump_id").loc[master.clump_id.astype(str)]
        for src_col in labels.columns:
            col = f"cell_{cell}__{src_col}"
            label_columns.append(col)
            if col not in master or not _same_values(master[col], labels[src_col]):
                raise AssertionError(f"Namespaced label readback differs from source: {col}")

    sets = _export_sets(output)
    for buffer in BUFFERS:
        chosen = sets[buffer]
        if chosen["train"] & chosen["validation"] or chosen["train"] & chosen["test"] or chosen["validation"] & chosen["test"]:
            raise AssertionError(f"Split IDs overlap at buffer {buffer}")
        expected_by_section = {}
        for section in SECTIONS:
            flag = f"included_buffer_{buffer}arcmin"
            expected_by_section[section] = set(master.loc[master.spatial_section.eq(section) & master[flag].fillna(False), "clump_id"].astype(str))
            if chosen[section] != expected_by_section[section]:
                raise AssertionError(f"{section} export disagrees with master include flag at buffer {buffer}")
        if any(master.loc[master.clump_id.isin(chosen[s]), "shared_identity_crosses_sections"].fillna(True).any() for s in SECTIONS):
            raise AssertionError(f"Cross-section shared-identity component leaked into an export at buffer {buffer}")
        for section in ("validation", "test"):
            if chosen[section] != sets[0][section]:
                raise AssertionError(f"{section} IDs changed across training buffer settings")
    if not sets[5]["train"] <= sets[1]["train"] <= sets[0]["train"]:
        raise AssertionError("Training IDs are not nested across 0, 1, and 5 arcmin buffers")
    crossing = master[master.shared_identity_crosses_sections.fillna(True)]
    if any(crossing[f"included_buffer_{b}arcmin"].fillna(False).any() for b in BUFFERS):
        raise AssertionError("A row in a cross-section shared-identity component was included")
    if any(master.loc[master[f"included_buffer_{b}arcmin"].fillna(False), "all_five_band_coverage"].ne(True).any() for b in BUFFERS):
        raise AssertionError("An exported row lacks complete five-band coverage or its cutout file")

    return {"status": "passed", "master_rows": len(master), "label_columns_verified": len(label_columns),
            "elia_physical_columns_verified": len(physical_columns),
            "cross_section_identity_rows_excluded": int(len(crossing)),
            "export_rows_by_buffer": {str(b): {s: len(sets[b][s]) for s in SECTIONS} for b in BUFFERS},
            "validation_test_fixed": True, "train_nested": True, "all_export_rows_have_five_band_coverage": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUN / "outputs")
    args = parser.parse_args()
    report = verify_exports(args.output_dir)
    path = args.output_dir / "verification.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
