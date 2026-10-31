#!/usr/bin/env python3
"""Split the accepted parent-center IPAC table into 1,000-row UKIDSS batches.

Run this script with Python 3 from any directory. It reads the existing parent
table but writes only to the directory containing this script.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.table import Column, Table


HERE = Path(__file__).resolve().parent
PARENT_TABLE = HERE.parent / "gator_parent_centers_v1.tbl"
BATCH_SIZE = 1_000
TABLE_COLUMNS = ["clump_id", "ra", "dec", "batch_id"]


def file_sha256(path: Path) -> str:
    """Fingerprint a file so the source and batches can be identified later."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_parent() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read and check the original IPAC table without changing its row order."""
    table = Table.read(PARENT_TABLE, format="ascii.ipac")
    if list(table.colnames) != ["clump_id", "ra", "dec"]:
        raise ValueError(f"Unexpected parent columns: {table.colnames}")
    if not table["ra"].unit.is_equivalent(u.deg):
        raise ValueError("Parent ra must be in degrees")
    if not table["dec"].unit.is_equivalent(u.deg):
        raise ValueError("Parent dec must be in degrees")

    ids = [str(value).strip() for value in table["clump_id"]]
    ra = np.asarray(table["ra"], dtype=float)
    dec = np.asarray(table["dec"], dtype=float)
    if not ids or any(not value for value in ids):
        raise ValueError("Parent table has no rows or contains an empty clump_id")
    if len(ids) != len(set(ids)):
        raise ValueError("Parent table contains duplicate clump IDs")
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))):
        raise ValueError("Parent table contains non-finite coordinates")
    if not (np.all((0 <= ra) & (ra < 360)) and np.all((-90 <= dec) & (dec <= 90))):
        raise ValueError("Parent table contains out-of-range coordinates")
    return ids, ra, dec


def write_batch(path: Path, ids: list[str], ra: np.ndarray,
                dec: np.ndarray, batch_id: str) -> None:
    """Write a TOPCAT/IRSA-readable IPAC table with explicit degree units."""
    table = Table()
    table.add_column(Column(ids, name="clump_id", dtype="U16"))
    table.add_column(Column(ra, name="ra", unit=u.deg))
    table.add_column(Column(dec, name="dec", unit=u.deg))
    table.add_column(Column([batch_id] * len(ids), name="batch_id", dtype="U20"))
    table.write(path, format="ascii.ipac", overwrite=True)


def main() -> None:
    source_hash_before = file_sha256(PARENT_TABLE)
    parent_ids, parent_ra, parent_dec = read_parent()
    batch_count = math.ceil(len(parent_ids) / BATCH_SIZE)
    expected_filenames = {
        f"ukidss_batch_{number:02d}.tbl" for number in range(1, batch_count + 1)
    }
    existing_filenames = {path.name for path in HERE.glob("ukidss_batch_*.tbl")}
    stale_filenames = existing_filenames - expected_filenames
    if stale_filenames:
        raise ValueError(f"Unexpected old batch files need review: {sorted(stale_filenames)}")

    summary_rows: list[dict[str, object]] = []
    combined_rows: list[dict[str, object]] = []
    all_batch_ids: list[str] = []
    max_coordinate_delta_deg = 0.0

    for number in range(1, batch_count + 1):
        start = (number - 1) * BATCH_SIZE
        stop = min(start + BATCH_SIZE, len(parent_ids))
        batch_id = f"ukidss_batch_{number:02d}"
        filename = f"{batch_id}.tbl"
        ids = parent_ids[start:stop]
        ra = parent_ra[start:stop]
        dec = parent_dec[start:stop]
        path = HERE / filename
        write_batch(path, ids, ra, dec, batch_id)

        # Read the saved bytes back rather than trusting the table in memory.
        saved = Table.read(path, format="ascii.ipac")
        if list(saved.colnames) != TABLE_COLUMNS or len(saved) != len(ids):
            raise ValueError(f"Invalid IPAC columns or row count in {filename}")
        if not (saved["ra"].unit.is_equivalent(u.deg)
                and saved["dec"].unit.is_equivalent(u.deg)):
            raise ValueError(f"Missing degree units in {filename}")
        saved_ids = [str(value).strip() for value in saved["clump_id"]]
        saved_batch_ids = [str(value).strip() for value in saved["batch_id"]]
        if saved_ids != ids or any(value != batch_id for value in saved_batch_ids):
            raise ValueError(f"Clump IDs or batch IDs changed in {filename}")
        saved_ra = np.asarray(saved["ra"], dtype=float)
        saved_dec = np.asarray(saved["dec"], dtype=float)
        coordinate_delta = max(
            float(np.max(np.abs(saved_ra - ra))),
            float(np.max(np.abs(saved_dec - dec))),
        )
        max_coordinate_delta_deg = max(max_coordinate_delta_deg, coordinate_delta)
        if coordinate_delta > 1e-10:
            raise ValueError(f"Coordinates changed in {filename}")

        all_batch_ids.extend(saved_ids)
        summary_rows.append({
            "batch_id": batch_id,
            "filename": filename,
            "row_count": len(ids),
            "first_clump_id": ids[0],
            "last_clump_id": ids[-1],
            "sha256": file_sha256(path),
        })
        combined_rows.extend(
            {"clump_id": clump_id, "ra": float(source_ra),
             "dec": float(source_dec), "batch_id": batch_id}
            for clump_id, source_ra, source_dec in zip(ids, ra, dec)
        )

    # Check both membership and order. The latter makes reassembly simple.
    duplicate_ids = sorted(value for value, count in Counter(all_batch_ids).items()
                           if count > 1)
    missing_ids = sorted(set(parent_ids) - set(all_batch_ids))
    extra_ids = sorted(set(all_batch_ids) - set(parent_ids))
    if (len(all_batch_ids) != len(parent_ids) or duplicate_ids or missing_ids
            or extra_ids or all_batch_ids != parent_ids):
        raise ValueError("Batch membership or order differs from the parent table")
    if sum(int(row["row_count"]) for row in summary_rows) != len(parent_ids):
        raise ValueError("Batch summary counts do not add up to the parent table")

    combined_path = HERE / "ukidss_parent_clumps_batched.csv"
    with combined_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(combined_rows)
    with combined_path.open("r", encoding="utf-8", newline="") as source:
        saved_combined = list(csv.DictReader(source))
    if len(saved_combined) != len(parent_ids):
        raise ValueError("Combined CSV row count changed after writing")
    if [row["clump_id"] for row in saved_combined] != parent_ids:
        raise ValueError("Combined CSV IDs changed after writing")
    if [row["batch_id"] for row in saved_combined] != [
        row["batch_id"] for row in combined_rows
    ]:
        raise ValueError("Combined CSV batch IDs changed after writing")
    for index, row in enumerate(saved_combined):
        if (not math.isclose(float(row["ra"]), float(parent_ra[index]),
                             rel_tol=0.0, abs_tol=1e-10)
                or not math.isclose(float(row["dec"]), float(parent_dec[index]),
                                    rel_tol=0.0, abs_tol=1e-10)):
            raise ValueError(f"Combined CSV coordinates changed at row {index + 1}")

    summary_csv = HERE / "batch_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with summary_csv.open("r", encoding="utf-8", newline="") as source:
        saved_summary = list(csv.DictReader(source))
    if (len(saved_summary) != batch_count
            or [row["batch_id"] for row in saved_summary]
            != [row["batch_id"] for row in summary_rows]
            or sum(int(row["row_count"]) for row in saved_summary) != len(parent_ids)):
        raise ValueError("Batch summary CSV changed after writing")

    source_hash_after = file_sha256(PARENT_TABLE)
    if source_hash_after != source_hash_before:
        raise ValueError("The parent table changed during batching")
    summary = {
        "status": "PASS",
        "source_table": str(PARENT_TABLE),
        "source_sha256_before_and_after": source_hash_before,
        "batch_size": BATCH_SIZE,
        "parent_row_count": len(parent_ids),
        "batch_count": batch_count,
        "total_batch_rows": len(all_batch_ids),
        "unique_clump_ids": len(set(all_batch_ids)),
        "duplicate_clump_ids": duplicate_ids,
        "missing_clump_ids": missing_ids,
        "extra_clump_ids": extra_ids,
        "same_order_as_parent": all_batch_ids == parent_ids,
        "maximum_coordinate_roundtrip_delta_deg": max_coordinate_delta_deg,
        "combined_csv_sha256": file_sha256(combined_path),
        "batches": summary_rows,
    }
    (HERE / "batch_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"PASS: {len(parent_ids):,} clumps in {batch_count} batches")
    for row in summary_rows:
        print(f"{row['batch_id']}: {row['row_count']} rows "
              f"({row['first_clump_id']} through {row['last_clump_id']})")


if __name__ == "__main__":
    main()
