#!/usr/bin/env python3
"""Add numeric 1,000-row batch IDs to the accepted parent-clump IPAC table."""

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
PARENT_FILE = HERE.parent / "gator_parent_centers_v1.tbl"
QUERY_FILE = HERE / "parent_clump_query_input_with_batch_id.tbl"
SUMMARY_CSV = HERE / "batch_summary.csv"
SUMMARY_JSON = HERE / "batch_summary.json"
BATCH_SIZE = 1_000
COLUMNS = ["clump_id", "ra", "dec", "batch_id"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parent_hash_before = sha256(PARENT_FILE)
    parent = Table.read(PARENT_FILE, format="ascii.ipac")
    if list(parent.colnames) != ["clump_id", "ra", "dec"]:
        raise ValueError(f"Unexpected parent columns: {parent.colnames}")
    if not (parent["ra"].unit.is_equivalent(u.deg)
            and parent["dec"].unit.is_equivalent(u.deg)):
        raise ValueError("Parent RA and Dec must have degree units")

    ids = [str(value).strip() for value in parent["clump_id"]]
    ra = np.asarray(parent["ra"], dtype=float)
    dec = np.asarray(parent["dec"], dtype=float)
    n_rows = len(ids)
    if not ids or any(not value for value in ids):
        raise ValueError("Parent table has no rows or contains an empty clump ID")
    if len(ids) != len(set(ids)):
        raise ValueError("Parent clump IDs are not unique")
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))):
        raise ValueError("Parent contains non-finite coordinates")
    if not (np.all((0 <= ra) & (ra < 360)) and np.all((-90 <= dec) & (dec <= 90))):
        raise ValueError("Parent coordinates are outside RA/Dec bounds")

    # Sequential groups retain the exact input order. For 17,596 rows this
    # yields 17 groups of 1,000 and one group of 596.
    batch_ids = np.arange(n_rows, dtype=np.int32) // BATCH_SIZE + 1
    n_batches = math.ceil(n_rows / BATCH_SIZE)

    upload = Table()
    upload.add_column(Column(ids, name="clump_id", dtype="U16"))
    upload.add_column(Column(ra, name="ra", unit=u.deg))
    upload.add_column(Column(dec, name="dec", unit=u.deg))
    upload.add_column(Column(batch_ids, name="batch_id"))
    upload.write(QUERY_FILE, format="ascii.ipac", overwrite=True)

    # Validate the file that will actually be used, including its numeric IDs.
    saved = Table.read(QUERY_FILE, format="ascii.ipac")
    if list(saved.colnames) != COLUMNS or len(saved) != n_rows:
        raise ValueError("The saved IPAC table changed columns or row count")
    if not (saved["ra"].unit.is_equivalent(u.deg)
            and saved["dec"].unit.is_equivalent(u.deg)):
        raise ValueError("The saved RA/Dec degree units were lost")
    saved_ids = [str(value).strip() for value in saved["clump_id"]]
    saved_batches = np.asarray(saved["batch_id"], dtype=np.int32)
    saved_ra = np.asarray(saved["ra"], dtype=float)
    saved_dec = np.asarray(saved["dec"], dtype=float)
    if saved_ids != ids or not np.array_equal(saved_batches, batch_ids):
        raise ValueError("The saved IDs or batch assignments differ from the parent")
    if not (np.array_equal(saved_ra, ra) and np.array_equal(saved_dec, dec)):
        raise ValueError("The saved coordinates differ from the parent")

    summary_rows = []
    for batch_id in range(1, n_batches + 1):
        first_index = (batch_id - 1) * BATCH_SIZE
        end_index = min(first_index + BATCH_SIZE, n_rows)
        row_ids = saved_ids[first_index:end_index]
        if not row_ids or not np.all(saved_batches[first_index:end_index] == batch_id):
            raise ValueError(f"Invalid membership in batch {batch_id}")
        summary_rows.append({
            "batch_id": batch_id,
            "row_count": len(row_ids),
            "first_clump_id": row_ids[0],
            "last_clump_id": row_ids[-1],
        })

    duplicate_ids = sorted(value for value, count in Counter(saved_ids).items()
                           if count > 1)
    missing_ids = sorted(set(ids) - set(saved_ids))
    extra_ids = sorted(set(saved_ids) - set(ids))
    if duplicate_ids or missing_ids or extra_ids:
        raise ValueError("The saved IPAC table has duplicate, missing, or extra IDs")
    if sum(row["row_count"] for row in summary_rows) != n_rows:
        raise ValueError("Batch counts do not add up to the parent row count")

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with SUMMARY_CSV.open("r", encoding="utf-8", newline="") as source:
        saved_summary = list(csv.DictReader(source))
    if (len(saved_summary) != n_batches
            or [int(row["batch_id"]) for row in saved_summary]
            != list(range(1, n_batches + 1))
            or sum(int(row["row_count"]) for row in saved_summary) != n_rows):
        raise ValueError("The summary CSV did not round-trip")

    parent_hash_after = sha256(PARENT_FILE)
    if parent_hash_after != parent_hash_before:
        raise ValueError("The original parent table changed during this build")
    summary = {
        "status": "PASS",
        "source_table": str(PARENT_FILE),
        "source_sha256_before_and_after": parent_hash_before,
        "query_input_file": QUERY_FILE.name,
        "query_input_sha256": sha256(QUERY_FILE),
        "parent_row_count": n_rows,
        "query_input_row_count": len(saved),
        "batch_size": BATCH_SIZE,
        "batch_count": n_batches,
        "unique_clump_ids": len(set(saved_ids)),
        "duplicate_clump_ids": duplicate_ids,
        "missing_clump_ids": missing_ids,
        "extra_clump_ids": extra_ids,
        "coordinates_equal_parent": True,
        "ipac_roundtrip_valid": True,
        "batches": summary_rows,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {n_rows:,} rows with numeric batch_id 1–{n_batches}")
    for row in summary_rows:
        print(f"batch {row['batch_id']:2d}: {row['row_count']:4d} rows "
              f"({row['first_clump_id']} through {row['last_clump_id']})")


if __name__ == "__main__":
    main()
