#!/usr/bin/env python3
"""Keep UKIDSS sources inside each clump's 350-um enclosing FWHM circle.

WSA CrossID accepted one 65-arcsec radius for an entire upload batch. This
read-only postprocessing step applies each clump's own Molinari PMW radius,
max(FWHMA, FWHMB)/2, to the already downloaded pairings. A circle still
contains points outside the rotated ellipse; no PA-dependent cut occurs here.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.table import Table


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
INPUT = HERE / "ukidss_gps_dr8_all_pairings.parquet"
GEOMETRY = PARENT / "higal_parent_clumps_v1.csv"
CANONICAL = PARENT / "query_input_batches/parent_clump_query_input_with_batch_id.tbl"
PREVIOUS_REPORT = HERE / "full_validation_report.json"
OUTPUT = HERE / "ukidss_gps_dr8_within_350um_enclosing_circle.parquet"
REPORT = HERE / "enclosing_circle_filter_report.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_slot_lookup() -> tuple[np.ndarray, np.ndarray, int]:
    """Map WSA's (batch_id, upload_ID) to clump ID and fitted radius."""
    with GEOMETRY.open(newline="") as handle:
        geometry_rows = list(csv.DictReader(handle))
    geometry = {row["clump_id"]: row for row in geometry_rows}
    if len(geometry) != len(geometry_rows):
        raise ValueError("Duplicate clump IDs in master geometry table")
    canonical = Table.read(CANONICAL, format="ascii.ipac")
    if len(canonical) != len(geometry):
        raise ValueError("Canonical input and geometry row counts differ")
    if set(str(x) for x in canonical["clump_id"]) != set(geometry):
        raise ValueError("Canonical input and geometry clump IDs differ")

    slot_radius = np.full(18_000, np.nan, dtype=np.float64)
    slot_id = np.full(18_000, "", dtype=object)
    for batch_id in range(1, 19):
        rows = canonical[np.asarray(canonical["batch_id"], dtype=int) == batch_id]
        if len(rows) != (596 if batch_id == 18 else 1000):
            raise ValueError(f"Unexpected number of inputs in batch {batch_id}")
        for upload_index, row in enumerate(rows):
            clump_id = str(row["clump_id"])
            source = geometry[clump_id]
            axis_a = float(source["FWHMA"])
            axis_b = float(source["FWHMB"])
            radius = max(axis_a, axis_b) / 2.0
            if not (np.isfinite(radius) and 0 < radius < 65.0):
                raise ValueError(f"Invalid or oversized geometry for clump {clump_id}")
            if abs(radius - float(source["r_fwhm_arcsec"])) > 1e-9:
                raise ValueError(f"Stored radius differs from axes for clump {clump_id}")
            if (
                abs(float(row["ra"]) - float(source["pmw_ra"])) > 1e-9
                or abs(float(row["dec"]) - float(source["pmw_dec"])) > 1e-9
            ):
                raise ValueError(f"PMW center differs from upload center for clump {clump_id}")
            slot = (batch_id - 1) * 1000 + upload_index
            slot_radius[slot] = radius
            slot_id[slot] = clump_id
    return slot_radius, slot_id, len(canonical)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Validated output already exists: {OUTPUT}")
    previous = json.loads(PREVIOUS_REPORT.read_text())
    slot_radius, slot_id, total_clumps = make_slot_lookup()
    parquet = pq.ParquetFile(INPUT)
    if parquet.metadata.num_rows != previous["total_returned_pairings"]:
        raise ValueError("Raw Parquet row count differs from validated WSA report")
    if sha256_file(INPUT) != previous["combined_parquet_sha256"]:
        raise ValueError("Raw Parquet checksum differs from validated WSA report")

    temporary = HERE / f"enclosing_circle_{uuid4().hex[:12]}.parquet.tmp"
    output_schema = parquet.schema_arrow.append(pa.field("r_fwhm_arcsec", pa.float64()))
    input_rows = 0
    kept_rows = 0
    clump_counts = np.zeros(18_000, dtype=np.int64)
    kept_source_chunks: list[np.ndarray] = []
    smallest_margin = np.inf
    with pq.ParquetWriter(temporary, output_schema, compression="zstd") as writer:
        for chunk_number, chunk in enumerate(parquet.iter_batches(batch_size=150_000), start=1):
            batch_id = chunk.column("batch_id").to_numpy(zero_copy_only=False)
            upload_id = chunk.column("upload_ID").to_numpy(zero_copy_only=False)
            slot = (batch_id.astype(np.int64) - 1) * 1000 + upload_id - 1
            if np.any((slot < 0) | (slot >= len(slot_radius))):
                raise ValueError("WSA batch/upload ID outside input lookup")
            radius = slot_radius[slot]
            if not np.isfinite(radius).all():
                raise ValueError("A WSA row maps to no accepted clump geometry")
            clump_id = chunk.column("clump_id").to_numpy(zero_copy_only=False)
            if not np.array_equal(clump_id, slot_id[slot]):
                raise ValueError("WSA clump IDs do not match batch upload order")
            distance = chunk.column("distance").to_numpy(zero_copy_only=False)
            if not (np.isfinite(distance).all() and (distance >= 0).all()
                    and (distance <= 65.001).all()):
                raise ValueError("Invalid WSA radial distance")

            keep = distance <= radius
            kept_slot = slot[keep]
            clump_counts += np.bincount(kept_slot, minlength=18_000)
            kept_source_chunks.append(
                chunk.column("sourceID").to_numpy(zero_copy_only=False)[keep].copy()
            )
            smallest_margin = min(smallest_margin, float(np.min(np.abs(distance - radius))))
            # PyArrow RecordBatch has no append_column method; Table does.
            with_radius = pa.Table.from_batches([chunk]).append_column(
                "r_fwhm_arcsec", pa.array(radius)
            )
            filtered = with_radius.filter(pa.array(keep))
            writer.write_table(filtered)
            input_rows += len(chunk)
            kept_rows += len(filtered)
            if chunk_number % 25 == 0:
                print(f"Scanned {input_rows:,}; kept {kept_rows:,}", flush=True)

    if input_rows != previous["total_returned_pairings"]:
        raise ValueError("Not all raw pairing rows were scanned")
    output_file = pq.ParquetFile(temporary)
    if output_file.metadata.num_rows != kept_rows:
        raise ValueError("Filtered Parquet row count differs from written count")
    if int(clump_counts.sum()) != kept_rows:
        raise ValueError("Filtered clump counts do not sum to row count")
    source_ids = np.concatenate(kept_source_chunks)
    unique_sources, source_degrees = np.unique(source_ids, return_counts=True)
    valid_slots = np.isfinite(slot_radius)
    counts = clump_counts[valid_slots]
    zero_ids = sorted((str(slot_id[slot]) for slot in np.flatnonzero(valid_slots & (clump_counts == 0))), key=int)
    report = {
        "status": "enclosing_circle_filter_validated",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "definition": "distance_arcsec <= max(Molinari FWHMA, FWHMB)/2 for that clump",
        "exact_ellipse_cut_applied": False,
        "input_pairings": input_rows,
        "within_enclosing_circle_pairings": kept_rows,
        "excluded_outside_enclosing_circle": input_rows - kept_rows,
        "fraction_of_raw_pairings_retained": kept_rows / input_rows,
        "input_clumps": total_clumps,
        "clumps_with_at_least_one_circle_source": int(np.count_nonzero(counts)),
        "clumps_with_zero_circle_sources": int(np.count_nonzero(counts == 0)),
        "zero_circle_source_clump_ids": zero_ids,
        "median_circle_sources_per_clump": float(np.median(counts)),
        "maximum_circle_sources_per_clump": int(np.max(counts)),
        "unique_ukidss_source_ids": len(unique_sources),
        "ukidss_source_ids_around_multiple_clumps": int(np.count_nonzero(source_degrees > 1)),
        "extra_pairings_from_repeated_source_ids": int(np.sum(source_degrees - 1)),
        "minimum_abs_distance_minus_radius_arcsec": smallest_margin,
        "input_parquet": str(INPUT),
        "input_parquet_sha256": previous["combined_parquet_sha256"],
        "master_geometry_csv": str(GEOMETRY),
        "master_geometry_sha256": sha256_file(GEOMETRY),
        "canonical_input": str(CANONICAL),
        "canonical_input_sha256": sha256_file(CANONICAL),
        "output_parquet": str(OUTPUT),
        "output_parquet_bytes": temporary.stat().st_size,
        "output_parquet_sha256": sha256_file(temporary),
    }
    temporary.replace(OUTPUT)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: report[key] for key in (
        "input_pairings", "within_enclosing_circle_pairings",
        "excluded_outside_enclosing_circle", "input_clumps",
        "clumps_with_at_least_one_circle_source", "clumps_with_zero_circle_sources",
        "median_circle_sources_per_clump", "maximum_circle_sources_per_clump",
        "unique_ukidss_source_ids", "output_parquet_bytes",
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
