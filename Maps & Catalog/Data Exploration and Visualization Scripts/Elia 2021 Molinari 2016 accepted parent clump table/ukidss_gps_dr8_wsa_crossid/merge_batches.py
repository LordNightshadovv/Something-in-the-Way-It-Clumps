#!/usr/bin/env python3
"""Combine the 18 validated UKIDSS CrossID batches without dropping pairings.

FITS is retained for each original batch. The combined table is Parquet so it
can be written in small chunks instead of loading all ~20 million rows at once.
Each batch is read back from the combined file with Astropy after writing.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.table import Table

from run_all_batches import (HERE, PRODUCTION, PHASE1, checkpoint_for,
                             discover_batches, save_json, sha256_file)


COMBINED = HERE / "ukidss_gps_dr8_all_pairings.parquet"
REPORT = HERE / "full_validation_report.json"
CHUNK_ROWS = 100_000


def to_arrow(rows: Table, schema: pa.Schema | None) -> pa.Table:
    """Preserve FITS values while making the clump ID a text column."""
    frame = rows.to_pandas()
    if frame["clump_id"].dtype == object:
        frame["clump_id"] = frame["clump_id"].map(
            lambda value: value.decode("ascii") if isinstance(value, bytes) else str(value)
        )
    arrow = pa.Table.from_pandas(frame, preserve_index=False)
    if schema is not None:
        arrow = arrow.cast(schema, safe=True)
    return arrow


def main() -> int:
    batches, canonical_hash = discover_batches()
    checkpoints = {}
    for batch_id, batch in batches.items():
        checkpoint = checkpoint_for(batch_id, len(batch), canonical_hash)
        if checkpoint is None:
            raise RuntimeError(f"Batch {batch_id} lacks a valid checkpoint")
        checkpoints[batch_id] = checkpoint

    total_rows = sum(int(item["pairings"]) for item in checkpoints.values())
    # A fresh name lets a rerun proceed even if a previous merge was
    # interrupted; partial files remain inspectable instead of being replaced.
    merge_id = uuid4().hex[:12]
    ids_path = HERE / f"source_ids_for_merge_{merge_id}.int64.tmp"
    output_tmp = HERE / f"ukidss_gps_dr8_all_pairings_{merge_id}.parquet.tmp"
    source_ids = np.memmap(ids_path, mode="w+", dtype=np.int64, shape=(total_rows,))
    writer = None
    schema = None
    position = 0
    per_batch_rows = {}
    zero_match_ids = {}
    try:
        for batch_id, checkpoint in checkpoints.items():
            expected_clumps = set(str(x) for x in batches[batch_id]["clump_id"])
            path = Path(checkpoint["fits_path"])
            with fits.open(path, memmap=True) as hdus:
                data = hdus[1].data
                size = len(data)
                if size != checkpoint["pairings"]:
                    raise ValueError(f"Batch {batch_id} FITS count changed")
                if not np.all(np.asarray(data["batch_id"]) == batch_id):
                    raise ValueError(f"Batch {batch_id} contains another batch ID")
                found_clumps = set(str(x).strip() for x in data["clump_id"])
                if not found_clumps.issubset(expected_clumps):
                    raise ValueError(f"Batch {batch_id} contains unknown clump IDs")
                missing = sorted(expected_clumps - found_clumps, key=int)
                if len(missing) != checkpoint["clumps_with_zero_matches"]:
                    raise ValueError(f"Batch {batch_id} zero-match clump count differs")
                if len(found_clumps) != checkpoint["clumps_with_matches"]:
                    raise ValueError(f"Batch {batch_id} matched clump count differs")
                zero_match_ids[str(batch_id)] = missing
                source_ids[position:position + size] = np.asarray(data["sourceID"], dtype=np.int64)
                if np.any(source_ids[position:position + size] <= 0):
                    raise ValueError(f"Batch {batch_id} contains invalid source IDs")
                position += size
                for start in range(0, size, CHUNK_ROWS):
                    chunk = Table(data[start:start + CHUNK_ROWS])
                    arrow = to_arrow(chunk, schema)
                    if writer is None:
                        schema = arrow.schema
                        writer = pq.ParquetWriter(output_tmp, schema, compression="zstd")
                    writer.write_table(arrow)
            per_batch_rows[str(batch_id)] = size
            print(f"Merged batch {batch_id:02d}: {size:,} rows", flush=True)
        if position != total_rows:
            raise ValueError("Merged row count differs from checkpoint sum")
    finally:
        if writer is not None:
            writer.close()
        source_ids.flush()

    parquet = pq.ParquetFile(output_tmp)
    if parquet.metadata.num_rows != total_rows:
        raise ValueError("Parquet metadata row count differs from checkpoint sum")
    expected_names = set(schema.names)
    if not {"clump_id", "batch_id", "sourceID", "upload_ID", "distance"}.issubset(expected_names):
        raise ValueError("Combined Parquet lacks essential columns")
    for batch_id, checkpoint in checkpoints.items():
        # Read the finished table back through Astropy, using a Parquet filter
        # so this validation does not load all source rows into memory.
        readback = Table.read(
            output_tmp, format="parquet",
            include_names=["clump_id", "batch_id", "sourceID"],
            filters=[("batch_id", "=", batch_id)],
        )
        if len(readback) != checkpoint["pairings"]:
            raise ValueError(f"Astropy readback count differs for batch {batch_id}")
        if not np.all(np.asarray(readback["batch_id"]) == batch_id):
            raise ValueError(f"Astropy readback batch IDs differ for batch {batch_id}")
        if not set(str(x) for x in readback["clump_id"]).issubset(
            set(str(x) for x in batches[batch_id]["clump_id"])
        ):
            raise ValueError(f"Astropy readback clump IDs differ for batch {batch_id}")
        print(f"Astropy readback batch {batch_id:02d}: {len(readback):,} rows", flush=True)

    unique_ids = np.unique(source_ids)
    unique_source_count = len(unique_ids)
    repeated_source_ids = int(np.count_nonzero(np.diff(np.sort(source_ids)) == 0))
    del unique_ids, source_ids
    ids_path.unlink()
    output_tmp.replace(COMBINED)
    combined_sha = sha256_file(COMBINED)
    report = {
        "status": "all_batches_validated_and_merged",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "database": "UKIDSSDR8PLUS",
        "programme": "GPS",
        "base_table": "source",
        "radius_arcsec": 65,
        "pairing": "all",
        "canonical_input_path": str(HERE.parent / "query_input_batches/parent_clump_query_input_with_batch_id.tbl"),
        "canonical_input_sha256": canonical_hash,
        "expected_batch_ids": list(batches),
        "completed_batch_ids": list(checkpoints),
        "batches_completed": len(checkpoints),
        "batches_failed": 0,
        "total_clumps_submitted": sum(len(x) for x in batches.values()),
        "clumps_with_at_least_one_source": sum(x["clumps_with_matches"] for x in checkpoints.values()),
        "clumps_with_zero_sources": sum(x["clumps_with_zero_matches"] for x in checkpoints.values()),
        "total_returned_pairings": total_rows,
        "total_unique_ukidss_source_ids": unique_source_count,
        "extra_pairings_from_repeated_source_ids": repeated_source_ids,
        "duplicate_source_clump_associations": sum(x["duplicate_source_clump_pairs"] for x in checkpoints.values()),
        "per_batch_pairings": per_batch_rows,
        "zero_match_clump_ids_by_batch": zero_match_ids,
        "all_batches_astropy_readback_valid": True,
        "combined_parquet_path": str(COMBINED),
        "combined_parquet_bytes": COMBINED.stat().st_size,
        "combined_parquet_sha256": combined_sha,
        "per_batch_output_bytes": {
            str(batch_id): {"fits": item["fits_bytes"], "votable_gzip": item["raw_votable_bytes"]}
            for batch_id, item in checkpoints.items()
        },
        "total_fits_bytes": sum(x["fits_bytes"] for x in checkpoints.values()),
        "total_raw_votable_gzip_bytes": sum(x["raw_votable_bytes"] for x in checkpoints.values()),
    }
    if report["clumps_with_at_least_one_source"] + report["clumps_with_zero_sources"] != report["total_clumps_submitted"]:
        raise ValueError("Clump coverage is inconsistent")
    save_json(REPORT, report)
    print(json.dumps({k: report[k] for k in (
        "total_clumps_submitted", "batches_completed", "total_returned_pairings",
        "clumps_with_at_least_one_source", "clumps_with_zero_sources",
        "total_unique_ukidss_source_ids", "duplicate_source_clump_associations",
        "combined_parquet_bytes",
    )}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
