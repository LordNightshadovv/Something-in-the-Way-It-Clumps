#!/usr/bin/env python3
"""Count both sides of the saved 65-arcsec UKIDSS/clump pairings.

The relationship is many-to-many: a clump can have many UKIDSS sources, and a
UKIDSS source can lie inside more than one clump's search circle. This script
reads only three columns from the combined Parquet file and does not edit it.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from astropy.table import Table


HERE = Path(__file__).resolve().parent
PAIRINGS = HERE / "ukidss_gps_dr8_all_pairings.parquet"
PARENT = HERE.parent / "query_input_batches/parent_clump_query_input_with_batch_id.tbl"
VALIDATION = HERE / "full_validation_report.json"
OUTPUT = HERE / "pairing_multiplicity_report.json"


def integer_histogram(values: np.ndarray) -> dict[str, int]:
    numbers, frequencies = np.unique(values, return_counts=True)
    return {str(int(number)): int(frequency) for number, frequency in zip(numbers, frequencies)}


def main() -> None:
    previous = json.loads(VALIDATION.read_text())
    parent = Table.read(PARENT, format="ascii.ipac")
    input_counts = Counter(int(x) for x in parent["batch_id"])
    if set(input_counts) != set(range(1, 19)):
        raise ValueError("Expected parent batch IDs 1..18")
    parquet = pq.ParquetFile(PAIRINGS)
    row_count = parquet.metadata.num_rows
    if row_count != previous["total_returned_pairings"]:
        raise ValueError("Parquet row count disagrees with validated run")

    # A batch's WSA upload_ID is its 1-based row number in that input batch.
    # Reserve 1,000 slots per batch; batch 18 uses only its first 596 slots.
    clump_counts = np.zeros(18_000, dtype=np.int64)
    last_source_by_slot = np.zeros(18_000, dtype=np.int64)
    source_ids = np.empty(row_count, dtype=np.int64)
    offset = 0
    for chunk in parquet.iter_batches(
        batch_size=250_000, columns=["sourceID", "batch_id", "upload_ID"]
    ):
        source = chunk.column("sourceID").to_numpy(zero_copy_only=False)
        batch_id = chunk.column("batch_id").to_numpy(zero_copy_only=False)
        upload_id = chunk.column("upload_ID").to_numpy(zero_copy_only=False)
        if np.any(source <= 0) or np.any((batch_id < 1) | (batch_id > 18)):
            raise ValueError("Invalid source or batch ID")
        if np.any((upload_id < 1) | (upload_id > 1_000)):
            raise ValueError("Invalid WSA upload_ID")
        for number, size in input_counts.items():
            if np.any((batch_id == number) & (upload_id > size)):
                raise ValueError(f"Batch {number} contains an out-of-range upload_ID")
        slot = (batch_id.astype(np.int64) - 1) * 1_000 + upload_id - 1
        clump_counts += np.bincount(slot, minlength=18_000)
        # For degree-one clumps, this is their only source. Other slots use
        # this value only as a scratch value, never in the final answer.
        np.maximum.at(last_source_by_slot, slot, source)
        size = len(source)
        source_ids[offset:offset + size] = source
        offset += size
    if offset != row_count:
        raise ValueError("Did not read all Parquet rows")

    valid_slots = np.concatenate([
        np.arange((number - 1) * 1_000, (number - 1) * 1_000 + input_counts[number])
        for number in range(1, 19)
    ])
    degrees_clump = clump_counts[valid_slots]
    if int(degrees_clump.sum()) != row_count:
        raise ValueError("Clump link counts do not add to table row count")
    if int(np.count_nonzero(degrees_clump == 0)) != previous["clumps_with_zero_sources"]:
        raise ValueError("Zero-match clump count disagrees with validated run")

    # A repeated sourceID means the same source lies in multiple clump cones.
    # The full-run validator found zero duplicate (clump_id, sourceID) rows,
    # so this frequency also equals the number of *different* clumps linked
    # to each UKIDSS source.
    unique_source_ids, degrees_source = np.unique(source_ids, return_counts=True)
    if len(unique_source_ids) != previous["total_unique_ukidss_source_ids"]:
        raise ValueError("Unique source count disagrees with validated run")
    if int(degrees_source.sum()) != row_count:
        raise ValueError("Source link counts do not add to table row count")

    one_source_slots = np.flatnonzero(clump_counts == 1)
    one_source_ids = last_source_by_slot[one_source_slots]
    lookup = np.searchsorted(unique_source_ids, one_source_ids)
    true_one_to_one = int(np.count_nonzero(degrees_source[lookup] == 1))
    source_hist = integer_histogram(degrees_source)
    clump_hist = integer_histogram(degrees_clump)
    shared = degrees_source > 1
    output = {
        "definition": "One link is one distinct (clump_id, UKIDSS sourceID) pairing inside a 65-arcsec cone.",
        "total_pairings": row_count,
        "total_clumps": len(parent),
        "total_unique_ukidss_sources": len(unique_source_ids),
        "true_one_to_one_pairs": true_one_to_one,
        "clumps_with_exactly_one_ukidss_source": int(np.count_nonzero(degrees_clump == 1)),
        "ukidss_sources_linked_to_exactly_one_clump": int(np.count_nonzero(degrees_source == 1)),
        "ukidss_sources_linked_to_multiple_clumps": int(np.count_nonzero(shared)),
        "pairings_from_ukidss_sources_linked_to_multiple_clumps": int(degrees_source[shared].sum()),
        "extra_pairings_beyond_one_per_ukidss_source": int((degrees_source - 1).sum()),
        "clump_degree_min": int(degrees_clump.min()),
        "clump_degree_median": float(np.median(degrees_clump)),
        "clump_degree_max": int(degrees_clump.max()),
        "ukidss_source_degree_max": int(degrees_source.max()),
        "clump_to_ukidss_source_degree_histogram": clump_hist,
        "ukidss_source_to_clump_degree_histogram": source_hist,
    }
    if output["extra_pairings_beyond_one_per_ukidss_source"] != previous["extra_pairings_from_repeated_source_ids"]:
        raise ValueError("Repeated source count disagrees with validated run")
    OUTPUT.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: output[key] for key in output if "histogram" not in key}, indent=2))
    print("UKIDSS source degree histogram:", source_hist)
    print("Clump degree 0..5:", {str(k): clump_hist.get(str(k), 0) for k in range(6)})


if __name__ == "__main__":
    main()
