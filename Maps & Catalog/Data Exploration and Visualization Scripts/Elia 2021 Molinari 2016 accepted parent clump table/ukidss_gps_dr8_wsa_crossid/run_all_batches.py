#!/usr/bin/env python3
"""Run all numeric UKIDSS DR8 GPS CrossID batches after Phase 1 validation.

The current canonical IPAC table supplies clump centers and numeric batch_id.
The older ukidss_batch_XX.tbl files are read only as a consistency check.
Each successful batch gets a checksum checkpoint. Failed attempts and raw
HTTP responses stay on disk; rerunning skips completed, still-valid batches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
CANONICAL = PARENT / "query_input_batches/parent_clump_query_input_with_batch_id.tbl"
ARCHIVED = PARENT / "superseded_query_batch_files"
PHASE1 = HERE / "phase1_batch_01"
PRODUCTION = HERE / "production_batches"
SUMMARY = HERE / "production_summary.json"
FAILED = HERE / "failed_batch_ids.json"
MERGER = HERE / "merge_batches.py"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def discover_batches() -> tuple[dict[int, Table], str]:
    """Confirm all 18 archived batches exactly match the canonical rows."""
    parent = Table.read(CANONICAL, format="ascii.ipac")
    required = {"clump_id", "ra", "dec", "batch_id"}
    if not required.issubset(parent.colnames):
        raise ValueError(f"Canonical input lacks {sorted(required - set(parent.colnames))}")
    ids = np.asarray(parent["batch_id"], dtype=int)
    numbers = sorted(set(ids.tolist()))
    if numbers != list(range(1, 19)):
        raise ValueError(f"Expected contiguous numeric batches 1..18, found {numbers}")
    if len(set(str(x) for x in parent["clump_id"])) != len(parent):
        raise ValueError("Canonical parent has duplicate clump IDs")

    archived_paths = sorted(ARCHIVED.glob("ukidss_batch_*.tbl"))
    archived_ids = []
    for path in archived_paths:
        match = re.fullmatch(r"ukidss_batch_(\d+)\.tbl", path.name)
        if not match:
            raise ValueError(f"Unrecognized archived batch filename: {path.name}")
        archived_ids.append(int(match.group(1)))
    if archived_ids != numbers:
        raise ValueError("Archived batch files are missing, duplicated, or out of order")

    batches: dict[int, Table] = {}
    for batch_id, path in zip(numbers, archived_paths):
        canonical_batch = parent[ids == batch_id]
        archived_batch = Table.read(path, format="ascii.ipac")
        if len(archived_batch) != len(canonical_batch):
            raise ValueError(f"Archived batch {batch_id} row count differs from canonical")
        if not np.array_equal(
            np.asarray(archived_batch["clump_id"], dtype=str),
            np.asarray(canonical_batch["clump_id"], dtype=str),
        ):
            raise ValueError(f"Archived batch {batch_id} clump IDs differ from canonical")
        for column in ("ra", "dec"):
            if not np.array_equal(
                np.asarray(archived_batch[column], dtype=float),
                np.asarray(canonical_batch[column], dtype=float),
            ):
                raise ValueError(f"Archived batch {batch_id} {column} differs from canonical")
        expected = 596 if batch_id == 18 else 1000
        if len(canonical_batch) != expected:
            raise ValueError(f"Batch {batch_id} should have {expected} rows")
        batches[batch_id] = canonical_batch
    if sum(len(batch) for batch in batches.values()) != len(parent):
        raise ValueError("Batch rows do not sum to parent row count")
    return batches, sha256_file(CANONICAL)


def valid_result(batch_id: int, expected_rows: int, folder: Path,
                 canonical_hash: str) -> dict | None:
    """Check a finished batch without loading millions of FITS rows."""
    report_path = folder / "validation_report.json"
    fits_path = folder / f"ukidss_gps_dr8_batch_{batch_id:02d}_pairings.fits"
    raw_path = folder / "wsa_result.xml.gz"
    if not report_path.is_file() or not fits_path.is_file() or not raw_path.is_file():
        return None
    report = json.loads(report_path.read_text())
    expected_status = "phase1_validated" if batch_id == 1 else "batch_validated"
    if (
        report.get("status") != expected_status
        or int(report.get("batch_id", -1)) != batch_id
        or int(report.get("input_clumps", -1)) != expected_rows
        or report.get("canonical_input_sha256_before") != canonical_hash
        or not report.get("upload_id_and_coordinate_mapping_valid")
        or not report.get("all_match_multiplicity_observed")
        or not report.get("fits_round_trip_valid")
        or report.get("duplicate_source_clump_pairs") != 0
    ):
        return None
    with fits.open(fits_path, memmap=True) as hdus:
        if len(hdus) < 2 or hdus[1].header.get("NAXIS2") != report.get("total_returned_pairings"):
            return None
        names = set(hdus[1].columns.names)
        if not {"clump_id", "batch_id", "sourceID", "upload_ID"}.issubset(names):
            return None
    if sha256_file(raw_path) != report.get("download_sha256"):
        return None
    return {
        "batch_id": batch_id,
        "input_clumps": expected_rows,
        "pairings": report["total_returned_pairings"],
        "clumps_with_matches": report["clumps_with_matches"],
        "clumps_with_zero_matches": report["clumps_with_zero_matches"],
        "unique_source_ids_within_batch": report["unique_ukidss_source_ids"],
        "duplicate_source_clump_pairs": report["duplicate_source_clump_pairs"],
        "fits_path": str(fits_path),
        "fits_bytes": fits_path.stat().st_size,
        "fits_sha256": sha256_file(fits_path),
        "raw_votable_path": str(raw_path),
        "raw_votable_bytes": raw_path.stat().st_size,
        "report_path": str(report_path),
    }


def checkpoint_for(batch_id: int, expected_rows: int, canonical_hash: str) -> dict | None:
    """Accept a checkpoint only if its files still pass validation."""
    folder = PHASE1 if batch_id == 1 else PRODUCTION / f"batch_{batch_id:02d}"
    if batch_id == 1:
        return valid_result(batch_id, expected_rows, folder, canonical_hash)
    marker = folder / "completed.json"
    if not marker.is_file():
        return None
    saved = json.loads(marker.read_text())
    attempt = Path(saved.get("attempt_folder", ""))
    if not attempt.is_dir():
        return None
    current = valid_result(batch_id, expected_rows, attempt, canonical_hash)
    if current is None or current["fits_sha256"] != saved.get("fits_sha256"):
        return None
    return current


def next_attempt_folder(batch_id: int) -> Path:
    root = PRODUCTION / f"batch_{batch_id:02d}"
    root.mkdir(parents=True, exist_ok=True)
    for number in range(1, 100):
        candidate = root / f"attempt_{number:02d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Too many previous attempts for batch {batch_id}")


def transient_failure(attempt: Path) -> bool:
    """Retry transport errors and temporary server errors only."""
    path = attempt / "validation_report.json"
    if not path.is_file():
        return True
    report = json.loads(path.read_text())
    if report.get("error_type") in {
        "ConnectionError", "ConnectTimeout", "ReadTimeout", "Timeout",
        "ChunkedEncodingError", "RemoteDisconnected",
    }:
        return True
    for key in ("form_http_status", "post_http_status"):
        status = report.get(key)
        if status in (429, 500, 502, 503, 504):
            return True
    if "result download returned HTTP" in str(report.get("error", "")):
        return True
    return False


def update_summary(batches: dict[int, Table], canonical_hash: str,
                   completed: dict[int, dict], failures: dict[int, list]) -> None:
    data = {
        "updated_at_utc": now_utc(),
        "canonical_input": str(CANONICAL),
        "canonical_input_sha256": canonical_hash,
        "expected_batch_ids": list(batches),
        "expected_clump_count": sum(len(x) for x in batches.values()),
        "completed_batch_ids": sorted(completed),
        "failed_batch_ids": sorted(failures),
        "completed_batches": {str(k): v for k, v in completed.items()},
        "failed_attempts": {str(k): v for k, v in failures.items()},
        "pairings_in_completed_batches": sum(x["pairings"] for x in completed.values()),
    }
    save_json(SUMMARY, data)
    save_json(FAILED, {"updated_at_utc": now_utc(), "failed_batch_ids": sorted(failures)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Ignore broken environment proxy")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=30.0)
    args = parser.parse_args()
    if args.max_attempts < 1 or args.retry_delay < 0:
        parser.error("Attempts must be positive and retry delay nonnegative")
    batches, canonical_hash = discover_batches()
    phase1 = checkpoint_for(1, len(batches[1]), canonical_hash)
    if phase1 is None:
        raise RuntimeError("Phase 1 is not valid; production is gated")
    completed: dict[int, dict] = {1: phase1}
    failures: dict[int, list] = {}
    update_summary(batches, canonical_hash, completed, failures)

    for batch_id in list(batches)[1:]:
        expected = len(batches[batch_id])
        prior = checkpoint_for(batch_id, expected, canonical_hash)
        if prior is not None:
            completed[batch_id] = prior
            print(f"Batch {batch_id:02d}: valid checkpoint, skipping", flush=True)
            update_summary(batches, canonical_hash, completed, failures)
            continue

        print(f"Batch {batch_id:02d}: starting {expected} clumps", flush=True)
        for attempt_number in range(1, args.max_attempts + 1):
            attempt = next_attempt_folder(batch_id)
            command = [
                sys.executable, "-B", str(HERE / "run_batch.py"),
                "--batch-id", str(batch_id),
                "--expected-clumps", str(expected),
                "--output-dir", str(attempt),
            ]
            if args.direct:
                command.append("--direct")
            result = subprocess.run(command, check=False)
            validated = valid_result(batch_id, expected, attempt, canonical_hash)
            if result.returncode == 0 and validated is not None:
                marker = {**validated, "attempt_folder": str(attempt), "completed_at_utc": now_utc()}
                save_json(PRODUCTION / f"batch_{batch_id:02d}" / "completed.json", marker)
                completed[batch_id] = validated
                print(f"Batch {batch_id:02d}: checkpointed {validated['pairings']} pairings", flush=True)
                break

            failure = {
                "attempt_folder": str(attempt),
                "return_code": result.returncode,
                "failed_at_utc": now_utc(),
            }
            report_path = attempt / "validation_report.json"
            if report_path.is_file():
                report = json.loads(report_path.read_text())
                failure["error_type"] = report.get("error_type")
                failure["error"] = report.get("error")
            failures.setdefault(batch_id, []).append(failure)
            update_summary(batches, canonical_hash, completed, failures)
            if attempt_number < args.max_attempts and transient_failure(attempt):
                print(f"Batch {batch_id:02d}: transient failure, waiting {args.retry_delay}s", flush=True)
                time.sleep(args.retry_delay)
            else:
                print(f"Batch {batch_id:02d}: failed; preserving diagnostics", flush=True)
                break
        if batch_id in completed:
            failures.pop(batch_id, None)
        update_summary(batches, canonical_hash, completed, failures)

    if len(completed) == len(batches):
        print("All 18 batches validated; merging into one Parquet table...", flush=True)
        merge = subprocess.run([sys.executable, "-B", str(MERGER)], check=False)
        if merge.returncode != 0:
            print("All batches completed, but final merge failed; checkpoints remain valid", file=sys.stderr)
            return 1
        return 0
    print(f"Completed {len(completed)} of {len(batches)} batches; failed {sorted(failures)}", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
