#!/usr/bin/env python3
"""Run the required UKIDSS GPS DR8 Phase 1 check on batch 1 only.

This is deliberately a one-batch runner. It does not launch the remaining
batches. The Phase 1 gate has to produce a real result table that can be
inspected before any larger run is considered.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table


OUTPUT_DIR = Path(__file__).resolve().parent
PARENT_DIR = OUTPUT_DIR.parent
CANONICAL_INPUT = (
    PARENT_DIR
    / "query_input_batches"
    / "parent_clump_query_input_with_batch_id.tbl"
)
ORIGINAL_PARENT = PARENT_DIR / "gator_parent_centers_v1.tbl"
INPUT_SNAPSHOT = OUTPUT_DIR / "phase1_batch01_input_snapshot.ecsv"
PAYLOAD_FILE = OUTPUT_DIR / "phase1_query_configuration.json"
ATTEMPT_MARKER = OUTPUT_DIR / "phase1_request_attempted.json"
REPORT_FILE = OUTPUT_DIR / "phase1_report.json"
LOG_FILE = OUTPUT_DIR / "phase1.log"

DATABASE = "UKIDSSDR8PLUS"
PROGRAMME_ID = "GPS"
TABLE_NAME = "source"
RADIUS = 65 * u.arcsec
PAIRING = "all"
SYSTEM = "J2000"
ATTRIBUTES = "default"
BATCH_ID = 1
EXPECTED_BATCH_ROWS = 1000


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest without changing it."""
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, contents: dict) -> None:
    """Write a readable JSON artifact in this run's output folder."""
    path.write_text(json.dumps(contents, indent=2, sort_keys=True) + "\n")


def log(message: str) -> None:
    """Print each status line and save the same line to the run log."""
    print(message, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as log_file:
        log_file.write(message + "\n")


def inspect_astroquery_api() -> dict:
    """Record the installed public API before attempting the remote query."""
    from astroquery import __version__ as astroquery_version
    from astroquery.ukidss import Ukidss
    from astroquery.wfau import BaseWFAUClass
    from astroquery.wfau.core import _parse_dimension

    region_signature = str(inspect.signature(Ukidss.query_region))
    cross_id_signature = str(inspect.signature(Ukidss.query_cross_id_async))
    cross_id_source = inspect.getsource(BaseWFAUClass.query_cross_id_async)
    dimension_source = inspect.getsource(_parse_dimension)
    request_line = cross_id_source.find("self._request(")
    not_implemented_line = cross_id_source.find("raise NotImplementedError")

    return {
        "astroquery_version": astroquery_version,
        "crossid_url": Ukidss.CROSSID_URL,
        "query_region_signature": region_signature,
        "query_region_has_pairing_parameter": "pairing" in inspect.signature(
            Ukidss.query_region
        ).parameters,
        "query_cross_id_async_signature": cross_id_signature,
        "gps_programme_id_numeric": Ukidss.programmes_short.get(PROGRAMME_ID),
        "radius_payload_unit_from_source": (
            "arcmin" if "u.arcmin" in dimension_source else "unverified"
        ),
        "cross_id_source_has_request_before_unconditional_not_implemented": (
            request_line >= 0 and not_implemented_line > request_line
        ),
    }


def main() -> int:
    if ATTEMPT_MARKER.exists():
        print(
            "A Phase 1 request attempt is already recorded. Inspect the saved "
            "report instead of submitting the same 1,000-row query again.",
            file=sys.stderr,
        )
        return 2

    if not CANONICAL_INPUT.is_file():
        raise FileNotFoundError(f"Canonical query input is missing: {CANONICAL_INPUT}")
    if not ORIGINAL_PARENT.is_file():
        raise FileNotFoundError(f"Original parent table is missing: {ORIGINAL_PARENT}")

    input_hash_before = sha256_file(CANONICAL_INPUT)
    parent_hash_before = sha256_file(ORIGINAL_PARENT)
    full_input = Table.read(CANONICAL_INPUT, format="ascii.ipac")

    required_columns = {"clump_id", "ra", "dec", "batch_id"}
    missing_columns = required_columns.difference(full_input.colnames)
    if missing_columns:
        raise ValueError(f"Canonical table is missing columns: {sorted(missing_columns)}")

    batch = full_input[full_input["batch_id"] == BATCH_ID]
    if len(batch) != EXPECTED_BATCH_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_BATCH_ROWS} rows for numeric batch_id={BATCH_ID}; "
            f"found {len(batch)}. No remote request was submitted."
        )
    if len(set(str(value) for value in batch["clump_id"])) != len(batch):
        raise ValueError("Batch 1 contains duplicate clump_id values.")
    if np.ma.getmaskarray(batch["ra"]).any():
        raise ValueError("Batch 1 contains masked RA values.")
    if np.ma.getmaskarray(batch["dec"]).any():
        raise ValueError("Batch 1 contains masked Dec values.")

    # Astropy reads the IPAC RA/Dec columns with attached degree units.
    # Convert to plain numeric arrays before passing the units explicitly.
    ra = np.asarray(batch["ra"], dtype=float)
    dec = np.asarray(batch["dec"], dtype=float)
    if not np.isfinite(ra).all():
        raise ValueError("Batch 1 contains non-finite RA values.")
    if not np.isfinite(dec).all():
        raise ValueError("Batch 1 contains non-finite Dec values.")
    if not ((ra >= 0) & (ra < 360)).all():
        raise ValueError("Batch 1 contains right ascensions outside [0, 360) degrees.")
    if not ((dec >= -90) & (dec <= 90)).all():
        raise ValueError("Batch 1 contains declinations outside [-90, 90] degrees.")

    # Use the current canonical numeric batch_id input, not the archived
    # ukidss_batch_01.tbl whose batch_id is a descriptive string.
    batch.write(INPUT_SNAPSHOT, format="ascii.ecsv", overwrite=True)
    coordinates = SkyCoord(
        ra=ra,
        dec=dec,
        unit=(u.deg, u.deg),
        frame="icrs",
    )

    api = inspect_astroquery_api()
    from astroquery.ukidss import Ukidss

    client = Ukidss(database=DATABASE, programme_id=PROGRAMME_ID)
    call_options = {
        "radius": RADIUS,
        "database": DATABASE,
        "programme_id": PROGRAMME_ID,
        "table": TABLE_NAME,
        "pairing": PAIRING,
        "system": SYSTEM,
        "attributes": ATTRIBUTES,
    }

    # This asks Astroquery to build the request, but does not contact WSA.
    request_payload = client.query_cross_id_async(
        coordinates,
        get_query_payload=True,
        **call_options,
    )
    payload_summary = {
        key: value
        for key, value in request_payload.items()
        if key not in {"ra", "dec"}
    }
    write_json(PAYLOAD_FILE, payload_summary)

    started_at = datetime.now(timezone.utc).isoformat()
    write_json(
        ATTEMPT_MARKER,
        {
            "started_at_utc": started_at,
            "input_rows": len(batch),
            "batch_id": BATCH_ID,
            "database": DATABASE,
            "programme_id": PROGRAMME_ID,
            "table": TABLE_NAME,
            "radius_arcsec": 65.0,
            "pairing": PAIRING,
            "astroquery_version": api["astroquery_version"],
        },
    )

    report = {
        "created_at_utc": started_at,
        "phase1_batch_id": BATCH_ID,
        "phase1_input_rows": len(batch),
        "phase1_input_first_clump_id": str(batch["clump_id"][0]),
        "phase1_input_last_clump_id": str(batch["clump_id"][-1]),
        "preflight_fixes": [
            "An initial local-only attempt caught a degree-unit double application "
            "in SkyCoord construction before any WSA request was submitted. The "
            "runner now converts the IPAC columns to plain degree values first."
        ],
        "canonical_input": str(CANONICAL_INPUT),
        "canonical_input_sha256_before": input_hash_before,
        "original_parent_table": str(ORIGINAL_PARENT),
        "original_parent_table_sha256_before": parent_hash_before,
        "input_snapshot": str(INPUT_SNAPSHOT),
        "configuration": {
            "database": DATABASE,
            "programme_id": PROGRAMME_ID,
            "table": TABLE_NAME,
            "radius_arcsec": 65.0,
            "pairing": PAIRING,
            "system": SYSTEM,
            "attributes": ATTRIBUTES,
        },
        "astroquery_api": api,
        "request_payload_summary": payload_summary,
        "request_payload_radius_arcmin": payload_summary.get("radius"),
        "request_payload_programme_id_numeric": payload_summary.get("programmeID"),
        "gps_programme_mapping_confirmed": (
            payload_summary.get("programmeID") == api["gps_programme_id_numeric"]
        ),
        "radius_arcsec_to_payload_arcmin_confirmed": (
            api["radius_payload_unit_from_source"] == "arcmin"
            and abs(
                float(payload_summary.get("radius", float("nan")))
                - RADIUS.to_value(u.arcmin)
            )
            < 1e-12
        ),
        "query_attempts": 1,
        "queries_completed": 0,
        "ukidss_match_count": None,
        "returned_columns": None,
        "association_inspected": False,
        "photometry_and_flags_inspected": False,
        "phase2_enabled": False,
        "phase2_reason": "Phase 2 requires a successful, validated Phase 1 result table.",
    }

    log(
        f"Prepared one UKIDSS GPS DR8 CrossID request for {len(batch)} batch-1 "
        f"clump centers (65 arcsec; pairing={PAIRING})."
    )
    if not api["query_region_has_pairing_parameter"]:
        log("Confirmed query_region has no pairing parameter; using query_cross_id.")

    try:
        result = client.query_cross_id(coordinates, **call_options)
    except NotImplementedError as error:
        report.update(
            {
                "phase1_status": "failed_astroquery_not_implemented_after_request",
                "astroquery_http_response_object_returned": True,
                "wsa_endpoint_response_confirmed": False,
                "http_status_or_body_inspected": False,
                "returned_table_available": False,
                "exception_type": type(error).__name__,
                "exception_message": str(error),
                "matching_sources": None,
                "association_status": "unverified; no table was returned",
                "photometry_flags_status": "unverified; no table was returned",
                "pairing_behavior_status": (
                    "unverified; Astroquery mapped pairing='all' to "
                    "nearest=1, but WSA results were not returned for inspection"
                ),
            }
        )
        log(f"Phase 1 failed: {type(error).__name__}: {error}")
        log(
            "Astroquery returned an HTTP response object from its POST helper, "
            "then raised locally before inspecting the status or body. This does "
            "not confirm that WSA itself returned a successful response."
        )
    except Exception as error:  # Keep one failure report even for transport errors.
        report.update(
            {
                "phase1_status": "failed_before_result_table",
                "astroquery_http_response_object_returned": None,
                "wsa_endpoint_response_confirmed": False,
                "http_status_or_body_inspected": False,
                "returned_table_available": False,
                "exception_type": type(error).__name__,
                "exception_message": str(error),
                "traceback": traceback.format_exc(),
                "matching_sources": None,
                "association_status": "unverified; no table was returned",
                "photometry_flags_status": "unverified; no table was returned",
                "pairing_behavior_status": "unverified; no table was returned",
            }
        )
        log(f"Phase 1 failed before a result table: {type(error).__name__}: {error}")
    else:
        result.write(OUTPUT_DIR / "phase1_returned_table.ecsv", format="ascii.ecsv")
        report.update(
            {
                "phase1_status": "result_table_returned_review_required",
                "astroquery_http_response_object_returned": True,
                "wsa_endpoint_response_confirmed": False,
                "http_status_or_body_inspected": False,
                "returned_table_available": True,
                "queries_completed": 1,
                "ukidss_match_count": len(result),
                "returned_columns": list(result.colnames),
                "matching_sources": len(result),
                "result_table": str(OUTPUT_DIR / "phase1_returned_table.ecsv"),
                "association_status": "requires explicit review of returned columns",
                "photometry_flags_status": "requires explicit review of returned columns",
                "pairing_behavior_status": (
                    "requires comparison of returned associations with the "
                    "requested all-pairing behavior"
                ),
            }
        )
        log(f"Astroquery returned a table with {len(result)} rows and columns: {result.colnames}")

    report["canonical_input_sha256_after"] = sha256_file(CANONICAL_INPUT)
    report["original_parent_table_sha256_after"] = sha256_file(ORIGINAL_PARENT)
    report["canonical_input_unchanged"] = (
        report["canonical_input_sha256_before"]
        == report["canonical_input_sha256_after"]
    )
    report["original_parent_table_unchanged"] = (
        report["original_parent_table_sha256_before"]
        == report["original_parent_table_sha256_after"]
    )
    report["result_artifact_created"] = (OUTPUT_DIR / "phase1_returned_table.ecsv").is_file()
    report["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(REPORT_FILE, report)

    if report["phase1_status"] != "result_table_returned_review_required":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
