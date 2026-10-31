#!/usr/bin/env python3
"""Retrieve all UKIDSS GPS DR8 sources within 65 arcsec of one batch.

This uses the WSA CrossID web form directly. Astroquery 0.4.11 sends its
CrossID fields in the URL and raises NotImplementedError after the POST. The
live WSA form instead needs the fields in the multipart POST body. Its form
also defines radius in arcseconds and nearest=0 as "All nearby objects".

The orchestrator calls this once for each numeric batch after Phase 1 passes.
Each call writes into a separate attempt folder, preserving failed diagnostics.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import astropy.units as u
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.table import Column, Table
from bs4 import BeautifulSoup


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
SOURCE_TABLE = PARENT / "query_input_batches/parent_clump_query_input_with_batch_id.tbl"
ORIGINAL_PARENT = PARENT / "gator_parent_centers_v1.tbl"
OUT = HERE / "_unset_batch_output"
FORM_URL = "http://surveys.roe.ac.uk:8080/wsa/crossID_form.jsp"
CROSSID_URL = "http://surveys.roe.ac.uk:8080/wsa/CrossID"

BATCH_ID = 0
EXPECTED_CLUMPS = 1000
RADIUS_ARCSEC = 65.0

# 'default' expands to sourceID, RA/Dec, mergedClass, J/H/K_1/K_2 aperture
# magnitudes and their errors in gpsSource. The added fields retain useful
# morphology and per-band processing/post-processing quality flags.
SELECT_LIST = (
    "default,mergedClassStat,"
    "jErrBits,jppErrBits,hErrBits,hppErrBits,"
    "k_1ErrBits,k_1ppErrBits,k_2ErrBits,k_2ppErrBits"
)

REQUIRED_COLUMNS = {
    "upload_ID", "upload_RA", "upload_Dec", "distance", "sourceID",
    "RA", "Dec", "mergedClass", "mergedClassStat",
    "JAperMag3", "JAperMag3Err", "HAperMag3", "HAperMag3Err",
    "K_1AperMag3", "K_1AperMag3Err", "K_2AperMag3", "K_2AperMag3Err",
    "jErrBits", "jppErrBits", "hErrBits", "hppErrBits",
    "k_1ErrBits", "k_1ppErrBits", "k_2ErrBits", "k_2ppErrBits",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")


def save_response(response: requests.Response, name: str) -> Path:
    """Save HTTP status, headers, request, and full body before interpreting it."""
    metadata_path = OUT / f"{name}.json"
    body_path = OUT / f"{name}.body"
    write_json(
        metadata_path,
        {
            "status_code": response.status_code,
            "url": response.url,
            "response_headers": dict(response.headers),
            "request_method": response.request.method,
            "request_url": response.request.url,
            "request_headers": dict(response.request.headers),
            "saved_at_utc": utc_now(),
        },
    )
    body = response.request.body
    if body is not None:
        (OUT / f"{name}.request_body").write_bytes(
            body if isinstance(body, bytes) else body.encode("utf-8")
        )
    with body_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
    return body_path


def load_batch() -> tuple[Table, SkyCoord, dict]:
    """Select the requested batch; never edit source catalogs."""
    if not SOURCE_TABLE.is_file() or not ORIGINAL_PARENT.is_file():
        raise FileNotFoundError("A required parent query table is missing")
    hashes = {
        "canonical_input_sha256_before": sha256_file(SOURCE_TABLE),
        "original_parent_sha256_before": sha256_file(ORIGINAL_PARENT),
    }
    full = Table.read(SOURCE_TABLE, format="ascii.ipac")
    if not {"clump_id", "ra", "dec", "batch_id"}.issubset(full.colnames):
        raise ValueError("Canonical table needs clump_id, ra, dec, batch_id")
    batch = full[full["batch_id"] == BATCH_ID]
    if len(batch) != EXPECTED_CLUMPS:
        raise ValueError(f"Batch {BATCH_ID} should have {EXPECTED_CLUMPS} clumps; found {len(batch)}")
    ids = [str(x) for x in batch["clump_id"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate clump_id in batch {BATCH_ID}")
    ra = np.asarray(batch["ra"], dtype=float)
    dec = np.asarray(batch["dec"], dtype=float)
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()):
        raise ValueError(f"Invalid batch-{BATCH_ID} coordinates")
    if not (((ra >= 0) & (ra < 360)).all() and ((dec >= -90) & (dec <= 90)).all()):
        raise ValueError(f"Batch-{BATCH_ID} coordinates outside RA/Dec bounds")
    centers = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    return batch, centers, hashes


def make_payload() -> dict:
    """Adapt Astroquery's payload only where the live WSA form proves needed.

    Astroquery uses params=payload, files={'file.txt': ...}, radius in arcmin,
    and nearest=1 for pairing='all'. The WSA form/docs instead require the
    fields in multipart form data, radius in arcsec, and nearest=0 for all.
    Two-clump probes saved in diagnostics independently confirmed the form.
    """
    return {
        "database": "UKIDSSDR8PLUS",
        "programmeID": 102,  # WSA and Astroquery both identify GPS as 102.
        "baseTable": "source",
        "radius": RADIUS_ARCSEC,  # WSA CrossID form labels this ARCSECONDS.
        "nearest": 0,  # Live form: 0=all nearby; 1=nearest only.
        "sys": "J",  # Astroquery's code for J2000 input coordinates.
        "qType": "form",
        "formaction": "region",
        "from": "source",
        "boxAlignment": "RADec",
        "xSize": "",
        "ySize": "",
        "select": "default",
        "selectList": SELECT_LIST,
        "where": "",
        "whereClause": "(priOrSec<=0 OR priOrSec=frameSetID)",
        "disp": "",
        "emailAddress": "",
        "format": "VOT",
        "compress": "GZIP",  # Still a VOTable; smaller download.
        "rows": 1,  # HTML preview only; does not cap downloadable rows.
    }


def coordinate_text(centers: SkyCoord) -> str:
    # Exactly one numeric RA Dec pair per row. Its 1-based line number becomes
    # WSA upload_ID, which we verify against upload_RA/upload_Dec afterward.
    return "".join(
        f"{ra:.9f} {dec:.9f}\n"
        for ra, dec in zip(centers.ra.deg, centers.dec.deg)
    )


def allowed_result_url(url: str) -> bool:
    parsed = urlparse(url)
    return (
        parsed.scheme in {"http", "https"}
        and parsed.hostname in {"wsa.roe.ac.uk", "surveys.roe.ac.uk"}
        and parsed.path.endswith((".xml", ".xml.gz"))
    )


def result_link(html: bytes, page_url: str) -> tuple[str | None, dict]:
    """Inspect the saved page for completion and its downloadable VOTable."""
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ", strip=True)
    status = {
        "query_finished_marker": "QUERY FINISHED:" in text,
        "all_nearby_marker": "All nearby objects:" in text,
        "gps_marker": "UKIDSS Galactic Plane Survey, GPS" in text,
        "dr8_marker": "UKIDSSDR8PLUS" in text,
        "uploaded_rows_marker": f"{EXPECTED_CLUMPS} rows uploaded" in text,
    }
    match = re.search(r"Query returned\s+([\d,]+)\s+result rows", text)
    status["html_reported_result_rows"] = int(match.group(1).replace(",", "")) if match else None
    link = soup.find("a", id="dl_id")
    url = urljoin(page_url, link.get("href", "")) if link else None
    status["download_url"] = url
    return url, status


def follow_status_if_needed(session: requests.Session, response: requests.Response,
                            page: bytes, report: dict) -> tuple[bytes, str]:
    """Follow a server Location or HTML refresh, saving each intermediate page."""
    url = response.url
    for step in range(1, 6):
        link, state = result_link(page, url)
        if state["query_finished_marker"] and link:
            return page, url
        location = response.headers.get("Location")
        if not location:
            soup = BeautifulSoup(page, "html.parser")
            refresh = soup.find("meta", attrs={"http-equiv": re.compile("refresh", re.I)})
            if refresh:
                value = refresh.get("content", "")
                location = value.split("url=", 1)[-1] if "url=" in value.lower() else None
        if not location:
            break
        next_url = urljoin(url, location)
        parsed = urlparse(next_url)
        if parsed.hostname not in {"wsa.roe.ac.uk", "surveys.roe.ac.uk"}:
            raise ValueError(f"WSA supplied an unexpected status URL: {next_url}")
        response = session.get(next_url, timeout=(15, 300), stream=True, allow_redirects=False)
        body_path = save_response(response, f"status_{step:02d}")
        page = body_path.read_bytes()
        url = response.url
        report.setdefault("status_pages", []).append(
            {"url": url, "http_status": response.status_code}
        )
        write_json(OUT / "validation_report.json", report)
    return page, url


def download_votable(session: requests.Session, url: str, report: dict) -> Path:
    if not allowed_result_url(url):
        raise ValueError(f"Unexpected WSA result link: {url}")
    raw_path = OUT / ("wsa_result.xml.gz" if url.endswith(".gz") else "wsa_result.xml")
    response = session.get(url, timeout=(15, 300), stream=True, allow_redirects=True)
    write_json(
        OUT / "download_response.json",
        {
            "status_code": response.status_code,
            "url": response.url,
            "headers": dict(response.headers),
            "request_url": response.request.url,
            "saved_at_utc": utc_now(),
        },
    )
    if response.status_code != 200:
        (OUT / "download_error.body").write_bytes(response.content)
        raise RuntimeError(f"WSA result download returned HTTP {response.status_code}")
    if not allowed_result_url(response.url):
        raise ValueError(f"Unexpected redirect for WSA result: {response.url}")
    size = 0
    with raw_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
                size += len(chunk)
                if size // (25 * 1024 * 1024) != (size - len(chunk)) // (25 * 1024 * 1024):
                    print(f"Downloaded {size / (1024 * 1024):.1f} MiB", flush=True)
    report["download_bytes"] = size
    report["download_sha256"] = sha256_file(raw_path)
    report["raw_votable"] = str(raw_path)
    write_json(OUT / "validation_report.json", report)
    return raw_path


def validate_table(raw_path: Path, batch: Table, centers: SkyCoord,
                   report: dict) -> None:
    print("Parsing downloaded VOTable with Astropy...", flush=True)
    if raw_path.suffix == ".gz":
        with gzip.open(raw_path, "rb") as handle:
            table = Table.read(handle, format="votable")
    else:
        table = Table.read(raw_path, format="votable")
    report["returned_columns"] = list(table.colnames)
    missing = sorted(REQUIRED_COLUMNS.difference(table.colnames))
    report["missing_required_columns"] = missing
    if missing:
        raise ValueError(f"WSA result missing required columns: {missing}")
    if len(table) == 0:
        raise ValueError("WSA result table has no rows")

    upload_id = np.asarray(table["upload_ID"], dtype=int)
    if not (((upload_id >= 1) & (upload_id <= len(batch))).all()):
        raise ValueError(f"WSA upload_ID is outside the 1..{len(batch)} input-row range")
    index = upload_id - 1
    upload_ra = np.asarray(table["upload_RA"], dtype=float)
    upload_dec = np.asarray(table["upload_Dec"], dtype=float)
    if not (
        np.allclose(upload_ra, centers.ra.deg[index], atol=1e-6, rtol=0)
        and np.allclose(upload_dec, centers.dec.deg[index], atol=1e-6, rtol=0)
    ):
        raise ValueError("WSA upload_ID positions do not match local row order")

    # WSA's CrossID notes say no-match rows have zero-valued catalog fields.
    # Such rows preserve coverage of input IDs but are NOT source pairings.
    source_ids = np.asarray(table["sourceID"], dtype=np.int64)
    is_match = source_ids > 0
    matches = table[is_match]
    matched_index = index[is_match]
    distances = np.asarray(matches["distance"], dtype=float)
    if not (np.isfinite(distances).all() and ((distances >= 0) & (distances <= RADIUS_ARCSEC + 1e-3)).all()):
        raise ValueError("Returned matching separation exceeds 65 arcsec or is invalid")

    source_positions = SkyCoord(
        ra=np.asarray(matches["RA"], dtype=float) * u.deg,
        dec=np.asarray(matches["Dec"], dtype=float) * u.deg,
        frame="icrs",
    )
    measured = centers[matched_index].separation(source_positions).arcsec
    maximum_distance_disagreement = float(np.max(np.abs(measured - distances))) if len(matches) else 0.0
    if maximum_distance_disagreement > 0.1:
        raise ValueError("WSA distance differs from SkyCoord spherical separation")

    clump_ids = np.asarray([str(x) for x in batch["clump_id"]])
    matches.add_column(Column(clump_ids[matched_index], name="clump_id"), index=0)
    matches.add_column(Column(np.full(len(matches), BATCH_ID, dtype=np.int16), name="batch_id"), index=1)
    counts = np.bincount(matched_index, minlength=len(batch))
    source_counter = Counter(np.asarray(matches["sourceID"], dtype=np.int64).tolist())
    duplicate_ids = {key for key, count in source_counter.items() if count > 1}
    duplicate_pairings = len(matches) - len(
        set(zip(matches["clump_id"].tolist(), matches["sourceID"].tolist()))
    )

    report.update(
        {
            "result_table_rows_including_no_match_placeholders": len(table),
            "no_match_placeholder_rows": int(np.count_nonzero(~is_match)),
            "total_returned_pairings": len(matches),
            "clumps_with_matches": int(np.count_nonzero(counts)),
            "clumps_with_zero_matches": int(np.count_nonzero(counts == 0)),
            "mean_matches_per_clump": float(np.mean(counts)),
            "median_matches_per_clump": float(np.median(counts)),
            "max_matches_per_clump": int(np.max(counts)),
            "clumps_with_multiple_matches": int(np.count_nonzero(counts > 1)),
            "unique_ukidss_source_ids": len(source_counter),
            "ukidss_sources_around_multiple_clumps": len(duplicate_ids),
            "extra_pairings_from_repeated_source_ids": sum(source_counter[x] - 1 for x in duplicate_ids),
            "duplicate_source_clump_pairs": duplicate_pairings,
            "upload_id_and_coordinate_mapping_valid": True,
            "max_distance_disagreement_arcsec": maximum_distance_disagreement,
            "jh_k1_k2_photometry_and_errors_present": True,
            "classification_and_quality_columns_present": True,
            "all_match_multiplicity_observed": bool(np.any(counts > 1)),
        }
    )
    if report["html_reported_result_rows"] != len(table):
        raise ValueError("Downloaded VOTable row count differs from WSA HTML count")
    if len(set(upload_id)) != len(batch):
        raise ValueError(f"Not all {len(batch)} uploaded IDs appear in WSA output")
    if not report["all_match_multiplicity_observed"]:
        raise ValueError("No multi-source clump observed; all-pairing still unverified")
    if duplicate_pairings:
        raise ValueError("Duplicate (clump_id, sourceID) pairs in WSA result")

    output_fits = OUT / f"ukidss_gps_dr8_batch_{BATCH_ID:02d}_pairings.fits"
    matches.write(output_fits, format="fits", overwrite=True)
    reread = Table.read(output_fits, format="fits")
    if len(reread) != len(matches) or not {"clump_id", "sourceID", "distance"}.issubset(reread.colnames):
        raise ValueError("FITS output failed round-trip validation")
    report["fits_output"] = str(output_fits)
    report["fits_output_bytes"] = output_fits.stat().st_size
    report["fits_round_trip_valid"] = True
    write_json(OUT / "validation_report.json", report)


def main() -> int:
    global BATCH_ID, EXPECTED_CLUMPS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", type=int, required=True)
    parser.add_argument("--expected-clumps", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--direct", action="store_true", help="Ignore environment proxies")
    args = parser.parse_args()
    if args.batch_id < 1 or args.expected_clumps < 1:
        parser.error("batch ID and expected clump count must be positive")
    BATCH_ID = args.batch_id
    EXPECTED_CLUMPS = args.expected_clumps
    OUT = args.output_dir.resolve()
    if OUT.exists():
        print(f"Existing batch output folder: {OUT}. Inspect it before rerunning.", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True)
    report = {
        "started_at_utc": utc_now(),
        "phase": 2,
        "batch_id": BATCH_ID,
        "database": "UKIDSSDR8PLUS",
        "programme": "GPS",
        "table": "source",
        "radius_arcsec": RADIUS_ARCSEC,
        "pairing": "all",
        "phase2_started": True,
        "status": "preparing",
    }
    try:
        batch, centers, hashes = load_batch()
        report.update(hashes)
        report["input_clumps"] = len(batch)
        report["first_clump_id"] = str(batch["clump_id"][0])
        report["last_clump_id"] = str(batch["clump_id"][-1])
        batch.write(OUT / f"input_batch_{BATCH_ID:02d}.ecsv", format="ascii.ecsv")
        coordinates = coordinate_text(centers)
        (OUT / "coordinates.txt").write_text(coordinates)
        payload = make_payload()
        write_json(OUT / "post_payload.json", payload)
        write_json(OUT / "validation_report.json", report)

        session = requests.Session()
        if args.direct:
            session.trust_env = False
        form = session.get(
            FORM_URL,
            params={"database": "UKIDSSDR8PLUS", "programmeID": 102, "baseTable": "source"},
            timeout=(15, 45), stream=True, allow_redirects=False,
        )
        form_path = save_response(form, "form_response")
        report["form_http_status"] = form.status_code
        if form.status_code != 200:
            raise RuntimeError(f"WSA CrossID form returned HTTP {form.status_code}")
        if b"UKIDSSDR8PLUS" not in form_path.read_bytes() or b"Galactic Plane Survey" not in form_path.read_bytes():
            raise RuntimeError("WSA form did not confirm DR8 GPS selection")

        print(f"Submitting {len(batch)} batch-{BATCH_ID} centers to WSA CrossID...", flush=True)
        response = session.post(
            CROSSID_URL,
            data=payload,  # WSA needs form fields in multipart body, not URL params.
            # This multipart file part is the live form's uploadFile=file.txt;
            # a duplicate scalar uploadFile field would confuse servlet parsing.
            files={"uploadFile": ("file.txt", coordinates.encode("utf-8"), "text/plain")},
            timeout=(15, 600), stream=True, allow_redirects=False,
        )
        post_path = save_response(response, "post_response")
        report["post_http_status"] = response.status_code
        report["post_body_bytes"] = post_path.stat().st_size
        report["status"] = "post_response_saved"
        write_json(OUT / "validation_report.json", report)
        print(f"WSA POST returned HTTP {response.status_code}; saved {post_path.stat().st_size} bytes", flush=True)
        if response.status_code not in (200, 302, 303, 307, 308):
            raise RuntimeError(f"WSA CrossID returned HTTP {response.status_code}")

        page, page_url = follow_status_if_needed(session, response, post_path.read_bytes(), report)
        download_url, page_state = result_link(page, page_url)
        report.update(page_state)
        write_json(OUT / "validation_report.json", report)
        if not all(
            page_state[key]
            for key in ("query_finished_marker", "all_nearby_marker", "gps_marker", "dr8_marker", "uploaded_rows_marker")
        ) or not download_url:
            raise RuntimeError(f"WSA did not provide a finished DR8 GPS all-nearby result for {len(batch)} rows")

        raw_path = download_votable(session, download_url, report)
        validate_table(raw_path, batch, centers, report)
        report["canonical_input_sha256_after"] = sha256_file(SOURCE_TABLE)
        report["original_parent_sha256_after"] = sha256_file(ORIGINAL_PARENT)
        report["inputs_unchanged"] = (
            report["canonical_input_sha256_before"] == report["canonical_input_sha256_after"]
            and report["original_parent_sha256_before"] == report["original_parent_sha256_after"]
        )
        if not report["inputs_unchanged"]:
            raise ValueError("An original input changed during the run")
        report["status"] = "batch_validated"
        report["finished_at_utc"] = utc_now()
        write_json(OUT / "validation_report.json", report)
        print(
            f"PASS: {report['total_returned_pairings']} pairings; "
            f"{report['clumps_with_matches']} clumps with matches; "
            f"{report['clumps_with_zero_matches']} with none.",
            flush=True,
        )
        return 0
    except Exception as error:
        report["status"] = "batch_failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
        report["finished_at_utc"] = utc_now()
        if SOURCE_TABLE.is_file():
            report["canonical_input_sha256_after"] = sha256_file(SOURCE_TABLE)
        if ORIGINAL_PARENT.is_file():
            report["original_parent_sha256_after"] = sha256_file(ORIGINAL_PARENT)
        write_json(OUT / "validation_report.json", report)
        print(f"Batch {BATCH_ID} failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
