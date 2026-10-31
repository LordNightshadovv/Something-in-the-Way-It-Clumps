#!/usr/bin/env python3
"""Small, saved WSA CrossID probes using only clumps from numeric batch 1.

The first probe copies Astroquery 0.4.11's CrossID payload literally. The
other modes use the controls documented on WSA's live CrossID form. Every
HTTP response is saved before this script attempts to interpret its content.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests
from astropy.table import Table


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
INPUT = PARENT / "query_input_batches/parent_clump_query_input_with_batch_id.tbl"
PREVIOUS_PAYLOAD = (
    PARENT / "ukidss_gps_dr8_astroquery_phase1/phase1_query_configuration.json"
)
BASE_URL = "http://surveys.roe.ac.uk:8080/wsa/"
FORM_URL = BASE_URL + "crossID_form.jsp"
CROSSID_URL = BASE_URL + "CrossID"

# WSA documents these as GPS source columns. Default includes sourceID,
# RA/Dec, J/H/K_1/K_2 aperture photometry, magnitude errors and mergedClass.
QUALITY_COLUMNS = (
    "mergedClassStat,jErrBits,jppErrBits,hErrBits,hppErrBits,"
    "k_1ErrBits,k_1ppErrBits,k_2ErrBits,k_2ppErrBits"
)


def save_response(response: requests.Response, folder: Path, stem: str) -> None:
    """Persist exact body and status before examining any result page."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.body").write_bytes(response.content)
    (folder / f"{stem}.json").write_text(
        json.dumps(
            {
                "status_code": response.status_code,
                "url": response.url,
                "headers": dict(response.headers),
                "request_url": response.request.url,
                "request_headers": dict(response.request.headers),
                "location": response.headers.get("Location"),
                "content_length": len(response.content),
            },
            indent=2,
        )
        + "\n"
    )
    body = response.request.body
    if body is not None:
        (folder / f"{stem}.request_body").write_bytes(
            body if isinstance(body, bytes) else body.encode("utf-8")
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "astroquery_exact",
            "form_nearest",
            "form_all",
            "form_nearest_body",
            "form_all_body",
        ),
    )
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--gzip", action="store_true", help="Request GZIP VOTable")
    parser.add_argument("--direct", action="store_true", help="Ignore broken env proxy")
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        parser.error("--count must be from 1 to 1000")

    parent = Table.read(INPUT, format="ascii.ipac")
    batch = parent[parent["batch_id"] == 1]
    assert len(batch) == 1000
    chosen = batch[: args.count]
    suffix = "_gzip" if args.gzip else ""
    folder = HERE / "diagnostics" / f"{args.mode}_{args.count:04d}{suffix}"
    if folder.exists():
        parser.error(f"Probe already saved: {folder}")
    folder.mkdir(parents=True)
    chosen.write(folder / "input.ecsv", format="ascii.ecsv")
    coordinates = "".join(
        f"{float(row['ra']):.9f} {float(row['dec']):.9f}\n" for row in chosen
    )
    (folder / "coordinates.txt").write_text(coordinates)

    payload = json.loads(PREVIOUS_PAYLOAD.read_text())
    if args.mode != "astroquery_exact":
        # The form explicitly labels radius in arcsec and nearest=0 as all.
        payload["radius"] = 65.0
        payload["nearest"] = 1 if "nearest" in args.mode else 0
        payload["selectList"] = "default," + QUALITY_COLUMNS
        payload.pop("uploadFile", None)  # the form uploads this as a file part
    if args.gzip:
        payload["compress"] = "GZIP"
    (folder / "payload.json").write_text(json.dumps(payload, indent=2) + "\n")

    session = requests.Session()
    if args.direct:
        session.trust_env = False
    form = session.get(
        FORM_URL,
        params={"database": "UKIDSSDR8PLUS", "programmeID": 102, "baseTable": "source"},
        timeout=(15, 40),
        allow_redirects=False,
    )
    save_response(form, folder, "form_response")
    if form.status_code != 200:
        print(f"Form GET failed: HTTP {form.status_code}. Saved response in {folder}")
        return

    file_field = "file.txt" if args.mode == "astroquery_exact" else "uploadFile"
    post_options = {
        "data" if args.mode.endswith("_body") else "params": payload,
        "files": {file_field: ("file.txt", coordinates.encode("utf-8"), "text/plain")},
        "timeout": (15, 120),
        "allow_redirects": False,
    }
    response = session.post(CROSSID_URL, **post_options)
    save_response(response, folder, "post_response")
    print(
        f"{args.mode}: HTTP {response.status_code}; {len(response.content)} bytes; "
        f"Location={response.headers.get('Location')!r}; saved {folder}"
    )


if __name__ == "__main__":
    main()
