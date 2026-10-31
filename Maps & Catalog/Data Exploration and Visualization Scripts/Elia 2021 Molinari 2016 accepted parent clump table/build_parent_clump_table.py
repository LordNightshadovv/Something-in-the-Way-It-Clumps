#!/usr/bin/env python3
"""Build and validate the accepted Elia/Molinari parent-clump table.

The accepted rows are fixed by two existing diagnostic lists: exact-name
controls and the user-accepted positional-strong list. This script does not
search for, add, or remove matches.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.table import Column, Table


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parents[2]
ELIA_DEFAULT = (
    WORKSPACE_ROOT
    / "Maps & Catalog/Catalogs/Hi-GAL 360º physical properties (Elia 2021)/higal-elia-2021.csv"
)
PMW_DEFAULT = (
    WORKSPACE_ROOT
    / "Maps & Catalog/Catalogs/HI-GAL CSC (Molinari 2016)/J_A+A_591_A149_higalpmw.fits"
)
DIAGNOSTICS_DEFAULT = (
    WORKSPACE_ROOT
    / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 unmatched nearest-neighbor diagnostics/outputs"
)
OUTPUT_DEFAULT = SCRIPT_DIR

EXPECTED_EXACT = 677
EXPECTED_POSITIONAL_STRONG = 16_919
EXPECTED_TOTAL = EXPECTED_EXACT + EXPECTED_POSITIONAL_STRONG
GATOR_RADIUS_ARCSEC = 65.0

MASTER_FIELDS = [
    "elia_id",
    "clump_id",
    "elia_designation",
    "designation_350",
    "match_method",
    "match_type",
    "match_separation_arcsec",
    "pmw_rowid",
    "pmw_name",
    "pmw_ra",
    "pmw_dec",
    "ra",
    "dec",
    "pmw_glon_deg",
    "pmw_glat_deg",
    "elia_ra",
    "elia_dec",
    "elia_glon",
    "elia_glat",
    "query_coordinate_source",
    "query_ra_j2000_deg",
    "query_dec_j2000_deg",
    "d1_arcsec",
    "d2_arcsec",
    "d2_over_d1",
    "d2_minus_d1",
    "d2_minus_d1_arcsec",
    "mutual_nearest",
    "collision_flag",
    "designation_encoded_to_pmw_arcsec",
    "elia_bandmerged_center_to_pmw_arcsec",
    "FWHMA",
    "FWHMB",
    "PA",
    "Constr",
    "fitst",
    "r_fwhm_arcsec",
]


def text_value(value: Any) -> str:
    """Decode catalog strings and trim surrounding/fixed-width whitespace."""
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="strict")
    return str(value).strip()


def finite_number(value: Any, field_name: str) -> float:
    """Convert a CSV/FITS scalar to a finite float or raise a clear error."""
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} is not numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field_name} is not finite: {value!r}")
    return result


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plain_fits_value(value: Any) -> Any:
    """Return a JSON/CSV-friendly scalar while retaining raw numeric values."""
    if np.ma.is_masked(value):
        return None
    if isinstance(value, bytes):
        return text_value(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (float, int, bool)):
        return value
    return value


def check_close(label: str, reported: Any, original: Any, *, tolerance: float = 1e-6) -> None:
    first = finite_number(reported, f"diagnostic {label}")
    second = finite_number(original, f"FITS {label}")
    if not math.isclose(first, second, rel_tol=0.0, abs_tol=tolerance):
        raise ValueError(
            f"Input diagnostic {label}={first} does not match original FITS value {second}"
        )


def build(args: argparse.Namespace) -> dict[str, Any]:
    elia_path = args.elia_csv.expanduser().resolve()
    pmw_path = args.pmw_fits.expanduser().resolve()
    diagnostics_dir = args.diagnostics_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    exact_path = diagnostics_dir / "exact_name_control_offsets.csv"
    positional_path = diagnostics_dir / "very_strong_provisional_candidates.csv"
    required_files = [elia_path, pmw_path, exact_path, positional_path]
    missing_files = [str(path) for path in required_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError("Required input file(s) missing: " + ", ".join(missing_files))

    elia_rows = csv_rows(elia_path)
    exact_rows = csv_rows(exact_path)
    positional_rows = csv_rows(positional_path)

    elia_by_id: dict[str, dict[str, str]] = {}
    for row in elia_rows:
        clump_id = text_value(row["id"])
        if clump_id in elia_by_id:
            raise ValueError(f"Duplicate Elia id in original CSV: {clump_id}")
        elia_by_id[clump_id] = row

    requested_rowids = {
        int(row["claimed_pmw_rowid"]) for row in exact_rows
    } | {
        int(row["nearest_pmw_rowid"]) for row in positional_rows
    }
    # FITS rowid, rather than a designation lookup, is the stable index used to
    # retrieve original PMW centers and ellipse values. Index all rowids with
    # NumPy first, then materialize only the selected records.
    with fits.open(pmw_path, memmap=True) as hdul:
        unit_expectations = {
            "RAJ2000": "deg",
            "DEJ2000": "deg",
            "GLON": "deg",
            "GLAT": "deg",
            "FWHMA": "arcsec",
            "FWHMB": "arcsec",
            "PA": "deg",
        }
        fits_units = {name: hdul[1].columns[name].unit for name in unit_expectations}
        for column_name, expected_unit in unit_expectations.items():
            actual_unit = fits_units[column_name]
            if actual_unit is None or not u.Unit(actual_unit).is_equivalent(u.Unit(expected_unit)):
                raise ValueError(
                    f"Unexpected or missing FITS unit for {column_name}: {actual_unit!r}; expected {expected_unit}"
                )
        pmw_table = hdul[1].data
        all_rowids = np.asarray(pmw_table["rowid"], dtype=np.int64)
        if len(np.unique(all_rowids)) != len(all_rowids):
            raise ValueError("Molinari FITS rowid is not globally unique")
        rowid_to_index = {int(rowid): index for index, rowid in enumerate(all_rowids)}
        missing_rowids = sorted(requested_rowids - rowid_to_index.keys())
        if missing_rowids:
            raise ValueError(f"Accepted PMW rowids are absent from original FITS: {missing_rowids[:20]}")
        selected_fits_columns = (
            "rowid", "Name", "GLON", "GLAT", "RAJ2000", "DEJ2000",
            "FWHMA", "FWHMB", "PA", "fitst", "Constr",
        )
        pmw_by_rowid = {}
        for rowid in requested_rowids:
            record = pmw_table[rowid_to_index[rowid]]
            pmw_by_rowid[rowid] = {name: record[name] for name in selected_fits_columns}

    accepted: list[dict[str, Any]] = []
    provenance_checks = {
        "exact_elia_ids_verified": 0,
        "positional_elia_ids_verified": 0,
        "exact_pmw_rowids_verified_against_name": 0,
        "positional_pmw_rowids_verified_against_name": 0,
        "geometry_values_crosschecked_against_fits": 0,
        "pmw_centers_crosschecked_against_fits": 0,
    }

    def get_elia(clump_id: str, expected_designation: str, expected_350: str) -> dict[str, str]:
        if clump_id not in elia_by_id:
            raise ValueError(f"Accepted clump id {clump_id} is absent from original Elia CSV")
        row = elia_by_id[clump_id]
        if text_value(row["designation"]) != expected_designation:
            raise ValueError(f"Elia id {clump_id} has changed/mismatched designation")
        if text_value(row["designation_350"]) != expected_350:
            raise ValueError(f"Elia id {clump_id} has changed/mismatched DESIGNATION_350")
        return row

    def get_pmw(rowid_text: str, expected_name: str) -> dict[str, Any]:
        try:
            rowid = int(rowid_text)
        except ValueError as exc:
            raise ValueError(f"Invalid PMW rowid in accepted list: {rowid_text!r}") from exc
        if rowid not in pmw_by_rowid:
            raise ValueError(f"Accepted Molinari rowid {rowid} is absent from original FITS")
        row = pmw_by_rowid[rowid]
        actual_name = text_value(row["Name"])
        if actual_name != expected_name:
            raise ValueError(
                f"Molinari rowid {rowid} name {actual_name!r} does not match accepted-list name {expected_name!r}"
            )
        return row

    def compose_record(
        *,
        kind: str,
        source: dict[str, str],
        clump_id: str,
        elia_row: dict[str, str],
        pmw: dict[str, Any],
        separation: Any,
        d1: Any = "",
        d2: Any = "",
        d2_minus_d1: Any = "",
        query_source: Any = "",
        query_ra: Any = "",
        query_dec: Any = "",
        d2_over_d1: Any = "",
        mutual_nearest: Any = "",
        collision_flag: Any = "",
        designation_encoded_offset: Any = "",
        bandmerged_offset: Any = "",
    ) -> dict[str, Any]:
        pmw_ra = finite_number(plain_fits_value(pmw["RAJ2000"]), "PMW RAJ2000")
        pmw_dec = finite_number(plain_fits_value(pmw["DEJ2000"]), "PMW DEJ2000")
        fwhma = finite_number(plain_fits_value(pmw["FWHMA"]), "PMW FWHMA")
        fwhmb = finite_number(plain_fits_value(pmw["FWHMB"]), "PMW FWHMB")
        pa = finite_number(plain_fits_value(pmw["PA"]), "PMW PA")
        fwhm_radius = max(fwhma, fwhmb) / 2.0
        return {
            "elia_id": clump_id,
            "clump_id": clump_id,
            "elia_designation": text_value(elia_row["designation"]),
            "designation_350": text_value(elia_row["designation_350"]),
            "match_method": kind,
            "match_type": kind,
            "match_separation_arcsec": finite_number(separation, "match separation"),
            "pmw_rowid": int(pmw["rowid"]),
            "pmw_name": text_value(pmw["Name"]),
            "pmw_ra": pmw_ra,
            "pmw_dec": pmw_dec,
            "ra": pmw_ra,
            "dec": pmw_dec,
            "pmw_glon_deg": finite_number(plain_fits_value(pmw["GLON"]), "PMW GLON"),
            "pmw_glat_deg": finite_number(plain_fits_value(pmw["GLAT"]), "PMW GLAT"),
            "elia_ra": finite_number(elia_row["ra"], "Elia RA"),
            "elia_dec": finite_number(elia_row["dec"], "Elia Dec"),
            "elia_glon": finite_number(elia_row["glon"], "Elia glon"),
            "elia_glat": finite_number(elia_row["glat"], "Elia glat"),
            "query_coordinate_source": query_source,
            "query_ra_j2000_deg": query_ra,
            "query_dec_j2000_deg": query_dec,
            "d1_arcsec": d1,
            "d2_arcsec": d2,
            "d2_over_d1": d2_over_d1,
            "d2_minus_d1": d2_minus_d1,
            "d2_minus_d1_arcsec": d2_minus_d1,
            "mutual_nearest": mutual_nearest,
            "collision_flag": collision_flag,
            "designation_encoded_to_pmw_arcsec": designation_encoded_offset,
            "elia_bandmerged_center_to_pmw_arcsec": bandmerged_offset,
            "FWHMA": fwhma,
            "FWHMB": fwhmb,
            "PA": pa,
            "Constr": int(plain_fits_value(pmw["Constr"])),
            "fitst": int(plain_fits_value(pmw["fitst"])),
            "r_fwhm_arcsec": fwhm_radius,
        }

    exact_seen_ids: set[str] = set()
    exact_seen_rowids: set[int] = set()
    for source in exact_rows:
        clump_id = text_value(source["clump_id"])
        designation = text_value(source["elia_designation"])
        designation_350 = text_value(source["designation_350"])
        if clump_id in exact_seen_ids:
            raise ValueError(f"Duplicate exact-control Elia id: {clump_id}")
        exact_seen_ids.add(clump_id)
        if text_value(source["pmw_name"]) != designation_350:
            raise ValueError(f"Exact control {clump_id} does not have an exact DESIGNATION_350/Name match")
        elia_row = get_elia(clump_id, designation, designation_350)
        provenance_checks["exact_elia_ids_verified"] += 1
        pmw = get_pmw(source["claimed_pmw_rowid"], text_value(source["pmw_name"]))
        rowid = int(pmw["rowid"])
        if rowid in exact_seen_rowids:
            raise ValueError(f"Exact controls share PMW rowid {rowid}")
        exact_seen_rowids.add(rowid)
        provenance_checks["exact_pmw_rowids_verified_against_name"] += 1

        for control_field, fits_field in [
            ("exact_pmw_FWHMA_arcsec", "FWHMA"),
            ("exact_pmw_FWHMB_arcsec", "FWHMB"),
            ("exact_pmw_PA_deg_raw", "PA"),
        ]:
            check_close(control_field, source[control_field], plain_fits_value(pmw[fits_field]))
        provenance_checks["geometry_values_crosschecked_against_fits"] += 1

        encoded_sep = finite_number(
            source["designation_encoded_to_exact_pmw_arcsec"],
            "exact designation-to-PMW separation",
        )
        bandmerged_sep = finite_number(
            source["elia_bandmerged_center_to_exact_pmw_arcsec"],
            "exact Elia-bandmerged-center-to-PMW separation",
        )
        accepted.append(
            compose_record(
                kind="exact_name",
                source=source,
                clump_id=clump_id,
                elia_row=elia_row,
                pmw=pmw,
                separation=encoded_sep,
                designation_encoded_offset=encoded_sep,
                bandmerged_offset=bandmerged_sep,
            )
        )
        provenance_checks["pmw_centers_crosschecked_against_fits"] += 1

    positional_seen_ids: set[str] = set()
    positional_seen_rowids: set[int] = set()
    for source in positional_rows:
        clump_id = text_value(source["clump_id"])
        designation = text_value(source["elia_designation"])
        designation_350 = text_value(source["designation_350"])
        if clump_id in positional_seen_ids:
            raise ValueError(f"Duplicate positional-strong Elia id: {clump_id}")
        if clump_id in exact_seen_ids:
            raise ValueError(f"Elia id {clump_id} occurs in both exact and positional input lists")
        positional_seen_ids.add(clump_id)
        if text_value(source["provisional_category"]) != "very_strong_candidate":
            raise ValueError(f"Unexpected accepted-list category for Elia id {clump_id}")
        elia_row = get_elia(clump_id, designation, designation_350)
        provenance_checks["positional_elia_ids_verified"] += 1
        pmw = get_pmw(source["nearest_pmw_rowid"], text_value(source["nearest_pmw_name"]))
        rowid = int(pmw["rowid"])
        if rowid in positional_seen_rowids:
            raise ValueError(f"Accepted positional candidates share PMW rowid {rowid}")
        if rowid in exact_seen_rowids:
            raise ValueError(f"Positional candidate reuses exact-control PMW rowid {rowid}")
        positional_seen_rowids.add(rowid)
        provenance_checks["positional_pmw_rowids_verified_against_name"] += 1

        for input_field, fits_field in [
            ("nearest_pmw_ra_j2000_deg", "RAJ2000"),
            ("nearest_pmw_dec_j2000_deg", "DEJ2000"),
            ("nearest_pmw_glon_deg", "GLON"),
            ("nearest_pmw_glat_deg", "GLAT"),
            ("nearest_pmw_FWHMA_arcsec", "FWHMA"),
            ("nearest_pmw_FWHMB_arcsec", "FWHMB"),
            ("nearest_pmw_PA_deg_raw", "PA"),
            ("nearest_pmw_fitst", "fitst"),
            ("nearest_pmw_Constr", "Constr"),
        ]:
            check_close(input_field, source[input_field], plain_fits_value(pmw[fits_field]))
        provenance_checks["geometry_values_crosschecked_against_fits"] += 1
        provenance_checks["pmw_centers_crosschecked_against_fits"] += 1

        d1 = finite_number(source["d1_arcsec"], f"Elia id {clump_id} d1")
        d2 = finite_number(source["d2_arcsec"], f"Elia id {clump_id} d2")
        query_ra = finite_number(source["query_ra_j2000_deg"], "query RA")
        query_dec = finite_number(source["query_dec_j2000_deg"], "query Dec")
        accepted.append(
            compose_record(
                kind="positional_strong",
                source=source,
                clump_id=clump_id,
                elia_row=elia_row,
                pmw=pmw,
                separation=d1,
                d1=d1,
                d2=d2,
                d2_minus_d1=finite_number(source["d2_minus_d1_arcsec"], "d2-d1"),
                d2_over_d1=finite_number(source["d2_over_d1"], "d2/d1"),
                mutual_nearest=text_value(source["mutual_nearest"]),
                collision_flag=text_value(source["collision_flag"]),
                query_source=text_value(source["query_coordinate_source"]),
                query_ra=query_ra,
                query_dec=query_dec,
            )
        )

    if len(exact_rows) != EXPECTED_EXACT:
        raise ValueError(f"Expected {EXPECTED_EXACT} exact controls; got {len(exact_rows)}")
    if len(positional_rows) != EXPECTED_POSITIONAL_STRONG:
        raise ValueError(
            f"Expected {EXPECTED_POSITIONAL_STRONG} accepted positional-strong rows; got {len(positional_rows)}"
        )
    if len(accepted) != EXPECTED_TOTAL:
        raise ValueError(f"Expected {EXPECTED_TOTAL} total parent rows; got {len(accepted)}")

    accepted.sort(key=lambda row: int(row["clump_id"]))
    clump_ids = [str(row["clump_id"]) for row in accepted]
    pmw_rowids = [int(row["pmw_rowid"]) for row in accepted]
    if len(clump_ids) != len(set(clump_ids)):
        raise ValueError("Accepted master table contains duplicate Elia clump IDs")
    if len(pmw_rowids) != len(set(pmw_rowids)):
        raise ValueError("Accepted master table contains duplicate Molinari PMW rowids")

    # Prepare deliverable CSV with raw A/B/PA convention copied from original FITS.
    master_path = output_dir / "higal_parent_clumps_v1.csv"
    with master_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=MASTER_FIELDS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(accepted)

    # Gator accepts decimal-degree RA/Dec columns. The 65 arcsec retrieval radius
    # is set in Gator and is deliberately not written as a per-row column.
    ipac_table = Table()
    ipac_table.add_column(Column(clump_ids, name="clump_id", dtype="U16"))
    ipac_table.add_column(Column([row["ra"] for row in accepted], name="ra", unit=u.deg))
    ipac_table.add_column(Column([row["dec"] for row in accepted], name="dec", unit=u.deg))
    ipac_path = output_dir / "gator_parent_centers_v1.tbl"
    ipac_table.write(ipac_path, format="ascii.ipac", overwrite=True)

    # Reopen both outputs to validate their actual serialized forms.
    saved_master = csv_rows(master_path)
    parsed_ipac = Table.read(ipac_path, format="ascii.ipac")
    serialized_master_fits_rows = 0
    exact_separation_rows_checked = 0
    positional_separation_rows_checked = 0
    exact_separations: list[float] = []
    for row in saved_master:
        rowid = int(row["pmw_rowid"])
        pmw = pmw_by_rowid[rowid]
        if text_value(row["pmw_name"]) != text_value(pmw["Name"]):
            raise ValueError(f"Serialized master PMW name changed for rowid {rowid}")
        for master_field, fits_field in [
            ("pmw_ra", "RAJ2000"),
            ("pmw_dec", "DEJ2000"),
            ("FWHMA", "FWHMA"),
            ("FWHMB", "FWHMB"),
            ("PA", "PA"),
            ("Constr", "Constr"),
            ("fitst", "fitst"),
        ]:
            check_close(
                f"serialized master {master_field}",
                row[master_field],
                plain_fits_value(pmw[fits_field]),
            )
        if row["elia_id"] != row["clump_id"] or row["match_method"] != row["match_type"]:
            raise ValueError("Required master aliases disagree with their canonical fields")
        if row["ra"] != row["pmw_ra"] or row["dec"] != row["pmw_dec"]:
            raise ValueError("IPAC coordinate aliases disagree with PMW center fields")
        if row["match_method"] == "exact_name":
            separation = finite_number(row["match_separation_arcsec"], "exact-name match separation")
            encoded_offset = finite_number(
                row["designation_encoded_to_pmw_arcsec"],
                "exact-name designation-to-PMW separation",
            )
            if separation <= 0 or not math.isclose(separation, encoded_offset, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("Exact-name separation must retain its nonzero designation-to-PMW value")
            if row["d1_arcsec"] or row["d2_arcsec"]:
                raise ValueError("Exact-name rows should leave unmatched-only d1/d2 fields blank")
            exact_separations.append(separation)
            exact_separation_rows_checked += 1
        elif row["match_method"] == "positional_strong":
            if not math.isclose(
                finite_number(row["match_separation_arcsec"], "positional match separation"),
                finite_number(row["d1_arcsec"], "positional d1"),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("Positional match separation must equal the accepted d1")
            if row["d2_minus_d1"] != row["d2_minus_d1_arcsec"]:
                raise ValueError("Positional d2-d1 aliases disagree")
            positional_separation_rows_checked += 1
        else:
            raise ValueError(f"Unexpected match_method value: {row['match_method']!r}")
        serialized_master_fits_rows += 1
    ipac_names = list(parsed_ipac.colnames)
    if ipac_names != ["clump_id", "ra", "dec"]:
        raise ValueError(f"Unexpected IPAC columns/order: {ipac_names}")
    if len(parsed_ipac) != EXPECTED_TOTAL or len(saved_master) != EXPECTED_TOTAL:
        raise ValueError("Serialized outputs do not contain the expected 17,596 rows")
    if not parsed_ipac["ra"].unit.is_equivalent(u.deg) or not parsed_ipac["dec"].unit.is_equivalent(u.deg):
        raise ValueError("IPAC round-trip did not preserve degree units for ra/dec")
    if [text_value(value) for value in parsed_ipac["clump_id"]] != clump_ids:
        raise ValueError("IPAC round-trip changed clump_id values or order")
    ipac_ra = np.asarray(parsed_ipac["ra"], dtype=float)
    ipac_dec = np.asarray(parsed_ipac["dec"], dtype=float)
    source_ra = np.asarray([row["ra"] for row in accepted], dtype=float)
    source_dec = np.asarray([row["dec"] for row in accepted], dtype=float)
    if not np.allclose(ipac_ra, source_ra, rtol=0.0, atol=1e-10):
        raise ValueError("IPAC ra values do not round-trip to the master PMW centers")
    if not np.allclose(ipac_dec, source_dec, rtol=0.0, atol=1e-10):
        raise ValueError("IPAC dec values do not round-trip to the master PMW centers")

    def invalid_coordinate_ids() -> list[str]:
        invalid: list[str] = []
        for row in accepted:
            ra = float(row["ra"])
            dec = float(row["dec"])
            elia_ra = float(row["elia_ra"])
            elia_dec = float(row["elia_dec"])
            if not (0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0):
                invalid.append(str(row["clump_id"]))
            if not (0.0 <= elia_ra < 360.0 and -90.0 <= elia_dec <= 90.0):
                invalid.append(str(row["clump_id"]))
        return sorted(set(invalid), key=int)

    invalid_coords = invalid_coordinate_ids()
    invalid_geometry_ids = [
        str(row["clump_id"])
        for row in accepted
        if not all(math.isfinite(float(row[key])) for key in ("FWHMA", "FWHMB", "PA", "r_fwhm_arcsec"))
        or float(row["FWHMA"]) <= 0
        or float(row["FWHMB"]) <= 0
    ]
    oversized_ids = [
        str(row["clump_id"])
        for row in accepted
        if float(row["r_fwhm_arcsec"]) >= GATOR_RADIUS_ARCSEC
    ]
    max_fwhm_radius = max(float(row["r_fwhm_arcsec"]) for row in accepted)
    if invalid_coords:
        raise ValueError(f"Invalid Elia or PMW coordinates in accepted sample: {invalid_coords[:20]}")
    if invalid_geometry_ids:
        raise ValueError(f"Invalid PMW ellipse geometry in accepted sample: {invalid_geometry_ids[:20]}")

    match_counts = {
        "exact_name": sum(row["match_type"] == "exact_name" for row in accepted),
        "positional_strong": sum(row["match_type"] == "positional_strong" for row in accepted),
    }
    validation = {
        "status": "PASS" if not oversized_ids else "FLAGGED_RADIUS_COVERAGE",
        "sample_definition": {
            "exact_name_input": exact_path.name,
            "positional_strong_input": positional_path.name,
            "positional_rule_recomputed": False,
            "exclusions": "No review, distant, or other unmatched rows were added.",
            "identity_limit": "The positional-strong list is accepted as the requested sample, but its same-band cross-catalog proximity does not independently prove same-extracted-source identity or geometry transfer.",
        },
        "counts": {
            "original_elia_rows": len(elia_rows),
            "accepted_exact_name": match_counts["exact_name"],
            "accepted_positional_strong": match_counts["positional_strong"],
            "accepted_total": len(accepted),
            "unique_elia_ids": len(set(clump_ids)),
            "unique_pmw_rowids": len(set(pmw_rowids)),
            "invalid_elia_or_pmw_ra_dec": len(invalid_coords),
            "invalid_geometry": len(invalid_geometry_ids),
            "rows_with_half_max_fwhm_at_or_above_65_arcsec": len(oversized_ids),
        },
        "coordinate_and_separation_definitions": {
            "master_ra_dec": "Original Molinari 2016 higalpmw RAJ2000/DEJ2000 center in decimal degrees (J2000).",
            "exact_name_match_separation_arcsec": "Existing diagnostic control field designation_encoded_to_exact_pmw_arcsec; not zero. The separate Elia band-merged-center offset is retained in elia_bandmerged_center_to_pmw_arcsec.",
            "positional_strong_match_separation_arcsec": "Accepted diagnostic d1_arcsec, using its query coordinate source; d2_arcsec is also retained.",
            "geometry": "Raw Molinari FWHMA, FWHMB, PA, Constr, and fitst copied from FITS by rowid; A/B order and raw PA are preserved.",
            "gator_radius_arcsec": GATOR_RADIUS_ARCSEC,
            "radius_application": "Set the 65 arcsec circular preselection in Gator. The IPAC table contains no radius column and this script does not query Gator.",
        },
        "match_separation_validation": {
            "exact_name_rows_using_nonzero_encoded_coordinate_offset": exact_separation_rows_checked,
            "exact_name_offset_min_arcsec": min(exact_separations),
            "exact_name_offset_max_arcsec": max(exact_separations),
            "positional_rows_match_separation_equals_d1": positional_separation_rows_checked,
        },
        "coverage_check": {
            "definition": "max(FWHMA, FWHMB)/2 is the circumscribed half-FWHM radius.",
            "maximum_half_max_axis_arcsec": max_fwhm_radius,
            "strictly_below_65_arcsec": max_fwhm_radius < GATOR_RADIUS_ARCSEC,
            "affected_clump_ids": oversized_ids,
        },
        "fits_units_verified": fits_units,
        "source_row_verification": {
            **provenance_checks,
            "serialized_master_rows_crosschecked_against_fits_by_rowid_and_name": serialized_master_fits_rows,
        },
        "serialization_validation": {
            "master_csv_rows": len(saved_master),
            "ipac_rows": len(parsed_ipac),
            "ipac_column_names": ipac_names,
            "ipac_ra_dec_units": {"ra": str(parsed_ipac["ra"].unit), "dec": str(parsed_ipac["dec"].unit)},
            "ipac_roundtrip_matches_master_pmw_centers": True,
            "ipac_first_five_rows": [
                {
                    "clump_id": text_value(parsed_ipac["clump_id"][i]),
                    "ra": float(parsed_ipac["ra"][i]),
                    "dec": float(parsed_ipac["dec"][i]),
                }
                for i in range(5)
            ],
        },
        "input_sha256": {
            "elia_2021_csv": sha256(elia_path),
            "molinari_2016_pmw_fits": sha256(pmw_path),
            "exact_name_controls_csv": sha256(exact_path),
            "accepted_positional_strong_csv": sha256(positional_path),
        },
        "output_sha256": {
            "higal_parent_clumps_v1.csv": sha256(master_path),
            "gator_parent_centers_v1.tbl": sha256(ipac_path),
        },
    }
    report_path = output_dir / "validation_report.json"
    report_path.write_text(json.dumps(validation, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    # A successful script run still returns a report if the requested radius
    # check fails; the oversized IDs and failed status make that visible.
    print(json.dumps(validation, indent=2, sort_keys=True))
    print("First five IPAC rows:")
    for row in validation["serialization_validation"]["ipac_first_five_rows"]:
        print(row)
    return validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elia-csv", type=Path, default=ELIA_DEFAULT)
    parser.add_argument("--pmw-fits", type=Path, default=PMW_DEFAULT)
    parser.add_argument("--diagnostics-dir", type=Path, default=DIAGNOSTICS_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
