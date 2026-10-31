#!/usr/bin/env python3
"""Keep source--clump pairings inside each fitted Hi-GAL 350 um ellipse.

The GLIMPSE and AllWISE inputs are IPAC fixed-width tables and are read in
chunks. UKIDSS is read from the validated, all-pairings Parquet table in row
batches. Original catalog columns are retained in the filtered Parquet files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from astropy import units as u
from astropy.coordinates import SkyCoord


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
PARENT_TABLE = PROJECT / "Maps & Catalog" / "Data Exploration and Visualization Scripts" / "Elia 2021 Molinari 2016 accepted parent clump table" / "higal_parent_clumps_v1.csv"
GLIMPSE_INPUT = PROJECT / "Maps & Catalog" / "Catalogs" / "glimpse_higal_bulk.tbl"
ALLWISE_INPUT = PROJECT / "Maps & Catalog" / "Catalogs" / "allwise_higal_bulk.tbl"
UKIDSS_INPUT = PROJECT / "Maps & Catalog" / "Data Exploration and Visualization Scripts" / "Elia 2021 Molinari 2016 accepted parent clump table" / "ukidss_gps_dr8_wsa_crossid" / "ukidss_gps_dr8_all_pairings.parquet"
UKIDSS_BATCH_REPORT = UKIDSS_INPUT.parent / "full_validation_report.json"


@dataclass(frozen=True)
class SurveyInput:
    name: str
    path: Path
    source_id: str
    clump_id: str
    ra: str
    dec: str
    format: str


SURVEYS = (
    SurveyInput("GLIMPSE I", GLIMPSE_INPUT, "designation", "clump_id_01", "ra", "dec", "ipac"),
    SurveyInput("AllWISE", ALLWISE_INPUT, "designation", "clump_id_01", "ra", "dec", "ipac"),
    SurveyInput("UKIDSS GPS DR8", UKIDSS_INPUT, "sourceID", "clump_id", "RA", "Dec", "parquet"),
)


def normalized_id(value: object) -> str | None:
    """Turn IDs from CSV, IPAC, and Parquet into a stable string key."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"null", "none", "nan", "<na>"}:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def load_parent_geometry(path: Path) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Load centers and dimensions, marking invalid rows for transparent reporting."""
    table = pd.read_csv(path, dtype={"clump_id": "string"})
    needed = {"clump_id", "pmw_ra", "pmw_dec", "FWHMA", "FWHMB", "PA"}
    missing = needed.difference(table.columns)
    if missing:
        raise ValueError(f"Parent table is missing required columns: {sorted(missing)}")

    geometries: dict[str, dict[str, float]] = {}
    invalid: dict[str, str] = {}
    for row in table.to_dict(orient="records"):
        key = normalized_id(row["clump_id"])
        if key is None:
            raise ValueError("Parent table contains an empty clump_id")
        try:
            ra, dec, fwhma, fwhmb, pa_deg = (float(row[name]) for name in ("pmw_ra", "pmw_dec", "FWHMA", "FWHMB", "PA"))
        except (TypeError, ValueError):
            invalid[key] = "non_numeric_geometry"
            continue
        if not all(math.isfinite(value) for value in (ra, dec, fwhma, fwhmb, pa_deg)):
            invalid[key] = "non_finite_geometry"
        elif not 0 <= ra <= 360 or not -90 <= dec <= 90:
            invalid[key] = "center_out_of_range"
        elif fwhma <= 0 or fwhmb <= 0:
            invalid[key] = "non_positive_fwhm"
        else:
            # Preserve FWHMA/FWHMB as given. They are axes a/b in the source
            # catalog, even when the numeric value of FWHMB is larger.
            geometries[key] = {"ra": ra, "dec": dec, "a": fwhma / 2.0, "b": fwhmb / 2.0, "pa": pa_deg}
    return geometries, invalid


def ipac_layout(path: Path) -> tuple[list[str], list[tuple[int, int]], dict[str, str], int]:
    """Read column names/types and fixed-width spans from an IPAC table header."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle):
            if line.startswith("|"):
                header_line = line.rstrip("\r\n")
                type_line = next(handle).rstrip("\r\n")
                # Unit and null-value rows follow the type row.
                next(handle)
                next(handle)
                first_data_line = line_number + 4
                break
        else:
            raise ValueError(f"No pipe-delimited IPAC header found in {path}")

    boundaries = [index for index, char in enumerate(header_line) if char == "|"]
    names = [header_line[boundaries[i] + 1:boundaries[i + 1]].strip() for i in range(len(boundaries) - 1)]
    types = [type_line[boundaries[i] + 1:boundaries[i + 1]].strip().lower() for i in range(len(boundaries) - 1)]
    if not names or len(names) != len(types):
        raise ValueError(f"Could not parse matching IPAC column names/types from {path}")
    # The first data field starts at byte zero; subsequent fields start just
    # after each header bar. Column widths are fixed by those bar positions.
    colspecs = [(0, boundaries[1])] + [(boundaries[i] + 1, boundaries[i + 1]) for i in range(1, len(boundaries) - 1)]
    return names, colspecs, dict(zip(names, types)), first_data_line


def ipac_chunks(path: Path, batch_size: int) -> Iterable[pd.DataFrame]:
    names, colspecs, types, first_data_line = ipac_layout(path)
    dtype: dict[str, str] = {}
    for name, kind in types.items():
        if kind in {"char", "varchar", "string"}:
            dtype[name] = "string"
        elif kind in {"int", "long", "short", "byte"}:
            dtype[name] = "Int64"
        elif kind in {"double", "float", "real"}:
            dtype[name] = "float64"
    reader = pd.read_fwf(
        path,
        colspecs=colspecs,
        names=names,
        skiprows=first_data_line,
        dtype=dtype,
        chunksize=batch_size,
        na_values=["null", "NULL"],
        keep_default_na=True,
    )
    yield from reader


def source_batches(survey: SurveyInput, batch_size: int) -> Iterable[pd.DataFrame]:
    if survey.format == "ipac":
        yield from ipac_chunks(survey.path, batch_size)
    else:
        parquet_file = pq.ParquetFile(survey.path)
        for batch in parquet_file.iter_batches(batch_size=batch_size):
            yield batch.to_pandas()


def ellipse_values(
    frame: pd.DataFrame,
    survey: SurveyInput,
    geometries: dict[str, dict[str, float]],
    invalid_geometry: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return q, separation, inside, status, and normalized clump IDs per row."""
    count = len(frame)
    q = np.full(count, np.nan, dtype="float64")
    separation = np.full(count, np.nan, dtype="float64")
    inside = np.zeros(count, dtype=bool)
    status = np.full(count, "unmatched_clump_id", dtype=object)
    clump_ids = frame[survey.clump_id].map(normalized_id).to_numpy(dtype=object)
    source_ids = frame[survey.source_id].map(normalized_id).to_numpy(dtype=object)

    numeric_ra = pd.to_numeric(frame[survey.ra], errors="coerce").to_numpy(dtype="float64")
    numeric_dec = pd.to_numeric(frame[survey.dec], errors="coerce").to_numpy(dtype="float64")
    candidate_idx: list[int] = []
    for i, key in enumerate(clump_ids):
        if source_ids[i] is None:
            status[i] = "missing_source_id"
        elif key in invalid_geometry:
            status[i] = "invalid_clump_geometry"
        elif key in geometries:
            if math.isfinite(numeric_ra[i]) and 0 <= numeric_ra[i] < 360 and math.isfinite(numeric_dec[i]) and -90 <= numeric_dec[i] <= 90:
                candidate_idx.append(i)
            else:
                status[i] = "invalid_source_coordinates"

    if candidate_idx:
        idx = np.asarray(candidate_idx, dtype="int64")
        keys = clump_ids[idx]
        centers_ra = np.fromiter((geometries[key]["ra"] for key in keys), dtype="float64", count=len(idx))
        centers_dec = np.fromiter((geometries[key]["dec"] for key in keys), dtype="float64", count=len(idx))
        a = np.fromiter((geometries[key]["a"] for key in keys), dtype="float64", count=len(idx))
        b = np.fromiter((geometries[key]["b"] for key in keys), dtype="float64", count=len(idx))
        pa_deg = np.fromiter((geometries[key]["pa"] for key in keys), dtype="float64", count=len(idx))
        centers = SkyCoord(ra=centers_ra * u.deg, dec=centers_dec * u.deg, frame="icrs")
        sources = SkyCoord(ra=numeric_ra[idx] * u.deg, dec=numeric_dec[idx] * u.deg, frame="icrs")
        east, north = centers.spherical_offsets_to(sources)
        east_arcsec = east.to_value(u.arcsec)
        north_arcsec = north.to_value(u.arcsec)
        angle = np.deg2rad(pa_deg)
        along_a = east_arcsec * np.sin(angle) + north_arcsec * np.cos(angle)
        along_b = east_arcsec * np.cos(angle) - north_arcsec * np.sin(angle)
        q_values = (along_a / a) ** 2 + (along_b / b) ** 2
        # Astropy's spherical transforms introduce sub-nanoscopic roundoff at
        # an analytically exact ellipse boundary. Snap only that floating-point
        # neighborhood to q=1 so the documented q <= 1 rule stays literal.
        q_values[np.isclose(q_values, 1.0, rtol=0.0, atol=5e-10)] = 1.0
        sep_values = centers.separation(sources).to_value(u.arcsec)
        q[idx] = q_values
        separation[idx] = sep_values
        inside_values = q_values <= 1.0
        inside[idx] = inside_values
        status[idx] = np.where(inside_values, "inside_ellipse", "outside_ellipse")
    return q, separation, inside, status, clump_ids


def arrow_table(frame: pd.DataFrame) -> pa.Table:
    return pa.Table.from_pandas(frame, preserve_index=False, safe=False)


def reference_separation_sample(frame: pd.DataFrame, survey: SurveyInput, sample_size: int = 32) -> dict[str, object]:
    """Check a survey's own reported separation against Astropy in arcseconds."""
    if survey.format == "ipac":
        ra_name, dec_name, distance_name = "ra_01", "dec_01", "dist_x"
        source = "IRSA dist_x versus source ra/dec and uploaded ra_01/dec_01"
        unit_evidence = "IPAC metadata declares dist_x in arcsec"
    else:
        ra_name, dec_name, distance_name = "upload_RA", "upload_Dec", "distance"
        source = "UKIDSS distance versus source RA/Dec and upload_RA/upload_Dec"
        unit_evidence = "Parquet/FITS VOTable did not declare a unit; values match Astropy angular separations in arcsec"
    if not all(name in frame.columns for name in (ra_name, dec_name, distance_name, survey.ra, survey.dec)):
        return {"checked": 0, "pass": False, "reason": "reference columns missing"}
    values = frame[[ra_name, dec_name, distance_name, survey.ra, survey.dec]].head(sample_size).apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return {"checked": 0, "pass": False, "reason": "no finite reference rows"}
    query = SkyCoord(ra=values[ra_name].to_numpy() * u.deg, dec=values[dec_name].to_numpy() * u.deg, frame="icrs")
    source_coords = SkyCoord(ra=values[survey.ra].to_numpy() * u.deg, dec=values[survey.dec].to_numpy() * u.deg, frame="icrs")
    calculated = query.separation(source_coords).to_value(u.arcsec)
    reported = values[distance_name].to_numpy(dtype="float64")
    differences = np.abs(calculated - reported)
    return {
        "checked": len(differences),
        "pass": bool(np.all(differences <= 1e-5)),
        "comparison": source,
        "reported_distance_unit": "arcsec",
        "unit_evidence": unit_evidence,
        "max_absolute_difference_arcsec": float(np.max(differences)),
    }


def append_parquet(writer_box: list[pq.ParquetWriter | None], path: Path, table: pa.Table) -> None:
    if writer_box[0] is None:
        writer_box[0] = pq.ParquetWriter(path, table.schema, compression="zstd", use_dictionary=True)
    writer_box[0].write_table(table, row_group_size=min(100_000, max(1, table.num_rows)))


def update_source_shared_state(connection: sqlite3.Connection, survey_name: str, source_ids: pd.Series, clump_ids: np.ndarray, inside: np.ndarray) -> None:
    pairs = []
    for source, clump, keep in zip(source_ids, clump_ids, inside):
        if keep:
            source_key = normalized_id(source)
            if source_key is not None and clump is not None:
                pairs.append((survey_name, source_key, clump))
    connection.executemany(
        """INSERT INTO source_state(survey, source_id, first_clump, shared)
           VALUES (?, ?, ?, 0)
           ON CONFLICT(survey, source_id) DO UPDATE SET
             shared = MAX(source_state.shared, source_state.first_clump != excluded.first_clump)""",
        pairs,
    )


def validate_synthetic_geometry() -> dict[str, object]:
    """Hand-check axis ends, a rotated ellipse, and points just outside it."""
    center = SkyCoord(ra=359.999 * u.deg, dec=0 * u.deg, frame="icrs")
    pa = 45.0
    a, b = 2.0, 1.0
    angle = np.deg2rad(pa)
    # Coordinates are east/north offsets. These are the positive ends of axes A
    # and B for PA=45 degrees; the next two points are 1 percent outside.
    points = [
        (math.sqrt(2), math.sqrt(2), "A_boundary"),
        (1 / math.sqrt(2), -1 / math.sqrt(2), "B_boundary"),
        (1.01 * math.sqrt(2), 1.01 * math.sqrt(2), "A_outside"),
        (1.01 / math.sqrt(2), -1.01 / math.sqrt(2), "B_outside"),
    ]
    records = []
    for east_arcsec, north_arcsec, label in points:
        bearing = math.degrees(math.atan2(east_arcsec, north_arcsec)) % 360
        distance = math.hypot(east_arcsec, north_arcsec) * u.arcsec
        source = center.directional_offset_by(bearing * u.deg, distance)
        d_east, d_north = center.spherical_offsets_to(source)
        e, n = d_east.to_value(u.arcsec), d_north.to_value(u.arcsec)
        along_a = e * math.sin(angle) + n * math.cos(angle)
        along_b = e * math.cos(angle) - n * math.sin(angle)
        q_value = (along_a / a) ** 2 + (along_b / b) ** 2
        if math.isclose(q_value, 1.0, rel_tol=0.0, abs_tol=5e-10):
            q_value = 1.0
        records.append({"case": label, "ellipse_q": q_value, "inside": q_value <= 1.0})

    # PA=0 degrees: north is the A axis, east is B. This also exercises RA wrap.
    north_end = center.directional_offset_by(0 * u.deg, 2 * u.arcsec)
    east_end = center.directional_offset_by(90 * u.deg, 1 * u.arcsec)
    north_sep = center.separation(north_end).to_value(u.arcsec)
    east_sep = center.separation(east_end).to_value(u.arcsec)
    north_east, north_north = center.spherical_offsets_to(north_end)
    east_east, east_north = center.spherical_offsets_to(east_end)
    q_north = (north_north.to_value(u.arcsec) / 2) ** 2 + (north_east.to_value(u.arcsec) / 1) ** 2
    q_east = (east_north.to_value(u.arcsec) / 2) ** 2 + (east_east.to_value(u.arcsec) / 1) ** 2
    q_north = 1.0 if math.isclose(q_north, 1.0, rel_tol=0.0, abs_tol=5e-10) else q_north
    q_east = 1.0 if math.isclose(q_east, 1.0, rel_tol=0.0, abs_tol=5e-10) else q_east
    assert abs(q_north - 1.0) < 1e-8 and abs(q_east - 1.0) < 1e-8
    assert [row["inside"] for row in records] == [True, True, False, False]
    assert all(abs(row["ellipse_q"] - expected) < 1e-8 for row, expected in zip(records, [1.0, 1.0, 1.0201, 1.0201]))
    assert north_sep <= 2.000001 and east_sep <= 1.000001
    # PA=90 puts axis A eastward; axis B is north/south. Here A is the smaller
    # dimension to ensure the computation does not reorder FWHMA/FWHMB.
    east_a = center.directional_offset_by(90 * u.deg, 1 * u.arcsec)
    north_b = center.directional_offset_by(0 * u.deg, 2 * u.arcsec)
    e_a, n_a = center.spherical_offsets_to(east_a)
    e_b, n_b = center.spherical_offsets_to(north_b)
    q_east_a = (e_a.to_value(u.arcsec) / 1) ** 2 + (n_a.to_value(u.arcsec) / 2) ** 2
    q_north_b = (e_b.to_value(u.arcsec) / 1) ** 2 + (n_b.to_value(u.arcsec) / 2) ** 2
    q_east_a = 1.0 if math.isclose(q_east_a, 1.0, rel_tol=0.0, abs_tol=5e-10) else q_east_a
    q_north_b = 1.0 if math.isclose(q_north_b, 1.0, rel_tol=0.0, abs_tol=5e-10) else q_north_b
    assert abs(q_east_a - 1.0) < 1e-8 and abs(q_north_b - 1.0) < 1e-8
    return {"pass": True, "rotated_45_degree_cases": records, "pa_zero_checks": {"north_axis_q": q_north, "east_axis_q": q_east}, "pa_90_a_smaller_than_b_checks": {"east_axis_a_q": q_east_a, "north_axis_b_q": q_north_b, "dimensions_kept_as_a_1_b_2_arcsec": True}, "ra_wrap_center_deg": 359.999}


def run_pipeline(pilot: bool, pilot_rows: int, batch_size: int, output_dir: Path) -> dict[str, object]:
    geometries, invalid_geometry = load_parent_geometry(PARENT_TABLE)
    parent_ids = set(geometries) | set(invalid_geometry)
    ukidss_batch_provenance = None
    if UKIDSS_BATCH_REPORT.exists():
        batch_report = json.loads(UKIDSS_BATCH_REPORT.read_text(encoding="utf-8"))
        if batch_report.get("status") != "all_batches_validated_and_merged":
            raise ValueError("UKIDSS source Parquet does not have a successful all-batches validation report")
        expected_batches = batch_report.get("expected_batch_ids", [])
        completed_batches = batch_report.get("completed_batch_ids", [])
        if sorted(expected_batches) != sorted(completed_batches):
            raise ValueError("UKIDSS completed batch IDs do not match the expected batch IDs")
        ukidss_batch_provenance = {"batch_count": len(completed_batches), "batch_ids": completed_batches, "input_pairings": batch_report.get("total_returned_pairings")}
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    parent_retained_counts = {key: 0 for key in parent_ids}
    association_path = output_dir / "combined_association_index.parquet"
    association_writer: list[pq.ParquetWriter | None] = [None]
    shared_ids: dict[str, int] = {}

    with tempfile.TemporaryDirectory(prefix="ellipse_filter_stats_") as work_dir:
        db = sqlite3.connect(Path(work_dir) / "stats.sqlite")
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("CREATE TABLE source_state (survey TEXT, source_id TEXT, first_clump TEXT, shared INTEGER NOT NULL, PRIMARY KEY (survey, source_id)) WITHOUT ROWID")

        for survey in SURVEYS:
            if not survey.path.exists():
                raise FileNotFoundError(f"Missing {survey.name} input: {survey.path}")
            print(f"Processing {survey.name}: {survey.path}", flush=True)
            label = survey.name.lower().replace(" ", "").replace("dr8", "")
            if label == "glimpsei":
                label = "glimpse"
            elif label == "ukidssgps":
                label = "ukidss"
            filtered_path = output_dir / f"{label}_ellipse_filtered.parquet"
            invalid_path = output_dir / f"{label}_invalid_or_unmatched.parquet"
            filtered_writer: list[pq.ParquetWriter | None] = [None]
            invalid_writer: list[pq.ParquetWriter | None] = [None]
            input_rows = retained_rows = rejected_rows = invalid_rows = 0
            status_counts: dict[str, int] = {}
            retained_per_clump: dict[str, int] = {}
            separation_check: dict[str, object] | None = None
            observed_batch_ids: set[int] = set()
            batch_limit = pilot_rows if pilot else None
            batches_read = 0

            for frame in source_batches(survey, batch_size):
                if batch_limit is not None:
                    frame = frame.iloc[:max(0, batch_limit - input_rows)].copy()
                    if frame.empty:
                        break
                input_rows += len(frame)
                batches_read += 1
                if survey.format == "parquet" and "batch_id" in frame:
                    observed_batch_ids.update(int(value) for value in pd.to_numeric(frame["batch_id"], errors="coerce").dropna().unique())
                if separation_check is None:
                    separation_check = reference_separation_sample(frame, survey)
                q, separation, inside, statuses, clump_ids = ellipse_values(frame, survey, geometries, invalid_geometry)
                status_series = pd.Series(statuses, index=frame.index)
                valid = np.isin(statuses, ["inside_ellipse", "outside_ellipse"])
                keep = statuses == "inside_ellipse"
                reject = statuses == "outside_ellipse"
                invalid_mask = ~valid
                if np.any(q[keep] > 1.0) or np.any(~np.isfinite(q[keep])):
                    raise AssertionError(f"A retained {survey.name} pairing has ellipse_q > 1 or a non-finite q")
                retained_rows += int(keep.sum())
                rejected_rows += int(reject.sum())
                invalid_rows += int(invalid_mask.sum())
                for status, n in status_series.value_counts(dropna=False).items():
                    status_counts[str(status)] = status_counts.get(str(status), 0) + int(n)
                for key in clump_ids[keep]:
                    retained_per_clump[key] = retained_per_clump.get(key, 0) + 1
                    if key in parent_retained_counts:
                        parent_retained_counts[key] += 1

                enriched = frame.copy()
                if survey.clump_id != "clump_id":
                    enriched["clump_id"] = pd.Series(clump_ids, index=frame.index, dtype="string")
                enriched["separation_arcsec"] = separation
                enriched["ellipse_q"] = q
                enriched["inside_ellipse"] = pd.array(keep, dtype="boolean")
                if keep.any():
                    append_parquet(filtered_writer, filtered_path, arrow_table(enriched.loc[keep]))
                if invalid_mask.any():
                    bad = enriched.loc[invalid_mask].copy()
                    bad["validation_status"] = statuses[invalid_mask]
                    append_parquet(invalid_writer, invalid_path, arrow_table(bad))

                source_values = frame[survey.source_id]
                update_source_shared_state(db, survey.name, source_values, clump_ids, keep)
                index = pd.DataFrame({
                    "survey": survey.name,
                    "source_id": source_values.map(normalized_id).astype("string"),
                    "clump_id": pd.Series(clump_ids, index=frame.index, dtype="string"),
                    "separation_arcsec": separation,
                    "ellipse_q": q,
                    "inside_ellipse": pd.array(np.where(valid, keep, pd.NA), dtype="boolean"),
                    "validation_status": statuses,
                })
                append_parquet(association_writer, association_path, arrow_table(index))

                if batches_read % 10 == 0:
                    print(f"  {survey.name}: processed {input_rows:,} pairings", flush=True)

                if batch_limit is not None and input_rows >= batch_limit:
                    break

            if filtered_writer[0] is not None:
                filtered_writer[0].close()
            if invalid_writer[0] is not None:
                invalid_writer[0].close()
            db.commit()
            shared = db.execute("SELECT COUNT(*) FROM source_state WHERE survey=? AND shared=1", (survey.name,)).fetchone()[0]
            shared_ids[survey.name] = int(shared)
            if input_rows != retained_rows + rejected_rows + invalid_rows:
                raise AssertionError(f"Pairing counts do not reconcile for {survey.name}")
            if not pilot and survey.format == "ipac":
                metadata_rows = int(next((line.split("=", 1)[1].strip() for line in survey.path.open(errors="replace") if line.startswith("\\RowsRetrieved")), "-1"))
                if input_rows != metadata_rows:
                    raise AssertionError(f"Parsed {input_rows} rows, but IPAC header reports {metadata_rows} for {survey.name}")
            if not pilot and survey.format == "parquet":
                metadata_rows = pq.ParquetFile(survey.path).metadata.num_rows
                if input_rows != metadata_rows:
                    raise AssertionError(f"Parsed {input_rows} rows, but UKIDSS Parquet metadata reports {metadata_rows}")
                expected_batch_ids = set(ukidss_batch_provenance["batch_ids"]) if ukidss_batch_provenance else set()
                if observed_batch_ids != expected_batch_ids:
                    raise AssertionError(f"UKIDSS input batch_id values {sorted(observed_batch_ids)} do not match the validated batch manifest {sorted(expected_batch_ids)}")
            if separation_check is not None and not separation_check.get("pass", False):
                raise AssertionError(f"Survey separation reference check failed for {survey.name}: {separation_check}")
            filtered_readback_rows = pq.ParquetFile(filtered_path).metadata.num_rows if filtered_path.exists() else 0
            if filtered_readback_rows != retained_rows:
                raise AssertionError(f"Filtered Parquet readback count failed for {survey.name}")
            if filtered_path.exists() and retained_rows:
                sample = pq.read_table(filtered_path, columns=["ellipse_q", "inside_ellipse"]).slice(0, 100)
                if not np.all(sample["ellipse_q"].to_numpy() <= 1.0) or not np.all(sample["inside_ellipse"].to_numpy()):
                    raise AssertionError(f"Filtered Parquet sample failed membership readback for {survey.name}")
            if invalid_path.exists() and pq.ParquetFile(invalid_path).metadata.num_rows != invalid_rows:
                raise AssertionError(f"Invalid-row Parquet readback count failed for {survey.name}")
            summaries.append({
                "survey": survey.name,
                "input_path": str(survey.path),
                "input_pairings": input_rows,
                "retained_inside": retained_rows,
                "rejected_outside": rejected_rows,
                "invalid_or_unmatched": invalid_rows,
                "retention_percent_of_all_pairings": 100.0 * retained_rows / input_rows if input_rows else 0.0,
                "clumps_with_retained_sources": sum(value > 0 for value in retained_per_clump.values()),
                "clumps_with_zero_retained_sources": (len(parent_ids) - sum(value > 0 for value in retained_per_clump.values())) if not pilot else None,
                "shared_sources_across_multiple_retained_clumps": shared,
                "status_counts": status_counts,
                "reported_separation_crosscheck": separation_check,
                "observed_ukidss_batch_ids": sorted(observed_batch_ids) if survey.format == "parquet" else None,
                "filtered_path": str(filtered_path),
                "invalid_rows_path": str(invalid_path) if invalid_rows else None,
                "input_rows_processed": input_rows,
                "filtered_parquet_readback_rows": filtered_readback_rows,
            })
        if association_writer[0] is not None:
            association_writer[0].close()
        db.close()

    expected_index_rows = sum(int(summary["input_pairings"]) for summary in summaries)
    association_readback_rows = pq.ParquetFile(association_path).metadata.num_rows if association_path.exists() else 0
    if association_readback_rows != expected_index_rows:
        raise AssertionError(f"Association index contains {association_readback_rows} rows; expected {expected_index_rows}")

    for summary in summaries:
        summary["shared_sources_across_multiple_retained_clumps"] = shared_ids[summary["survey"]]
    report = {
        "run_mode": "pilot" if pilot else "full",
        "parent_table": str(PARENT_TABLE),
        "parent_clumps": len(parent_ids),
        "valid_parent_geometries": len(geometries),
        "invalid_parent_geometries": invalid_geometry,
        "pa_convention": "degrees north through east; PA is along Molinari axis a/FWHMA; preserve axis labels",
        "offset_method": "Astropy SkyCoord.spherical_offsets_to and SkyCoord.separation (ICRS), units arcsec",
        "ellipse_transform": "x_A=E*sin(PA)+N*cos(PA); y_B=E*cos(PA)-N*sin(PA); q=(x_A/(FWHMA/2))^2+(y_B/(FWHMB/2))^2",
        "synthetic_geometry_validation": validate_synthetic_geometry(),
        "association_index_path": str(association_path),
        "association_index_expected_rows": expected_index_rows,
        "association_index_readback_rows": association_readback_rows,
        "ukidss_batch_provenance": ukidss_batch_provenance,
        "surveys": summaries,
        "counts_reconcile": all(s["input_pairings"] == s["retained_inside"] + s["rejected_outside"] + s["invalid_or_unmatched"] for s in summaries),
        "source_identity_caveat": "The parent table documents 16,919 positional_strong Molinari matches whose source identity/geometry transfer is not independently established; filtered rows retain clump_id, which can be joined to the parent table to recover match_method and other provenance fields.",
    }
    report_file = output_dir / ("pilot_validation_report.json" if pilot else "ellipse_filter_validation_report.json")
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=lambda value: value.item() if isinstance(value, np.generic) else str(value)) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=lambda value: value.item() if isinstance(value, np.generic) else str(value)))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Process only the first --pilot-rows pairings per survey")
    parser.add_argument("--pilot-rows", type=int, default=25_000, help="Rows per survey in a pilot run (default: 25000)")
    parser.add_argument("--batch-size", type=int, default=100_000, help="Rows read per chunk (default: 100000)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory; defaults to outputs/pilot or outputs/full")
    args = parser.parse_args()
    if args.pilot_rows <= 0 or args.batch_size <= 0:
        parser.error("--pilot-rows and --batch-size must be positive")
    default_dir = HERE / "outputs" / ("pilot" if args.pilot else "full")
    run_pipeline(args.pilot, args.pilot_rows, args.batch_size, args.output_dir or default_dir)


if __name__ == "__main__":
    main()
