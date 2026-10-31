#!/usr/bin/env python3
"""Audit positional candidates for Elia 2021 rows lacking an exact 2016 PMW ID.

This is a diagnostic only. It does not assign a counterpart, edit either
catalog, apply an ellipse cut, or contact Gator. Exact-name matches are kept
as a control sample and to identify PMW rows already claimed by a known join.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Matplotlib's config cache belongs in a writable temporary folder.
MPL_CACHE = Path(tempfile.gettempdir()) / "elia_molinari_nn_matplotlib_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import FK5, SkyCoord, match_coordinates_sky
from astropy.io import fits
from astropy.time import Time
import astropy


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parents[2]
ELIA_CSV = (
    WORKSPACE_ROOT
    / "Maps & Catalog"
    / "Catalogs"
    / "Hi-GAL 360º physical properties (Elia 2021)"
    / "higal-elia-2021.csv"
)
PMW_FITS = (
    WORKSPACE_ROOT
    / "Maps & Catalog"
    / "Catalogs"
    / "HI-GAL CSC (Molinari 2016)"
    / "J_A+A_591_A149_higalpmw.fits"
)
OUTPUT_DIR = SCRIPT_DIR / "outputs"

L_MIN_DEG = 10.0
L_MAX_DEG = 60.0
B_MAX_ABS_DEG = 1.0
RADIUS_SWEEP_ARCSEC = [1, 2, 3, 5, 10, 20]
EXPECTED_EXACT_NAME_UNMATCHED_ROWS = 22147

# Selected after inspecting the first run: 5 arcsec is the largest tested
# radius with zero within-radius many-to-one collisions and only one row that
# has a second PMW neighbor inside the same radius. The distance distribution
# has no sharp knee, so this is an operational triage cutoff, not a proven
# identity threshold or purity guarantee.
PROVISIONAL_STRONG_RADIUS_ARCSEC = 5.0
PROVISIONAL_DISTANT_RADIUS_ARCSEC = 20.0

J2000 = FK5(equinox=Time("J2000"))
NAME_COORDINATE_RE = re.compile(
    r"^HIGALPM(?P<glon>\d{1,3}\.\d+)(?P<sign>[+-])(?P<glat>\d+(?:\.\d+))$",
    flags=re.IGNORECASE,
)


def number(value: Any) -> float:
    """Parse a CSV or FITS value; blanks and dash nulls become NaN."""
    if value is None or np.ma.is_masked(value):
        return math.nan
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("ascii", errors="replace")
    if isinstance(value, str):
        value = value.strip()
        if value in {"", "-", "null", "None", "nan", "NaN"}:
            return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def text(value: Any) -> str:
    """Decode a display string and remove fixed-width FITS padding."""
    if value is None or np.ma.is_masked(value):
        return ""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("ascii", errors="replace").rstrip(" \x00")
    return str(value).strip()


def fits_identifier(value: Any) -> str:
    """Decode a FITS key and remove only the right-side fixed-width padding."""
    if value is None or np.ma.is_masked(value):
        return ""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("ascii", errors="replace").rstrip(" \x00")
    return str(value).rstrip(" \x00")


def has_key(value: str) -> bool:
    return value.strip() not in {"", "-"}


def valid_equatorial(ra: float, dec: float) -> bool:
    return (
        math.isfinite(ra)
        and math.isfinite(dec)
        and 0.0 <= ra < 360.0
        and -90.0 <= dec <= 90.0
    )


def valid_galactic(glon: float, glat: float) -> bool:
    return (
        math.isfinite(glon)
        and math.isfinite(glat)
        and 0.0 <= glon < 360.0
        and -90.0 <= glat <= 90.0
    )


def parse_designation_position(value: str) -> tuple[float, float] | None:
    """Read l,b encoded in an HIGALPM designation; return degrees or None."""
    match = NAME_COORDINATE_RE.fullmatch(value.strip())
    if not match:
        return None
    glon = float(match.group("glon"))
    glat_abs = float(match.group("glat"))
    glat = glat_abs if match.group("sign") == "+" else -glat_abs
    return (glon, glat) if valid_galactic(glon, glat) else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_elia(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = list(reader.fieldnames or [])
        required = {"id", "designation", "glon", "glat", "ra", "dec", "designation_350"}
        missing = required.difference(columns)
        if missing:
            raise ValueError(f"Elia input lacks expected columns: {sorted(missing)}")
        return list(reader), columns


def read_pmw(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with fits.open(path, memmap=True) as hdul:
        if len(hdul) < 2 or hdul[1].data is None:
            raise ValueError("Expected the Molinari PMW table in FITS extension 1.")
        hdu = hdul[1]
        data = hdu.data
        names = list(data.names or [])
        required = {
            "rowid", "Name", "GLON", "GLAT", "RAJ2000", "DEJ2000",
            "FWHMA", "FWHMB", "PA", "fitst", "Constr",
        }
        missing = required.difference(names)
        if missing:
            raise ValueError(f"PMW FITS table lacks expected columns: {sorted(missing)}")

        expected_units = {
            "GLON": "deg", "GLAT": "deg", "RAJ2000": "deg", "DEJ2000": "deg",
            "FWHMA": "arcsec", "FWHMB": "arcsec", "PA": "deg",
        }
        units = {name: hdu.columns[name].unit for name in names if hdu.columns[name].unit}
        unit_errors = {}
        for name, expected in expected_units.items():
            actual = hdu.columns[name].unit
            if actual is None or u.Unit(actual) != u.Unit(expected):
                unit_errors[name] = {"actual": actual, "expected": expected}
        if unit_errors:
            raise ValueError(f"Unexpected PMW coordinate/geometry units: {unit_errors}")

        quality_fields = [
            name for name in [
                "e_FWHMA", "e_FWHMB", "e_PA", "Chi2O", "Ncomp", "NCont",
                "Clump", "Guess", "Group",
            ] if name in names
        ]
        rows = []
        for index in range(len(data)):
            row: dict[str, Any] = {}
            for field in [*required, *quality_fields]:
                value = data[field][index]
                if field == "Name":
                    row[field] = fits_identifier(value)
                elif field in {"Guess", "Group"}:
                    row[field] = text(value)
                elif field in {"rowid", "fitst", "Constr", "Ncomp", "NCont", "Clump"}:
                    parsed = number(value)
                    row[field] = int(parsed) if math.isfinite(parsed) else None
                else:
                    row[field] = number(value)
            rows.append(row)
        schema = {
            "extension_name": hdu.header.get("EXTNAME"),
            "row_count": len(rows),
            "columns": names,
            "column_units": units,
            "verified_units": expected_units,
            "quality_fields_included_when_present": quality_fields,
        }
    return rows, schema


def explicit_coordinate_pairs(columns: list[str]) -> dict[str, tuple[str, str]]:
    """Find plausible explicit 350-um position pairs by exact field names."""
    lower_to_original = {name.lower(): name for name in columns}
    variants = {
        "equatorial": [
            ("ra_350", "dec_350"), ("ra350", "dec350"),
            ("ra_350_deg", "dec_350_deg"),
        ],
        "galactic": [
            ("glon_350", "glat_350"), ("glon350", "glat350"),
            ("glon_350_deg", "glat_350_deg"),
        ],
    }
    found: dict[str, tuple[str, str]] = {}
    for kind, pairs in variants.items():
        for first, second in pairs:
            if first in lower_to_original and second in lower_to_original:
                found[kind] = (lower_to_original[first], lower_to_original[second])
                break
    return found


def choose_query_positions(
    elia_rows: list[dict[str, str]],
    footprint_indices: list[int],
    explicit_pairs: dict[str, tuple[str, str]],
) -> tuple[dict[int, dict[str, Any]], Counter[str]]:
    """Choose explicit 350 coords, else designation l/b, else Elia RA/Dec."""
    selected: dict[int, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    for index in footprint_indices:
        row = elia_rows[index]
        glon = number(row.get("glon"))
        glat = number(row.get("glat"))
        ra = number(row.get("ra"))
        dec = number(row.get("dec"))
        designation_350 = row.get("designation_350", "") or ""
        parsed_name = parse_designation_position(designation_350)
        result: dict[str, Any] = {
            "query_ra_deg": math.nan,
            "query_dec_deg": math.nan,
            "query_glon_deg": math.nan,
            "query_glat_deg": math.nan,
            "coordinate_source": "invalid_no_usable_position",
            "designation_parsed_glon_deg": parsed_name[0] if parsed_name else math.nan,
            "designation_parsed_glat_deg": parsed_name[1] if parsed_name else math.nan,
            "elia_bandmerged_ra_deg": ra,
            "elia_bandmerged_dec_deg": dec,
        }

        used = False
        if "equatorial" in explicit_pairs:
            ra_field, dec_field = explicit_pairs["equatorial"]
            explicit_ra = number(row.get(ra_field))
            explicit_dec = number(row.get(dec_field))
            if valid_equatorial(explicit_ra, explicit_dec):
                result.update(
                    query_ra_deg=explicit_ra,
                    query_dec_deg=explicit_dec,
                    coordinate_source=f"explicit_350_equatorial:{ra_field}/{dec_field}",
                )
                used = True
        if not used and "galactic" in explicit_pairs:
            glon_field, glat_field = explicit_pairs["galactic"]
            explicit_glon = number(row.get(glon_field))
            explicit_glat = number(row.get(glat_field))
            if valid_galactic(explicit_glon, explicit_glat):
                result.update(
                    query_glon_deg=explicit_glon,
                    query_glat_deg=explicit_glat,
                    coordinate_source=f"explicit_350_galactic:{glon_field}/{glat_field}",
                )
                used = True
        if not used and parsed_name is not None:
            result.update(
                query_glon_deg=parsed_name[0],
                query_glat_deg=parsed_name[1],
                coordinate_source="designation_350_encoded_galactic",
            )
            used = True
        if not used and valid_equatorial(ra, dec):
            result.update(
                query_ra_deg=ra,
                query_dec_deg=dec,
                coordinate_source="elia_bandmerged_equatorial_fallback",
            )
        elif not used and valid_galactic(glon, glat):
            # The band-merged Galactic center is retained as a last-resort
            # fallback only if its equatorial counterpart was unavailable.
            result.update(
                query_glon_deg=glon,
                query_glat_deg=glat,
                coordinate_source="elia_bandmerged_galactic_fallback",
            )

        source = result["coordinate_source"]
        selected[index] = result
        counts[source] += 1
    return selected, counts


def skycoord_for_records(records: list[dict[str, Any]]) -> tuple[SkyCoord, list[int]]:
    """Build a J2000 SkyCoord array from mixed equatorial/Galactic records."""
    valid_indices: list[int] = []
    ra_values: list[float] = []
    dec_values: list[float] = []
    gal_indices: list[int] = []
    gal_l: list[float] = []
    gal_b: list[float] = []
    for local_index, record in enumerate(records):
        source = record["coordinate_source"]
        ra = number(record.get("query_ra_deg"))
        dec = number(record.get("query_dec_deg"))
        glon = number(record.get("query_glon_deg"))
        glat = number(record.get("query_glat_deg"))
        if valid_equatorial(ra, dec):
            valid_indices.append(local_index)
            ra_values.append(ra)
            dec_values.append(dec)
            gal_indices.append(-1)
        elif valid_galactic(glon, glat):
            valid_indices.append(local_index)
            ra_values.append(math.nan)
            dec_values.append(math.nan)
            gal_indices.append(len(gal_l))
            gal_l.append(glon)
            gal_b.append(glat)

    sky_ra = np.asarray(ra_values, dtype=float)
    sky_dec = np.asarray(dec_values, dtype=float)
    if gal_l:
        transformed = SkyCoord(
            l=np.asarray(gal_l) * u.deg,
            b=np.asarray(gal_b) * u.deg,
            frame="galactic",
        ).transform_to(J2000)
        for index_in_output, gal_index in enumerate(gal_indices):
            if gal_index >= 0:
                sky_ra[index_in_output] = transformed.ra.deg[gal_index]
                sky_dec[index_in_output] = transformed.dec.deg[gal_index]
    coords = SkyCoord(ra=sky_ra * u.deg, dec=sky_dec * u.deg, frame=J2000)
    return coords, valid_indices


def valid_pmw_geometry(row: dict[str, Any]) -> bool:
    a, b, pa = number(row.get("FWHMA")), number(row.get("FWHMB")), number(row.get("PA"))
    return math.isfinite(a) and a > 0 and math.isfinite(b) and b > 0 and math.isfinite(pa)


def half_longer_axis(row: dict[str, Any]) -> float:
    if not valid_pmw_geometry(row):
        return math.nan
    return max(float(row["FWHMA"]), float(row["FWHMB"])) / 2.0


def percentile_summary(values: list[float]) -> dict[str, float | int | None]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if not len(finite):
        return {"n": 0, "min": None, "p05": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    quantiles = np.percentile(finite, [5, 50, 90, 95, 99])
    return {
        "n": int(len(finite)),
        "min": float(np.min(finite)),
        "p05": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p90": float(quantiles[2]),
        "p95": float(quantiles[3]),
        "p99": float(quantiles[4]),
        "max": float(np.max(finite)),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def output_plots(
    unmatched: list[dict[str, Any]],
    controls: list[dict[str, Any]],
    output_dir: Path,
) -> list[str]:
    d1 = np.asarray([row["d1_arcsec"] for row in unmatched if math.isfinite(row["d1_arcsec"])])
    d2 = np.asarray([row["d2_arcsec"] for row in unmatched if math.isfinite(row["d2_arcsec"])])
    name_offsets = np.asarray(
        [row["designation_encoded_to_exact_pmw_arcsec"] for row in controls
         if math.isfinite(row["designation_encoded_to_exact_pmw_arcsec"])],
        dtype=float,
    )
    merged_offsets = np.asarray(
        [row["elia_bandmerged_center_to_exact_pmw_arcsec"] for row in controls
         if math.isfinite(row["elia_bandmerged_center_to_exact_pmw_arcsec"])],
        dtype=float,
    )
    d1_over_r = np.asarray(
        [row["d1_over_r_fwhm"] for row in unmatched if math.isfinite(row["d1_over_r_fwhm"])],
        dtype=float,
    )
    paths: list[str] = []

    fig, (name_ax, merged_ax) = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    if len(name_offsets):
        name_ax.hist(name_offsets, bins=45, color="#286b9a", alpha=0.8)
    if len(merged_offsets):
        merged_ax.hist(merged_offsets, bins=45, color="#d47b32", alpha=0.8)
    name_ax.set_xlabel("Spherical separation (arcsec)")
    name_ax.set_ylabel("Exact-name control count")
    name_ax.set_title("Encoded designation → exact PMW center\n(name/rounding control)")
    merged_ax.set_xlabel("Spherical separation (arcsec)")
    merged_ax.set_ylabel("Exact-name control count")
    merged_ax.set_title("Elia band-merged center → exact PMW center")
    for ax in (name_ax, merged_ax):
        ax.grid(alpha=0.2)
    fig.suptitle("Exact-name control offsets (coordinate references kept separate)")
    path = output_dir / "exact_match_control_offsets.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path))

    fig, (hist_ax, zoom_ax) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    if len(d1):
        # The left panel spans the entire observed range; the right panel is
        # the explicitly zoomed view used to inspect the proposed radii.
        hist_ax.hist(d1, bins=np.linspace(0, max(1.0, float(np.max(d1))), 65),
                     color="#286b9a", alpha=0.8)
        zoom_ax.hist(d1[d1 <= 20.0], bins=np.linspace(0, 20.0, 41),
                     color="#d47b32", alpha=0.8)
    for radius in RADIUS_SWEEP_ARCSEC:
        zoom_ax.axvline(radius, color="#555555", linewidth=0.7, linestyle="--")
    hist_ax.set_xlabel("Nearest PMW center distance d1 (arcsec)")
    hist_ax.set_ylabel("Unmatched Elia clumps")
    hist_ax.set_title("Nearest-distance distribution")
    zoom_ax.set_xlabel("d1 (arcsec; zoom to 20)")
    zoom_ax.set_ylabel("Unmatched Elia clumps")
    zoom_ax.set_title("Short-distance zoom; dashed lines are sweep radii")
    hist_ax.grid(alpha=0.2)
    zoom_ax.grid(alpha=0.2)
    path = output_dir / "unmatched_nearest_distance_histogram_and_zoom.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path))

    fig, (full_ax, zoom_ax) = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    if len(d1):
        sorted_distances = np.sort(d1)
        ecdf = np.arange(1, len(sorted_distances) + 1) / len(sorted_distances)
        full_ax.step(sorted_distances, ecdf, where="post", color="#286b9a", linewidth=1.8)
        zoom_ax.step(sorted_distances, ecdf, where="post", color="#d47b32", linewidth=1.8)
    for radius in RADIUS_SWEEP_ARCSEC:
        full_ax.axvline(radius, color="#777777", linewidth=0.65, linestyle="--")
        zoom_ax.axvline(radius, color="#777777", linewidth=0.65, linestyle="--")
    full_ax.set_xlim(left=0, right=max(1.0, float(np.max(d1)) * 1.02) if len(d1) else 1.0)
    zoom_ax.set_xlim(0, 20)
    for ax in (full_ax, zoom_ax):
        ax.set_ylim(0, 1)
        ax.set_xlabel("Nearest PMW center distance d1 (arcsec)")
        ax.set_ylabel("Empirical cumulative fraction")
        ax.grid(alpha=0.2)
    full_ax.set_title("Full observed d1 range")
    zoom_ax.set_title("0–20 arcsec zoom")
    fig.suptitle("ECDF of nearest PMW distances (all unmatched Elia clumps included)")
    path = output_dir / "unmatched_nearest_distance_ecdf.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path))

    fig, ax = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
    if len(d1) and len(d2):
        ax.scatter(d1, d2, s=5, alpha=0.3, color="#286b9a", rasterized=True)
        limit = max(1.0, float(np.percentile(d2, 99.5)))
        ax.plot([0, limit], [0, limit], color="#555555", linestyle="--", linewidth=1)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
    ax.set_xlabel("Nearest distance d1 (arcsec)")
    ax.set_ylabel("Second-nearest distance d2 (arcsec)")
    ax.set_title(
        "Nearest versus second-nearest PMW candidates\n"
        "(axes capped at d2 p99.5; full data remain in CSV)"
    )
    ax.grid(alpha=0.2)
    path = output_dir / "unmatched_d1_vs_d2.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path))

    fig, (full_ax, zoom_ax) = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    if len(d1_over_r):
        finite = d1_over_r[np.isfinite(d1_over_r)]
        full_ax.hist(finite, bins=np.linspace(0, max(1.0, float(np.max(finite))), 65), color="#53804b", alpha=0.8)
        zoom_ax.hist(finite[finite <= 5], bins=np.linspace(0, 5, 51), color="#53804b", alpha=0.8)
    for ax in (full_ax, zoom_ax):
        ax.axvline(1.0, color="#555555", linewidth=1, linestyle="--", label="d1 = circumscribed half-FWHM")
        ax.set_xlabel("d1 / [max(FWHMA, FWHMB)/2]")
        ax.set_ylabel("Unmatched Elia clumps")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    full_ax.set_title("Full observed d1/r range")
    zoom_ax.set_title("0–5 zoom")
    fig.suptitle("Nearest offset scaled by nearest PMW candidate size (not ellipse membership)")
    path = output_dir / "unmatched_distance_over_fwhm_radius.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elia-csv", type=Path, default=ELIA_CSV)
    parser.add_argument("--pmw-fits", type=Path, default=PMW_FITS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    elia_path = args.elia_csv.expanduser().resolve()
    pmw_path = args.pmw_fits.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    elia_rows, elia_columns = read_elia(elia_path)
    pmw_rows, pmw_schema = read_pmw(pmw_path)
    explicit_pairs = explicit_coordinate_pairs(elia_columns)
    explicit_coordinate_columns = sorted({column for pair in explicit_pairs.values() for column in pair})

    # Filter by Elia's band-merged Galactic coordinates, inclusively.
    footprint_indices = []
    invalid_elia_galactic_indices = []
    for index, row in enumerate(elia_rows):
        glon, glat = number(row.get("glon")), number(row.get("glat"))
        if not valid_galactic(glon, glat):
            invalid_elia_galactic_indices.append(index)
            continue
        if L_MIN_DEG <= glon <= L_MAX_DEG and abs(glat) <= B_MAX_ABS_DEG:
            footprint_indices.append(index)

    # Resolve exact joins first. Keys are unchanged in CSV; only FITS fixed-
    # width right padding is removed from Molinari Name values.
    pmw_by_name: dict[str, list[int]] = defaultdict(list)
    for pmw_index, row in enumerate(pmw_rows):
        pmw_by_name[fits_identifier(row["Name"])].append(pmw_index)
    elia_exact: dict[int, int] = {}
    elia_status: dict[int, str] = {}
    claimed_by_rowid: dict[int, list[str]] = defaultdict(list)
    for elia_index in footprint_indices:
        key = elia_rows[elia_index].get("designation_350", "") or ""
        candidates = pmw_by_name.get(key, []) if has_key(key) else []
        if len(candidates) == 1:
            pmw_index = candidates[0]
            elia_exact[elia_index] = pmw_index
            elia_status[elia_index] = "exact_name_match"
            claimed_by_rowid[int(pmw_rows[pmw_index]["rowid"])].append(
                elia_rows[elia_index]["id"]
            )
        elif len(candidates) > 1:
            elia_status[elia_index] = "ambiguous_duplicate_pmw_name"
        elif not has_key(key):
            elia_status[elia_index] = "missing_350_designation"
        else:
            elia_status[elia_index] = "exact_name_unmatched"

    unmatched_indices = [
        index for index in footprint_indices if elia_status[index] == "exact_name_unmatched"
    ]
    controls_indices = [
        index for index in footprint_indices if elia_status[index] == "exact_name_match"
    ]
    query_by_index, query_source_counts = choose_query_positions(
        elia_rows, footprint_indices, explicit_pairs
    )

    # Materialize valid PMW centers from the whole 2016 catalog. No longitude
    # restriction is applied to the counterpart search catalog.
    pmw_valid_original_indices = [
        index for index, row in enumerate(pmw_rows)
        if valid_equatorial(number(row["RAJ2000"]), number(row["DEJ2000"]))
    ]
    pmw_invalid_coordinate_count = len(pmw_rows) - len(pmw_valid_original_indices)
    pmw_coords = SkyCoord(
        ra=np.asarray([pmw_rows[i]["RAJ2000"] for i in pmw_valid_original_indices]) * u.deg,
        dec=np.asarray([pmw_rows[i]["DEJ2000"] for i in pmw_valid_original_indices]) * u.deg,
        frame=J2000,
    )
    pmw_local_to_original = np.asarray(pmw_valid_original_indices, dtype=int)

    # Query positions are also built for all valid Elia footprint rows so a
    # candidate is mutual only if no exact-name control is nearer to it.
    footprint_records = []
    for index in footprint_indices:
        row = elia_rows[index]
        query = query_by_index[index]
        footprint_records.append(
            {
                **query,
                "elia_index": index,
                "clump_id": row["id"],
                "elia_designation": row["designation"],
                "designation_350": row.get("designation_350", "") or "",
            }
        )
    footprint_coords, footprint_coord_local_indices = skycoord_for_records(footprint_records)
    footprint_query_global_indices = [
        footprint_records[local_index]["elia_index"]
        for local_index in footprint_coord_local_indices
    ]
    footprint_local_by_global = {
        global_index: local_index
        for local_index, global_index in enumerate(footprint_query_global_indices)
    }

    # For every selected Elia position, find its first two PMW neighbors.
    nearest_and_second: dict[int, dict[str, Any]] = {}
    if len(footprint_coords) and len(pmw_coords) >= 2:
        nearest_local, d1_angle, _ = match_coordinates_sky(
            footprint_coords, pmw_coords, nthneighbor=1, storekdtree="pmw_sky_tree"
        )
        second_local, d2_angle, _ = match_coordinates_sky(
            footprint_coords, pmw_coords, nthneighbor=2, storekdtree="pmw_sky_tree"
        )
        for position, global_index in enumerate(footprint_query_global_indices):
            nearest_original = int(pmw_local_to_original[int(nearest_local[position])])
            second_original = int(pmw_local_to_original[int(second_local[position])])
            nearest_and_second[global_index] = {
                "nearest_pmw_original_index": nearest_original,
                "second_pmw_original_index": second_original,
                "d1_arcsec": float(d1_angle[position].arcsec),
                "d2_arcsec": float(d2_angle[position].arcsec),
            }
    elif len(pmw_coords) < 2:
        raise ValueError("At least two valid PMW coordinates are needed for first/second neighbors.")

    # Reverse nearest neighbor uses every valid Elia footprint coordinate,
    # including all exact-name controls.
    reverse_elia_for_pmw: dict[int, int] = {}
    if len(footprint_coords):
        reverse_local, _, _ = match_coordinates_sky(
            pmw_coords, footprint_coords, nthneighbor=1, storekdtree="elia_footprint_sky_tree"
        )
        for pmw_local, elia_local in enumerate(reverse_local):
            pmw_original = int(pmw_local_to_original[pmw_local])
            reverse_elia_for_pmw[pmw_original] = footprint_query_global_indices[int(elia_local)]

    # Control distances keep the designation-name offset separate from the
    # Elia band-merged center offset.
    controls: list[dict[str, Any]] = []
    for elia_index in controls_indices:
        elia = elia_rows[elia_index]
        pmw_index = elia_exact[elia_index]
        pmw = pmw_rows[pmw_index]
        parsed = parse_designation_position(elia.get("designation_350", "") or "")
        encoded_offset = math.nan
        if parsed and valid_equatorial(pmw["RAJ2000"], pmw["DEJ2000"]):
            name_coord = SkyCoord(
                l=parsed[0] * u.deg, b=parsed[1] * u.deg, frame="galactic"
            ).transform_to(J2000)
            pmw_coord = SkyCoord(
                ra=pmw["RAJ2000"] * u.deg,
                dec=pmw["DEJ2000"] * u.deg,
                frame=J2000,
            )
            encoded_offset = float(name_coord.separation(pmw_coord).arcsec)
        band_ra, band_dec = number(elia.get("ra")), number(elia.get("dec"))
        bandmerged_offset = math.nan
        if valid_equatorial(band_ra, band_dec) and valid_equatorial(
            pmw["RAJ2000"], pmw["DEJ2000"]
        ):
            band_coord = SkyCoord(ra=band_ra * u.deg, dec=band_dec * u.deg, frame=J2000)
            pmw_coord = SkyCoord(
                ra=pmw["RAJ2000"] * u.deg,
                dec=pmw["DEJ2000"] * u.deg,
                frame=J2000,
            )
            bandmerged_offset = float(band_coord.separation(pmw_coord).arcsec)
        control_geometry_radius = half_longer_axis(pmw)
        controls.append(
            {
                "clump_id": elia["id"],
                "elia_designation": elia["designation"],
                "designation_350": elia.get("designation_350", "") or "",
                "claimed_pmw_rowid": pmw["rowid"],
                "pmw_name": pmw["Name"],
                "designation_encoded_to_exact_pmw_arcsec": encoded_offset,
                "elia_bandmerged_center_to_exact_pmw_arcsec": bandmerged_offset,
                "exact_pmw_FWHMA_arcsec": pmw["FWHMA"],
                "exact_pmw_FWHMB_arcsec": pmw["FWHMB"],
                "exact_pmw_PA_deg_raw": pmw["PA"],
                "exact_pmw_r_fwhm_arcsec": control_geometry_radius,
                "bandmerged_offset_over_r_fwhm": (
                    bandmerged_offset / control_geometry_radius
                    if math.isfinite(bandmerged_offset)
                    and math.isfinite(control_geometry_radius)
                    and control_geometry_radius > 0
                    else math.nan
                ),
            }
        )

    # Build unmatched rows, keeping raw identifiers, candidate rowids, and
    # both closest distances for review. These are candidates, not matches.
    unmatched: list[dict[str, Any]] = []
    claimed_rowids = set(claimed_by_rowid)
    for elia_index in unmatched_indices:
        elia = elia_rows[elia_index]
        query = query_by_index[elia_index]
        neighbor = nearest_and_second.get(elia_index)
        if neighbor is None:
            unmatched.append(
                {
                    "clump_id": elia["id"],
                    "elia_designation": elia["designation"],
                    "designation_350": elia.get("designation_350", "") or "",
                    "query_coordinate_source": query["coordinate_source"],
                    "query_ra_j2000_deg": math.nan,
                    "query_dec_j2000_deg": math.nan,
                    "query_glon_deg": query["query_glon_deg"],
                    "query_glat_deg": query["query_glat_deg"],
                    "elia_bandmerged_ra_deg": query["elia_bandmerged_ra_deg"],
                    "elia_bandmerged_dec_deg": query["elia_bandmerged_dec_deg"],
                    "d1_arcsec": math.nan,
                    "d2_arcsec": math.nan,
                    "d2_minus_d1_arcsec": math.nan,
                    "d1_over_d2": math.nan,
                    "d2_over_d1": math.nan,
                    "nearest_pmw_rowid": None,
                    "nearest_pmw_name": "",
                    "second_pmw_rowid": None,
                    "second_pmw_name": "",
                    "nearest_pmw_ra_j2000_deg": math.nan,
                    "nearest_pmw_dec_j2000_deg": math.nan,
                    "nearest_pmw_FWHMA_arcsec": math.nan,
                    "nearest_pmw_FWHMB_arcsec": math.nan,
                    "nearest_pmw_PA_deg_raw": math.nan,
                    "nearest_pmw_fitst": None,
                    "nearest_pmw_Constr": None,
                    "nearest_geometry_valid": False,
                    "r_FWHM_arcsec": math.nan,
                    "d1_over_r_fwhm": math.nan,
                    "nearest_pmw_row_already_exact_name_claimed": False,
                    "nearest_pmw_claimed_by_elia_id": "",
                    "reverse_nearest_elia_id": "",
                    "reverse_nearest_elia_is_exact_control": False,
                    "mutual_nearest": False,
                    "unmatched_rows_sharing_nearest_pmw": 0,
                }
            )
            continue

        nearest_index = neighbor["nearest_pmw_original_index"]
        second_index = neighbor["second_pmw_original_index"]
        nearest_pmw = pmw_rows[nearest_index]
        second_pmw = pmw_rows[second_index]
        nearest_rowid = int(nearest_pmw["rowid"])
        reverse_elia_index = reverse_elia_for_pmw.get(nearest_index)
        reverse_elia = elia_rows[reverse_elia_index] if reverse_elia_index is not None else None
        query_local_index = footprint_local_by_global.get(elia_index)
        query_coord = footprint_coords[query_local_index] if query_local_index is not None else None
        query_ra = float(query_coord.fk5.ra.deg) if query_coord is not None else math.nan
        query_dec = float(query_coord.fk5.dec.deg) if query_coord is not None else math.nan
        d1, d2 = neighbor["d1_arcsec"], neighbor["d2_arcsec"]
        radius = half_longer_axis(nearest_pmw)
        claimed_ids = claimed_by_rowid.get(nearest_rowid, [])
        unmatched.append(
            {
                "elia_index": elia_index,
                "clump_id": elia["id"],
                "elia_designation": elia["designation"],
                "designation_350": elia.get("designation_350", "") or "",
                "query_coordinate_source": query["coordinate_source"],
                "query_ra_j2000_deg": query_ra,
                "query_dec_j2000_deg": query_dec,
                "query_glon_deg": query["query_glon_deg"],
                "query_glat_deg": query["query_glat_deg"],
                "designation_parsed_glon_deg": query["designation_parsed_glon_deg"],
                "designation_parsed_glat_deg": query["designation_parsed_glat_deg"],
                "elia_bandmerged_ra_deg": query["elia_bandmerged_ra_deg"],
                "elia_bandmerged_dec_deg": query["elia_bandmerged_dec_deg"],
                "d1_arcsec": d1,
                "d2_arcsec": d2,
                "d2_minus_d1_arcsec": d2 - d1,
                "d1_over_d2": d1 / d2 if d2 > 0 else math.nan,
                "d2_over_d1": d2 / d1 if d1 > 0 else math.nan,
                "nearest_pmw_rowid": nearest_rowid,
                "nearest_pmw_name": nearest_pmw["Name"],
                "second_pmw_rowid": int(second_pmw["rowid"]),
                "second_pmw_name": second_pmw["Name"],
                "nearest_pmw_ra_j2000_deg": nearest_pmw["RAJ2000"],
                "nearest_pmw_dec_j2000_deg": nearest_pmw["DEJ2000"],
                "nearest_pmw_glon_deg": nearest_pmw["GLON"],
                "nearest_pmw_glat_deg": nearest_pmw["GLAT"],
                "nearest_pmw_FWHMA_arcsec": nearest_pmw["FWHMA"],
                "nearest_pmw_FWHMB_arcsec": nearest_pmw["FWHMB"],
                "nearest_pmw_PA_deg_raw": nearest_pmw["PA"],
                "nearest_pmw_fitst": nearest_pmw["fitst"],
                "nearest_pmw_Constr": nearest_pmw["Constr"],
                "nearest_geometry_valid": valid_pmw_geometry(nearest_pmw),
                "r_FWHM_arcsec": radius,
                "d1_over_r_fwhm": d1 / radius if math.isfinite(radius) and radius > 0 else math.nan,
                "nearest_pmw_row_already_exact_name_claimed": nearest_rowid in claimed_rowids,
                "nearest_pmw_claimed_by_elia_id": ";".join(claimed_ids),
                "reverse_nearest_elia_id": reverse_elia["id"] if reverse_elia else "",
                "reverse_nearest_elia_designation": reverse_elia["designation"] if reverse_elia else "",
                "reverse_nearest_elia_is_exact_control": (
                    reverse_elia_index in elia_exact if reverse_elia_index is not None else False
                ),
                "mutual_nearest": reverse_elia_index == elia_index,
            }
        )

    # Count many-to-one nearest assignments across all unmatched rows.
    nearest_assignment_counts = Counter(
        row["nearest_pmw_rowid"] for row in unmatched
        if row.get("nearest_pmw_rowid") is not None
    )
    for row in unmatched:
        row["unmatched_rows_sharing_nearest_pmw"] = (
            nearest_assignment_counts.get(row.get("nearest_pmw_rowid"), 0)
            if row.get("nearest_pmw_rowid") is not None else 0
        )
        # Literal schema aliases requested for the review table. The original
        # descriptive columns remain alongside these short names.
        row.update(
            elia_id=row["clump_id"],
            elia_ra=row["elia_bandmerged_ra_deg"],
            elia_dec=row["elia_bandmerged_dec_deg"],
            molinari_name_nearest=row["nearest_pmw_name"],
            molinari_ra=row["nearest_pmw_ra_j2000_deg"],
            molinari_dec=row["nearest_pmw_dec_j2000_deg"],
            d2_minus_d1=row["d2_minus_d1_arcsec"],
            collision_flag=(row["unmatched_rows_sharing_nearest_pmw"] > 1),
            collision_flag_any_distance=(row["unmatched_rows_sharing_nearest_pmw"] > 1),
            FWHMA=row["nearest_pmw_FWHMA_arcsec"],
            FWHMB=row["nearest_pmw_FWHMB_arcsec"],
            r_fwhm=row["r_FWHM_arcsec"],
            coordinate_source_used=row["query_coordinate_source"],
        )

    # Requested threshold sweep. The category rules are ordered, mutually
    # exclusive, and sum to every unmatched input row at every radius.
    threshold_rows: list[dict[str, Any]] = []
    threshold_summaries: list[dict[str, Any]] = []
    for radius_arcsec in RADIUS_SWEEP_ARCSEC:
        eligible_by_pmw: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in unmatched:
            if math.isfinite(row["d1_arcsec"]) and row["d1_arcsec"] <= radius_arcsec:
                eligible_by_pmw[int(row["nearest_pmw_rowid"])].append(row)
        within_rows = [
            row for row in unmatched
            if math.isfinite(row["d1_arcsec"]) and row["d1_arcsec"] <= radius_arcsec
        ]
        valid_size_rows = [row for row in within_rows if math.isfinite(row["d1_over_r_fwhm"])]
        size_scale_rows = [row for row in valid_size_rows if row["d1_over_r_fwhm"] <= 1.0]
        categories = Counter()
        collision_group_count = 0
        collision_row_count = 0
        exact_claim_conflict_rows = 0
        one_to_one_unclaimed_rows = 0
        mutual_within_rows = 0
        claimed_conflict_rowids: set[int] = set()
        for candidate_rows in eligible_by_pmw.values():
            if len(candidate_rows) > 1:
                collision_group_count += 1
                collision_row_count += len(candidate_rows)
        for row in unmatched:
            within = math.isfinite(row["d1_arcsec"]) and row["d1_arcsec"] <= radius_arcsec
            claimed = bool(row["nearest_pmw_row_already_exact_name_claimed"])
            collision_members = (
                len(eligible_by_pmw.get(int(row["nearest_pmw_rowid"]), []))
                if row.get("nearest_pmw_rowid") is not None else 0
            )
            unique_within = within and row["d2_arcsec"] > radius_arcsec
            mutual = bool(row["mutual_nearest"])
            mutual_within_rows += int(within and mutual)
            one_to_one_unclaimed = (
                within
                and collision_members == 1
                and not claimed
            )
            one_to_one_unclaimed_rows += int(one_to_one_unclaimed)
            if row["query_coordinate_source"] == "invalid_no_usable_position":
                category = "no_valid_query_position"
            elif not within:
                category = "outside_radius_unmatched"
            elif claimed:
                category = "exact_claim_conflict"
                claimed_conflict_rowids.add(int(row["nearest_pmw_rowid"]))
                exact_claim_conflict_rows += 1
            elif collision_members > 1:
                category = "many_to_one_collision"
            elif unique_within and mutual:
                category = "unique_mutual_candidate"
            else:
                category = "ambiguous_candidate"
            categories[category] += 1
            row_copy = {
                key: row.get(key, "")
                for key in [
                    "clump_id", "elia_designation", "designation_350",
                    "query_coordinate_source", "d1_arcsec", "d2_arcsec",
                    "d2_minus_d1_arcsec", "d1_over_d2", "d2_over_d1",
                    "nearest_pmw_rowid", "nearest_pmw_name", "nearest_pmw_row_already_exact_name_claimed",
                    "nearest_pmw_claimed_by_elia_id", "mutual_nearest",
                    "unmatched_rows_sharing_nearest_pmw", "r_FWHM_arcsec", "d1_over_r_fwhm",
                    "elia_id", "elia_ra", "elia_dec", "molinari_name_nearest",
                    "molinari_ra", "molinari_dec", "d2_minus_d1", "collision_flag",
                    "collision_flag_any_distance",
                    "FWHMA", "FWHMB", "r_fwhm", "coordinate_source_used",
                ]
            }
            row_copy.update(
                elia_id=row["clump_id"],
                elia_ra=row["elia_bandmerged_ra_deg"],
                elia_dec=row["elia_bandmerged_dec_deg"],
                molinari_name_nearest=row["nearest_pmw_name"],
                molinari_ra=row["nearest_pmw_ra_j2000_deg"],
                molinari_dec=row["nearest_pmw_dec_j2000_deg"],
                d2_minus_d1=row["d2_minus_d1_arcsec"],
                collision_flag=(row["unmatched_rows_sharing_nearest_pmw"] > 1),
                collision_flag_any_distance=(row["unmatched_rows_sharing_nearest_pmw"] > 1),
                FWHMA=row["nearest_pmw_FWHMA_arcsec"],
                FWHMB=row["nearest_pmw_FWHMB_arcsec"],
                r_fwhm=row["r_FWHM_arcsec"],
                coordinate_source_used=row["query_coordinate_source"],
            )
            row_copy.update(
                threshold_arcsec=radius_arcsec,
                within_radius=within,
                unique_pmw_within_radius=unique_within,
                one_to_one_unclaimed_within_radius=one_to_one_unclaimed,
                within_radius_mutual_nearest=(within and mutual),
                circumscribed_size_scale_check=(
                    math.isfinite(row["d1_over_r_fwhm"]) and row["d1_over_r_fwhm"] <= 1.0
                ),
                collision_flag_within_radius=(collision_members > 1),
                unmatched_within_radius_sharing_candidate=collision_members,
                threshold_category=category,
            )
            threshold_rows.append(row_copy)
        threshold_summaries.append(
            {
                "radius_arcsec": radius_arcsec,
                "within_radius_rows": sum(
                    math.isfinite(row["d1_arcsec"]) and row["d1_arcsec"] <= radius_arcsec
                    for row in unmatched
                ),
                "within_radius_with_valid_fwhm_size_scale": len(valid_size_rows),
                "within_radius_d1_over_r_fwhm_le_1": len(size_scale_rows),
                "within_radius_d1_over_r_fwhm_le_1_percent": (
                    100.0 * len(size_scale_rows) / len(within_rows) if within_rows else 0.0
                ),
                "within_radius_percent_of_unmatched_sample": (
                    100.0 * sum(
                        math.isfinite(row["d1_arcsec"]) and row["d1_arcsec"] <= radius_arcsec
                    for row in unmatched
                ) / len(unmatched) if unmatched else 0.0
                ),
                "within_radius_percent_of_22147": (
                    100.0 * sum(
                        math.isfinite(row["d1_arcsec"]) and row["d1_arcsec"] <= radius_arcsec
                        for row in unmatched
                    ) / EXPECTED_EXACT_NAME_UNMATCHED_ROWS
                    if len(unmatched) == EXPECTED_EXACT_NAME_UNMATCHED_ROWS else None
                ),
                "mutual_nearest_rows_within_radius": mutual_within_rows,
                "category_counts": dict(sorted(categories.items())),
                "many_to_one_collision_groups": collision_group_count,
                "eligible_unmatched_rows_in_collision_groups": collision_row_count,
                "many_to_one_collision_rows": collision_row_count,
                "many_to_one_collision_excess_rows": sum(
                    len(rows) - 1 for rows in eligible_by_pmw.values() if len(rows) > 1
                ),
                "one_to_one_unclaimed_rows_within_radius": one_to_one_unclaimed_rows,
                "rows_nearest_to_exact_claimed_pmw": exact_claim_conflict_rows,
                "distinct_exact_claimed_pmw_rowids_in_conflict": len(claimed_conflict_rowids),
            }
        )

    # Provisional lists use the observed crowding and candidate-separation
    # diagnostics as triage conditions, never as final counterpart matches.
    strong_radius = PROVISIONAL_STRONG_RADIUS_ARCSEC
    distant_radius = PROVISIONAL_DISTANT_RADIUS_ARCSEC
    for row in unmatched:
        within_strong = math.isfinite(row["d1_arcsec"]) and row["d1_arcsec"] <= strong_radius
        unique_at_strong = within_strong and row["d2_arcsec"] > strong_radius
        relative_separation_ok = math.isfinite(row["d2_over_d1"]) and row["d2_over_d1"] >= 2.0
        absolute_separation_ok = math.isfinite(row["d2_minus_d1_arcsec"]) and row["d2_minus_d1_arcsec"] >= 5.0
        claimed = bool(row["nearest_pmw_row_already_exact_name_claimed"])
        collision = row["unmatched_rows_sharing_nearest_pmw"] > 1
        size_scale_plausibility = (
            math.isfinite(row["d1_over_r_fwhm"]) and row["d1_over_r_fwhm"] <= 1.0
        )
        failures = []
        if not within_strong:
            failures.append(f"d1_above_{strong_radius:g}_arcsec")
        if not unique_at_strong:
            failures.append(f"second_pmw_within_{strong_radius:g}_arcsec")
        if not relative_separation_ok:
            failures.append("d2_over_d1_below_2")
        if not absolute_separation_ok:
            failures.append("d2_minus_d1_below_5_arcsec")
        if not bool(row["mutual_nearest"]):
            failures.append("not_mutual_nearest_over_full_footprint")
        if claimed:
            failures.append("nearest_pmw_already_exact_name_claimed")
        if collision:
            failures.append("nearest_pmw_shared_by_other_unmatched_row_any_distance")
        if not size_scale_plausibility:
            failures.append("d1_over_r_fwhm_above_1_or_geometry_invalid")

        if row["query_coordinate_source"] == "invalid_no_usable_position":
            provisional = "position_unavailable"
            failures.append("no_valid_query_position")
        elif not math.isfinite(row["d1_arcsec"]) or row["d1_arcsec"] > distant_radius:
            provisional = "distant"
            failures.append(f"d1_above_{distant_radius:g}_arcsec")
        elif not failures:
            provisional = "very_strong_candidate"
        else:
            provisional = "ambiguous_or_unconfirmed"
        row["provisional_category_reason"] = ";".join(failures) if failures else "passes_all_provisional_gates"
        row["provisional_category"] = provisional

    unmatched_columns = [
        "clump_id", "elia_designation", "designation_350", "query_coordinate_source",
        "query_ra_j2000_deg", "query_dec_j2000_deg", "query_glon_deg", "query_glat_deg",
        "designation_parsed_glon_deg", "designation_parsed_glat_deg",
        "elia_bandmerged_ra_deg", "elia_bandmerged_dec_deg",
        "d1_arcsec", "d2_arcsec", "d2_minus_d1_arcsec", "d1_over_d2", "d2_over_d1",
        "nearest_pmw_rowid", "nearest_pmw_name", "second_pmw_rowid", "second_pmw_name",
        "nearest_pmw_ra_j2000_deg", "nearest_pmw_dec_j2000_deg",
        "nearest_pmw_glon_deg", "nearest_pmw_glat_deg",
        "nearest_pmw_FWHMA_arcsec", "nearest_pmw_FWHMB_arcsec", "nearest_pmw_PA_deg_raw",
        "nearest_pmw_fitst", "nearest_pmw_Constr", "nearest_geometry_valid",
        "r_FWHM_arcsec", "d1_over_r_fwhm",
        "nearest_pmw_row_already_exact_name_claimed", "nearest_pmw_claimed_by_elia_id",
        "reverse_nearest_elia_id", "reverse_nearest_elia_designation",
        "reverse_nearest_elia_is_exact_control", "mutual_nearest",
        "unmatched_rows_sharing_nearest_pmw", "provisional_category",
        "provisional_category_reason",
        "elia_id", "elia_ra", "elia_dec", "molinari_name_nearest", "molinari_ra",
        "molinari_dec", "d2_minus_d1", "collision_flag", "FWHMA", "FWHMB",
        "collision_flag_any_distance", "r_fwhm", "coordinate_source_used",
    ]
    controls_columns = [
        "clump_id", "elia_designation", "designation_350", "claimed_pmw_rowid", "pmw_name",
        "designation_encoded_to_exact_pmw_arcsec",
        "elia_bandmerged_center_to_exact_pmw_arcsec",
        "exact_pmw_FWHMA_arcsec", "exact_pmw_FWHMB_arcsec", "exact_pmw_PA_deg_raw",
        "exact_pmw_r_fwhm_arcsec", "bandmerged_offset_over_r_fwhm",
    ]
    threshold_columns = [
        "threshold_arcsec", "clump_id", "elia_designation", "designation_350",
        "query_coordinate_source", "d1_arcsec", "d2_arcsec", "d2_minus_d1_arcsec",
        "d1_over_d2", "d2_over_d1", "nearest_pmw_rowid", "nearest_pmw_name",
        "nearest_pmw_row_already_exact_name_claimed", "nearest_pmw_claimed_by_elia_id",
        "mutual_nearest", "unmatched_rows_sharing_nearest_pmw", "r_FWHM_arcsec",
        "d1_over_r_fwhm", "within_radius", "unique_pmw_within_radius",
        "one_to_one_unclaimed_within_radius", "unmatched_within_radius_sharing_candidate",
        "within_radius_mutual_nearest", "circumscribed_size_scale_check", "threshold_category",
        "collision_flag_within_radius", "collision_flag_any_distance",
        "elia_id", "elia_ra", "elia_dec", "molinari_name_nearest",
        "molinari_ra", "molinari_dec", "d2_minus_d1", "collision_flag", "FWHMA", "FWHMB",
        "r_fwhm", "coordinate_source_used",
    ]

    write_csv(output_dir / "unmatched_nearest_neighbor_diagnostics.csv", unmatched, unmatched_columns)
    write_csv(output_dir / "exact_name_control_offsets.csv", controls, controls_columns)
    write_csv(output_dir / "threshold_classifications_all_radii.csv", threshold_rows, threshold_columns)
    for category, filename in [
        ("very_strong_candidate", "very_strong_provisional_candidates.csv"),
        ("ambiguous_or_unconfirmed", "ambiguous_provisional_candidates.csv"),
        ("distant", "distant_provisional_candidates.csv"),
        ("position_unavailable", "position_unavailable.csv"),
    ]:
        write_csv(
            output_dir / filename,
            [row for row in unmatched if row["provisional_category"] == category],
            unmatched_columns,
        )

    strong_rows = [
        row for row in unmatched if row["provisional_category"] == "very_strong_candidate"
    ]
    geometry_ratio_bands = []
    for label, lower, upper in [
        ("d1_le_5_arcsec", None, 5.0),
        ("5_lt_d1_le_10_arcsec", 5.0, 10.0),
        ("10_lt_d1_le_20_arcsec", 10.0, 20.0),
        ("d1_gt_20_arcsec", 20.0, None),
    ]:
        band_rows = [
            row for row in unmatched
            if math.isfinite(row["d1_arcsec"])
            and (lower is None or row["d1_arcsec"] > lower)
            and (upper is None or row["d1_arcsec"] <= upper)
        ]
        valid_ratio = [row for row in band_rows if math.isfinite(row["d1_over_r_fwhm"])]
        plausible = [row for row in valid_ratio if row["d1_over_r_fwhm"] <= 1.0]
        geometry_ratio_bands.append(
            {
                "d1_band": label,
                "row_count": len(band_rows),
                "valid_fwhm_size_scale_count": len(valid_ratio),
                "d1_over_r_fwhm_le_1_count": len(plausible),
                "d1_over_r_fwhm_le_1_percent_of_band": (
                    100.0 * len(plausible) / len(band_rows) if band_rows else 0.0
                ),
                "d1_over_r_fwhm_summary": percentile_summary(
                    [row["d1_over_r_fwhm"] for row in valid_ratio]
                ),
            }
        )

    strong_radius_rows = [
        row for row in unmatched
        if math.isfinite(row["d1_arcsec"]) and row["d1_arcsec"] <= strong_radius
    ]
    near_tie_review_rows = [
        row for row in strong_radius_rows
        if row["d2_arcsec"] > strong_radius
        and bool(row["mutual_nearest"])
        and not row["nearest_pmw_row_already_exact_name_claimed"]
        and row["unmatched_rows_sharing_nearest_pmw"] <= 1
        and math.isfinite(row["d1_over_r_fwhm"])
        and row["d1_over_r_fwhm"] <= 1.0
        and (
            row["d2_over_d1"] < 2.0
            or row["d2_minus_d1_arcsec"] < 5.0
        )
    ]
    strong_d2_gaps = [row["d2_minus_d1_arcsec"] for row in strong_rows]
    strong_d2_ratios = [row["d2_over_d1"] for row in strong_rows]
    strong_separation = {
        "provisional_strong_rows": len(strong_rows),
        "d2_minus_d1_arcsec": percentile_summary(strong_d2_gaps),
        "d2_over_d1": percentile_summary(strong_d2_ratios),
        "rows_with_d2_le_5_arcsec": sum(row["d2_arcsec"] <= 5.0 for row in strong_rows),
        "rows_with_d2_le_10_arcsec": sum(row["d2_arcsec"] <= 10.0 for row in strong_rows),
        "rows_with_d2_over_d1_below_2": sum(row["d2_over_d1"] < 2.0 for row in strong_rows),
        "rows_with_d2_minus_d1_below_5_arcsec": sum(
            row["d2_minus_d1_arcsec"] < 5.0 for row in strong_rows
        ),
    }
    strong_rule_breakdown = {
        "within_selected_d1_radius": len(strong_radius_rows),
        "within_radius_mutual_nearest": sum(row["mutual_nearest"] for row in strong_radius_rows),
        "within_radius_d2_greater_than_radius": sum(
            row["d2_arcsec"] > strong_radius for row in strong_radius_rows
        ),
        "within_radius_d2_over_d1_at_least_2": sum(
            math.isfinite(row["d2_over_d1"]) and row["d2_over_d1"] >= 2.0
            for row in strong_radius_rows
        ),
        "within_radius_d2_minus_d1_at_least_5_arcsec": sum(
            math.isfinite(row["d2_minus_d1_arcsec"]) and row["d2_minus_d1_arcsec"] >= 5.0
            for row in strong_radius_rows
        ),
        "within_radius_not_exact_name_claimed": sum(
            not row["nearest_pmw_row_already_exact_name_claimed"]
            for row in strong_radius_rows
        ),
        "within_radius_no_any_distance_unmatched_collision": sum(
            row["unmatched_rows_sharing_nearest_pmw"] <= 1
            for row in strong_radius_rows
        ),
        "within_radius_d1_over_r_fwhm_le_1": sum(
            math.isfinite(row["d1_over_r_fwhm"]) and row["d1_over_r_fwhm"] <= 1.0
            for row in strong_radius_rows
        ),
        "all_conditions_count": len(strong_rows),
        "collision_exclusions_within_radius_due_to_other_unmatched_row_at_any_distance": sum(
            row["unmatched_rows_sharing_nearest_pmw"] > 1 for row in strong_radius_rows
        ),
        "near_ties_referred_to_ambiguous_list": len(near_tie_review_rows),
    }

    control_name_distances = [row["designation_encoded_to_exact_pmw_arcsec"] for row in controls]
    control_band_distances = [row["elia_bandmerged_center_to_exact_pmw_arcsec"] for row in controls]
    finite_d1 = [row["d1_arcsec"] for row in unmatched if math.isfinite(row["d1_arcsec"])]
    valid_geometry_rows = [row for row in unmatched if row["nearest_geometry_valid"]]
    unmatched_claim_conflicts = [
        row for row in unmatched if row["nearest_pmw_row_already_exact_name_claimed"]
    ]
    nearest_collision_groups = sum(count > 1 for count in nearest_assignment_counts.values())
    nearest_collision_members = sum(count for count in nearest_assignment_counts.values() if count > 1)
    normalized_match_count = 0
    pmw_casefold = {key.casefold() for key in pmw_by_name}
    pmw_alnum = {"".join(ch for ch in key.casefold() if ch.isalnum()) for key in pmw_by_name}
    for index in footprint_indices:
        key = elia_rows[index].get("designation_350", "") or ""
        if not has_key(key):
            continue
        if key.casefold() in pmw_casefold or "".join(ch for ch in key.casefold() if ch.isalnum()) in pmw_alnum:
            normalized_match_count += 1

    plot_paths = output_plots(unmatched, controls, output_dir)
    provisional_counts = dict(sorted(Counter(row["provisional_category"] for row in unmatched).items()))
    diagnostics = {
        "inputs": {
            "elia_csv": str(elia_path),
            "elia_csv_sha256": sha256(elia_path),
            "molinari_pmw_fits": str(pmw_path),
            "molinari_pmw_fits_sha256": sha256(pmw_path),
            "source_files_modified": False,
        },
        "runtime": {
            "python": platform.python_version(),
            "astropy": astropy.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "schema_and_coordinate_sources": {
            "elia_columns": elia_columns,
            "explicit_350_coordinate_columns_found": explicit_coordinate_columns,
            "explicit_350_coordinate_pairs": explicit_pairs,
            "coordinate_preference": [
                "explicit Elia 350 equatorial or Galactic coordinate columns, if found and valid",
                "Galactic l/b parsed from designation_350",
                "Elia band-merged ra/dec fallback for designation parse failures",
            ],
            "query_coordinate_source_counts_inside_footprint": dict(sorted(query_source_counts.items())),
            "designation_parse_pattern": "HIGALPM + Galactic longitude + signed Galactic latitude, both decimal degrees",
            "elia_coordinate_units": "CSV has no embedded unit metadata; Elia catalog describes GLON/GLAT and RA/Dec as coordinates; values checked against degree ranges.",
            "pmw_schema": pmw_schema,
            "matched_coordinate_frame": "FK5 J2000 for PMW RAJ2000/DEJ2000 and Elia RA/Dec; parsed Galactic coordinates transformed to FK5 J2000",
            "pmw_search_scope": "All Molinari higalpmw rows with valid RAJ2000/DEJ2000; no spatial subsetting of the PMW catalog",
            "mutual_nn_scope": "All valid Elia footprint query positions, including exact-name controls, against all valid PMW positions",
        },
        "counts": {
            "elia_rows_before_filtering": len(elia_rows),
            "elia_rows_inside_footprint": len(footprint_indices),
            "invalid_elia_galactic_coordinates_all_rows": len(invalid_elia_galactic_indices),
            "exact_name_matched_controls": len(controls),
            "exact_name_unmatched_analyzed": len(unmatched_indices),
            "ambiguous_duplicate_pmw_names_inside_footprint": sum(
                elia_status[index] == "ambiguous_duplicate_pmw_name" for index in footprint_indices
            ),
            "missing_designation_350_inside_footprint": sum(
                elia_status[index] == "missing_350_designation" for index in footprint_indices
            ),
            "pmw_rows_total": len(pmw_rows),
            "pmw_rows_with_invalid_coordinates_excluded_from_tree": pmw_invalid_coordinate_count,
            "unmatched_with_valid_query_position": len(finite_d1),
            "unmatched_without_valid_query_position": len(unmatched_indices) - len(finite_d1),
            "unmatched_nearest_to_exact_name_claimed_pmw": len(unmatched_claim_conflicts),
            "distinct_exact_claimed_pmw_rowids_touched_by_unmatched_nearest": len(
                {row["nearest_pmw_rowid"] for row in unmatched_claim_conflicts}
            ),
            "unmatched_nearest_assignment_collision_groups_any_distance": nearest_collision_groups,
            "unmatched_rows_in_nearest_assignment_collision_groups_any_distance": nearest_collision_members,
            "unmatched_nearest_candidate_geometry_valid": len(valid_geometry_rows),
            "unmatched_provisional_category_counts": provisional_counts,
        },
        "control_distance_summaries_arcsec": {
            "designation_encoded_coordinate_to_exact_name_pmw_center": percentile_summary(control_name_distances),
            "elia_bandmerged_clump_center_to_exact_name_pmw_center": percentile_summary(control_band_distances),
            "interpretation": "The designation coordinate is partly encoded in the identifier and is a naming/rounding control. The band-merged Elia center is a separate positional reference.",
        },
        "unmatched_nearest_distance_summary_arcsec": percentile_summary(finite_d1),
        "unmatched_nearest_size_scale_by_distance_band": geometry_ratio_bands,
        "provisional_strong_candidate_separation": strong_separation,
        "provisional_strong_rule_breakdown": strong_rule_breakdown,
        "global_exact_claim_conflicts": [
            {
                "elia_id": row["clump_id"],
                "nearest_pmw_rowid": row["nearest_pmw_rowid"],
                "nearest_pmw_name": row["nearest_pmw_name"],
                "d1_arcsec": row["d1_arcsec"],
                "claimed_by_elia_id": row["nearest_pmw_claimed_by_elia_id"],
            }
            for row in unmatched_claim_conflicts
        ],
        "near_tie_rows_referred_to_ambiguous_list": [
            {
                "elia_id": row["clump_id"],
                "designation_350": row["designation_350"],
                "d1_arcsec": row["d1_arcsec"],
                "d2_arcsec": row["d2_arcsec"],
                "d2_minus_d1_arcsec": row["d2_minus_d1_arcsec"],
                "d2_over_d1": row["d2_over_d1"],
            }
            for row in near_tie_review_rows
        ],
        "unmatched_nearest_distance_threshold_sweep": threshold_summaries,
        "identifier_audit": {
            "designation_350_to_Name_exact_matches_inside_footprint": len(controls),
            "case_or_alphanumeric_normalized_match_rows_inside_footprint": normalized_match_count,
            "positional_fallback_used_for_ID_join": False,
        },
        "provisional_category_rules": {
            "very_strong_candidate": f"d1 <= {strong_radius:g} arcsec; d2 > {strong_radius:g} arcsec; d2/d1 >= 2; d2-d1 >= 5 arcsec; mutual nearest to the full Elia footprint; nearest PMW row is not exact-name-claimed; no other exact-name-unmatched Elia row anywhere in this analyzed sample shares that nearest PMW row; d1/r_FWHM <= 1 as a size-scale plausibility check, where r_FWHM=max(FWHMA,FWHMB)/2 is the circumscribed half-FWHM circle. This does not test membership in the rotated ellipse. Diagnostic only, not an assigned counterpart.",
            "ambiguous_or_unconfirmed": f"Valid position with d1 <= {distant_radius:g} arcsec that fails at least one very-strong condition; includes exact-claim conflicts, non-mutual candidates, multiple PMW neighbors within the radius, collisions, and candidates outside the circumscribed half-FWHM radius.",
            "distant": f"No valid query position or d1 > {distant_radius:g} arcsec is stored separately in position_unavailable.csv or distant_provisional_candidates.csv.",
            "selected_strong_radius_arcsec": strong_radius,
            "distant_boundary_arcsec": distant_radius,
            "selection_note": "5 arcsec is the largest tested radius with zero within-radius unmatched-to-one-PMW collisions and one row whose second PMW neighbor is also within R. The d1 histogram/ECDF has no sharp knee. The added d2/d1 >= 2 and d2-d1 >= 5 arcsec gates send near-tie rows to review. These are conservative operational triage rules, not empirically proven identity or purity boundaries, and do not resolve source identity.",
        },
        "outputs": {
            "unmatched_diagnostics_csv": str(output_dir / "unmatched_nearest_neighbor_diagnostics.csv"),
            "exact_control_csv": str(output_dir / "exact_name_control_offsets.csv"),
            "threshold_classifications_csv": str(output_dir / "threshold_classifications_all_radii.csv"),
            "plot_files": plot_paths,
        },
    }
    (output_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    report = [
        "# Unmatched Elia 2021 to Molinari 2016 PMW position diagnostic",
        "",
        "This report measures positional proximity only. It does not assign final counterparts or modify either catalog.",
        "",
        "## Interpretation and catalog provenance",
        "",
        "Elia `DESIGNATION_350` is Elia's internal cross-band association to a 350 μm detection in its band-merged catalog. The comparison here is a same-band, cross-catalog position search against the separate 2016 Molinari `higalpmw` table. A nearby isolated PMW row is therefore only an isolated positional candidate. Same-band positional proximity alone does not establish that the Elia and PMW entries are the same extracted source, and it does not yet justify transferring the PMW fitted ellipse to the Elia clump. Source identity/provenance must be confirmed before geometry is transferred.",
        "",
        f"- Local 2016 `higalpmw` FITS rows: {len(pmw_rows):,}.",
        "- Elia et al. (2017) Paper I reports 160,972 entries in its final single-band 350 μm list. The row-count difference is catalog-product/version evidence that needs reconciliation; it does not establish the cause or identify individual correspondences.",
        "- Sources: [Elia et al. (2017) Paper I](https://academic.oup.com/mnras/article/471/1/100/3868791); [Elia et al. (2021) Paper II](https://academic.oup.com/mnras/article/504/2/2742/6228892); [Molinari et al. (2016)](https://arxiv.org/abs/1604.05911).",
        "",
        "## Sample and coordinate audit",
        "",
        f"- Elia rows read: {len(elia_rows):,}",
        f"- Elia rows in 10° ≤ l ≤ 60°, |b| ≤ 1°: {len(footprint_indices):,}",
        f"- Exact-name controls: {len(controls):,}",
        f"- Exact-name-unmatched rows analyzed: {len(unmatched_indices):,}",
        f"- Explicit 350 μm coordinate columns found: {explicit_coordinate_columns or 'none'}",
        f"- Query-coordinate source counts: `{dict(sorted(query_source_counts.items()))}`",
        f"- PMW search includes all {len(pmw_rows):,} catalog rows before excluding {pmw_invalid_coordinate_count} with invalid coordinates.",
        "- Mutual-nearest reverse matching uses all valid Elia footprint positions, including the exact-name controls.",
        "",
        "## Control offsets",
        "",
        "The designation-encoded coordinate is a partly tautological name/rounding control. The Elia band-merged center offset is reported separately and is the more independent control reference.",
        "",
        f"- Encoded designation to its exact PMW center: `{percentile_summary(control_name_distances)}` arcsec.",
        f"- Elia band-merged center to exact PMW center: `{percentile_summary(control_band_distances)}` arcsec.",
        "- The encoded-name offset is a naming/rounding control because the designation itself includes Galactic coordinates; it does not independently calibrate the unmatched-candidate distances.",
        "",
        "## Unmatched nearest-neighbor results",
        "",
        f"- d1 summary: `{percentile_summary(finite_d1)}` arcsec.",
        f"- Unmatched nearest neighbors landing on exact-name-claimed PMW rows: {len(unmatched_claim_conflicts):,}.",
        f"- Many-to-one groups among unmatched nearest assignments (any distance): {nearest_collision_groups:,} groups containing {nearest_collision_members:,} rows.",
        f"- Nearest candidate with valid A/B/PA geometry: {len(valid_geometry_rows):,} of {len(unmatched):,}.",
        "- `r_FWHM = max(FWHMA, FWHMB)/2`; `d1/r_FWHM ≤ 1` is only a circumscribed size-scale plausibility check. It does not show the query point lies inside the rotated FWHM ellipse, and no ellipse cut is applied here.",
        f"- d1/r_FWHM by distance band: `{geometry_ratio_bands}`.",
        f"- Exact-claim conflict details: `{diagnostics['global_exact_claim_conflicts']}`. The one global conflict is outside every tested radius; each threshold sweep has zero exact-claimed conflicts within R.",
        "",
        "### Radius sweep",
        "",
        "Categories below are mutually exclusive and sum to all analyzed rows at each radius. `unique_pmw_within_radius` means d1 ≤ R and d2 > R, so the nearest PMW row is isolated from the second PMW candidate within R. `one_to_one_unclaimed_rows_within_radius` separately counts rows within R whose nearest PMW row is not shared by another eligible unmatched Elia row and is not exact-name-claimed. `mutual_nearest_rows_within_radius` counts d1 ≤ R rows for which this Elia position is the nearest among all valid Elia footprint positions, including exact-name controls. A collision means at least two unmatched rows within R share the same nearest PMW row. Exact-claimed conflicts take priority over collisions in the category label; collision and mutual counts are also reported independently.",
        "",
        "| R (arcsec) | Within R | % of 22,147 | Mutual NN | 1:1 unclaimed | d1/r≤1 | % within | Unique mutual category | Ambiguous | Collision rows | Exact-claimed | Outside R | No position |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in threshold_summaries:
        cats = item["category_counts"]
        percent_of_sample = item["within_radius_percent_of_22147"]
        percent_text = f"{percent_of_sample:.2f}%" if percent_of_sample is not None else "n/a"
        report.append(
            f"| {item['radius_arcsec']} | {item['within_radius_rows']} | "
            f"{percent_text} | "
            f"{item['mutual_nearest_rows_within_radius']} | {item['one_to_one_unclaimed_rows_within_radius']} | "
            f"{item['within_radius_d1_over_r_fwhm_le_1']} | {item['within_radius_d1_over_r_fwhm_le_1_percent']:.2f}% | "
            f"{cats.get('unique_mutual_candidate', 0)} | {cats.get('ambiguous_candidate', 0)} | "
            f"{item['eligible_unmatched_rows_in_collision_groups']} | {cats.get('exact_claim_conflict', 0)} | "
            f"{cats.get('outside_radius_unmatched', 0)} | {cats.get('no_valid_query_position', 0)} |"
        )
    report.extend(
        [
            "",
            "## Provisional review lists",
            "",
            f"- Isolated positional candidate screen (legacy CSV category `very_strong_candidate`): `{diagnostics['provisional_category_rules']['very_strong_candidate']}`",
            f"- Selected radius rationale: {diagnostics['provisional_category_rules']['selection_note']}",
            f"- Ambiguous/unconfirmed: valid d1 ≤ {distant_radius:g} arcsec and at least one isolated-candidate condition fails.",
            f"- Distant: d1 > {distant_radius:g} arcsec; invalid positions have their own list.",
            f"- Provisional category counts (legacy category labels): `{provisional_counts}`.",
            f"- Isolated positional candidate d2−d1 summary: `{strong_separation['d2_minus_d1_arcsec']}` arcsec; d2/d1 summary: `{strong_separation['d2_over_d1']}`; d2≤5 arcsec: {strong_separation['rows_with_d2_le_5_arcsec']}; d2≤10 arcsec: {strong_separation['rows_with_d2_le_10_arcsec']}.",
            f"- Near-tie gates (d2/d1 < 2 or d2−d1 < 5 arcsec) moved {len(near_tie_review_rows)} otherwise-eligible rows to the ambiguous list; details: `{diagnostics['near_tie_rows_referred_to_ambiguous_list']}`.",
            f"- Strong-rule count breakdown: `{strong_rule_breakdown}`.",
            "",
            "The legacy `very_strong_candidate` label means only an isolated positional candidate passing the listed triage cuts. No row is a confirmed same-extracted-source match: same-band positional proximity does not establish source identity or justify transferring PMW ellipse geometry. Every category is provisional; source provenance must be confirmed before geometry is transferred or a final cross-catalog match is assigned.",
            "",
            "## Output validation",
            "",
            "The diagnostic CSVs preserve PMW FITS `rowid`; the raw `FWHMA`, `FWHMB`, and `PA` of the nearest candidate are not reordered or normalized. Source SHA-256 hashes and runtime versions are in `diagnostics.json`. The d1 histogram covers the complete observed maximum (not a clipped tail); the adjacent panel is explicitly zoomed to 20 arcsec.",
            "",
        ]
    )
    (output_dir / "run_report.md").write_text("\n".join(report), encoding="utf-8")

    # Internal consistency checks required for this diagnostic deliverable.
    if len(unmatched) != len(unmatched_indices):
        raise AssertionError("The unmatched diagnostics do not cover every unmatched Elia row.")
    if len(controls) != len(controls_indices):
        raise AssertionError("The control table does not cover every exact-name match.")
    for item in threshold_summaries:
        if sum(item["category_counts"].values()) != len(unmatched):
            raise AssertionError(f"Threshold categories do not partition the sample at R={item['radius_arcsec']}.")

    print(f"Elia rows: {len(elia_rows):,}; footprint: {len(footprint_indices):,}")
    print(f"Exact-name controls: {len(controls):,}; unmatched analyzed: {len(unmatched):,}")
    print(f"Explicit 350-coordinate columns: {explicit_coordinate_columns or 'none'}")
    print(f"Query coordinate sources: {dict(sorted(query_source_counts.items()))}")
    print("Control offsets, arcsec:")
    print(json.dumps(diagnostics["control_distance_summaries_arcsec"], indent=2, sort_keys=True))
    print("Unmatched d1, arcsec:")
    print(json.dumps(diagnostics["unmatched_nearest_distance_summary_arcsec"], indent=2, sort_keys=True))
    print("Threshold category counts:")
    print(json.dumps(threshold_summaries, indent=2, sort_keys=True))
    print("Provisional lists:", json.dumps(provisional_counts, sort_keys=True))
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
