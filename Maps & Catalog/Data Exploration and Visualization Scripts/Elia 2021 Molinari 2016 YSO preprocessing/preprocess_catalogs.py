#!/usr/bin/env python3
"""Join Elia (2021) clumps to their exact Molinari (2016) 350 um rows.

This script keeps Elia as the parent sample, applies the requested Galactic
footprint, and uses DESIGNATION_350 -> Name as the only join. It does not
perform positional matching or an ellipse cut.

Run from any directory with:

    python3 preprocess_catalogs.py

The default input paths are resolved from this script's location. Optional
arguments let the user choose different input files or an output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Keep Matplotlib's font/config cache in a writable temporary directory.
MATPLOTLIB_CACHE = Path(tempfile.gettempdir()) / "elia_molinari_matplotlib_cache"
MATPLOTLIB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MATPLOTLIB_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(MATPLOTLIB_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from astropy import units as u
from astropy.io import ascii, fits
from astropy.table import Table
import astropy


SCRIPT_DIR = Path(__file__).resolve().parent
# parents[2] is the workspace root for this directory layout:
# workspace / Maps & Catalog / Data Exploration and Visualization Scripts / this folder.
WORKSPACE_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_ELIA_CSV = (
    WORKSPACE_ROOT
    / "Maps & Catalog"
    / "Catalogs"
    / "Hi-GAL 360º physical properties (Elia 2021)"
    / "higal-elia-2021.csv"
)
DEFAULT_PMW_FITS = (
    WORKSPACE_ROOT
    / "Maps & Catalog"
    / "Catalogs"
    / "HI-GAL CSC (Molinari 2016)"
    / "J_A+A_591_A149_higalpmw.fits"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"

LONGITUDE_MIN_DEG = 10.0
LONGITUDE_MAX_DEG = 60.0
LATITUDE_ABS_MAX_DEG = 1.0
PRESELECTION_RADIUS_ARCSEC = 65.0

# Column names in the local files. The script stops with a clear error if the
# files change schema, instead of guessing which field should be used.
ELIA_REQUIRED_COLUMNS = {
    "id", "designation", "glon", "glat", "ra", "dec", "designation_350"
}
PMW_REQUIRED_COLUMNS = {
    "rowid", "Name", "GLON", "GLAT", "RAJ2000", "DEJ2000",
    "FWHMA", "FWHMB", "PA", "fitst", "Constr",
}


def parse_number(value: Any) -> float:
    """Convert a CSV/FITS value to float; blanks and common nulls become NaN."""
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


def decode_text(value: Any) -> str:
    """Decode fixed-width FITS text and remove its storage padding."""
    if value is None or np.ma.is_masked(value):
        return ""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("ascii", errors="replace").strip()
    return str(value).strip()


def decode_fits_identifier(value: Any) -> str:
    """Decode a FITS key and remove only its right-side fixed-width padding."""
    if value is None or np.ma.is_masked(value):
        return ""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("ascii", errors="replace").rstrip(" \x00")
    return str(value).rstrip(" \x00")


def has_designation(value: str) -> bool:
    """Treat an empty value or the catalog's dash marker as a missing key."""
    return value.strip() not in {"", "-"}


def is_valid_equatorial(ra_deg: float, dec_deg: float) -> bool:
    """Check decimal-degree J2000 coordinates against their legal ranges."""
    return (
        math.isfinite(ra_deg)
        and math.isfinite(dec_deg)
        and 0.0 <= ra_deg < 360.0
        and -90.0 <= dec_deg <= 90.0
    )


def is_valid_galactic(glon_deg: float, glat_deg: float) -> bool:
    """Check decimal-degree Galactic coordinates against their legal ranges."""
    return (
        math.isfinite(glon_deg)
        and math.isfinite(glat_deg)
        and 0.0 <= glon_deg < 360.0
        and -90.0 <= glat_deg <= 90.0
    )


def angular_separation_arcsec(
    ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float
) -> float:
    """Return spherical separation, in arcsec, for two RA/Dec positions."""
    if not is_valid_equatorial(ra1_deg, dec1_deg) or not is_valid_equatorial(
        ra2_deg, dec2_deg
    ):
        return math.nan
    ra1 = math.radians(ra1_deg)
    dec1 = math.radians(dec1_deg)
    ra2 = math.radians(ra2_deg)
    dec2 = math.radians(dec2_deg)
    delta_ra = ra2 - ra1
    delta_dec = dec2 - dec1
    hav = (
        math.sin(delta_dec / 2.0) ** 2
        + math.cos(dec1) * math.cos(dec2) * math.sin(delta_ra / 2.0) ** 2
    )
    angle_rad = 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, hav))))
    return math.degrees(angle_rad) * 3600.0


def sha256_file(path: Path) -> str:
    """Hash an input in chunks so the original file is never rewritten."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_elia(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Load the Elia CSV and verify its exact header names."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or [])
        missing = ELIA_REQUIRED_COLUMNS.difference(fieldnames)
        if missing:
            raise ValueError(f"Elia CSV is missing required columns: {sorted(missing)}")
        return list(reader), fieldnames


def read_pmw(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the PMW FITS table and verify names and unit metadata."""
    with fits.open(path, memmap=True) as hdul:
        if len(hdul) < 2 or hdul[1].data is None:
            raise ValueError("Expected the Molinari table in FITS extension 1.")
        hdu = hdul[1]
        source_data = hdu.data
        column_names = list(source_data.names or [])
        missing = PMW_REQUIRED_COLUMNS.difference(column_names)
        if missing:
            raise ValueError(f"PMW FITS table is missing columns: {sorted(missing)}")

        rows: list[dict[str, Any]] = []
        # Capture source values before closing the FITS file. All strings are
        # decoded and all numeric fields become plain Python numbers.
        optional_quality_columns = [
            name
            for name in [
                "e_FWHMA", "e_FWHMB", "e_PA", "Chi2O", "Ncomp", "NCont",
                "Clump", "Guess", "Group", "SNR",
            ]
            if name in column_names
        ]
        fields = list(PMW_REQUIRED_COLUMNS) + optional_quality_columns
        for index in range(len(source_data)):
            record: dict[str, Any] = {}
            for name in fields:
                value = source_data[name][index]
                if name == "Name":
                    record[name] = decode_fits_identifier(value)
                elif name in {"Guess", "Group"}:
                    record[name] = decode_text(value)
                elif name in {"rowid", "fitst", "Constr", "Ncomp", "NCont", "Clump"}:
                    number = parse_number(value)
                    record[name] = int(number) if math.isfinite(number) else None
                else:
                    record[name] = parse_number(value)
            rows.append(record)

        unit_columns = {
            name: hdu.columns[name].unit
            for name in column_names
            if hdu.columns[name].unit is not None
        }
        expected_units = {
            "GLON": "deg",
            "GLAT": "deg",
            "RAJ2000": "deg",
            "DEJ2000": "deg",
            "FWHMA": "arcsec",
            "FWHMB": "arcsec",
            "PA": "deg",
        }
        unit_errors = {}
        for name, expected_unit in expected_units.items():
            actual_unit = hdu.columns[name].unit
            if actual_unit is None or u.Unit(actual_unit) != u.Unit(expected_unit):
                unit_errors[name] = {"actual": actual_unit, "expected": expected_unit}
        if unit_errors:
            raise ValueError(f"Unexpected PMW coordinate/ellipse units: {unit_errors}")
        schema = {
            "extension_name": hdu.header.get("EXTNAME"),
            "row_count": len(source_data),
            "column_names": column_names,
            "column_units": unit_columns,
            "verified_coordinate_geometry_units": expected_units,
            "key_column": "Name",
            "coordinate_columns": ["RAJ2000", "DEJ2000", "GLON", "GLAT"],
            "geometry_columns": ["FWHMA", "FWHMB", "PA"],
            "quality_columns_included": [
                "fitst", "Constr", *optional_quality_columns
            ],
        }
    return rows, schema


def format_float(value: float) -> str:
    """Return a blank for missing values, otherwise a round-trippable number."""
    if not math.isfinite(value):
        return ""
    return repr(float(value))


def write_ipac_positions(
    output_path: Path,
    rows: list[dict[str, Any]],
    coordinate_keys: tuple[str, str],
    comment: str,
) -> dict[str, Any]:
    """Write and parse back a small IPAC table with Gator's required fields."""
    ra_key, dec_key = coordinate_keys
    ids = [str(row["clump_id"]) for row in rows]
    ras = [float(row[ra_key]) for row in rows]
    decs = [float(row[dec_key]) for row in rows]
    id_width = max(8, max((len(value) for value in ids), default=8))
    table = Table(
        [
            np.asarray(ids, dtype=f"U{id_width}"),
            np.asarray(ras, dtype=np.float64),
            np.asarray(decs, dtype=np.float64),
        ],
        names=["clump_id", "ra", "dec"],
    )
    table["ra"].unit = u.deg
    table["dec"].unit = u.deg
    table["ra"].format = ".10f"
    table["dec"].format = ".10f"
    ascii.write(table, output_path, format="ipac", overwrite=True)

    # Gator's own upload examples mark the equinox in an IPAC comment line.
    # Add the same metadata while leaving the generated table body unchanged.
    content = output_path.read_text(encoding="utf-8")
    output_path.write_text(
        f"\\ {comment}\n\\ EQUINOX = 'J2000.0'\n{content}", encoding="utf-8"
    )

    # Round-trip parse plus explicit Gator column/range checks.
    parsed = ascii.read(output_path, format="ipac")
    parsed_names = list(parsed.colnames)
    if parsed_names != ["clump_id", "ra", "dec"]:
        raise AssertionError(f"Unexpected IPAC columns: {parsed_names}")
    if len(parsed) != len(rows):
        raise AssertionError("IPAC round-trip changed the number of position rows.")
    if len(set(str(value) for value in parsed["clump_id"])) != len(parsed):
        raise AssertionError("IPAC clump_id values are not unique.")
    parsed_ra = np.asarray(parsed["ra"], dtype=float)
    parsed_dec = np.asarray(parsed["dec"], dtype=float)
    if not np.all(np.isfinite(parsed_ra)) or not np.all(
        (parsed_ra >= 0.0) & (parsed_ra < 360.0)
    ):
        raise AssertionError("IPAC RA values are not valid decimal degrees.")
    if not np.all(np.isfinite(parsed_dec)) or not np.all(
        (parsed_dec >= -90.0) & (parsed_dec <= 90.0)
    ):
        raise AssertionError("IPAC Dec values are not valid decimal degrees.")
    if not output_path.read_text(encoding="utf-8").lstrip().startswith("\\"):
        raise AssertionError("IPAC metadata comment lines are missing.")

    return {
        "path": str(output_path),
        "row_count": len(parsed),
        "columns": parsed_names,
        "units": {"ra": "deg", "dec": "deg"},
        "equinox": "J2000.0",
        "radius_column_present": False,
        "circular_radius_arcsec_to_set_in_gator": PRESELECTION_RADIUS_ARCSEC,
        "ipac_parser_round_trip": "passed",
        "gator_required_coordinate_columns": "ra and dec present as decimal degrees",
        "first_five_rows": [
            {
                "clump_id": str(parsed["clump_id"][index]),
                "ra": float(parsed_ra[index]),
                "dec": float(parsed_dec[index]),
            }
            for index in range(min(5, len(parsed)))
        ],
    }


def make_plot(
    elia_rows: list[dict[str, str]],
    footprint_indices: list[int],
    join_status: list[str],
    output_path: Path,
) -> None:
    """Plot all Elia positions and highlight footprint joins."""
    glon = np.asarray([parse_number(row["glon"]) for row in elia_rows], dtype=float)
    glat = np.asarray([parse_number(row["glat"]) for row in elia_rows], dtype=float)
    valid = np.isfinite(glon) & np.isfinite(glat)
    fig, (context_ax, zoom_ax) = plt.subplots(
        1, 2, figsize=(15, 5.8), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.25, 1.0]},
    )

    # All Elia sources provide the context layer. The highlighted markers are
    # only footprint rows, classified by the identifier join status.
    context_ax.scatter(
        glon[valid], glat[valid], s=1.8, color="#b7bdc5", alpha=0.45,
        linewidths=0, label="All Elia clumps",
        rasterized=True,
    )
    footprint = np.asarray(footprint_indices, dtype=int)
    is_matched = np.asarray([join_status[i] == "matched" for i in footprint])
    matched_idx = footprint[is_matched]
    unmatched_idx = footprint[~is_matched]
    # Full-sky context panel: all Elia sources plus the footprint boundary.
    context_ax.add_patch(
        Rectangle(
            (LONGITUDE_MIN_DEG, -LATITUDE_ABS_MAX_DEG),
            LONGITUDE_MAX_DEG - LONGITUDE_MIN_DEG,
            2.0 * LATITUDE_ABS_MAX_DEG,
            fill=False,
            edgecolor="#272727",
            linewidth=1.5,
            linestyle="--",
            label="Selected footprint",
        )
    )
    context_ax.set_xlim(360, 0)
    context_ax.set_ylim(-8, 8)
    context_ax.set_xlabel("Galactic longitude, l (deg; increases to the left)")
    context_ax.set_ylabel("Galactic latitude, b (deg)")
    context_ax.set_title("All Elia clumps")
    context_ax.grid(alpha=0.2)
    context_ax.legend(loc="upper right", frameon=True, fontsize=8)

    # Footprint zoom makes the small matched set visible among the unmatched
    # parent clumps. Draw unmatched points first and matched points on top.
    if len(unmatched_idx):
        zoom_ax.scatter(
            glon[unmatched_idx], glat[unmatched_idx], s=2.0, marker=".",
            color="#dc6b2f", alpha=0.28, linewidths=0,
            label="Footprint: unmatched or ambiguous",
            rasterized=True,
        )
    if len(matched_idx):
        zoom_ax.scatter(
            glon[matched_idx], glat[matched_idx], s=25, color="#075b96",
            alpha=1.0, linewidths=0.45, edgecolors="white",
            label="Footprint: exact PMW match",
            rasterized=True,
        )
    zoom_ax.add_patch(
        Rectangle(
            (LONGITUDE_MIN_DEG, -LATITUDE_ABS_MAX_DEG),
            LONGITUDE_MAX_DEG - LONGITUDE_MIN_DEG,
            2.0 * LATITUDE_ABS_MAX_DEG,
            fill=False,
            edgecolor="#272727",
            linewidth=1.5,
            linestyle="--",
            label="Selected footprint",
        )
    )
    zoom_ax.set_xlim(LONGITUDE_MAX_DEG, LONGITUDE_MIN_DEG)
    zoom_ax.set_ylim(-1.2, 1.2)
    zoom_ax.set_xlabel("Galactic longitude, l (deg; increases to the left)")
    zoom_ax.set_ylabel("Galactic latitude, b (deg)")
    zoom_ax.set_title("Selected footprint: exact ID matches")
    zoom_ax.text(
        0.01,
        0.98,
        f"Selected footprint: {len(footprint):,} clumps; "
        f"{len(matched_idx):,} matched, {len(unmatched_idx):,} unmatched",
        transform=zoom_ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )
    zoom_ax.grid(alpha=0.2)
    zoom_ax.legend(loc="lower left", frameon=True, fontsize=8)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Elia footprint positions and exact Molinari PMW geometry."
    )
    parser.add_argument("--elia-csv", type=Path, default=DEFAULT_ELIA_CSV)
    parser.add_argument("--pmw-fits", type=Path, default=DEFAULT_PMW_FITS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    elia_path = args.elia_csv.expanduser().resolve()
    pmw_path = args.pmw_fits.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not elia_path.is_file():
        raise FileNotFoundError(f"Elia CSV not found: {elia_path}")
    if not pmw_path.is_file():
        raise FileNotFoundError(f"Molinari PMW FITS not found: {pmw_path}")

    elia_rows, elia_columns = read_elia(elia_path)
    pmw_rows, pmw_schema = read_pmw(pmw_path)

    # First inspect the identifier grain. Elia keys remain exactly as read;
    # only right-side fixed-width padding is removed from FITS keys. Case and
    # punctuation are left unchanged for the actual join.
    # Keep Elia designation strings byte-for-byte as read from CSV. The PMW
    # FITS reader removes only the right-side padding required by fixed-width
    # FITS character columns.
    elia_keys = [row.get("designation_350", "") or "" for row in elia_rows]
    pmw_key_to_indices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(pmw_rows):
        pmw_key_to_indices[decode_fits_identifier(row["Name"])].append(index)
    pmw_key_counts = Counter(decode_fits_identifier(row["Name"]) for row in pmw_rows)

    def normalize_key(value: str) -> str:
        return "".join(character for character in value.casefold() if character.isalnum())

    pmw_lower_keys = {key.casefold() for key in pmw_key_to_indices}
    pmw_alphanumeric_keys = {normalize_key(key) for key in pmw_key_to_indices}

    glon_values = [parse_number(row.get("glon")) for row in elia_rows]
    glat_values = [parse_number(row.get("glat")) for row in elia_rows]
    ra_values = [parse_number(row.get("ra")) for row in elia_rows]
    dec_values = [parse_number(row.get("dec")) for row in elia_rows]

    valid_galactic_indices = [
        index
        for index, (glon, glat) in enumerate(zip(glon_values, glat_values))
        if is_valid_galactic(glon, glat)
    ]
    footprint_indices = [
        index
        for index in valid_galactic_indices
        if LONGITUDE_MIN_DEG <= glon_values[index] <= LONGITUDE_MAX_DEG
        and abs(glat_values[index]) <= LATITUDE_ABS_MAX_DEG
    ]
    footprint_set = set(footprint_indices)

    elia_id_counts = Counter(decode_text(row["id"]) for row in elia_rows)
    footprint_designation_counts = Counter(
        elia_keys[index]
        for index in footprint_indices
        if has_designation(elia_keys[index])
    )

    geometry_columns = [
        "clump_id", "elia_designation", "designation_350", "glon", "glat",
        "ra", "dec", "elia_ra", "elia_dec", "pmw_glon", "pmw_glat",
        "FWHMA", "FWHMB", "PA", "e_FWHMA", "e_FWHMB", "e_PA",
        "fitst", "Constr", "Chi2O", "Ncomp", "NCont", "Clump", "Guess",
        "Group", "molinari_name", "molinari_rowid", "molinari_candidate_count",
        "molinari_candidate_rowids", "match_status", "coordinate_status",
        "centroid_offset_arcsec", "FWHMA_less_than_FWHMB",
        "ellipse_geometry_valid", "ellipse_geometry_suspicious",
        "ellipse_geometry_flags", "max_axis_half_fwhm_arcsec",
        "half_max_ellipse_within_65_arcsec",
    ]
    geometry_rows: list[dict[str, Any]] = []
    status_by_elia_index = ["outside_footprint"] * len(elia_rows)
    matched_footprint_indices: list[int] = []
    ambiguous_rows: list[dict[str, Any]] = []

    for index in footprint_indices:
        elia = elia_rows[index]
        key = elia_keys[index]
        has_key = has_designation(key)
        candidate_indices = pmw_key_to_indices.get(key, []) if has_key else []
        elia_duplicate = has_key and footprint_designation_counts[key] > 1
        id_duplicate = elia_id_counts[decode_text(elia["id"])] > 1

        if not has_key:
            status = "missing_designation_350"
        elif elia_duplicate:
            status = "ambiguous_duplicate_elia_designation_350"
        elif len(candidate_indices) > 1:
            status = "ambiguous_duplicate_molinari_name"
        elif not candidate_indices:
            status = "unmatched_in_molinari_2016_pmw"
        else:
            status = "matched"

        status_by_elia_index[index] = status
        pmw: dict[str, Any] | None = None
        if status == "matched":
            pmw = pmw_rows[candidate_indices[0]]
            matched_footprint_indices.append(index)
        elif len(candidate_indices) > 1:
            ambiguous_rows.append(
                {
                    "clump_id": decode_text(elia["id"]),
                    "elia_designation": decode_text(elia["designation"]),
                    "designation_350": key,
                    "candidate_count": len(candidate_indices),
                    "molinari_rowids": ";".join(
                        str(pmw_rows[candidate]["rowid"])
                        for candidate in candidate_indices
                    ),
                    "molinari_names": ";".join(
                        pmw_rows[candidate]["Name"] for candidate in candidate_indices
                    ),
                }
            )

        elia_ra = ra_values[index]
        elia_dec = dec_values[index]
        if pmw is None:
            pmw_ra = pmw_dec = pmw_glon = pmw_glat = math.nan
            axis_a = axis_b = pa = math.nan
            e_axis_a = e_axis_b = e_pa = chi2o = math.nan
            fitst = constr = ncomp = ncont = clump = rowid = None
            guess = group = molinari_name = ""
            candidate_rowids = ";".join(
                str(pmw_rows[candidate]["rowid"]) for candidate in candidate_indices
            )
        else:
            pmw_ra = pmw["RAJ2000"]
            pmw_dec = pmw["DEJ2000"]
            pmw_glon = pmw["GLON"]
            pmw_glat = pmw["GLAT"]
            axis_a = pmw["FWHMA"]
            axis_b = pmw["FWHMB"]
            pa = pmw["PA"]
            e_axis_a = pmw.get("e_FWHMA", math.nan)
            e_axis_b = pmw.get("e_FWHMB", math.nan)
            e_pa = pmw.get("e_PA", math.nan)
            fitst = pmw.get("fitst")
            constr = pmw.get("Constr")
            chi2o = pmw.get("Chi2O", math.nan)
            ncomp = pmw.get("Ncomp")
            ncont = pmw.get("NCont")
            clump = pmw.get("Clump")
            guess = pmw.get("Guess", "")
            group = pmw.get("Group", "")
            molinari_name = pmw["Name"]
            rowid = pmw["rowid"]
            candidate_rowids = str(rowid)

        coordinate_ok = is_valid_equatorial(pmw_ra, pmw_dec) if pmw else False
        if status != "matched":
            coordinate_status = "no_unique_pmw_coordinate"
        elif coordinate_ok:
            coordinate_status = "valid_pmw_j2000"
        else:
            coordinate_status = "invalid_pmw_j2000"

        flags: list[str] = []
        invalid_axis_a = not math.isfinite(axis_a) or axis_a <= 0.0
        invalid_axis_b = not math.isfinite(axis_b) or axis_b <= 0.0
        invalid_pa = not math.isfinite(pa)
        if status != "matched":
            flags.append("no_unique_molinari_geometry")
        if invalid_axis_a:
            flags.append("FWHMA_missing_nonfinite_or_nonpositive")
        if invalid_axis_b:
            flags.append("FWHMB_missing_nonfinite_or_nonpositive")
        if invalid_pa:
            flags.append("PA_missing_or_nonfinite")
        if status == "matched" and fitst != 1:
            flags.append("fitst_not_equal_to_1")
        if status == "matched" and constr == 4:
            flags.append("Constr_4_fit_limit_unreliability")
        if id_duplicate:
            flags.append("duplicate_Elia_id")

        ellipse_valid = (
            status == "matched"
            and not invalid_axis_a
            and not invalid_axis_b
            and not invalid_pa
        )
        ellipse_suspicious = (
            not ellipse_valid
            or (status == "matched" and fitst != 1)
            or (status == "matched" and constr == 4)
            or id_duplicate
        )
        half_max_axis = max(axis_a, axis_b) / 2.0 if ellipse_valid else math.nan
        within_preselection = (
            half_max_axis <= PRESELECTION_RADIUS_ARCSEC
            if math.isfinite(half_max_axis)
            else None
        )
        centroid_offset = (
            angular_separation_arcsec(elia_ra, elia_dec, pmw_ra, pmw_dec)
            if pmw and coordinate_ok and is_valid_equatorial(elia_ra, elia_dec)
            else math.nan
        )

        record = {
            "clump_id": decode_text(elia["id"]),
            "elia_designation": decode_text(elia["designation"]),
            "designation_350": key,
            "glon": glon_values[index],
            "glat": glat_values[index],
            # On matched rows, ra/dec are explicitly the PMW fitted center.
            # The Elia parent coordinates are retained in their own columns.
            "ra": pmw_ra,
            "dec": pmw_dec,
            "elia_ra": elia_ra,
            "elia_dec": elia_dec,
            "pmw_glon": pmw_glon,
            "pmw_glat": pmw_glat,
            "FWHMA": axis_a,
            "FWHMB": axis_b,
            "PA": pa,
            "e_FWHMA": e_axis_a,
            "e_FWHMB": e_axis_b,
            "e_PA": e_pa,
            "fitst": fitst,
            "Constr": constr,
            "Chi2O": chi2o,
            "Ncomp": ncomp,
            "NCont": ncont,
            "Clump": clump,
            "Guess": guess,
            "Group": group,
            "molinari_name": molinari_name,
            "molinari_rowid": rowid,
            "molinari_candidate_count": len(candidate_indices),
            "molinari_candidate_rowids": candidate_rowids,
            "match_status": status,
            "coordinate_status": coordinate_status,
            "centroid_offset_arcsec": centroid_offset,
            "FWHMA_less_than_FWHMB": (
                axis_a < axis_b if math.isfinite(axis_a) and math.isfinite(axis_b) else None
            ),
            "ellipse_geometry_valid": ellipse_valid,
            "ellipse_geometry_suspicious": ellipse_suspicious,
            "ellipse_geometry_flags": ";".join(flags),
            "max_axis_half_fwhm_arcsec": half_max_axis,
            "half_max_ellipse_within_65_arcsec": within_preselection,
        }
        geometry_rows.append(record)

    geometry_path = output_dir / "geometry_all_footprint_clumps.csv"
    with geometry_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=geometry_columns, extrasaction="ignore")
        writer.writeheader()
        for row in geometry_rows:
            formatted = {
                key: format_float(value) if isinstance(value, (float, np.floating)) else value
                for key, value in row.items()
            }
            writer.writerow(formatted)

    unmatched_rows = [
        row for row in geometry_rows if row["match_status"] != "matched"
    ]
    unmatched_path = output_dir / "unmatched_or_ambiguous_footprint_clumps.csv"
    with unmatched_path.open("w", encoding="utf-8", newline="") as target:
        fields = [
            "clump_id", "elia_designation", "designation_350", "glon", "glat",
            "elia_ra", "elia_dec", "match_status", "molinari_candidate_count",
            "molinari_candidate_rowids",
        ]
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in unmatched_rows:
            writer.writerow(
                {
                    key: format_float(row[key])
                    if isinstance(row[key], (float, np.floating))
                    else row[key]
                    for key in fields
                }
            )

    ambiguous_path = output_dir / "ambiguous_identifier_matches.csv"
    ambiguous_fields = [
        "clump_id", "elia_designation", "designation_350", "candidate_count",
        "molinari_rowids", "molinari_names",
    ]
    with ambiguous_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=ambiguous_fields)
        writer.writeheader()
        writer.writerows(ambiguous_rows)

    # The primary Gator upload is only the unique, exact-ID-matched set, with
    # each position centered on the matched 350 um PMW fit.
    matched_position_rows = [
        row
        for row in geometry_rows
        if row["match_status"] == "matched"
        and row["coordinate_status"] == "valid_pmw_j2000"
        and "duplicate_Elia_id" not in row["ellipse_geometry_flags"]
    ]
    gator_path = output_dir / "gator_matched_pmw_centers_65arcsec_preselection.tbl"
    gator_validation = write_ipac_positions(
        gator_path,
        matched_position_rows,
        ("ra", "dec"),
        "Unique Elia footprint clumps with exact 350um Molinari PMW matches; PMW J2000 centers",
    )

    # This optional table preserves the full Elia parent-footprint coverage.
    # Its Elia centers are not paired with a 2016 PMW ellipse when unmatched.
    valid_elia_position_rows = [
        {
            "clump_id": decode_text(elia_rows[index]["id"]),
            "ra": ra_values[index],
            "dec": dec_values[index],
        }
        for index in footprint_indices
        if is_valid_equatorial(ra_values[index], dec_values[index])
        and elia_id_counts[decode_text(elia_rows[index]["id"])] == 1
    ]
    full_parent_path = output_dir / "elia_footprint_all_valid_positions_not_ellipse_ready.tbl"
    full_parent_validation = write_ipac_positions(
        full_parent_path,
        valid_elia_position_rows,
        ("ra", "dec"),
        "All valid Elia parent positions in the requested footprint; not ellipse-ready",
    )

    make_plot(
        elia_rows,
        footprint_indices,
        status_by_elia_index,
        output_dir / "elia_galactic_footprint_and_pmw_matches.png",
    )

    footprint_status_counts = Counter(status_by_elia_index[index] for index in footprint_indices)
    matched_geometry = [row for row in geometry_rows if row["match_status"] == "matched"]
    invalid_ellipse_count = sum(not row["ellipse_geometry_valid"] for row in matched_geometry)
    suspicious_geometry_count = sum(
        row["ellipse_geometry_suspicious"] for row in matched_geometry
    )
    matched_axes_a = [row["FWHMA"] for row in matched_geometry]
    matched_axes_b = [row["FWHMB"] for row in matched_geometry]
    matched_pa = [row["PA"] for row in matched_geometry]
    matched_offsets = [
        row["centroid_offset_arcsec"]
        for row in matched_geometry
        if math.isfinite(row["centroid_offset_arcsec"])
    ]

    def finite_range(values: list[float]) -> dict[str, float | None]:
        finite = [float(value) for value in values if math.isfinite(value)]
        return {"min": min(finite), "max": max(finite)} if finite else {"min": None, "max": None}

    elia_invalid_eq_all = sum(
        not is_valid_equatorial(ra_values[i], dec_values[i])
        for i in range(len(elia_rows))
    )
    elia_invalid_gal_all = sum(
        not is_valid_galactic(glon_values[i], glat_values[i])
        for i in range(len(elia_rows))
    )
    elia_invalid_eq_inside = sum(
        not is_valid_equatorial(ra_values[i], dec_values[i]) for i in footprint_indices
    )
    pmw_invalid_coords = sum(
        row["coordinate_status"] == "invalid_pmw_j2000" for row in matched_geometry
    )
    id_match_counts = {
        "exact_after_fits_padding_trim": sum(
            elia_keys[index] in pmw_key_to_indices
            for index in footprint_indices
            if has_designation(elia_keys[index])
        ),
        "casefold_normalized_diagnostic": sum(
            key.casefold() in pmw_lower_keys
            for key in (elia_keys[index] for index in footprint_indices)
            if has_designation(key)
        ),
        "alphanumeric_casefold_normalized_diagnostic": sum(
            normalize_key(key) in pmw_alphanumeric_keys
            for key in (elia_keys[index] for index in footprint_indices)
            if has_designation(key)
        ),
    }
    global_duplicate_pmw_keys = [
        {"Name": key, "row_count": count}
        for key, count in sorted(pmw_key_counts.items())
        if count > 1
    ]
    duplicate_footprint_keys = [
        {"designation_350": key, "row_count": count}
        for key, count in sorted(footprint_designation_counts.items())
        if count > 1
    ]

    diagnostics: dict[str, Any] = {
        "inputs": {
            "elia_csv": str(elia_path),
            "elia_csv_sha256": sha256_file(elia_path),
            "pmw_fits": str(pmw_path),
            "pmw_fits_sha256": sha256_file(pmw_path),
            "original_files_modified": False,
        },
        "runtime": {
            "python": platform.python_version(),
            "astropy": astropy.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "schema_inspection": {
            "elia_exact_columns": elia_columns,
            "elia_required_columns": sorted(ELIA_REQUIRED_COLUMNS),
            "elia_embedded_units": "CSV has no unit metadata; article defines GLON/GLAT and RA/Dec fields, and values are decimal degrees.",
            "pmw": pmw_schema,
            "identifier_join": "Elia designation_350 -> Molinari FITS Name; only fixed-width FITS padding is stripped for the exact key comparison.",
            "normalization_audit_counts": id_match_counts,
            "join_used_case_or_punctuation_normalization": False,
            "fwhm_definitions": {
                "FWHMA": "FWHM along fitted elliptical-Gaussian axis a; FITS unit arcsec.",
                "FWHMB": "FWHM along fitted elliptical-Gaussian axis b; FITS unit arcsec.",
                "PA": "Fitted ellipse position angle with catalog convention N toward E; FITS unit deg; raw values are preserved.",
                "axis_order": "A/B are retained exactly; A is not assumed numerically larger than B.",
            },
        },
        "counts": {
            "elia_rows_before_filtering": len(elia_rows),
            "elia_rows_inside_10_to_60_deg_and_abs_b_le_1_deg": len(footprint_indices),
            "inside_footprint_join_status_counts": dict(sorted(footprint_status_counts.items())),
            "successfully_matched_unique_350um_counterparts": len(matched_geometry),
            "unmatched_or_ambiguous_rows": len(unmatched_rows),
            "missing_designation_350_inside_footprint": footprint_status_counts.get("missing_designation_350", 0),
            "duplicate_elia_designation_350_keys_inside_footprint": len(duplicate_footprint_keys),
            "duplicate_molinari_name_keys_global": len(global_duplicate_pmw_keys),
            "ambiguous_identifier_match_rows_inside_footprint": len(ambiguous_rows),
            "ambiguous_identifier_match_file_rows": len(ambiguous_rows),
            "invalid_elia_equatorial_coordinates_all_rows": elia_invalid_eq_all,
            "invalid_elia_galactic_coordinates_all_rows": elia_invalid_gal_all,
            "invalid_elia_equatorial_coordinates_inside_footprint": elia_invalid_eq_inside,
            "invalid_molinari_equatorial_coordinates_among_unique_matches": pmw_invalid_coords,
            "invalid_ellipse_geometry_among_matches": invalid_ellipse_count,
            "suspicious_ellipse_geometry_among_matches": suspicious_geometry_count,
            "matched_rows_with_FWHMA_less_than_FWHMB": sum(
                row["FWHMA_less_than_FWHMB"] is True for row in matched_geometry
            ),
            "matched_rows_with_equal_FWHMA_and_FWHMB": sum(
                row["FWHMA"] == row["FWHMB"] for row in matched_geometry
            ),
            "matched_rows_with_half_longer_axis_over_65_arcsec": sum(
                row["half_max_ellipse_within_65_arcsec"] is False
                for row in matched_geometry
            ),
            "matched_rows_with_fitst_not_1": sum(
                row["fitst"] != 1 for row in matched_geometry
            ),
            "matched_rows_with_Constr_equal_4": sum(
                row["Constr"] == 4 for row in matched_geometry
            ),
            "matched_rows_with_duplicate_Elia_ID_excluded_from_upload": sum(
                "duplicate_Elia_id" in row["ellipse_geometry_flags"]
                for row in matched_geometry
            ),
            "primary_gator_upload_rows": len(matched_position_rows),
            "all_elia_footprint_position_aid_rows": len(valid_elia_position_rows),
        },
        "value_checks": {
            "matched_FWHMA_arcsec_range": finite_range(matched_axes_a),
            "matched_FWHMB_arcsec_range": finite_range(matched_axes_b),
            "matched_raw_PA_deg_range": finite_range(matched_pa),
            "matched_elia_to_pmw_centroid_offset_arcsec": {
                "min": min(matched_offsets) if matched_offsets else None,
                "median": float(np.median(matched_offsets)) if matched_offsets else None,
                "max": max(matched_offsets) if matched_offsets else None,
            },
            "global_duplicate_molinari_name_keys": global_duplicate_pmw_keys,
            "duplicate_elia_designation_350_keys_in_footprint": duplicate_footprint_keys,
            "raw_PA_range_validation": "Finiteness checked; no 0..180 degree restriction or modulo normalization applied because raw catalog PA values include negative and >180 degree values.",
        },
        "outputs": {
            "geometry_table_all_footprint_rows": str(geometry_path),
            "unmatched_or_ambiguous_rows": str(unmatched_path),
            "ambiguous_identifier_candidates": str(ambiguous_path),
            "primary_gator_ipac_table": gator_validation,
            "full_elia_parent_positions_not_ellipse_ready": full_parent_validation,
            "galactic_plot": str(output_dir / "elia_galactic_footprint_and_pmw_matches.png"),
        },
        "catalog_scope_notes": [
            "The local Elia CSV has 94,604 rows, equal to the Elia paper's high-reliability table count; the low-reliability 55,619-row table is not present as this input file.",
            "Only 677 of the 22,824 footprint rows match the 2016 PMW Name exactly after FITS fixed-width padding is stripped. Case-folding and alphanumeric normalization do not increase this count.",
            "The 2021 paper says its SED lists start from Molinari et al. photometry 'in preparation'. The exact-ID coverage pattern is consistent with a catalog-version difference, but this is an inference and is not proven as the cause of the unmatched rows.",
            "No nearest-neighbor fallback was used. Unmatched parent clumps remain in the all-footprint geometry CSV and unmatched CSV with blank Molinari ellipse fields.",
            "The authoritative Gator table contains matched rows only and uses matched PMW RAJ2000/DEJ2000 centers. The separately named all-Elia positions table preserves parent coverage but is not ellipse-ready.",
            "No GLIMPSE or AllWISE queries and no exact ellipse cut were performed.",
        ],
    }

    diagnostics_path = output_dir / "diagnostics.json"
    diagnostics_path.write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    report_path = output_dir / "run_report.txt"
    report_lines = [
        "Elia (2021) + Molinari (2016) preprocessing run",
        f"Elia rows before filtering: {len(elia_rows):,}",
        f"Elia rows inside footprint: {len(footprint_indices):,}",
        f"Unique exact 350 um matches: {len(matched_geometry):,}",
        f"Unmatched or ambiguous footprint rows: {len(unmatched_rows):,}",
        f"Ambiguous matched identifiers: {len(ambiguous_rows):,}",
        f"Invalid Elia equatorial coordinates in footprint: {elia_invalid_eq_inside:,}",
        f"Invalid PMW coordinates among unique matches: {pmw_invalid_coords:,}",
        f"Invalid ellipse geometries among matches: {invalid_ellipse_count:,}",
        f"Suspicious ellipse geometries among matches: {suspicious_geometry_count:,}",
        f"FWHMA < FWHMB among matches (preserved raw): {diagnostics['counts']['matched_rows_with_FWHMA_less_than_FWHMB']:,}",
        f"Half-longer-axis > 65 arcsec among matches: {diagnostics['counts']['matched_rows_with_half_longer_axis_over_65_arcsec']:,}",
        f"Primary matched-only Gator rows: {len(matched_position_rows):,}",
        f"All-Elia position aid rows (not ellipse-ready): {len(valid_elia_position_rows):,}",
        "",
        "Primary Gator IPAC table: first 5 rows",
        "clump_id,ra,dec (PMW J2000 degrees)",
    ]
    for row in gator_validation["first_five_rows"]:
        report_lines.append(
            f"{row['clump_id']},{row['ra']:.10f},{row['dec']:.10f}"
        )
    report_lines.extend(
        [
            "",
            "IPAC read-back: passed with astropy.io.ascii IPAC parser.",
            "Gator upload columns: ra and dec, decimal degrees; clump_id is retained as an extra identifier.",
            "No radius column is present; set the circular preselection radius to 65 arcsec in Gator.",
            "The source catalog definition identifies RAJ2000/DEJ2000 as J2000 coordinates.",
            "No remote Gator upload was attempted.",
        ]
    )
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("Counts")
    print(json.dumps(diagnostics["counts"], indent=2, sort_keys=True))
    print("\nPrimary Gator IPAC table first five rows (clump_id, ra, dec):")
    for row in gator_validation["first_five_rows"]:
        print(f"{row['clump_id']:<8} {row['ra']:.10f} {row['dec']:.10f}")
    print("\nIPAC validation: parsed successfully; Gator-required ra/dec columns are present in decimal degrees.")
    print("The upload has no radius column; set the circular preselection radius to 65 arcsec in Gator.")
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
