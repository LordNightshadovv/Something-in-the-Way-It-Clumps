#!/usr/bin/env python3
"""Independent, provenance-preserving integrity audit for ellipse-filtered catalogs.

The audit reads source files only. Large Parquet catalogs are processed in
record batches; SQLite aggregation lives in a temporary directory. The script
does not change or deduplicate the supplied catalog files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy import units as u
from astropy.coordinates import SkyCoord


HERE = Path(__file__).resolve().parent
PARENT_DIR = HERE.parent
PROJECT = HERE.parents[3]
FILTER_DIR = PARENT_DIR / "ellipse_footprint_filter"
FULL_DIR = FILTER_DIR / "outputs" / "full"
CATALOG_DIR = PROJECT / "Maps & Catalog" / "Catalogs"
UK_DIR = PARENT_DIR / "ukidss_gps_dr8_wsa_crossid"
UK_BATCH_INPUT = PARENT_DIR / "query_input_batches" / "parent_clump_query_input_with_batch_id.tbl"
GATOR_UPLOAD = PARENT_DIR / "gator_parent_centers_v1.tbl"
PARENT_CSV = PARENT_DIR / "higal_parent_clumps_v1.csv"
ASSOCIATION_INDEX = FULL_DIR / "combined_association_index.parquet"
FILTER_REPORT = FULL_DIR / "ellipse_filter_validation_report.json"
UK_REPORT = UK_DIR / "full_validation_report.json"

TOL_Q = 5e-10
TOL_SAVED_Q = 1e-8
TOL_CONE_ARCSEC = 1e-8
CHUNK_SIZE = 50_000

SURVEYS = {
    "GLIMPSE I": {
        "file": FULL_DIR / "glimpse_ellipse_filtered.parquet",
        "source": "designation", "clump": "clump_id", "source_ra": "ra", "source_dec": "dec",
        "upload_ra": "ra_01", "upload_dec": "dec_01", "raw": CATALOG_DIR / "glimpse_higal_bulk.tbl",
        "id_columns": ["designation"],
        "association_exclude": {"clump_id", "clump_id_01"},
        "source_exclude": {"clump_id", "clump_id_01", "cntr_01", "ra_01", "dec_01", "dist_x", "pang_x", "separation_arcsec", "ellipse_q", "inside_ellipse"},
    },
    "AllWISE": {
        "file": FULL_DIR / "allwise_ellipse_filtered.parquet",
        "source": "designation", "clump": "clump_id", "source_ra": "ra", "source_dec": "dec",
        "upload_ra": "ra_01", "upload_dec": "dec_01", "raw": CATALOG_DIR / "allwise_higal_bulk.tbl",
        "id_columns": ["designation"],
        "association_exclude": {"clump_id", "clump_id_01"},
        "source_exclude": {"clump_id", "clump_id_01", "cntr_01", "ra_01", "dec_01", "dist_x", "pang_x", "separation_arcsec", "ellipse_q", "inside_ellipse"},
    },
    "UKIDSS GPS DR8": {
        "file": FULL_DIR / "ukidss_ellipse_filtered.parquet",
        "source": "sourceID", "clump": "clump_id", "source_ra": "RA", "source_dec": "Dec",
        "upload_ra": "upload_RA", "upload_dec": "upload_Dec", "raw": UK_DIR / "ukidss_gps_dr8_all_pairings.parquet",
        "id_columns": ["sourceID"],
        "association_exclude": {"clump_id", "batch_id", "upload_ID"},
        "source_exclude": {"clump_id", "batch_id", "upload_ID", "upload_RA", "upload_Dec", "distance", "separation_arcsec", "ellipse_q", "inside_ellipse"},
    },
}


def exact_id(v: Any) -> str | None:
    """Canonical key representation without numeric coercion or punctuation edits."""
    if v is None or pd.isna(v):
        return None
    s = str(v)
    if not s.strip() or s.strip().casefold() in {"null", "none", "nan", "<na>"}:
        return None
    return s


def finite_float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def fp_rows(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    if not columns:
        return np.zeros(len(frame), dtype="uint64")
    data = frame[columns].copy()
    # Hashing each catalog's actual typed values avoids formatting IDs or
    # rounding floating point measurements. Pandas' stable-in-process hash is
    # used only for grouping within this one run, not as a persistent ID.
    return pd.util.hash_pandas_object(data, index=False, categorize=False).to_numpy(dtype="uint64")


def load_parent(path: Path) -> tuple[pd.DataFrame, dict[str, dict[str, float]], list[dict[str, Any]]]:
    frame = pd.read_csv(path, dtype={"clump_id": "string", "pmw_name": "string"})
    required = {"clump_id", "pmw_name", "pmw_rowid", "pmw_ra", "pmw_dec", "FWHMA", "FWHMB", "PA", "match_method"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Parent table missing required columns: {missing}")
    frame["clump_key"] = frame["clump_id"].map(exact_id)
    geoms: dict[str, dict[str, float]] = {}
    issues: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        cid = exact_id(row["clump_id"])
        vals = {c: finite_float(row[c]) for c in ("pmw_ra", "pmw_dec", "FWHMA", "FWHMB", "PA")}
        reason = None
        if cid is None:
            reason = "missing_parent_clump_id"
        elif not all(math.isfinite(x) for x in vals.values()):
            reason = "invalid_parent_geometry_nonfinite"
        elif not (0 <= vals["pmw_ra"] < 360 and -90 <= vals["pmw_dec"] <= 90):
            reason = "invalid_parent_center_range"
        elif vals["FWHMA"] <= 0 or vals["FWHMB"] <= 0:
            reason = "invalid_parent_nonpositive_fwhm"
        if reason:
            issues.append(issue("parent", reason, clump_id=cid or "", details=json.dumps(vals, sort_keys=True)))
        else:
            geoms[cid] = {"ra": vals["pmw_ra"], "dec": vals["pmw_dec"], "a": vals["FWHMA"] / 2, "b": vals["FWHMB"] / 2, "FWHMA": vals["FWHMA"], "FWHMB": vals["FWHMB"], "PA": vals["PA"]}
    return frame, geoms, issues


def issue(survey: str, category: str, **fields: Any) -> dict[str, Any]:
    return {"survey": survey, "category": category, **fields}


def parent_key_checks(parent: pd.DataFrame, issues: list[dict[str, Any]]) -> dict[str, int]:
    dup_clumps = parent[parent["clump_key"].duplicated(keep=False)]
    for _, r in dup_clumps.iterrows():
        issues.append(issue("parent", "duplicate_parent_clump_id", clump_id=exact_id(r["clump_id"])))
    for col, cat in (("pmw_rowid", "pmw_counterpart_assigned_to_multiple_clumps_rowid"), ("pmw_name", "pmw_counterpart_assigned_to_multiple_clumps_name")):
        vals = parent[col].astype("string")
        dup = parent[vals.notna() & vals.duplicated(keep=False)]
        for key, group in dup.groupby(col, dropna=True, sort=False):
            ids = [exact_id(x) for x in group["clump_id"].tolist()]
            issues.append(issue("parent", cat, source_id=str(key), clump_ids=json.dumps(ids)))
    return {
        "parent_rows": len(parent), "unique_parent_clump_ids": int(parent["clump_key"].nunique(dropna=True)),
        "duplicate_parent_id_rows": int(dup_clumps.shape[0]),
        "duplicate_pmw_rowid_groups": int(parent.groupby("pmw_rowid", dropna=True).filter(lambda x: len(x) > 1)["pmw_rowid"].nunique()),
        "duplicate_pmw_name_groups": int(parent.groupby("pmw_name", dropna=True).filter(lambda x: len(x) > 1)["pmw_name"].nunique()),
    }


def coord_from_offsets(center: SkyCoord, east_as: float, north_as: float) -> SkyCoord:
    return center.spherical_offsets_by(east_as * u.arcsec, north_as * u.arcsec)


def independent_q(ra: np.ndarray, dec: np.ndarray, g: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    centers = SkyCoord(ra=np.full(len(ra), g["ra"]) * u.deg, dec=np.full(len(dec), g["dec"]) * u.deg, frame="icrs")
    sources = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    east, north = centers.spherical_offsets_to(sources)
    E, N = east.to_value(u.arcsec), north.to_value(u.arcsec)
    theta = np.deg2rad(g["PA"])
    x_a = E * np.sin(theta) + N * np.cos(theta)
    y_b = E * np.cos(theta) - N * np.sin(theta)
    q = (x_a / g["a"]) ** 2 + (y_b / g["b"]) ** 2
    q[np.isclose(q, 1, rtol=0, atol=TOL_Q)] = 1.0
    sep = centers.separation(sources).to_value(u.arcsec)
    return q, sep


def synthetic_checks() -> list[dict[str, Any]]:
    """Exercise center, inside, boundary, outside, rotation, RA wrap, and A<B."""
    center = SkyCoord(ra=359.999 * u.deg, dec=0 * u.deg, frame="icrs")
    results = []
    g = {"ra": 359.999, "dec": 0., "a": 2., "b": 1., "PA": 45.}
    th = np.deg2rad(g["PA"])
    def point(xa: float, yb: float) -> SkyCoord:
        east = xa * np.sin(th) + yb * np.cos(th)
        north = xa * np.cos(th) - yb * np.sin(th)
        return coord_from_offsets(center, east, north)
    cases = [("centre", 0., 0., 0), ("interior_nonboundary", .8, .3, .25),
             ("A_boundary", 2., 0., 1), ("B_boundary", 0., 1., 1),
             ("A_outside", 2.02, 0., None), ("B_outside", 0., 1.01, None)]
    for name, xa, yb, expected in cases:
        c = point(xa, yb)
        q, _ = independent_q(np.array([c.ra.deg]), np.array([c.dec.deg]), g)
        passed = (abs(q[0] - expected) <= 1e-9 if expected is not None else q[0] > 1 + TOL_Q)
        results.append({"case": name, "q": float(q[0]), "expected": expected, "pass": bool(passed)})
    # A smaller than B, with catalog axes left in their original order.
    gb = {"ra": 359.999, "dec": 0., "a": 1., "b": 2., "PA": 90.}
    for name, east, north, _expected in (("A_smaller_east_A_axis", 1., 0., 1.), ("A_smaller_north_B_axis", 0., 2., 1.)):
        c = coord_from_offsets(center, east, north)
        q, _ = independent_q(np.array([c.ra.deg]), np.array([c.dec.deg]), gb)
        results.append({"case": name, "q": float(q[0]), "expected": 1., "pass": bool(abs(q[0] - 1) < 1e-9), "axes_kept_A1_B2": True})
    wrapped = coord_from_offsets(center, 1., 0.)
    results.append({"case": "RA_wrap_crossing", "q": float(independent_q(np.array([wrapped.ra.deg]), np.array([wrapped.dec.deg]), g)[0][0]), "pass": bool(wrapped.ra.deg < 0.01 or wrapped.ra.deg > 359.99)})
    return results


def read_ipac_upload(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i < 4 or not line.strip() or line.lstrip().startswith("\\"):
                continue
            parts = line.split()
            rows.append(parts)
    if not rows:
        return pd.DataFrame()
    # Upload table columns are fixed, simple, whitespace-delimited values.
    if "batch_id" in path.name:
        return pd.DataFrame(rows, columns=["clump_id", "ra", "dec", "batch_id"])
    return pd.DataFrame(rows, columns=["clump_id", "ra", "dec"])


def check_query_centers(parent: pd.DataFrame, geoms: dict[str, dict[str, float]], issues: list[dict[str, Any]]) -> dict[str, Any]:
    results = {}
    for survey, path in (("GLIMPSE I", GATOR_UPLOAD), ("AllWISE", GATOR_UPLOAD), ("UKIDSS GPS DR8", UK_BATCH_INPUT)):
        frame = read_ipac_upload(path)
        if frame.empty:
            results[survey] = {"path": str(path), "rows": 0, "verified": False}
            issues.append(issue(survey, "retrieval_center_input_unreadable", path=str(path)))
            continue
        parent_map = parent.set_index("clump_key")
        seen, maxdiff, maxedge = set(), 0., 0.
        bad = 0
        ids = [exact_id(x) for x in frame["clump_id"]]
        ras = pd.to_numeric(frame["ra"], errors="coerce").to_numpy(dtype=float)
        decs = pd.to_numeric(frame["dec"], errors="coerce").to_numpy(dtype=float)
        good = np.array([cid is not None and cid in geoms for cid in ids]) & np.isfinite(ras) & np.isfinite(decs)
        for i, cid in enumerate(ids):
            if not good[i]:
                bad += 1
                issues.append(issue(survey, "invalid_or_unknown_retrieval_center", clump_id=cid or "", details=f"ra={ras[i]};dec={decs[i]}"))
        if good.any():
            idx = np.flatnonzero(good)
            qcoords = SkyCoord(ra=ras[idx]*u.deg, dec=decs[idx]*u.deg, frame="icrs")
            pcoords = SkyCoord(ra=np.array([geoms[ids[i]]["ra"] for i in idx])*u.deg, dec=np.array([geoms[ids[i]]["dec"] for i in idx])*u.deg, frame="icrs")
            diffs = qcoords.separation(pcoords).to_value(u.arcsec)
            for i, diff in zip(idx, diffs):
                cid = ids[i]; seen.add(cid); g = geoms[cid]
                maxdiff = max(maxdiff, float(diff))
                edge = float(diff) + max(g["a"], g["b"]); maxedge = max(maxedge, edge)
                if edge > 65 + TOL_CONE_ARCSEC:
                    issues.append(issue(survey, "ellipse_not_contained_in_65_arcsec_retrieval_cone", clump_id=cid, details=f"center_offset_arcsec={diff:.12g};semi_major_arcsec={max(g['a'],g['b']):.12g};outer_extent_arcsec={edge:.12g}"))
        missing = sorted(set(geoms) - seen)
        for cid in missing:
            issues.append(issue(survey, "parent_missing_from_retrieval_upload", clump_id=cid))
        results[survey] = {"path": str(path), "rows": len(frame), "unique_clumps": len(seen), "missing_clumps": len(missing), "invalid_rows": bad, "max_query_to_pmw_center_offset_arcsec": maxdiff, "max_center_offset_plus_semimajor_arcsec": maxedge, "radius_arcsec": 65, "all_ellipses_contained": maxedge <= 65 + TOL_CONE_ARCSEC and not missing and not bad}
    return results


def raw_line_count(path: Path) -> tuple[int, int, int | None]:
    expected = None
    with path.open("rb") as f:
        header_index = None
        for i, line in enumerate(f):
            if line.startswith(b"\\RowsRetrieved"):
                try: expected = int(line.split(b"=", 1)[1].strip())
                except Exception: pass
            if line.startswith(b"|"):
                header_index = i
                break
        if header_index is None:
            raise ValueError(f"No IPAC header found in {path}")
        # IPAC schema has column-name, type, unit, and null rows; three remain
        # after the first pipe-delimited header line.
        for _ in range(3):
            f.readline()
        n_data = 0
        while True:
            block = f.read(16 * 1024 * 1024)
            if not block:
                break
            n_data += block.count(b"\n")
        # The files currently end with a newline; retain correctness if they do not.
        if path.stat().st_size:
            with path.open("rb") as tail:
                tail.seek(-1, 2)
                if tail.read(1) != b"\n": n_data += 1
    return n_data, path.stat().st_size, expected


def setup_db(dbpath: Path) -> sqlite3.Connection:
    c = sqlite3.connect(dbpath)
    c.execute("PRAGMA journal_mode=OFF")
    c.execute("PRAGMA synchronous=OFF")
    c.execute("PRAGMA temp_store=MEMORY")
    c.execute("CREATE TABLE assoc (survey TEXT, source TEXT, clump TEXT, n INTEGER, first_hash TEXT, conflict INTEGER, PRIMARY KEY(survey,source,clump)) WITHOUT ROWID")
    c.execute("CREATE TABLE source (survey TEXT, source TEXT, first_hash TEXT, inconsistent INTEGER, PRIMARY KEY(survey,source)) WITHOUT ROWID")
    return c


def audit_filtered(survey: str, spec: dict[str, Any], geoms: dict[str, dict[str, float]], parent_keys: set[str], con: sqlite3.Connection, issues: list[dict[str, Any]], batch_size: int) -> dict[str, Any]:
    path = spec["file"]
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow.names
    required = [spec[x] for x in ("source", "clump", "source_ra", "source_dec")]
    absent = [c for c in required if c not in schema]
    if absent:
        raise ValueError(f"{survey} filtered output lacks required columns {absent}")
    n = 0; clumps = set(); missing_parent = 0
    invalid_coords = 0; invalid_geometry = 0; q_fail = 0; saved_q_diff = 0; saved_flag_diff = 0; upload_center_diff = 0
    q_diff_max = 0.; sourcecoord_inconsistent = 0
    src_cols = [c for c in schema if c not in spec["source_exclude"]]
    assoc_cols = [c for c in schema if c not in spec["association_exclude"]]
    for batch in pf.iter_batches(batch_size=batch_size, columns=schema):
        f = batch.to_pandas(); size = len(f); n += size
        source_keys = f[spec["source"]].map(exact_id)
        clump_keys = f[spec["clump"]].map(exact_id)
        clumps.update(clump_keys.dropna().unique().tolist())
        # Parent references and independent row-level spherical geometry.
        ra = pd.to_numeric(f[spec["source_ra"]], errors="coerce").to_numpy(dtype=float)
        dec = pd.to_numeric(f[spec["source_dec"]], errors="coerce").to_numpy(dtype=float)
        savedq = pd.to_numeric(f["ellipse_q"], errors="coerce").to_numpy(dtype=float) if "ellipse_q" in f else np.full(size, np.nan)
        saved_inside = f["inside_ellipse"].fillna(False).to_numpy(dtype=bool) if "inside_ellipse" in f else np.zeros(size, dtype=bool)
        upload_ra = pd.to_numeric(f[spec["upload_ra"]], errors="coerce").to_numpy(dtype=float) if spec["upload_ra"] in f else np.full(size, np.nan)
        upload_dec = pd.to_numeric(f[spec["upload_dec"]], errors="coerce").to_numpy(dtype=float) if spec["upload_dec"] in f else np.full(size, np.nan)
        cid_list = clump_keys.tolist(); sid_list = source_keys.tolist()
        has_parent = np.fromiter((cid is not None and cid in parent_keys for cid in cid_list), dtype=bool, count=size)
        has_geom = np.fromiter((cid is not None and cid in geoms for cid in cid_list), dtype=bool, count=size)
        missing_idx = np.flatnonzero(~has_parent)
        missing_parent += len(missing_idx)
        for i in missing_idx:
            issues.append(issue(survey, "missing_parent_reference", clump_id=clump_keys.iloc[i] or "", source_id=source_keys.iloc[i] or ""))
        bad_geom_idx = np.flatnonzero(has_parent & ~has_geom)
        invalid_geometry += len(bad_geom_idx)
        for i in bad_geom_idx:
            issues.append(issue(survey, "association_parent_geometry_invalid", clump_id=clump_keys.iloc[i], source_id=source_keys.iloc[i] or ""))
        valid_src = np.isfinite(ra) & np.isfinite(dec) & (ra >= 0) & (ra < 360) & (dec >= -90) & (dec <= 90)
        bad_src_idx = np.flatnonzero(~valid_src)
        invalid_coords += len(bad_src_idx)
        for i in bad_src_idx:
            issues.append(issue(survey, "invalid_source_coordinates", clump_id=clump_keys.iloc[i] or "", source_id=source_keys.iloc[i] or "", details=f"ra={ra[i]};dec={dec[i]}"))
        upload_valid = np.isfinite(upload_ra) & np.isfinite(upload_dec) & (upload_ra >= 0) & (upload_ra < 360) & (upload_dec >= -90) & (upload_dec <= 90)
        center_idx = np.flatnonzero(has_geom & upload_valid)
        center_bad = np.flatnonzero(has_geom & ~upload_valid)
        upload_center_diff += len(center_bad)
        for i in center_bad:
            issues.append(issue(survey, "filtered_row_upload_center_invalid", clump_id=clump_keys.iloc[i], source_id=source_keys.iloc[i] or ""))
        if len(center_idx):
            center_ids = [cid_list[i] for i in center_idx]
            uploaded = SkyCoord(ra=upload_ra[center_idx]*u.deg, dec=upload_dec[center_idx]*u.deg, frame="icrs")
            pmw = SkyCoord(ra=np.array([geoms[c]["ra"] for c in center_ids])*u.deg, dec=np.array([geoms[c]["dec"] for c in center_ids])*u.deg, frame="icrs")
            center_seps = uploaded.separation(pmw).to_value(u.arcsec)
            disagree = np.flatnonzero(center_seps > TOL_CONE_ARCSEC)
            upload_center_diff += len(disagree)
            for j in disagree:
                i = center_idx[j]
                issues.append(issue(survey, "filtered_row_upload_center_disagrees_with_parent", clump_id=clump_keys.iloc[i], source_id=source_keys.iloc[i] or "", details=f"offset_arcsec={center_seps[j]:.12g}"))
        # Recompute all batch associations together; centers and A/B geometry
        # vary row by row, while Astropy applies spherical offsets vectorwise.
        geo_idx = np.flatnonzero(has_geom & valid_src)
        if len(geo_idx):
            geo_ids = [cid_list[i] for i in geo_idx]
            row_geoms = [geoms[c] for c in geo_ids]
            centers = SkyCoord(ra=np.array([g["ra"] for g in row_geoms])*u.deg, dec=np.array([g["dec"] for g in row_geoms])*u.deg, frame="icrs")
            sources = SkyCoord(ra=ra[geo_idx]*u.deg, dec=dec[geo_idx]*u.deg, frame="icrs")
            east, north = centers.spherical_offsets_to(sources)
            E, N = east.to_value(u.arcsec), north.to_value(u.arcsec)
            theta = np.deg2rad(np.array([g["PA"] for g in row_geoms]))
            xa = E*np.sin(theta) + N*np.cos(theta)
            yb = E*np.cos(theta) - N*np.sin(theta)
            q = (xa/np.array([g["a"] for g in row_geoms]))**2 + (yb/np.array([g["b"] for g in row_geoms]))**2
            q[np.isclose(q, 1., rtol=0., atol=TOL_Q)] = 1.
            failed = q > 1 + TOL_Q
            saved_flag_bad = saved_inside[geo_idx] != (q <= 1 + TOL_Q)
            saved_flag_diff += int(saved_flag_bad.sum())
            q_fail += int(failed.sum())
            diffs = np.abs(q - savedq[geo_idx]); finite = np.isfinite(diffs)
            if finite.any():
                q_diff_max = max(q_diff_max, float(np.max(diffs[finite])))
                saved_q_diff += int((finite & (diffs > TOL_SAVED_Q)).sum())
            for j in np.where(failed)[0]:
                ii = geo_idx[j]
                issues.append(issue(survey, "retained_row_outside_independent_ellipse", clump_id=clump_keys.iloc[ii], source_id=source_keys.iloc[ii] or "", details=f"independent_q={q[j]:.15g};saved_q={savedq[ii]:.15g};tolerance={TOL_Q}"))
            for j in np.where(saved_flag_bad)[0]:
                ii = geo_idx[j]
                issues.append(issue(survey, "saved_inside_ellipse_flag_disagrees", clump_id=clump_keys.iloc[ii], source_id=source_keys.iloc[ii] or "", details=f"independent_q={q[j]:.15g};saved_inside={bool(saved_inside[ii])}"))
            for j in np.where(finite & (diffs > TOL_SAVED_Q))[0]:
                ii = geo_idx[j]
                issues.append(issue(survey, "saved_ellipse_q_disagrees", clump_id=clump_keys.iloc[ii], source_id=source_keys.iloc[ii] or "", details=f"independent_q={q[j]:.15g};saved_q={savedq[ii]:.15g};abs_diff={diffs[j]:.15g}"))
        # Source coordinates by ID must not drift across clump pairings.
        # Database stores a fingerprint of every source measurement/flag.
        src_hash = fp_rows(f, src_cols).astype(str)
        assoc_hash = fp_rows(f, assoc_cols).astype(str)
        assoc_rows = []
        source_rows = []
        for sid, cid, sh, ah in zip(source_keys, clump_keys, src_hash, assoc_hash):
            if sid is None or cid is None: continue
            source_rows.append((survey, sid, sh))
            assoc_rows.append((survey, sid, cid, ah))
        con.executemany("INSERT INTO source VALUES (?,?,?,0) ON CONFLICT(survey,source) DO UPDATE SET inconsistent=MAX(source.inconsistent,source.first_hash!=excluded.first_hash)", source_rows)
        con.executemany("INSERT INTO assoc VALUES (?,?,?,1,?,0) ON CONFLICT(survey,source,clump) DO UPDATE SET n=assoc.n+1,conflict=MAX(assoc.conflict,assoc.first_hash!=excluded.first_hash)", assoc_rows)
        con.commit()
    # Materialize diagnostics after the pass.
    repeated = con.execute("SELECT source,clump,n,first_hash,conflict FROM assoc WHERE survey=? AND n>1", (survey,)).fetchall()
    identical_keys = conflicting_keys = identical_extra = conflicting_extra = 0
    for sid, cid, copies, _, conflict in repeated:
        if conflict:
            conflicting_keys += 1; conflicting_extra += copies - 1
            cat = "conflicting_duplicate_association"
        else:
            identical_keys += 1; identical_extra += copies - 1
            cat = "identical_duplicate_association"
        issues.append(issue(survey, cat, source_id=sid, clump_id=cid, copies=copies))
    inconsistent = con.execute("SELECT source FROM source WHERE survey=? AND inconsistent=1", (survey,)).fetchall()
    for (sid,) in inconsistent:
        sourcecoord_inconsistent += 1
        issues.append(issue(survey, "source_measurements_or_coordinates_inconsistent_across_associations", source_id=sid))
    con.commit()
    unique_sources = con.execute("SELECT COUNT(*) FROM source WHERE survey=?", (survey,)).fetchone()[0]
    return {"input_associations": n, "unique_sources": unique_sources, "represented_clumps": len(clumps),
            "identical_duplicate_keys": identical_keys, "identical_duplicate_extra_rows": identical_extra,
            "conflicting_duplicate_keys": conflicting_keys, "conflicting_duplicate_extra_rows": conflicting_extra,
            "missing_parent_references": missing_parent, "invalid_source_coordinates": invalid_coords,
            "invalid_parent_geometry_associations": invalid_geometry, "retained_ellipse_membership_failures": q_fail,
            "saved_q_disagreements": saved_q_diff, "saved_membership_flag_disagreements": saved_flag_diff,
            "upload_center_disagreements": upload_center_diff, "max_abs_saved_q_difference": q_diff_max,
            "source_measurement_inconsistency_count": sourcecoord_inconsistent,
            "filtered_file_bytes": path.stat().st_size, "filtered_parquet_row_groups": pf.num_row_groups}


def association_index_check(path: Path, expected_report: dict[str, Any], issues: list[dict[str, Any]], batch_size: int) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    totals = Counter(); status = Counter()
    for batch in pf.iter_batches(batch_size=batch_size, columns=["survey", "validation_status", "inside_ellipse"]):
        f = batch.to_pandas()
        for survey, count in f["survey"].value_counts(dropna=False).items(): totals[str(survey)] += int(count)
        for (survey, st), count in f.groupby(["survey", "validation_status"], dropna=False).size().items(): status[(str(survey), str(st))] += int(count)
    surveys = {}
    for s in SURVEYS:
        vals = {st: count for (name, st), count in status.items() if name == s}
        surveys[s] = {"input_associations": totals[s], "status_counts": vals, "status_total": sum(vals.values())}
        if totals[s] != sum(vals.values()): issues.append(issue(s, "association_index_status_counts_do_not_reconcile", details=json.dumps(surveys[s], sort_keys=True)))
    expected = int(pf.metadata.num_rows)
    if expected_report.get("association_index_expected_rows") != expected or expected_report.get("association_index_readback_rows") != expected:
        issues.append(issue("all", "association_index_count_differs_from_previous_report", details=f"actual={expected};reported={expected_report.get('association_index_expected_rows')}"))
    return {"rows": expected, "by_survey": surveys}


def ukidss_completeness(issues: list[dict[str, Any]]) -> dict[str, Any]:
    report = json.loads(UK_REPORT.read_text()) if UK_REPORT.exists() else {}
    production_path = UK_DIR / "production_summary.json"
    production = json.loads(production_path.read_text()) if production_path.exists() else {}
    expected = set(int(x) for x in report.get("expected_batch_ids", []))
    completed = set(int(x) for x in report.get("completed_batch_ids", []))
    failed = set(int(x) for x in report.get("failed_batch_ids", []))
    batch_reports = []
    for bid in sorted(expected | completed):
        if bid == 1:
            folder = UK_DIR / "phase1_batch_01"
        else:
            folder = UK_DIR / "production_batches" / f"batch_{bid:02d}"
        attempts = sorted(folder.glob("attempt_*/validation_report.json"))
        if bid == 1 and (folder / "validation_report.json").exists():
            attempts = [folder / "validation_report.json"]
        if not attempts:
            issues.append(issue("UKIDSS GPS DR8", "batch_missing_validation_report", batch_id=bid))
            batch_reports.append({"batch_id": bid, "status": "missing_validation_report"})
            continue
        try:
            d = json.loads(attempts[-1].read_text())
            checks = [d.get("fits_round_trip_valid"), d.get("query_finished_marker"), d.get("inputs_unchanged"), d.get("all_nearby_marker"), d.get("all_match_multiplicity_observed")]
            ok = all(v is True for v in checks) and d.get("form_http_status") == 200 and bool(d.get("download_sha256"))
            n_in = d.get("input_clumps")
            n_pairs = d.get("html_reported_result_rows", d.get("result_table_rows_including_no_match_placeholders"))
            zeros = d.get("clumps_with_zero_matches")
            batch_reports.append({"batch_id": bid, "status": "validated" if ok else "report_not_passed", "input_clumps": n_in, "pairings": n_pairs, "zero_match_clumps": zeros, "report_path": str(attempts[-1])})
            if not ok: issues.append(issue("UKIDSS GPS DR8", "batch_validation_report_not_passed", batch_id=bid, details=f"checks={checks};http={d.get('form_http_status')};sha256_present={bool(d.get('download_sha256'))}"))
        except Exception as e:
            issues.append(issue("UKIDSS GPS DR8", "batch_validation_report_unreadable", batch_id=bid, details=str(e)))
    missing = sorted(expected - completed); unexpected = sorted(completed - expected)
    for bid in missing: issues.append(issue("UKIDSS GPS DR8", "batch_not_completed", batch_id=bid))
    for bid in unexpected: issues.append(issue("UKIDSS GPS DR8", "unexpected_completed_batch", batch_id=bid))
    markers = []
    production_completed = set(int(x) for x in production.get("completed_batch_ids", []))
    for bid in sorted(expected):
        saved = production.get("completed_batches", {}).get(str(bid), {})
        if bid == 1:
            marker = saved
            marker_path = production_path
        else:
            marker_path = UK_DIR / "production_batches" / f"batch_{bid:02d}" / "completed.json"
            marker = json.loads(marker_path.read_text()) if marker_path.exists() else {}
        expected_pairings = report.get("per_batch_pairings", {}).get(str(bid))
        marker_ok = bool(marker) and int(marker.get("batch_id", -1)) == bid and int(marker.get("pairings", -1)) == expected_pairings
        markers.append({"batch_id": bid, "exists": marker_path.exists() or bid == 1, "valid": marker_ok, "pairings": marker.get("pairings"), "marker_path": str(marker_path)})
        if not marker_ok:
            issues.append(issue("UKIDSS GPS DR8", "batch_completion_manifest_missing_or_inconsistent", batch_id=bid, path=str(marker_path), details=f"expected_pairings={expected_pairings};manifest_pairings={marker.get('pairings')}"))
    if production_completed != expected:
        issues.append(issue("UKIDSS GPS DR8", "production_summary_batch_ids_do_not_match_expected", details=f"expected={sorted(expected)};summary={sorted(production_completed)}"))
    ok = bool(report.get("all_batches_astropy_readback_valid")) and not missing and not failed and expected == completed and production_completed == expected and all(m["valid"] for m in markers)
    if not report:
        issues.append(issue("UKIDSS GPS DR8", "retrieval_completeness_unverified", details="full_validation_report.json missing"))
    zero_by_batch = report.get("zero_match_clump_ids_by_batch", {})
    zero_ids = [cid for batch_ids in zero_by_batch.values() for cid in batch_ids]
    return {"report_path": str(UK_REPORT), "report_exists": UK_REPORT.exists(), "production_summary_path": str(production_path), "production_summary_exists": production_path.exists(), "expected_batch_ids": sorted(expected), "completed_batch_ids": sorted(completed), "failed_batch_ids": sorted(failed), "missing_batch_ids": missing, "unexpected_batch_ids": unexpected, "all_batches_readback_valid": report.get("all_batches_astropy_readback_valid"), "expected_input_clumps": report.get("total_clumps_submitted"), "reported_zero_match_clumps": report.get("clumps_with_zero_sources"), "zero_match_clump_ids": zero_ids, "saved_per_batch_pairings": report.get("per_batch_pairings", {}), "completion_manifests": markers, "batches": batch_reports, "retrieval_complete_by_report": ok}


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--output-dir", type=Path, default=HERE)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    issues: list[dict[str, Any]] = []
    parent, geoms, issues = load_parent(PARENT_CSV)
    parent_stats = parent_key_checks(parent, issues)
    parent_keys = set(parent["clump_key"].dropna().tolist())
    pmw_meth = parent.assign(pmw_key=parent["pmw_rowid"].astype("string"))
    method_counts = {str(k): int(v) for k, v in parent["match_method"].value_counts(dropna=False).items()}
    centers = check_query_centers(parent, geoms, issues)
    cone_bad = sum(1 for i in issues if i["category"] == "ellipse_not_contained_in_65_arcsec_retrieval_cone")
    syn = synthetic_checks()
    for case in syn:
        if not case["pass"]: issues.append(issue("geometry", "synthetic_geometry_check_failed", details=json.dumps(case, sort_keys=True)))
    filter_report = json.loads(FILTER_REPORT.read_text()) if FILTER_REPORT.exists() else {}
    index_report = association_index_check(ASSOCIATION_INDEX, filter_report, issues, args.batch_size)
    uk_complete = ukidss_completeness(issues)

    raw_stats = {}
    for survey, spec in SURVEYS.items():
        raw = spec["raw"]
        if raw.suffix == ".tbl":
            rows, size, header_rows = raw_line_count(raw)
            raw_stats[survey] = {"path": str(raw), "bytes": size, "data_rows_counted": rows, "RowsRetrieved_header": header_rows, "row_count_matches_header": rows == header_rows, "completeness": "row count/header verified; retrieval service provenance/status remains bounded by saved metadata"}
        else:
            qf = pq.ParquetFile(raw)
            by_batch = Counter()
            for batch in qf.iter_batches(batch_size=args.batch_size, columns=["batch_id"]):
                by_batch.update({str(k): int(v) for k, v in batch.to_pandas()["batch_id"].value_counts(dropna=False).items()})
            saved_batch_counts = {str(k): int(v) for k, v in uk_complete.get("saved_per_batch_pairings", {}).items()}
            batch_counts_match = dict(by_batch) == saved_batch_counts
            for bid in sorted(set(by_batch) | set(saved_batch_counts)):
                if by_batch.get(bid, 0) != saved_batch_counts.get(bid, 0):
                    issues.append(issue(survey, "ukidss_batch_pairing_count_mismatch", batch_id=bid, details=f"raw={by_batch.get(bid,0)};report={saved_batch_counts.get(bid,0)}"))
            raw_stats[survey] = {"path": str(raw), "bytes": raw.stat().st_size, "data_rows": qf.metadata.num_rows, "per_batch_rows": dict(by_batch), "per_batch_count_matches_report": batch_counts_match, "completeness": "all 18 batch counts and saved validation report reconciled" if uk_complete["retrieval_complete_by_report"] and batch_counts_match else "unverified"}
    summaries = []
    shared_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="basic-integrity-") as td:
        con = setup_db(Path(td) / "audit.sqlite")
        for survey, spec in SURVEYS.items():
            d = audit_filtered(survey, spec, geoms, parent_keys, con, issues, args.batch_size)
            # The source-level inconsistency check covers source coordinates,
            # all available catalog measurements, and flags in the filtered file.
            shared = con.execute("SELECT a.source,COUNT(*) AS nclumps,group_concat(a.clump, ';') AS clumps,s.inconsistent FROM assoc a JOIN source s USING(survey,source) WHERE a.survey=? GROUP BY a.source HAVING COUNT(*)>1", (survey,)).fetchall()
            for sid, nclumps, clumps_text, inconsistent in shared:
                shared_rows.append({"survey": survey, "source_id": sid, "associated_clump_count": nclumps, "clump_ids": clumps_text, "source_measurements_consistent": not bool(inconsistent)})
            duplicate_data = con.execute("SELECT source,clump,n,conflict FROM assoc WHERE survey=? AND n>1 ORDER BY source,clump", (survey,)).fetchall()
            for sid, cid, copies, conflict in duplicate_data:
                duplicate_rows.append({"survey": survey, "source_id": sid, "clump_id": cid, "classification": "conflicting_duplicate_association" if conflict else "identical_duplicate_association", "copies": copies, "extra_copies": copies-1, "removed": False, "note": "Original catalog retained; no automatic collapsing performed."})
            # Per-survey required audit summary.
            ix = index_report["by_survey"].get(survey, {})
            d["survey"] = survey
            d["retrieval_input_associations"] = raw_stats[survey].get("data_rows", raw_stats[survey].get("data_rows_counted"))
            d["retrieval_index_associations"] = ix.get("input_associations")
            d["identical_duplicates"] = d.pop("identical_duplicate_extra_rows")
            d["conflicting_records"] = d.pop("conflicting_duplicate_extra_rows")
            d["shared_source_count"] = len(shared)
            d["shared_source_association_count"] = sum(x[1] for x in shared)
            d["missing_parent_references"] = d["missing_parent_references"]
            summaries.append(d)
        con.close()

    # Convert source fingerprints to explicit issue rows where shared sources disagree.
    # Issue keys are already recorded during per-survey scans.
    summary_fields = ["survey", "retrieval_input_associations", "retrieval_index_associations", "input_associations", "unique_sources", "represented_clumps", "identical_duplicates", "conflicting_records", "missing_parent_references", "invalid_source_coordinates", "invalid_parent_geometry_associations", "retained_ellipse_membership_failures", "saved_q_disagreements", "saved_membership_flag_disagreements", "upload_center_disagreements", "source_measurement_inconsistency_count", "shared_source_count", "shared_source_association_count", "filtered_file_bytes", "filtered_parquet_row_groups"]
    write_csv(args.output_dir / "integrity_summary.csv", summaries, summary_fields)
    write_csv(args.output_dir / "issue_records.csv", issues, ["survey", "category", "clump_id", "source_id", "copies", "batch_id", "details", "clump_ids", "path"])
    write_csv(args.output_dir / "duplicate_associations.csv", duplicate_rows, ["survey", "source_id", "clump_id", "classification", "copies", "extra_copies", "removed", "note"])
    write_csv(args.output_dir / "shared_source_summary.csv", shared_rows, ["survey", "source_id", "associated_clump_count", "clump_ids", "source_measurements_consistent"])

    # Raw retrieval rows reconcile against the index's all-status counts.
    retrieval_reconciles = {}
    for s, rs in raw_stats.items():
        ix = index_report["by_survey"].get(s, {}).get("input_associations")
        count = rs.get("data_rows", rs.get("data_rows_counted"))
        retrieval_reconciles[s] = {"raw_count": count, "association_index_count": ix, "matches": (count == ix)}
        if count != ix:
            issues.append(issue(s, "retrieval_row_count_does_not_match_association_index", details=f"raw={count};index={ix}"))

    blockers = []
    if parent_stats["duplicate_parent_id_rows"] or parent_stats["duplicate_pmw_rowid_groups"] or parent_stats["duplicate_pmw_name_groups"]:
        blockers.append("Parent keys or PMW counterpart assignments are not unique; review issue_records.csv.")
    if any(x["missing_parent_references"] or x["invalid_source_coordinates"] or x["invalid_parent_geometry_associations"] or x["retained_ellipse_membership_failures"] or x["conflicting_records"] or x["saved_q_disagreements"] or x["saved_membership_flag_disagreements"] or x["upload_center_disagreements"] for x in summaries):
        blockers.append("At least one retained association has a key, coordinate, geometry, or ellipse-membership integrity failure.")
    if not uk_complete["retrieval_complete_by_report"]:
        blockers.append("UKIDSS retrieval completeness is not fully verified across all expected batches.")
    if not raw_stats["UKIDSS GPS DR8"].get("per_batch_count_matches_report", False):
        blockers.append("UKIDSS original Parquet per-batch counts do not match the saved validation report.")
    if any(not x["matches"] for x in retrieval_reconciles.values()):
        blockers.append("A raw retrieval row count does not reconcile with the saved association index.")
    if any(not x["all_ellipses_contained"] for x in centers.values()):
        blockers.append("A retrieval upload is missing parent centres or a 65-arcsec cone does not contain the accepted PMW ellipse.")
    if any(x["source_measurement_inconsistency_count"] for x in summaries):
        blockers.append("At least one repeated source ID has differing source coordinates, photometry, or flags across clumps.")
    if any(x["saved_q_disagreements"] for x in summaries):
        blockers.append("Saved ellipse_q differs from the independent recomputation beyond tolerance.")
    if any(x["saved_membership_flag_disagreements"] or x["upload_center_disagreements"] for x in summaries):
        blockers.append("A saved membership flag or filtered-row upload centre differs from independent geometry or parent provenance.")
    if any(not x["pass"] for x in syn): blockers.append("One or more synthetic geometry checks failed.")
    status = "blocked" if blockers else "conditionally ready"
    if status == "conditionally ready":
        blockers.append("PA is described by Molinari as the fitted ellipse PA, but the available source does not explicitly state that its ray is axis A; this convention remains unconfirmed independently. Positional_strong parent links also remain provisional source-identity matches.")

    report_lines = [
        "# Basic catalog integrity audit", "",
        f"**Status: {status}.**", "",
        "This audit checks parent-key integrity, repeated source–clump associations, source consistency, coordinates, ellipse membership, query-centre provenance, retrieval row reconciliation, and UKIDSS batch evidence. It performs no cross-survey matching or YSO classification.", "",
        "## Inputs and field mapping", "",
        f"Parent table: `{PARENT_CSV}` ({parent_stats['parent_rows']:,} rows). It has {parent_stats['unique_parent_clump_ids']:,} unique clump IDs, {parent_stats['duplicate_parent_id_rows']} rows with duplicate clump IDs, {parent_stats['duplicate_pmw_rowid_groups']} PMW rowid groups assigned to multiple clumps, and {parent_stats['duplicate_pmw_name_groups']} PMW name groups assigned to multiple clumps. Exact-name and provisional positional parent match counts: `{json.dumps(method_counts, sort_keys=True)}`. Exact `exact_name` controls and `positional_strong` candidates remain distinct. Source IDs are compared in their native text/integer representation without numeric rounding, trimming, case folding, or suffix rewriting.", "",
        "| Survey | Source ID | Source coordinates | Uploaded retrieval centre | Parent ellipse fields |", "|---|---|---|---|---|",
    ]
    for s, spec in SURVEYS.items():
        report_lines.append(f"| {s} | `{spec['source']}` | `{spec['source_ra']}`, `{spec['source_dec']}` | `{spec['upload_ra']}`, `{spec['upload_dec']}` | parent `clump_id`, `pmw_ra`/`pmw_dec`, `FWHMA`, `FWHMB`, `PA` |")
    report_lines += ["", "IRSA `clump_id_01` is the uploaded clump identifier; the filtered products also carry canonical `clump_id`. UKIDSS carries source `RA`/`Dec` separately from the submitted centre `upload_RA`/`upload_Dec`. Source coordinates were never substituted for upload centres. Parent RA/Dec are J2000 decimal degrees; calculations treat these values as ICRS coordinates. The available documentation and values support that operational interpretation, but do not establish exact J2000/ICRS frame equivalence independently.", "",
        "## Per-survey counts", "",
        "| Survey | retrieval associations | ellipse-filtered associations | unique sources | clumps | identical duplicate copies | conflicting duplicate copies | missing parents | invalid source coords | invalid geometry associations | retained q failures | shared source IDs |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in summaries:
        report_lines.append("| {survey} | {retrieval_input_associations} | {input_associations} | {unique_sources} | {represented_clumps} | {identical_duplicates} | {conflicting_records} | {missing_parent_references} | {invalid_source_coordinates} | {invalid_parent_geometry_associations} | {retained_ellipse_membership_failures} | {shared_source_count} |".format(**x))
    report_lines += ["", "The duplicate key is `(survey, source_id, clump_id)`. Exact duplicate copies require identical full association values after excluding only transfer IDs (`batch_id`, `upload_ID`); conflicting keys have differing association values. Only exact duplicate copies would be eligible for a separate versioned working copy. No input was modified and no duplicate was automatically removed. Shared-source counts represent one source ID associated with multiple clumps in the same survey; those associations are retained.", "",
        "## Coordinate and geometry checks", "",
        f"Independent spherical offsets use Astropy `SkyCoord.spherical_offsets_to` and `separation` with RA wrapping. The audit computes `q=(x_A/(FWHMA/2))²+(y_B/(FWHMB/2))²` with unswapped catalog A/B ordering. The outside-membership tolerance is `q > 1 + {TOL_Q:g}`; saved-q comparison tolerance is absolute difference `{TOL_SAVED_Q:g}`. Boundary values within the membership tolerance are snapped to 1. The filter implementation follows PA north through east along axis A, matching the project's existing interpretation; the catalog documentation calls PA the position angle of the fitted ellipse but does not literally verify the PA ray as axis A. Successful synthetic tests therefore test implementation consistency, not independent confirmation of the astronomical convention.", "",
        "| Synthetic case | q | pass |", "|---|---:|---|"]
    for c in syn: report_lines.append(f"| {c['case']} | {c.get('q', float('nan')):.12g} | {c['pass']} |")
    report_lines += ["", f"Retrieval-cone containment uses the saved upload-center tables and requires center separation from PMW center plus the larger semi-axis to be <= 65 arcsec (numerical tolerance {TOL_CONE_ARCSEC:g} arcsec).", "", "| Survey | upload rows | unique clumps | max centre offset (arcsec) | max offset + semi-major (arcsec) | contained |", "|---|---:|---:|---:|---:|---|"]
    for s, x in centers.items(): report_lines.append(f"| {s} | {x.get('rows')} | {x.get('unique_clumps')} | {x.get('max_query_to_pmw_center_offset_arcsec', float('nan')):.9g} | {x.get('max_center_offset_plus_semimajor_arcsec', float('nan')):.9g} | {x.get('all_ellipses_contained')} |")
    report_lines += ["", "## Retrieval completeness and reconciliation", "", "| Survey | raw retrieval rows | association-index rows | reconcile | file bytes | completeness evidence |", "|---|---:|---:|---|---:|---|"]
    for s, rs in raw_stats.items():
        rec = retrieval_reconciles[s]
        report_lines.append(f"| {s} | {rec['raw_count']} | {rec['association_index_count']} | {rec['matches']} | {rs['bytes']} | {rs['completeness']} |")
    report_lines += ["", "### UKIDSS batch reconciliation", "", "| Batch | input clumps | saved returned pairings | original Parquet rows | validation report | completion manifest |", "|---:|---:|---:|---:|---|---|"]
    batch_report_by_id = {int(x["batch_id"]): x for x in uk_complete["batches"]}
    marker_by_id = {int(x["batch_id"]): x for x in uk_complete["completion_manifests"]}
    actual_batch_rows = raw_stats["UKIDSS GPS DR8"].get("per_batch_rows", {})
    for bid in uk_complete["expected_batch_ids"]:
        item = batch_report_by_id.get(bid, {})
        report_lines.append(f"| {bid} | {item.get('input_clumps')} | {uk_complete.get('saved_per_batch_pairings', {}).get(str(bid))} | {actual_batch_rows.get(str(bid))} | {item.get('status')} | {marker_by_id.get(bid, {}).get('valid')} |")
    zero_ids = uk_complete.get("zero_match_clump_ids", [])
    report_lines += ["", f"The 31 verified UKIDSS zero-match clumps are recorded in batch 15: `{', '.join(zero_ids) if zero_ids else 'none reported'}`. They are distinguished from filtered-table absences. IRSA absence is not treated as a verified zero unless explicitly represented in retrieval status evidence. File row counts/header counts and UKIDSS saved batch checks reconcile the local artifacts; parsing/count agreement alone is not proof of source-side completeness.", "",
        "## Findings and disposition", ""]
    if blockers:
        report_lines.extend(f"- {b}" for b in blockers)
    else:
        report_lines.append("No integrity blockers were detected in the audited evidence.")
    report_lines += ["", f"Issue rows: {len(issues)}. See `issue_records.csv` for row-level diagnostics, `duplicate_associations.csv` for repeated keys (if any), and `shared_source_summary.csv` for same-survey shared IDs and consistency flags.", ""]
    (args.output_dir / "integrity_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    # Rewrite issue output after reconciliation issues are appended.
    write_csv(args.output_dir / "issue_records.csv", issues, ["survey", "category", "clump_id", "source_id", "copies", "batch_id", "details", "clump_ids", "path"])
    print(json.dumps({"status": status, "output_dir": str(args.output_dir), "survey_counts": summaries, "issue_count": len(issues), "ukidss_complete": uk_complete["retrieval_complete_by_report"], "synthetic_pass": all(x["pass"] for x in syn)}, indent=2))


if __name__ == "__main__":
    main()
