#!/usr/bin/env python3
"""Provisional GLIMPSE/AllWISE/UKIDSS positional cross-match diagnostics.

This reconstructs the positional stage described by Maruccia et al. (2025),
without claiming undocumented implementation equivalence. Inputs and all output
files configured in YAML are resolved relative to its data_root; absolute paths
are honored. Relative --config and --output overrides are resolved from this script.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parent


def path_for(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def data_path_for(cfg: dict[str, Any], value: str) -> Path:
    """Resolve configured inputs and outputs under the relocatable data root."""
    p = Path(value)
    if p.is_absolute():
        return p
    return path_for(cfg.get("data_root", ".")) / p


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported table format {path}; use Parquet or CSV")


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    # Validate Parquet metadata and a small projected row sample without reloading
    # multi-million-row tables into memory.
    import pyarrow.parquet as pq
    check = pq.ParquetFile(path)
    if check.metadata.num_rows != len(df) or check.schema.names != list(df.columns):
        raise RuntimeError(f"Readback mismatch for {path}")
    if check.metadata.num_rows:
        next(check.iter_batches(batch_size=8, columns=check.schema.names[:min(2, len(check.schema.names))]))


def write_multiwavelength_sources(rows: list[dict], lookup: dict[str, pd.DataFrame],
                                  cfg: dict, path: Path, chunk_size: int = 5000) -> None:
    """Expand groups into survey-prefixed measurements with bounded memory."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    fields = [pa.field("provisional_group_id", pa.string()),
              pa.field("survey_count", pa.int64()), pa.field("member_count", pa.int64()),
              pa.field("members_json", pa.string()), pa.field("group_status", pa.string())]
    source_columns: dict[str, list[str]] = {}
    for survey, frame in lookup.items():
        slug = cfg["surveys"][survey]["slug"]
        columns = [c for c in frame.columns if c != "_sid_key"]
        source_columns[survey] = columns
        sample = frame[columns].head(4096)
        inferred = pa.Schema.from_pandas(sample, preserve_index=False)
        inferred_by_name = {f.name: f.type for f in inferred}
        for col in columns:
            typ = inferred_by_name[col]
            if pa.types.is_null(typ):
                nonnull = frame[col].dropna()
                if len(nonnull):
                    typ = pa.array(nonnull.iloc[:1], from_pandas=True).type
            fields.append(pa.field(f"{slug}__{col}", typ))
    schema = pa.schema(fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = pq.ParquetWriter(path, schema, compression="zstd")
    try:
        for start in range(0, len(rows), chunk_size):
            batch = rows[start:start + chunk_size]
            columns = {k: [rec.get(k) for rec in batch] for k in
                       ("provisional_group_id", "survey_count", "member_count", "members_json", "group_status")}
            for survey, frame in lookup.items():
                ids = [None] * len(batch)
                for i, rec in enumerate(batch):
                    for member in json.loads(rec["members_json"]):
                        if member["survey"] == survey:
                            ids[i] = member["source_id"]
                            break
                # Compute one indexer for the batch, then gather columns directly.
                # This avoids both row-wise mixed-dtype Series and DataFrame-wide
                # reindexing over millions of source detections.
                indexer = frame.index.get_indexer(ids)
                slug = cfg["surveys"][survey]["slug"]
                for col in source_columns[survey]:
                    columns[f"{slug}__{col}"] = frame[col].array.take(indexer, allow_fill=True)
            out = pd.DataFrame(columns).reindex(columns=schema.names)
            table = pa.Table.from_pandas(out, schema=schema, preserve_index=False, safe=False)
            writer.write_table(table)
        if not rows:
            writer.write_table(pa.Table.from_pylist([], schema=schema))
    finally:
        writer.close()
    check = pq.ParquetFile(path)
    if check.metadata.num_rows != len(rows) or check.schema.names != schema.names:
        raise RuntimeError(f"Readback mismatch for {path}")
    if check.metadata.num_rows:
        next(check.iter_batches(batch_size=8, columns=check.schema.names[:min(2, len(check.schema.names))]))


def valid_coords(df: pd.DataFrame, ra: str, dec: str) -> np.ndarray:
    r = pd.to_numeric(df[ra], errors="coerce").to_numpy(float)
    d = pd.to_numeric(df[dec], errors="coerce").to_numpy(float)
    return np.isfinite(r) & np.isfinite(d) & (r >= 0) & (r < 360) & (d >= -90) & (d <= 90)


def consolidate(df: pd.DataFrame, survey: str, spec: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sid, cid = spec["id"], spec["clump"]
    if sid not in df or cid not in df:
        raise KeyError(f"{survey}: missing {sid!r} or {cid!r}; columns={list(df.columns)}")
    df = df.loc[df[sid].notna()].copy()
    # Preserve every retained source-clump row; this is not collapsed into memberships.
    assoc_cols = [c for c in [sid, cid, "ellipse_q", "separation_arcsec", "batch_id", "upload_ID"] if c in df]
    assoc = df[assoc_cols].copy()
    # stable first occurrence; source IDs remain exact native strings/integers.
    dup_counts = df.groupby(sid, sort=False, dropna=False).size()
    unique = df.drop_duplicates(sid, keep="first").copy().reset_index(drop=True)
    unique["_association_count"] = unique[sid].map(dup_counts).astype("int32")
    unique["_source_metadata_conflict"] = False
    for col in [spec["ra"], spec["dec"]]:
        spread = df.groupby(sid, sort=False)[col].nunique(dropna=False)
        unique["_source_metadata_conflict"] |= unique[sid].map(spread).fillna(0).gt(1).to_numpy()
    return unique, assoc


def unit_vectors(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    return np.column_stack((np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)))


def coverage_mask(ra: np.ndarray, dec: np.ndarray, parent_ra: np.ndarray, parent_dec: np.ndarray,
                 retrieval_radius_arcsec: float) -> np.ndarray:
    """Membership in the union of saved retrieval cones, using a unit-vector index."""
    tree = cKDTree(unit_vectors(parent_ra, parent_dec))
    # chord distance is exact for a spherical cap; small radius is stable here.
    theta = np.deg2rad(retrieval_radius_arcsec / 3600)
    chord = 2 * np.sin(theta / 2)
    vec = unit_vectors(ra, dec)
    return np.asarray(tree.query_ball_point(vec, chord, return_length=True, workers=-1)) > 0


def local_neighbor_counts(df: pd.DataFrame, spec: dict, radius_arcsec: float) -> np.ndarray:
    """Same-catalogue neighbor count, excluding self; a density proxy only."""
    if not len(df): return np.zeros(0, dtype=np.int32)
    vec = unit_vectors(df[spec["ra"]].to_numpy(float), df[spec["dec"]].to_numpy(float))
    tree = cKDTree(vec)
    chord = 2 * np.sin(np.deg2rad(radius_arcsec / 3600) / 2)
    return np.maximum(np.asarray(tree.query_ball_point(vec, chord, return_length=True, workers=-1)) - 1, 0).astype(np.int32)


def crowding_bins(counts: np.ndarray) -> np.ndarray:
    return np.where(counts == 0, "0", np.where(counts == 1, "1", "2+"))


def stream_raw_batches(survey: str, cfg: dict, primary: pd.DataFrame):
    """Yield projected source columns from original 65-arcsec IPAC/Parquet files."""
    spec = cfg["surveys"][survey]
    source = data_path_for(cfg, spec["original_65_path"])
    association_only = {"clump_id", "clump_id_01", "cntr_01", "batch_id", "upload_ID",
                        "upload_RA", "upload_Dec", "distance", "dist_x", "pang_x",
                        "ra_01", "dec_01", "separation_arcsec", "ellipse_q", "inside_ellipse"}
    requested = set(spec.get("boundary_columns", [])) | {spec["id"], spec["ra"], spec["dec"]}
    if source.suffix.lower() in {".parquet", ".pq"}:
        import pyarrow.parquet as pq
        names = pq.ParquetFile(source).schema.names
        columns = [x for x in names if x in requested and x not in association_only]
        for batch in pq.ParquetFile(source).iter_batches(batch_size=50_000, columns=columns):
            yield batch.to_pandas()
        return
    # Reuse the already validated IPAC column-span parser from the ellipse filter.
    filter_script = data_path_for(cfg, cfg["parent_geometry_path"]).parent / "ellipse_footprint_filter" / "filter_catalogs_by_ellipse.py"
    module_name = "ellipse_filter_catalog_module"
    module = sys.modules.get(module_name)
    if module is None:
        module_spec = importlib.util.spec_from_file_location(module_name, filter_script)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
    names, colspecs, types, first = module.ipac_layout(source)
    columns = [x for x in names if x in requested and x not in association_only]
    dtype = {}
    for name in columns:
        kind = types[name]
        if kind in {"char", "varchar", "string"}: dtype[name] = "string"
        elif kind in {"int", "long", "short", "byte"}: dtype[name] = "Int64"
        elif kind in {"double", "float", "real"}: dtype[name] = "float64"
    yield from pd.read_fwf(source, colspecs=colspecs, names=names, skiprows=first,
                           usecols=columns, dtype=dtype, chunksize=50_000,
                           na_values=["null", "NULL"], keep_default_na=True)


def extract_boundary_pools(cfg: dict, surveys: dict[str, pd.DataFrame], output: Path) -> dict[str, pd.DataFrame]:
    """Stream raw retrievals and retain candidate-only detections near any other primary survey source."""
    targets = {}
    for name, frame in surveys.items():
        spec = cfg["surveys"][name]
        valid = valid_coords(frame, spec["ra"], spec["dec"])
        targets[name] = pd.DataFrame({"target_key": [f"{name}\x1f{x}" for x in frame.loc[valid, spec["id"]].astype(str)],
            "ra": frame.loc[valid, spec["ra"]].to_numpy(float), "dec": frame.loc[valid, spec["dec"]].to_numpy(float),
            "target_survey": name})
    chord = 2*np.sin(np.deg2rad(max(cfg["thresholds_arcsec"])/3600)/2)
    aux_dir = output / "boundary_candidate_detections"
    aux_dir.mkdir(parents=True, exist_ok=True)
    pools = {}
    for name, primary in surveys.items():
        spec = cfg["surveys"][name]
        target_all = pd.concat([v for target_name, v in targets.items() if target_name != name], ignore_index=True)
        target_tree = cKDTree(unit_vectors(target_all.ra.to_numpy(float), target_all.dec.to_numpy(float)))
        if not spec.get("original_65_path") or not data_path_for(cfg, spec["original_65_path"]).exists():
            pools[name] = primary.iloc[0:0].copy()
            pools[name]["candidate_only_outside_ellipse"] = pd.Series(dtype=bool)
            continue
        primary_ids = set(primary[spec["id"]].astype(str))
        selected = []
        for raw in stream_raw_batches(name, cfg, primary):
            if spec["id"] not in raw or spec["ra"] not in raw or spec["dec"] not in raw:
                continue
            valid = valid_coords(raw, spec["ra"], spec["dec"])
            if not valid.any(): continue
            indices = np.flatnonzero(valid)
            vectors = unit_vectors(raw.iloc[indices][spec["ra"]].to_numpy(float), raw.iloc[indices][spec["dec"]].to_numpy(float))
            near = target_tree.query_ball_point(vectors, chord, workers=-1, return_sorted=False)
            candidate_idx = indices[np.fromiter((len(v) > 0 for v in near), dtype=bool, count=len(near))]
            if not len(candidate_idx): continue
            part = raw.iloc[candidate_idx].copy()
            part = part.loc[~part[spec["id"]].astype(str).isin(primary_ids)]
            if part.empty: continue
            part["candidate_only_outside_ellipse"] = True
            selected.append(part)
        if selected:
            pool = pd.concat(selected, ignore_index=True, sort=False).drop_duplicates(spec["id"], keep="first")
        else:
            pool = primary.iloc[0:0].copy()
            pool["candidate_only_outside_ellipse"] = pd.Series(dtype=bool)
        pools[name] = pool.reset_index(drop=True)
        write_parquet(pools[name], aux_dir / f"{spec['slug']}_candidate_only_from_65arcsec.parquet")
        print(f"{name}: candidate-only detections near other-survey primary sources={len(pool):,}")
    return pools


def boundary_pair_candidates(left: pd.DataFrame, right: pd.DataFrame, left_aux: pd.DataFrame, right_aux: pd.DataFrame,
                             ls: dict, rs: dict, max_radius: float) -> pd.DataFrame:
    """Auxiliary edges from raw 65-arcsec detections to primary ellipse detections."""
    outputs = []
    if len(right_aux):
        x = search_candidates(left, right_aux, ls, rs, max_radius)
        if len(x):
            x["left_candidate_only_outside_ellipse"] = False
            x["right_candidate_only_outside_ellipse"] = True
            outputs.append(x)
    if len(left_aux):
        x = search_candidates(left_aux, right, ls, rs, max_radius)
        if len(x):
            x = x.rename(columns={"left_row": "_aux_left_row"})
            x["left_row"] = -1
            x["left_candidate_only_outside_ellipse"] = True
            x["right_candidate_only_outside_ellipse"] = False
            outputs.append(x)
    if not outputs:
        return pd.DataFrame(columns=["left_source_id", "right_source_id", "separation_arcsec",
                                     "left_candidate_only_outside_ellipse", "right_candidate_only_outside_ellipse"])
    out = pd.concat(outputs, ignore_index=True, sort=False)
    return out.drop_duplicates(["left_source_id", "right_source_id"], keep="first").reset_index(drop=True)


def search_candidates(left: pd.DataFrame, right: pd.DataFrame, ls: dict, rs: dict,
                      radius_arcsec: float) -> pd.DataFrame:
    """All spherical candidates within radius, with directional degrees and ranks."""
    lra, ldec = left[ls["ra"]].to_numpy(float), left[ls["dec"]].to_numpy(float)
    rra, rdec = right[rs["ra"]].to_numpy(float), right[rs["dec"]].to_numpy(float)
    lk, rk = valid_coords(left, ls["ra"], ls["dec"]), valid_coords(right, rs["ra"], rs["dec"])
    li, ri = np.flatnonzero(lk), np.flatnonzero(rk)
    lc = SkyCoord(lra[li] * u.deg, ldec[li] * u.deg, frame="icrs")
    rc = SkyCoord(rra[ri] * u.deg, rdec[ri] * u.deg, frame="icrs")
    ilocal, jlocal, sep, _ = SkyCoord.search_around_sky(lc, rc, radius_arcsec * u.arcsec)
    # Astropy method returns indices into self then catalog; enforce deterministic sort.
    # Astropy's instance wrapper reports the catalog indices first (coords2),
    # then self indices. Verify with asymmetric 1xN tests before relying on order.
    li_idx, ri_idx = li[np.asarray(jlocal)], ri[np.asarray(ilocal)]
    sep_as = np.asarray(sep.to_value(u.arcsec), dtype=float)
    out = pd.DataFrame({"left_row": li_idx, "right_row": ri_idx, "separation_arcsec": sep_as})
    if out.empty:
        return pd.DataFrame({
            "left_row": pd.Series(dtype="int64"), "right_row": pd.Series(dtype="int64"),
            "separation_arcsec": pd.Series(dtype="float64"), "left_source_id": pd.Series(dtype="object"),
            "right_source_id": pd.Series(dtype="object"), "left_candidate_count": pd.Series(dtype="int32"),
            "right_candidate_count": pd.Series(dtype="int32"), "left_rank": pd.Series(dtype="int32"),
            "right_rank": pd.Series(dtype="int32"), "mutual_nearest": pd.Series(dtype="bool"),
            "left_second_nearest_arcsec": pd.Series(dtype="float64"),
            "right_second_nearest_arcsec": pd.Series(dtype="float64"),
            "left_no_second_neighbor_within_search": pd.Series(dtype="bool"),
            "right_no_second_neighbor_within_search": pd.Series(dtype="bool")})
    out["left_source_id"] = left.iloc[out.left_row.to_numpy()][ls["id"]].to_numpy()
    out["right_source_id"] = right.iloc[out.right_row.to_numpy()][rs["id"]].to_numpy()
    out["left_candidate_count"] = out.groupby("left_row").right_row.transform("size").astype("int32")
    out["right_candidate_count"] = out.groupby("right_row").left_row.transform("size").astype("int32")
    out = out.sort_values(["left_row", "separation_arcsec", "right_row"], kind="stable").reset_index(drop=True)
    out["left_rank"] = out.groupby("left_row").cumcount().add(1).astype("int32")
    out = out.sort_values(["right_row", "separation_arcsec", "left_row"], kind="stable")
    out["right_rank"] = out.groupby("right_row").cumcount().add(1).astype("int32")
    out["mutual_nearest"] = (out.left_rank.eq(1) & out.right_rank.eq(1))
    left_second = out.groupby("left_row").separation_arcsec.apply(lambda s: s.nsmallest(2).iloc[1] if len(s) > 1 else np.nan)
    right_second = out.groupby("right_row").separation_arcsec.apply(lambda s: s.nsmallest(2).iloc[1] if len(s) > 1 else np.nan)
    out["left_second_nearest_arcsec"] = out.left_row.map(left_second)
    out["right_second_nearest_arcsec"] = out.right_row.map(right_second)
    out["left_no_second_neighbor_within_search"] = out.left_candidate_count.eq(1)
    out["right_no_second_neighbor_within_search"] = out.right_candidate_count.eq(1)
    return out.sort_values(["left_row", "separation_arcsec", "right_row"], kind="stable").reset_index(drop=True)


def refresh_candidate_relationships(edges: pd.DataFrame) -> pd.DataFrame:
    """Recompute directional counts/ranks over the union of primary and auxiliary edges."""
    out = edges.copy()
    if out.empty:
        return out
    out["_left_key"] = out.left_source_id.astype(str)
    out["_right_key"] = out.right_source_id.astype(str)
    out = out.sort_values(["_left_key", "separation_arcsec", "_right_key"], kind="stable").reset_index(drop=True)
    out["left_candidate_count"] = out.groupby("_left_key")._right_key.transform("size").astype("int32")
    out["left_rank"] = out.groupby("_left_key").cumcount().add(1).astype("int32")
    left_second = out.groupby("_left_key").separation_arcsec.apply(lambda s: s.iloc[1] if len(s) > 1 else np.nan)
    out["left_second_nearest_arcsec"] = out._left_key.map(left_second)
    out = out.sort_values(["_right_key", "separation_arcsec", "_left_key"], kind="stable").reset_index(drop=True)
    out["right_candidate_count"] = out.groupby("_right_key")._left_key.transform("size").astype("int32")
    out["right_rank"] = out.groupby("_right_key").cumcount().add(1).astype("int32")
    right_second = out.groupby("_right_key").separation_arcsec.apply(lambda s: s.iloc[1] if len(s) > 1 else np.nan)
    out["right_second_nearest_arcsec"] = out._right_key.map(right_second)
    out["mutual_nearest"] = out.left_rank.eq(1) & out.right_rank.eq(1)
    out["left_no_second_neighbor_within_search"] = out.left_candidate_count.eq(1)
    out["right_no_second_neighbor_within_search"] = out.right_candidate_count.eq(1)
    return out.drop(columns=["_left_key", "_right_key"])


def uncertainty_metrics(candidates: pd.DataFrame, left: pd.DataFrame, right: pd.DataFrame,
                        ls: dict, rs: dict) -> pd.DataFrame:
    c = candidates.copy()
    # GLIMPSE dra/ddec are documented equatorial RA/Dec errors (arcsec); AllWISE
    # sigra/sigdec and sigradec provide an error ellipse/correlation. Combining these
    # assumes independent catalogs and diagonal GLIMPSE errors. UKIDSS has no source
    # astrometric sigma in this retrieval product, so its combined chi-square is omitted.
    def covariance(df: pd.DataFrame, spec: dict, rows: np.ndarray):
        cov = spec.get("uncertainty")
        if not cov: return None
        xcol, ycol = cov.get("east_sigma"), cov.get("north_sigma")
        if not xcol or not ycol or xcol not in df or ycol not in df: return None
        sub = df.iloc[rows]
        cosdec = np.cos(np.deg2rad(pd.to_numeric(sub[spec["dec"]], errors="coerce").to_numpy(float)))
        sx = pd.to_numeric(sub[xcol], errors="coerce").to_numpy(float) * cosdec
        sy = pd.to_numeric(sub[ycol], errors="coerce").to_numpy(float)
        cx, cy = sx*sx, sy*sy
        rho_col = cov.get("correlation")
        if rho_col and rho_col in df:
            rho = pd.to_numeric(sub[rho_col], errors="coerce").to_numpy(float)
            cxy = (rho * np.abs(rho) * cosdec if cov.get("covariance_rule") == "sigradec_signed_square"
                   else rho*sx*sy)
        else: cxy = np.zeros(len(rows))
        return cx, cy, cxy
    lrows, rrows = c.left_row.to_numpy(int), c.right_row.to_numpy(int)
    lc, rc = covariance(left, ls, lrows), covariance(right, rs, rrows)
    if lc is not None and rc is not None:
        covx, covy, covxy = lc[0]+rc[0], lc[1]+rc[1], lc[2]+rc[2]
        # Tangent-plane east/north residuals; position angle positive north through east.
        l, r = left.iloc[lrows], right.iloc[rrows]
        lra, ld = l[ls["ra"]].to_numpy(float), l[ls["dec"]].to_numpy(float)
        rra, rd = r[rs["ra"]].to_numpy(float), r[rs["dec"]].to_numpy(float)
        dra = ((rra - lra + 180) % 360 - 180) * np.cos(np.deg2rad((rd + ld) / 2)) * 3600
        ddec = (rd - ld) * 3600
        c["offset_east_arcsec"] = dra
        c["offset_north_arcsec"] = ddec
        det = covx * covy - covxy * covxy
        ok = (covx > 0) & (covy > 0) & (det > 0) & np.isfinite(det)
        chi2 = np.full(len(c), np.nan)
        chi2[ok] = (covy[ok] * dra[ok] ** 2 + covx[ok] * ddec[ok] ** 2 -
                    2 * covxy[ok] * dra[ok] * ddec[ok]) / det[ok]
        c["offset_chi2_2d"] = chi2
        c["offset_chi2_model_available"] = ok
    else:
        c["offset_chi2_2d"] = np.nan
        c["offset_chi2_model_available"] = False
        c["offset_chi2_model_limitation"] = "combined covariance unavailable for at least one survey"
        lra, ld = left.iloc[lrows][ls["ra"]].to_numpy(float), left.iloc[lrows][ls["dec"]].to_numpy(float)
        rra, rd = right.iloc[rrows][rs["ra"]].to_numpy(float), right.iloc[rrows][rs["dec"]].to_numpy(float)
        c["offset_east_arcsec"] = ((rra-lra+180)%360-180)*np.cos(np.deg2rad((rd+ld)/2))*3600
        c["offset_north_arcsec"] = (rd-ld)*3600
    return c


def shift_catalog(df: pd.DataFrame, spec: dict, shift: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    # Tangent-plane shift preserves internal density scales while breaking genuine
    # pairings at radii <= 5 arcsec. Use balanced east/west/north/south controls.
    ra, dec = df[spec["ra"]].to_numpy(float), df[spec["dec"]].to_numpy(float)
    east, north = shift
    shifted_ra = (ra + east / (3600 * np.maximum(np.cos(np.deg2rad(dec)), 1e-5))) % 360
    shifted_dec = np.clip(dec + north / 3600, -90, 90)
    return shifted_ra, shifted_dec


def resume_finalize(outdir: Path, cfg: dict, surveys: dict[str, pd.DataFrame],
                    associations: pd.DataFrame, skip_pa: bool) -> None:
    """Finish products from already-written full diagnostics after a serialization failure."""
    import pyarrow.parquet as pq

    diag_path = outdir / "threshold_diagnostics.csv"
    chance_path = outdir / "chance_match_diagnostics.csv"
    crowd_path = outdir / "crowding_diagnostics.csv"
    if not all(p.exists() for p in (diag_path, chance_path, crowd_path)):
        raise FileNotFoundError("Resume requires saved threshold, chance, and crowding diagnostics")
    diag, chance = pd.read_csv(diag_path), pd.read_csv(chance_path)
    parent = pd.read_csv(data_path_for(cfg, cfg["parent_geometry_path"]), low_memory=False)
    pra, pdec = parent[cfg["parent_ra"]].to_numpy(float), parent[cfg["parent_dec"]].to_numpy(float)
    proposed = cfg["proposed_pair_policy"]
    graph: dict[tuple[str, str], set[tuple[str, str]]] = {}
    accepted_links: set[frozenset[tuple[str, str]]] = set()
    accepted_rows, ambiguous_rows = [], []
    boundary_stats = {}

    for left_name, right_name in [tuple(pair) for pair in cfg["pairs"]]:
        ls, rs = cfg["surveys"][left_name], cfg["surveys"][right_name]
        slug_left, slug_right = ls["slug"], rs["slug"]
        pair_key = f"{left_name}__{right_name}"
        candidate_path = outdir / "pairwise_match_candidates" / f"{slug_left}__{slug_right}.parquet"
        boundary_path = outdir / "pairwise_match_candidates" / f"{slug_left}__{slug_right}_65arcsec_neighbors.parquet"
        if not candidate_path.exists() or not boundary_path.exists():
            raise FileNotFoundError(f"Resume requires saved pairwise candidate files for {pair_key}")
        cand = pd.read_parquet(candidate_path)
        boundary = pd.read_parquet(boundary_path)
        boundary_stats[pair_key] = (
            int(boundary.loc[boundary.left_candidate_only_outside_ellipse.fillna(False), "left_source_id"].astype(str).nunique() +
                boundary.loc[boundary.right_candidate_only_outside_ellipse.fillna(False), "right_source_id"].astype(str).nunique()),
            len(boundary))
        if len(cand) and "pair" not in cand:
            cand["pair"] = pair_key
        radius = float(proposed[pair_key]["radius_arcsec"])
        sub = cand[cand.separation_arcsec.le(radius)].copy()
        degree_left = sub.groupby(sub.left_source_id.astype(str)).size().to_dict()
        degree_right = sub.groupby(sub.right_source_id.astype(str)).size().to_dict()
        for row in sub.to_dict("records"):
            left_id, right_id = str(row["left_source_id"]), str(row["right_source_id"])
            clean = {k: v for k, v in row.items() if k not in {"left_row", "right_row"}}
            clean["left_source_id"], clean["right_source_id"] = left_id, right_id
            left_aux = bool(row.get("left_candidate_only_outside_ellipse", False))
            right_aux = bool(row.get("right_candidate_only_outside_ellipse", False))
            accepted = bool(row.get("mutual_nearest", False) and degree_left.get(left_id, 0) == 1 and
                            degree_right.get(right_id, 0) == 1 and not row.get("possible_blend", False) and
                            not left_aux and not right_aux)
            clean["provisional_status"] = "provisionally_accepted" if accepted else "ambiguous_or_possible_blend"
            (accepted_rows if accepted else ambiguous_rows).append(clean)
            if accepted:
                a, b = (left_name, left_id), (right_name, right_id)
                graph.setdefault(a, set()).add(b)
                graph.setdefault(b, set()).add(a)
                accepted_links.add(frozenset((a, b)))
        if len(boundary):
            for row in boundary[boundary.separation_arcsec.gt(radius)].to_dict("records"):
                row["left_source_id"] = str(row["left_source_id"])
                row["right_source_id"] = str(row["right_source_id"])
                row["pair"] = pair_key
                row["provisional_status"] = "candidate_only_outside_ellipse_neighbor"
                row["identity_status"] = "unresolved_candidate"
                ambiguous_rows.append(row)

    write_parquet(pd.DataFrame(accepted_rows), outdir / "provisionally_accepted_associations.parquet")
    write_parquet(pd.DataFrame(ambiguous_rows), outdir / "ambiguous_and_blended_candidates.parquet")

    seen, components = set(), []
    for node in graph:
        if node in seen:
            continue
        stack, comp = [node], set()
        while stack:
            cur = stack.pop()
            if cur in comp:
                continue
            comp.add(cur); seen.add(cur); stack.extend(graph.get(cur, set()) - comp)
        components.append(comp)
    mw_rows, conflict_rows = [], []
    for i, comp in enumerate(components, 1):
        counts = Counter(s for s, _ in comp)
        ids = {survey: sid for survey, sid in comp}
        missing_pair = (len(counts) == 3 and any(
            frozenset(((a, ids[a]), (b, ids[b]))) not in accepted_links
            for a, b in itertools.combinations(sorted(counts), 2)))
        rec = {"provisional_group_id": f"MW{i:08d}", "survey_count": len(counts), "member_count": len(comp),
               "members_json": json.dumps([{"survey": s, "source_id": sid} for s, sid in sorted(comp)], ensure_ascii=False)}
        has_duplicate_survey = any(count > 1 for count in counts.values())
        if has_duplicate_survey or missing_pair:
            rec["group_status"] = "unresolved_conflict" if has_duplicate_survey else "missing_pairwise_support"
            conflict_rows.append(rec)
        else:
            rec["group_status"] = "provisional_unambiguous"
            mw_rows.append(rec)
    lookup = {}
    for name, df in surveys.items():
        indexed = df.copy()
        indexed["_sid_key"] = indexed[cfg["surveys"][name]["id"]].astype(str)
        lookup[name] = indexed.set_index("_sid_key", drop=False)
    write_multiwavelength_sources(mw_rows, lookup, cfg,
                                  outdir / "provisional_multiwavelength_sources.parquet")
    conflict_columns = ["provisional_group_id", "survey_count", "member_count", "members_json", "group_status"]
    write_parquet(pd.DataFrame(conflict_rows, columns=conflict_columns), outdir / "unresolved_three_survey_groups.parquet")

    matched = {node for comp in components for node in comp}
    ambiguous_ids = set()
    for row in ambiguous_rows:
        pair_names = row.get("pair", "").split("__")
        if len(pair_names) == 2:
            ambiguous_ids.update(((pair_names[0], str(row["left_source_id"])),
                                  (pair_names[1], str(row["right_source_id"]))))
    thresholds = [float(x) for x in cfg["thresholds_arcsec"]]
    coverage_limited, unmatched = [], []
    for name, df in surveys.items():
        spec = cfg["surveys"][name]
        coverage = coverage_mask(df[spec["ra"]].to_numpy(float), df[spec["dec"]].to_numpy(float), pra, pdec,
                                 cfg["retrieval_radius_arcsec"] - max(thresholds))
        for ix, source_id in enumerate(df[spec["id"]]):
            key = (name, str(source_id))
            if not coverage[ix]:
                coverage_limited.append({"survey": name, "source_id": str(source_id),
                                         "status": "search_neighborhood_not_fully_covered"})
            elif key not in matched:
                status = "ambiguous_candidate_only" if key in ambiguous_ids else "no_accepted_counterpart_in_covered_downloaded_search"
                unmatched.append({"survey": name, "source_id": str(source_id), "status": status})
    status_columns = ["survey", "source_id", "status"]
    write_parquet(pd.DataFrame(unmatched, columns=status_columns), outdir / "unmatched_detections.parquet")
    write_parquet(pd.DataFrame(coverage_limited, columns=status_columns), outdir / "coverage_limited_cases.parquet")

    if not skip_pa:
        pa_sensitivity(cfg, data_path_for(cfg, cfg["parent_geometry_path"])).to_csv(outdir / "pa_membership_sensitivity.csv", index=False)
    report(outdir, cfg, diag, chance, surveys, associations, parent, skip_pa, boundary_stats)
    for path in [outdir / "provisionally_accepted_associations.parquet",
                 outdir / "ambiguous_and_blended_candidates.parquet",
                 outdir / "provisional_multiwavelength_sources.parquet",
                 outdir / "unresolved_three_survey_groups.parquet",
                 outdir / "unmatched_detections.parquet", outdir / "coverage_limited_cases.parquet"]:
        check = pq.ParquetFile(path)
        if check.metadata.num_rows:
            next(check.iter_batches(batch_size=8, columns=check.schema.names[:min(2, len(check.schema.names))]))
    print(f"Resumed finalization complete; outputs read back from {outdir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="matching_config.yaml")
    ap.add_argument("--output", default=None, help="override configured output directory")
    ap.add_argument("--skip-pa", action="store_true", help="skip the expensive original-65-arcsec PA sensitivity pass")
    ap.add_argument("--resume-finalize", action="store_true",
                    help="reuse saved pairwise candidates and diagnostics; skip raw 65-arcsec scans")
    ap.add_argument("--recompute-from-checkpoint", action="store_true",
                    help="reuse saved raw-65 candidate pools but recompute pairwise/control diagnostics")
    args = ap.parse_args()
    cfg = yaml.safe_load(path_for(args.config).read_text())
    outdir = path_for(args.output) if args.output else data_path_for(cfg, cfg["output_dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    dirs = {k: outdir / k for k in ["unique_survey_detections", "pairwise_match_candidates"]}
    for d in dirs.values(): d.mkdir(parents=True, exist_ok=True)

    surveys, assoc_frames = {}, []
    for name, spec in cfg["surveys"].items():
        source = read_table(data_path_for(cfg, spec["filtered_path"]))
        unique, assoc = consolidate(source, name, spec)
        surveys[name], assoc_frames = unique, assoc_frames + [assoc.assign(survey=name)]
        write_parquet(unique, dirs["unique_survey_detections"] / f"{spec['slug']}.parquet")
        print(f"{name}: filtered associations={len(source):,}; unique={len(unique):,}; expected={spec.get('expected_unique'):,}")
    associations = pd.concat(assoc_frames, ignore_index=True, sort=False)
    write_parquet(associations, outdir / "source_clump_associations.parquet")
    if args.resume_finalize:
        resume_finalize(outdir, cfg, surveys, associations, args.skip_pa)
        return
    if args.recompute_from_checkpoint:
        aux_pools = {}
        for name, spec in cfg["surveys"].items():
            pool_path = outdir / "boundary_candidate_detections" / f"{spec['slug']}_candidate_only_from_65arcsec.parquet"
            if not pool_path.exists():
                raise FileNotFoundError(f"Checkpoint candidate pool missing: {pool_path}")
            aux_pools[name] = pd.read_parquet(pool_path)
    else:
        aux_pools = extract_boundary_pools(cfg, surveys, outdir)

    parent = pd.read_csv(data_path_for(cfg, cfg["parent_geometry_path"]), low_memory=False)
    pra, pdec = parent[cfg["parent_ra"]].to_numpy(float), parent[cfg["parent_dec"]].to_numpy(float)
    thresholds = [float(x) for x in cfg["thresholds_arcsec"]]
    pairs = [tuple(p) for p in cfg["pairs"]]
    threshold_rows, chance_rows, crowding_rows = [], [], []
    boundary_stats = {}
    proposed = cfg["proposed_pair_policy"]
    graph, accepted_rows, ambiguous_rows = {}, [], []
    accepted_links = set()
    for left_name, right_name in pairs:
        ls, rs = cfg["surveys"][left_name], cfg["surveys"][right_name]
        left, right = surveys[left_name], surveys[right_name]
        primary_cand = search_candidates(left, right, ls, rs, max(thresholds))
        primary_cand = uncertainty_metrics(primary_cand, left, right, ls, rs)
        wise_side = "left" if left_name == "AllWISE" else ("right" if right_name == "AllWISE" else None)
        blend_radius = float(cfg.get("blend_neighbor_radius_arcsec", 5.0))
        if wise_side and len(primary_cand):
            wise_id_col = "left_source_id" if wise_side == "left" else "right_source_id"
            other_id_col = "right_source_id" if wise_side == "left" else "left_source_id"
            base_blend = primary_cand[primary_cand.separation_arcsec <= blend_radius]
            base_neighbors = {str(w): set(part[other_id_col].astype(str)) for w, part in base_blend.groupby(wise_id_col, sort=False)}
            primary_cand["possible_blend"] = primary_cand[wise_id_col].astype(str).map(lambda x: len(base_neighbors.get(x, set())) >= 2)
        else:
            primary_cand["possible_blend"] = False
        primary_cand["left_candidate_only_outside_ellipse"] = False
        primary_cand["right_candidate_only_outside_ellipse"] = False
        boundary = boundary_pair_candidates(left, right, aux_pools[left_name], aux_pools[right_name],
                                            ls, rs, max(thresholds))
        pkey = f"{left_name}__{right_name}"
        boundary["pair"] = pkey
        boundary_stats[pkey] = (int(boundary.loc[boundary.left_candidate_only_outside_ellipse.fillna(False), "left_source_id"].astype(str).nunique() +
                                    boundary.loc[boundary.right_candidate_only_outside_ellipse.fillna(False), "right_source_id"].astype(str).nunique()), len(boundary))
        write_parquet(boundary, dirs["pairwise_match_candidates"] /
                      f"{cfg['surveys'][left_name]['slug']}__{cfg['surveys'][right_name]['slug']}_65arcsec_neighbors.parquet")
        if len(boundary):
            boundary["offset_chi2_2d"] = np.nan
            boundary["offset_chi2_model_available"] = False
            boundary["offset_east_arcsec"] = np.nan
            boundary["offset_north_arcsec"] = np.nan
            cand = refresh_candidate_relationships(pd.concat([primary_cand, boundary], ignore_index=True, sort=False))
            cand["offset_chi2_model_limitation"] = cand["offset_chi2_model_limitation"].fillna("candidate-only outside-ellipse covariance not evaluated") if "offset_chi2_model_limitation" in cand else "candidate-only outside-ellipse covariance not evaluated"
        else:
            cand = primary_cand
        # WISE-to-higher-resolution competition is a blend warning; it is not a claim
        # about exclusive flux attribution. Survey flags are retained below.
        if wise_side:
            blend_sub = cand[cand.separation_arcsec <= blend_radius]
            wise_id_col = "left_source_id" if wise_side == "left" else "right_source_id"
            other_id_col = "right_source_id" if wise_side == "left" else "left_source_id"
            neighbors = {}
            for wid, part in blend_sub.groupby(wise_id_col, sort=False):
                neighbors[str(wid)] = set(part[other_id_col].astype(str))
            if len(boundary):
                bsub = boundary[boundary.separation_arcsec <= blend_radius]
                for wid, part in bsub.groupby(wise_id_col, sort=False):
                    neighbors.setdefault(str(wid), set()).update(part[other_id_col].astype(str))
            cand["possible_blend"] = cand[wise_id_col].astype(str).map(lambda x: len(neighbors.get(x, set())) >= 2)
            wdf = left if wise_side == "left" else right
            wrow = cand[f"{wise_side}_row"].to_numpy(int)
            for flag in ["ext_flg", "cc_flags", "nb"]:
                if flag in wdf:
                    vals = pd.Series(index=cand.index, dtype="object")
                    valid_wrow = wrow >= 0
                    vals.loc[valid_wrow] = wdf.iloc[wrow[valid_wrow]][flag].to_numpy()
                    cand[f"wise_{flag}"] = vals
        else:
            cand["possible_blend"] = False
        cand["pair"] = f"{left_name}__{right_name}"
        write_parquet(cand, dirs["pairwise_match_candidates"] / f"{cfg['surveys'][left_name]['slug']}__{cfg['surveys'][right_name]['slug']}.parquet")
        # Independent local-crowding proxy: count same-survey neighbors within
        # the configured radius; this is not a beam or positional uncertainty.
        crowd_radius = float(cfg.get("crowding_radius_arcsec", 5.0))
        left_crowd = local_neighbor_counts(left, ls, crowd_radius)
        right_crowd = local_neighbor_counts(right, rs, crowd_radius)
        left_bins = crowding_bins(left_crowd)
        # coverage checks use the same parent-centered retrieval footprint for all catalogs.
        # A search neighborhood must fit wholly inside at least one saved retrieval
        # cone. The 65 arcsec disks therefore shrink by the 5 arcsec search radius.
        covered_radius = cfg["retrieval_radius_arcsec"] - max(thresholds)
        lc = coverage_mask(left[ls["ra"]].to_numpy(float), left[ls["dec"]].to_numpy(float), pra, pdec, covered_radius)
        rc = coverage_mask(right[rs["ra"]].to_numpy(float), right[rs["dec"]].to_numpy(float), pra, pdec, covered_radius)
        left_aux, right_aux = aux_pools[left_name], aux_pools[right_name]
        lac = coverage_mask(left_aux[ls["ra"]].to_numpy(float), left_aux[ls["dec"]].to_numpy(float), pra, pdec, covered_radius) if len(left_aux) else np.zeros(0, bool)
        rac = coverage_mask(right_aux[rs["ra"]].to_numpy(float), right_aux[rs["dec"]].to_numpy(float), pra, pdec, covered_radius) if len(right_aux) else np.zeros(0, bool)
        # Shift the whole available left candidate population. Raw-65 auxiliary
        # detections compete for nearest-neighbor and blend status on both sides;
        # only primary-primary edges count in the chance-association numerator.
        control_runs = []
        real_eligible_runs = []
        for shift in cfg.get("control_shifts_arcsec", [[cfg["control_shift_arcsec"], 0]]):
            shift = tuple(map(float, shift))
            lra, ld = shift_catalog(left, ls, shift)
            lshiftcov = coverage_mask(lra, ld, pra, pdec, covered_radius)
            eligible_l = lc & lshiftcov
            control_left = left.loc[eligible_l].copy().reset_index(drop=True)
            control_left["_primary_row"] = np.flatnonzero(eligible_l)
            control_left[ls["ra"]], control_left[ls["dec"]] = lra[eligible_l], ld[eligible_l]
            control_right = right.loc[rc].copy().reset_index(drop=True)
            la_shift_ra, la_shift_dec = shift_catalog(left_aux, ls, shift)
            la_shiftcov = coverage_mask(la_shift_ra, la_shift_dec, pra, pdec, covered_radius) if len(left_aux) else np.zeros(0, bool)
            eligible_la = lac & la_shiftcov
            control_left_aux = left_aux.loc[eligible_la].copy().reset_index(drop=True)
            if len(control_left_aux):
                control_left_aux[ls["ra"]], control_left_aux[ls["dec"]] = la_shift_ra[eligible_la], la_shift_dec[eligible_la]
            control_right_aux = right_aux.loc[rac].copy().reset_index(drop=True)
            control = search_candidates(control_left, control_right, ls, rs, max(thresholds))
            if len(control):
                control["left_candidate_only_outside_ellipse"] = False
                control["right_candidate_only_outside_ellipse"] = False
            control_boundary = boundary_pair_candidates(control_left, control_right,
                control_left_aux, control_right_aux, ls, rs, max(thresholds))
            if len(control_boundary):
                if len(control):
                    control = refresh_candidate_relationships(pd.concat([control, control_boundary], ignore_index=True, sort=False))
                else:
                    control = refresh_candidate_relationships(control_boundary)
            if len(control):
                primary_left_lookup = dict(zip(control_left[ls["id"]].astype(str), control_left["_primary_row"]))
                control["_primary_left_row"] = control.left_source_id.astype(str).map(primary_left_lookup)
                control["_primary_control_edge"] = ~control.left_candidate_only_outside_ellipse.fillna(False) & ~control.right_candidate_only_outside_ellipse.fillna(False)
            if wise_side:
                blend_sub = control[control.separation_arcsec <= blend_radius]
                wise_id_col = f"{wise_side}_source_id"
                other_id_col = "right_source_id" if wise_side == "left" else "left_source_id"
                competing = {str(w): set(g[other_id_col].astype(str)) for w, g in blend_sub.groupby(wise_id_col, sort=False)}
                control["possible_blend"] = control[wise_id_col].astype(str).map(lambda x: len(competing.get(x, set())) >= 2) if len(control) else pd.Series(dtype=bool)
            else:
                control["possible_blend"] = False
            eligible_frac = (len(control_left) / max(int(lc.sum()), 1)) * (len(control_right) / max(int(rc.sum()), 1))
            control_runs.append((shift, control, len(control_left), len(control_right), eligible_frac, eligible_l.copy()))
            if len(cand):
                left_aux_edge = cand.left_candidate_only_outside_ellipse.fillna(False).to_numpy(bool)
                right_aux_edge = cand.right_candidate_only_outside_ellipse.fillna(False).to_numpy(bool)
                left_ok, right_ok = np.zeros(len(cand), bool), np.zeros(len(cand), bool)
                lp = ~left_aux_edge
                rp = ~right_aux_edge
                left_ok[lp] = eligible_l[cand.loc[lp, "left_row"].to_numpy(int)]
                if left_aux_edge.any():
                    left_ok[left_aux_edge] = eligible_la[cand.loc[left_aux_edge, "_aux_left_row"].to_numpy(int)]
                right_ok[rp] = rc[cand.loc[rp, "right_row"].to_numpy(int)]
                if right_aux_edge.any():
                    right_ok[right_aux_edge] = rac[cand.loc[right_aux_edge, "right_row"].to_numpy(int)]
                real_eligible_runs.append(cand.loc[left_ok & right_ok].copy())
            else:
                real_eligible_runs.append(cand)
        for rad in thresholds:
            sub = cand[cand.separation_arcsec <= rad]
            degrees_l = sub.groupby(sub.left_source_id.astype(str)).size()
            degrees_r = sub.groupby(sub.right_source_id.astype(str)).size()
            ld_map, rd_map = degrees_l.to_dict(), degrees_r.to_dict()
            strict_mask = sub.mutual_nearest & sub.left_source_id.astype(str).map(ld_map).eq(1) & sub.right_source_id.astype(str).map(rd_map).eq(1) & ~sub.possible_blend
            acc = sub[strict_mask]
            primary_edge = ~sub.left_candidate_only_outside_ellipse.fillna(False) & ~sub.right_candidate_only_outside_ellipse.fillna(False)
            run_fractions = []
            real_counts = []
            for run_no, ((shift, control, ncl, ncr, eligible_frac, _eligible_l), real_eligible) in enumerate(zip(control_runs, real_eligible_runs), 1):
                real_sub = real_eligible[real_eligible.separation_arcsec <= rad]
                real_ld = real_sub.groupby(real_sub.left_source_id.astype(str)).size().to_dict()
                real_rd = real_sub.groupby(real_sub.right_source_id.astype(str)).size().to_dict()
                real_primary = ~real_sub.left_candidate_only_outside_ellipse.fillna(False) & ~real_sub.right_candidate_only_outside_ellipse.fillna(False)
                real_strict = real_sub[real_sub.mutual_nearest & real_sub.left_source_id.astype(str).map(real_ld).eq(1) &
                    real_sub.right_source_id.astype(str).map(real_rd).eq(1) & ~real_sub.possible_blend & real_primary]
                real_eligible_n = len(real_strict)
                ctrl_sub = control[control.separation_arcsec <= rad]
                ctrl_ld, ctrl_rd = ctrl_sub.groupby("left_row").size().to_dict(), ctrl_sub.groupby("right_row").size().to_dict()
                ctrl_strict = ctrl_sub[ctrl_sub.mutual_nearest & ctrl_sub.left_source_id.astype(str).map(ctrl_sub.groupby(ctrl_sub.left_source_id.astype(str)).size().to_dict()).eq(1) &
                    ctrl_sub.right_source_id.astype(str).map(ctrl_sub.groupby(ctrl_sub.right_source_id.astype(str)).size().to_dict()).eq(1) &
                    ~ctrl_sub.possible_blend & ctrl_sub.get("_primary_control_edge", pd.Series(False, index=ctrl_sub.index))]
                ctrl_n = len(ctrl_strict)
                estimated = min(1.0, ctrl_n / max(real_eligible_n, 1))
                real_counts.append(real_eligible_n)
                run_fractions.append(estimated)
                chance_rows.append({"pair": pkey, "radius_arcsec": rad, "run": run_no,
                    "shift_east_arcsec": shift[0], "shift_north_arcsec": shift[1], "control_matches": ctrl_n,
                    "eligible_left": ncl, "eligible_right": ncr,
                    "eligible_population_fraction": eligible_frac,
                    "real_strict_unambiguous_edges": real_eligible_n, "estimated_false_fraction": estimated,
                    "limitations": "Finite footprint; real and shifted candidates include primary and raw-65 auxiliary competitors on both sides. Left primary and auxiliary sources require original and shifted coverage; right primary and auxiliary sources require actual coverage. Only strict primary-primary edges enter the estimate, which is not calibrated per match."})
            mean_est = float(np.mean(run_fractions)) if run_fractions else np.nan
            sd_est = float(np.std(run_fractions, ddof=1)) if len(run_fractions) > 1 else np.nan
            real_eligible_n = int(np.mean(real_counts)) if real_counts else 0
            threshold_rows.append({"pair": pkey, "radius_arcsec": rad,
                "candidate_edges": len(sub), "unique_left_with_match": int(degrees_l.size),
                "unique_right_with_match": int(degrees_r.size), "reciprocal_mutual_nearest": int(sub.mutual_nearest.sum()),
                "strict_unambiguous_reciprocal_including_boundary_candidates": len(acc),
                "strict_primary_primary_reciprocal": int((strict_mask & primary_edge).sum()),
                "primary_primary_candidate_edges": int(primary_edge.sum()), "left_ambiguous_sources": int((degrees_l > 1).sum()),
                "right_ambiguous_sources": int((degrees_r > 1).sum()), "possible_blend_within_5arcsec_edges": int(sub.possible_blend.sum()),
                "left_no_second_neighbor_within_search_edges": int(sub.left_no_second_neighbor_within_search.sum()),
                "right_no_second_neighbor_within_search_edges": int(sub.right_no_second_neighbor_within_search.sum()),
                "offset_chi2_available": int(sub.offset_chi2_model_available.sum()),
                "offset_chi2_median": float(sub.offset_chi2_2d.median()) if sub.offset_chi2_2d.notna().any() else np.nan,
                "offset_chi2_q90": float(sub.offset_chi2_2d.quantile(.9)) if sub.offset_chi2_2d.notna().any() else np.nan,
                "offset_east_median_arcsec": float(sub.offset_east_arcsec.median()) if len(sub) else np.nan,
                "offset_north_median_arcsec": float(sub.offset_north_arcsec.median()) if len(sub) else np.nan,
                "control_eligible_left": int(np.mean([x[2] for x in control_runs])), "control_eligible_right": int(np.mean([x[3] for x in control_runs])),
                "control_runs": len(control_runs), "estimated_false_association_fraction_mean": mean_est,
                "estimated_false_association_fraction_sd_across_runs": sd_est,
                "real_eligible_strict_associations": real_eligible_n,
                "coverage_limited_left": int((~lc).sum()), "coverage_limited_right": int((~rc).sum())})

            # Controls are subset-normalized and segmented by left-source local
            # crowding. Denominators are eligible primary left detections for
            # each shift, not the full downloaded footprint.
            for bin_name in ["0", "1", "2+"]:
                real_n = control_n_bin = 0
                real_yield = real_ambig = real_blend = 0
                control_yield = 0
                for (shift, control, ncl, ncr, eligible_frac, eligible_l), real_eligible in zip(control_runs, real_eligible_runs):
                    eligible_rows = np.flatnonzero(eligible_l & (left_bins == bin_name))
                    real_n += len(eligible_rows)
                    rs_all = real_eligible[real_eligible.separation_arcsec <= rad]
                    rld = rs_all.groupby(rs_all.left_source_id.astype(str)).size().to_dict()
                    rrd = rs_all.groupby(rs_all.right_source_id.astype(str)).size().to_dict()
                    rp = ~rs_all.left_candidate_only_outside_ellipse.fillna(False) & ~rs_all.right_candidate_only_outside_ellipse.fillna(False)
                    rstrict = rs_all[rs_all.mutual_nearest & rs_all.left_source_id.astype(str).map(rld).eq(1) &
                        rs_all.right_source_id.astype(str).map(rrd).eq(1) & ~rs_all.possible_blend & rp &
                        rs_all.left_row.isin(eligible_rows)]
                    real_yield += rstrict.left_row.nunique()
                    primary_left_edges = rs_all[~rs_all.left_candidate_only_outside_ellipse.fillna(False)]
                    primary_bin_edges = primary_left_edges[primary_left_edges.left_row.isin(eligible_rows)]
                    real_ambig += int((primary_bin_edges.groupby("left_row").size() > 1).sum())
                    real_blend += int(primary_bin_edges.possible_blend.sum())
                    if len(control):
                        control_all = control[control.separation_arcsec <= rad]
                        cb = control_all[control_all._primary_left_row.map(lambda x: left_bins[int(x)] if pd.notna(x) else "NA") == bin_name]
                        control_n_bin += cb._primary_left_row.nunique()
                        cl_by_id = control_all.groupby(control_all.left_source_id.astype(str)).size().to_dict()
                        cr_by_id = control_all.groupby(control_all.right_source_id.astype(str)).size().to_dict()
                        cstrict = cb[cb.mutual_nearest & cb.left_source_id.astype(str).map(cl_by_id).eq(1) &
                            cb.right_source_id.astype(str).map(cr_by_id).eq(1) & ~cb.possible_blend & cb._primary_control_edge]
                        control_yield += cstrict._primary_left_row.nunique()
                crowding_rows.append({"pair": pkey, "radius_arcsec": rad, "left_crowding_bin": bin_name,
                    "eligible_primary_left_sources_across_runs": real_n,
                    "strict_real_left_sources_across_runs": real_yield,
                    "ambiguous_left_sources_across_runs": real_ambig,
                    "possible_blend_edges_across_runs": real_blend,
                    "control_strict_left_sources_across_runs": control_yield,
                    "estimated_false_fraction": min(1.0, control_yield / max(real_yield, 1)),
                    "scope": "run-aggregated common-coverage primary population; descriptive crowding proxy"})

        # Save proposed pair decision rows now, then release this pair's large
        # augmented candidate frame before processing the next pair.
        rad = float(proposed[pkey]["radius_arcsec"])
        sub = cand[cand.separation_arcsec.le(rad)].copy()
        degree_l = sub.groupby(sub.left_source_id.astype(str)).size().to_dict()
        degree_r = sub.groupby(sub.right_source_id.astype(str)).size().to_dict()
        for row in sub.to_dict("records"):
            clean = {k: v for k, v in row.items() if k not in {"left_row", "right_row"}}
            clean["left_source_id"] = str(row["left_source_id"])
            clean["right_source_id"] = str(row["right_source_id"])
            unamb = bool(row["mutual_nearest"] and degree_l.get(str(row["left_source_id"]), 0) == 1 and
                         degree_r.get(str(row["right_source_id"]), 0) == 1 and not row["possible_blend"] and
                         not row.get("left_candidate_only_outside_ellipse", False) and
                         not row.get("right_candidate_only_outside_ellipse", False))
            clean["provisional_status"] = "provisionally_accepted" if unamb else "ambiguous_or_possible_blend"
            (accepted_rows if unamb else ambiguous_rows).append(clean)
            if unamb:
                a, b = (left_name, str(row["left_source_id"])), (right_name, str(row["right_source_id"]))
                graph.setdefault(a, set()).add(b); graph.setdefault(b, set()).add(a)
                accepted_links.add(frozenset((a, b)))
        # Boundary edges beyond the proposed radius remain explicitly unresolved.
        if len(boundary):
            for row in boundary[boundary.separation_arcsec.gt(rad)].to_dict("records"):
                row["left_source_id"] = str(row["left_source_id"])
                row["right_source_id"] = str(row["right_source_id"])
                row["provisional_status"] = "candidate_only_outside_ellipse_neighbor"
                row["identity_status"] = "unresolved_candidate"
                ambiguous_rows.append(row)
        del cand, primary_cand, boundary

    threshold_df = pd.DataFrame(threshold_rows)
    chance_df = pd.DataFrame(chance_rows)
    threshold_df.to_csv(outdir / "threshold_diagnostics.csv", index=False)
    chance_df.to_csv(outdir / "chance_match_diagnostics.csv", index=False)
    pd.DataFrame(crowding_rows).to_csv(outdir / "crowding_diagnostics.csv", index=False)

    # Provisional graph only joins mutual, degree-one, non-blend candidates under
    # pair-specific proposed thresholds; edges remain inspectable and do not imply identity.
    write_parquet(pd.DataFrame(accepted_rows), outdir / "provisionally_accepted_associations.parquet")
    write_parquet(pd.DataFrame(ambiguous_rows), outdir / "ambiguous_and_blended_candidates.parquet")

    # Connected components yield provisional multi-survey records; conflicting graph
    # patterns (duplicate survey in a component or non-triangle complete triplets) are held.
    seen, components = set(), []
    for node in graph:
        if node in seen: continue
        stack, comp = [node], set()
        while stack:
            cur = stack.pop()
            if cur in comp: continue
            comp.add(cur); seen.add(cur); stack.extend(graph.get(cur, set()) - comp)
        components.append(comp)
    mw_rows, conflict_rows = [], []
    for i, comp in enumerate(components, 1):
        svcounts = Counter(s for s, _ in comp)
        members = [{"survey": s, "source_id": sid} for s, sid in sorted(comp)]
        rec = {"provisional_group_id": f"MW{i:08d}", "survey_count": len(svcounts), "member_count": len(comp),
               "members_json": json.dumps(members, ensure_ascii=False)}
        missing_pair = False
        names = sorted(svcounts)
        if len(names) == 3:
            for a, b in itertools.combinations(names, 2):
                ids = {s: sid for s, sid in comp}
                if frozenset(((a, str(ids[a])), (b, str(ids[b])))) not in accepted_links:
                    missing_pair = True
        has_duplicate_survey = any(count > 1 for count in svcounts.values())
        if has_duplicate_survey or missing_pair:
            rec["group_status"] = "unresolved_conflict" if has_duplicate_survey else "missing_pairwise_support"
            conflict_rows.append(rec)
        else:
            rec["group_status"] = "provisional_unambiguous"; mw_rows.append(rec)
    mw_df = pd.DataFrame(mw_rows)
    # Materialize prefixed measurements for groups up to the 3 surveys.
    for col in ["members_json"]: pass
    lookup = {}
    for name, df in surveys.items():
        indexed = df.copy()
        indexed["_sid_key"] = indexed[cfg["surveys"][name]["id"]].astype(str)
        lookup[name] = indexed.set_index("_sid_key", drop=False)
    write_multiwavelength_sources(mw_rows, lookup, cfg,
                                  outdir / "provisional_multiwavelength_sources.parquet")
    conflict_columns = ["provisional_group_id", "survey_count", "member_count", "members_json", "group_status"]
    pd.DataFrame(conflict_rows, columns=conflict_columns).to_parquet(outdir / "unresolved_three_survey_groups.parquet", index=False)

    # Explicit unmatched detection states under the proposed pair rules.
    matched_ids = {n for comp in components for n in comp}
    unmatched, coverage_limited = [], []
    ambiguous_keys = set()
    for row in ambiguous_rows:
        ambiguous_keys.add((row["pair"].split("__")[0], str(row["left_source_id"])))
        ambiguous_keys.add((row["pair"].split("__")[1], str(row["right_source_id"])))
    coverage_by_survey = {}
    for name, df in surveys.items():
        spec = cfg["surveys"][name]
        coverage_by_survey[name] = coverage_mask(df[spec["ra"]].to_numpy(float), df[spec["dec"]].to_numpy(float), pra, pdec,
                                                  cfg["retrieval_radius_arcsec"] - max(thresholds))
    for name, df in surveys.items():
        sid = cfg["surveys"][name]["id"]
        for ix, value in enumerate(df[sid]):
            key = (name, str(value))
            if not coverage_by_survey[name][ix]:
                coverage_limited.append({"survey": name, "source_id": str(value), "status": "search_neighborhood_not_fully_covered"})
            elif key not in matched_ids:
                status = "ambiguous_candidate_only" if key in ambiguous_keys else "no_accepted_counterpart_in_covered_downloaded_search"
                unmatched.append({"survey": name, "source_id": str(value), "status": status})
    status_columns = ["survey", "source_id", "status"]
    pd.DataFrame(unmatched, columns=status_columns).to_parquet(outdir / "unmatched_detections.parquet", index=False)
    pd.DataFrame(coverage_limited, columns=status_columns).to_parquet(outdir / "coverage_limited_cases.parquet", index=False)

    # PA sensitivity uses every original 65-arcsec pairing where the retrieval source is present.
    if not args.skip_pa:
        pa = pa_sensitivity(cfg, data_path_for(cfg, cfg["parent_geometry_path"]))
        pa.to_csv(outdir / "pa_membership_sensitivity.csv", index=False)
    report(outdir, cfg, threshold_df, chance_df, surveys, associations, parent, args.skip_pa, boundary_stats)
    # Readback checks all primary outputs.
    import pyarrow.parquet as pq
    for p in [outdir / "provisionally_accepted_associations.parquet", outdir / "ambiguous_and_blended_candidates.parquet",
              outdir / "provisional_multiwavelength_sources.parquet", outdir / "unmatched_detections.parquet",
              outdir / "coverage_limited_cases.parquet"]:
        if p.exists():
            pf = pq.ParquetFile(p)
            if pf.metadata.num_rows: next(pf.iter_batches(batch_size=8, columns=pf.schema.names[:min(2, len(pf.schema.names))]))
    print(f"Outputs written and read back from {outdir}")


def pa_sensitivity(cfg: dict, parent_path: Path) -> pd.DataFrame:
    """Stream all original retrieval rows and compare PA vs PA+90 memberships."""
    parents = pd.read_csv(parent_path, low_memory=False)
    parents["_clump_key"] = parents.clump_id.astype(str)
    parents = parents.set_index("_clump_key", drop=False)
    filter_script = parent_path.parent / "ellipse_footprint_filter" / "filter_catalogs_by_ellipse.py"
    spec = importlib.util.spec_from_file_location("ellipse_filter_catalog_module", filter_script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    def membership_batch(frame: pd.DataFrame, sid: str, cid: str, ra_col: str, dec_col: str):
        keys = frame[cid].astype(str).to_numpy()
        pidx = parents.index.get_indexer(keys)
        ok = (pidx >= 0) & valid_coords(frame, ra_col, dec_col)
        if not ok.any(): return 0, 0, set(), set()
        d = frame.iloc[np.flatnonzero(ok)]
        pi = pidx[ok]
        centers = SkyCoord(parents.iloc[pi].pmw_ra.to_numpy(float)*u.deg,
                           parents.iloc[pi].pmw_dec.to_numpy(float)*u.deg, frame="icrs")
        src = SkyCoord(d[ra_col].to_numpy(float)*u.deg, d[dec_col].to_numpy(float)*u.deg, frame="icrs")
        east, north = centers.spherical_offsets_to(src)
        E, N = east.to_value(u.arcsec), north.to_value(u.arcsec)
        pa = np.deg2rad(parents.iloc[pi].PA.to_numpy(float))
        a, b = parents.iloc[pi].FWHMA.to_numpy(float)/2, parents.iloc[pi].FWHMB.to_numpy(float)/2
        qa = (E*np.sin(pa)+N*np.cos(pa))/a
        qb = (E*np.cos(pa)-N*np.sin(pa))/b
        q0 = qa*qa + qb*qb
        pa90 = pa + np.pi/2
        q1 = ((E*np.sin(pa90)+N*np.cos(pa90))/a)**2 + ((E*np.cos(pa90)-N*np.sin(pa90))/b)**2
        m0, m1 = q0 <= 1+5e-10, q1 <= 1+5e-10
        delta = m0 != m1
        changed_clumps = set(keys[ok][delta])
        return int(m0.sum()), int(m1.sum()), int(delta.sum()), changed_clumps

    records = []
    ipac_specs = {
        "GLIMPSE I": ("glimpse", "designation", "clump_id_01", "ra", "dec"),
        "AllWISE": ("allwise", "designation", "clump_id_01", "ra", "dec"),
    }
    for name, (slug, sid, cid, ra_col, dec_col) in ipac_specs.items():
        raw = data_path_for(cfg, cfg["surveys"][name]["original_65_path"])
        names, colspecs, types, first = module.ipac_layout(raw)
        needed = [sid, cid, ra_col, dec_col]
        dtype = {c: ("string" if types[c] in {"char", "varchar", "string"} else "float64") for c in needed}
        chunks = pd.read_fwf(raw, colspecs=colspecs, names=names, skiprows=first,
                             usecols=needed, dtype=dtype, chunksize=100_000,
                             na_values=["null", "NULL"], keep_default_na=True)
        c0, c1, changed, clumps = 0, 0, 0, set()
        for frame in chunks:
            a0, a1, n_changed, changed_clumps = membership_batch(frame, sid, cid, ra_col, dec_col)
            c0 += a0; c1 += a1; changed += n_changed; clumps.update(changed_clumps)
        records.append({"survey": name, "scope": "original 65-arcsec retrieval", "current_memberships": c0,
            "alternative_90deg_memberships": c1, "memberships_changed": changed,
            "clumps_with_changed_membership": len(clumps),
            "status": "sensitivity_only; PA axis-A convention unresolved"})

    import pyarrow.parquet as pq
    raw = data_path_for(cfg, cfg["ukidss_original_65_path"])
    pf = pq.ParquetFile(raw)
    c0, c1, changed, clumps = 0, 0, 0, set()
    for batch in pf.iter_batches(batch_size=250_000, columns=["sourceID", "RA", "Dec", "clump_id"]):
        a0, a1, n_changed, changed_clumps = membership_batch(batch.to_pandas(), "sourceID", "clump_id", "RA", "Dec")
        c0 += a0; c1 += a1; changed += n_changed; clumps.update(changed_clumps)
    records.append({"survey": "UKIDSS GPS DR8", "scope": "original 65-arcsec retrieval", "current_memberships": c0,
        "alternative_90deg_memberships": c1, "memberships_changed": changed,
        "clumps_with_changed_membership": len(clumps),
        "status": "sensitivity_only; PA axis-A convention unresolved"})
    return pd.DataFrame(records)


def report(outdir: Path, cfg: dict, diag: pd.DataFrame, chance: pd.DataFrame,
           surveys: dict, assoc: pd.DataFrame, parents: pd.DataFrame, pa_skipped: bool,
           boundary_by_pair: dict[str, pd.DataFrame]) -> None:
    lines = ["# Cross-survey positional matching report", "",
        "Status: provisional diagnostics complete; pair policies require scientific review before merged photometry is finalized.", "",
        "This reconstructs the positional matching stage described in Maruccia et al. §3.2. Undocumented choices are not claimed to be reproduced exactly.", "",
        "## Inputs and coordinate handling", "",
        f"Parent rows: {len(parents):,}; source-clump associations retained: {len(assoc):,}.",
        "GLIMPSE and AllWISE use catalog RA/Dec in decimal degrees and designation IDs; UKIDSS uses RA/Dec in decimal degrees and integer sourceID. Uploaded clump centers (`ra_01`/`dec_01`, `upload_RA`/`upload_Dec`) are not used as source positions.",
        "IRSA retrieval metadata declares J2000 equinox. This does not settle frame vs equinox vs observation epoch equivalence with ICRS. AllWISE exposes RA/Dec and pm-corrected RA/Dec plus proper-motion fields; this run uses catalog RA/Dec as delivered and does not propagate. GLIMPSE/UKIDSS source epoch/proper-motion measurements are unavailable in these selected tables.",
        "GLIMPSE dra/ddec are used as diagonal RA/Dec coordinate errors; AllWISE sigra/sigdec and sigradec co-sigma are converted to a 2-D covariance. Their combination assumes independent catalogs and no GLIMPSE cross term. RA residuals and sigmas are projected consistently to tangent-plane east. UKIDSS has no per-source positional sigma in the downloaded product, so UKIDSS normalized offsets are unavailable. Offset chi-square medians and 90th percentiles are descriptive checks, not calibrated acceptance probabilities. No errors are inferred from beam widths.", "",
        "## Unique-source reconciliation", "",
        "| Survey | filtered association rows | unique IDs | expected unique | difference |", "|---|---:|---:|---:|---:|"]
    for name, df in surveys.items():
        spec = cfg["surveys"][name]
        lines.append(f"| {name} | {len(assoc[assoc.survey == name]):,} | {len(df):,} | {spec.get('expected_unique', 'n/a'):,} | {len(df)-spec.get('expected_unique', len(df)):+,} |")
    lines += ["", "The retained source-clump association table preserves shared memberships. Pairwise matching operates on detections and does not require equal clump membership lists.", "",
        "## Pairwise threshold diagnostics", "", diag.to_markdown(index=False, floatfmt=".4g"), "",
        "## Original 65-arcsec boundary candidates", "",
        "| Pair | candidate-only detections near primary counterpart(s) | boundary edges |", "|---|---:|---:|"]
    for pair, (unique_sources, edge_count) in boundary_by_pair.items():
        lines.append(f"| {pair} | {unique_sources:,} | {edge_count:,} |")
    lines += ["", "These are supplemental candidates found by streaming the original retrieval pools and matching them against the other surveys' primary ellipse-filtered detections. They preserve nearby out-of-ellipse detections and are included as unresolved rows in the ambiguous candidate output. They affect ambiguity and blend competition in both real and shifted candidate graphs; only strict primary-primary edges enter accepted yields and chance-control numerators.", "", "## Proposed pair policies for review", ""]
    for pair, rule in cfg["proposed_pair_policy"].items():
        lines.append(f"- {pair}: {rule['radius_arcsec']} arcsec; {rule['rule']}. This is a proposed compromise, not approved.")
    lines += ["", "| Pair | Proposed radius (arcsec) | Strict primary associations | Left ambiguous sources | Right ambiguous sources | Blend-flagged edges | Shifted-control false fraction mean | Across-run SD | Run range |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for pair, rule in cfg["proposed_pair_policy"].items():
        radius = float(rule["radius_arcsec"])
        selected = diag[(diag["pair"] == pair) & np.isclose(diag["radius_arcsec"], radius)].iloc[0]
        runs = chance[(chance["pair"] == pair) & np.isclose(chance["radius_arcsec"], radius)]["estimated_false_fraction"]
        lines.append(
            f"| {pair} | {radius:g} | {int(selected['strict_primary_primary_reciprocal']):,} | "
            f"{int(selected['left_ambiguous_sources']):,} | {int(selected['right_ambiguous_sources']):,} | "
            f"{int(selected['possible_blend_within_5arcsec_edges']):,} | "
            f"{selected['estimated_false_association_fraction_mean']:.3%} | "
            f"{selected['estimated_false_association_fraction_sd_across_runs']:.3%} | "
            f"{runs.min():.3%}-{runs.max():.3%} |")
    lines += ["", "Strict yields are below the all-candidate counts. Threshold ambiguity is recomputed at each candidate radius. WISE blend risk is separate: `possible_blend` means at least two higher-resolution counterparts within the configured 5 arcsec blend neighborhood, regardless of pair acceptance radius; it does not prove flux attribution.", "",
        "## Local crowding diagnostics", "", "Crowding is the number of same-survey detections within the configured 5-arcsec radius, excluding self; bins are 0, 1, and 2+. This is a descriptive density proxy, not a positional-error or blending model. See `crowding_diagnostics.csv`; its denominators use the common-coverage primary population, aggregated over control runs.", "",
        "## Shifted-position controls", "", chance.to_markdown(index=False, floatfmt=".4g"), "",
        "Six balanced tangent-plane shifts (east/west/north/south at 30 arcsec and east/north at 45 arcsec) break genuine matches at the searched radii. Each control and real comparison uses the same eligible source subset, requiring left actual and shifted neighborhoods plus right actual neighborhoods to fit inside saved retrieval cones (65 arcsec minus the maximum 5 arcsec search radius). Mean, standard deviation, and individual runs estimate population-level chance associations; they are not calibrated per-match probabilities and shifts may still sample density gradients. Primary and supplemental raw-65 candidates enter the same ambiguity/blend competition in real and shifted graphs; reported accepted yields and control numerators count only strict primary-primary edges.", "",
        "## Coverage and unmatched status", "",
        "Candidates are detected only inside the downloaded survey footprint. Unmatched detections mean no accepted counterpart among downloaded detections. They do not mean no astrophysical detection; areas outside retrieval cones and incomplete service-side downloads remain coverage-limited. Download integrity caveats and provisional positional-strong parent matches in the basic integrity audit carry forward.", "",
        "## PA sensitivity", "", "The ellipse membership PA axis-A assumption is unresolved. The output compares current and +90 degree orientation using original 65-arcsec pairings for all three surveys. This is sensitivity only and cannot determine the correct convention.", "" if not pa_skipped else "PA pass skipped by command line.",
        "## Review decisions before final merged photometry", "",
        "1. Approve or revise each pair-specific radius and reciprocal/degree-one rule.",
        "2. Review covariance interpretation and unusually broad offset tails where the uncertainty model is available.",
        "3. Decide how WISE blended flux should be represented when multiple higher-resolution sources compete.",
        "4. Review finite-footprint controls and request more shifted runs before interpreting the false-association estimate as stable.",
        "5. Resolve or retain the ellipse PA axis convention sensitivity; keep source matching independent of it.",
        "6. Revisit frame/equinox/epoch handling and input completeness with the survey documentation and retrieval evidence.", "",
        "No YSO-color cuts, labels, clump ownership assignments, or independently verified source identities are produced."]
    (outdir / "crossmatch_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
