#!/usr/bin/env python3
"""Shared library for the option-B (missing-pixel rule) run, policy v1.1.

Implements ``Policies/image_cutout_policy_v1_1.md`` sections A and B on top of the pilot
library ``Runs/2026-11-25_image_cutout_pilot_v1/scripts/cutout_lib.py`` (imported, never
modified; everything here is new code in this run directory).

What is new relative to the pilot
---------------------------------
* ``exterior_invalid`` / ``ExteriorStore``: source-pixel-level definition of the
  "unobserved exterior of the source map" (spec v1.1 A.2).
* ``stencil_edge_flags``: classifies every invalid grid pixel as *edge* (its bilinear
  stencil touches the exterior) or *interior hole*.
* ``eval_band_candidates``: validity-only evaluation of every candidate map of one band
  for many parents at once (no pixel value is ever interpolated, so the same code can be
  run for the test section without touching a test pixel).
* ``pick_maps``: v1.1 section B map choice (and the v1 rule, for comparison).
* ``assemble_band_b`` / ``build_clump_product_b`` / ``write_option_b_fits``: the builder
  side (pixel extraction) with the section-B map choice.

Definitions (also in README)
----------------------------
* valid source pixel: ``(coverage > 0) & isfinite(image)`` (pilot / v1).
* valid grid pixel: bilinear validity weight >= 1 - 1e-6 (pilot / v1).
* exterior: the invalid source pixels connected (8-neighbourhood) to the array border,
  plus everything outside the array.  A source pixel not in the exterior but invalid
  belongs to an *interior hole*.
* an invalid grid pixel is *edge* when any source pixel of its 2x2 bilinear stencil with
  weight > CORNER_W_MIN is outside the array or in the exterior; otherwise it is an
  *interior hole pixel*.
* option B (spec A.1, A.2): for every band of the chosen map, no invalid grid pixel
  whose centre lies inside the FWHM ellipse, and no edge grid pixel anywhere in the field.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
PILOT_RUN = ROOT / "Runs/2026-11-25_image_cutout_pilot_v1"
PILOT_SCRIPTS = PILOT_RUN / "scripts"
if str(PILOT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PILOT_SCRIPTS))

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates

import cutout_lib as L  # pilot library (read-only reuse)

POLICY_V1 = ROOT / "Policies/image_cutout_policy_v1.md"
POLICY_V1_1 = ROOT / "Policies/image_cutout_policy_v1_1.md"
PILOT_OUT = PILOT_RUN / "outputs"
PILOT_COVERAGE_CSV = PILOT_OUT / "single_map_coverage_all.csv"
PILOT_MANIFEST = PILOT_OUT / "pilot_manifest.csv"
PILOT_SELECTION = PILOT_OUT / "pilot_selection.csv"
COMPONENTS_CSV = L.V1_RUN / "outputs/component_members.csv"
MASTER_CSV = L.V1_RUN / "outputs/master_spatial_catalogue.csv"
ELIA_CSV = ROOT / ("Maps & Catalog/Catalogs/Hi-GAL 360º physical properties (Elia 2021)/"
                   "higal-elia-2021.csv")

BANDS = L.BANDS
NPIX = L.NPIX
NTOT = NPIX * NPIX
WEIGHT_MIN = L.WEIGHT_MIN
CORNER_W_MIN = (1.0 - WEIGHT_MIN) / 4.0   # an invalid pixel has invalid mass > 1e-6, so one corner exceeds this
FILL_FLAG_FRACTION = 0.05                 # spec v1.1 A.6
MAX_DLON = 4.0                            # candidate window, as in the pilot
STRUCT8 = np.ones((3, 3), dtype=int)
STRUCT4 = ndi.generate_binary_structure(2, 1).astype(int)

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ----------------------------------------------------------------------------
# Exterior of a source map
# ----------------------------------------------------------------------------
def exterior_invalid(valid: np.ndarray, connectivity: int = 8) -> np.ndarray:
    """Invalid source pixels connected to the unobserved exterior of the map.

    ``valid`` is the 2-D boolean source validity.  Components of the invalid set are
    found with 8-connectivity (``connectivity=8``, default) or 4-connectivity; a
    component containing any pixel of the outermost ring of the array is connected to
    the area outside the array and is *exterior*.  Returns a boolean array, True for
    invalid pixels that belong to the exterior; invalid pixels that are False are
    interior holes.  Pixels outside the array are exterior by definition and are not
    represented here (see ``stencil_edge_flags``).
    """
    valid = np.asarray(valid, bool)
    structure = STRUCT8 if connectivity == 8 else STRUCT4
    lab, n = ndi.label(~valid, structure=structure)
    if n == 0:
        return np.zeros(valid.shape, bool)
    border = np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    is_ext = np.zeros(n + 1, bool)
    is_ext[border[border > 0]] = True
    return is_ext[lab]


def _pack(a: np.ndarray) -> np.ndarray:
    return np.packbits(a.ravel())


def _unpack(packed: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    return np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)


class ExteriorStore:
    """Disk-cached exterior masks, one per tile and connectivity.

    The cache file stores the signature of the source maps and of the tile-validity cache
    file it was computed from; a mismatch recomputes it.
    """

    def __init__(self, cache_dir: Path, max_open: int = 8):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_open = max_open
        self.mem: "Dict[Tuple[str, int], np.ndarray]" = {}

    def _file(self, tile, connectivity: int) -> Path:
        return self.cache_dir / f"ext{connectivity}_{L.tile_key(tile)}.npz"

    def _sig(self, tile, connectivity: int) -> str:
        vf = L._mask_cache_file(self.cache_dir, tile)
        st = vf.stat()
        return f"{L._signature(tile)}|valid:{st.st_size}:{st.st_mtime_ns}|conn{connectivity}|v1"

    def get(self, tile, connectivity: int = 8) -> np.ndarray:
        key = (L.tile_key(tile), connectivity)
        if key in self.mem:
            return self.mem[key]
        f = self._file(tile, connectivity)
        if not L._mask_cache_file(self.cache_dir, tile).exists():
            L.load_valid_mask(tile, self.cache_dir)          # computes and stores the validity cache
        sig = self._sig(tile, connectivity)
        ext = None
        if f.exists():
            try:
                with np.load(f) as z:
                    if str(z["signature"]) == sig:
                        ext = _unpack(z["packed"], tuple(int(s) for s in z["shape"]))
            except Exception:
                ext = None
        if ext is None:
            valid, _ = L.load_valid_mask(tile, self.cache_dir)
            ext = exterior_invalid(valid, connectivity)
            tmp = f.with_name(f.name + ".tmp.npz")
            np.savez(tmp, packed=_pack(ext), shape=np.array(ext.shape), signature=sig)
            tmp.replace(f)
        if len(self.mem) >= self.max_open:
            self.mem.pop(next(iter(self.mem)))
        self.mem[key] = ext
        return ext


# ----------------------------------------------------------------------------
# Grid-pixel classification
# ----------------------------------------------------------------------------
def stencil_edge_flags(px: np.ndarray, py: np.ndarray, good: np.ndarray, ext: np.ndarray,
                       shape: Tuple[int, int], wmin: float = CORNER_W_MIN
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Classify the invalid grid pixels as edge or interior hole.

    ``px, py``: 0-based source coordinates of the grid pixel centres (any shape);
    ``good``: bool, valid grid pixels (bilinear weight >= 1 - 1e-6); ``ext``: the
    exterior mask of the source map; ``shape`` = (ny, nx) of the source map.

    An invalid grid pixel is *edge* when any of the four source pixels of its bilinear
    stencil with weight > ``wmin`` lies outside the array or is in ``ext``; otherwise
    (all contributing invalid source pixels are interior-hole pixels) it is *interior*.
    Valid grid pixels are neither.  Returns (edge, interior), both bool, shape of ``good``.
    """
    px = np.asarray(px, float)
    py = np.asarray(py, float)
    ny, nx = shape
    x0 = np.floor(px)
    y0 = np.floor(py)
    fx = px - x0
    fy = py - y0
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    edge = np.zeros(px.shape, bool)
    for dx in (0, 1):
        for dy in (0, 1):
            w = (fx if dx else 1.0 - fx) * (fy if dy else 1.0 - fy)
            xi, yi = x0 + dx, y0 + dy
            inside = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
            e = np.ones(px.shape, bool)
            e[inside] = ext[yi[inside], xi[inside]]
            edge |= (w > wmin) & e
    good = np.asarray(good, bool)
    edge &= ~good
    interior = ~good & ~edge
    return edge, interior


def invalid_in_ellipse(good: np.ndarray, ellipse: np.ndarray, axis=None):
    """Number of invalid grid pixels whose centre lies inside the target FWHM ellipse (spec v1.1 A.1).

    ``good``: valid grid pixels; ``ellipse``: pixel centres inside the ellipse (boundary inclusive,
    ``cutout_lib.ellipse_inside``).  Counts the pixels that are invalid AND inside.
    """
    return ((~np.asarray(good, bool)) & np.asarray(ellipse, bool)).sum(axis=axis)


def validity_weights(valid32: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Bilinear validity weight (same call as the pilot's ``bilinear_sample``)."""
    coords = np.vstack([np.asarray(py, float).ravel(), np.asarray(px, float).ravel()])
    return map_coordinates(valid32, coords, order=1, mode="constant", cval=0.0, prefilter=False,
                           output=np.float64).reshape(np.asarray(px).shape)


# ----------------------------------------------------------------------------
# Section B map choice
# ----------------------------------------------------------------------------
def choose_index_b(n_valid: Sequence[int], n_inv_ell: Sequence[int], tile_lon: Sequence[float],
                   lon: float, n_total: int = NTOT) -> Optional[int]:
    """Index of the chosen candidate under spec v1 section 4 + v1.1 section B, or None.

    1. If any map is complete: the complete map whose nominal longitude is nearest
       (ties: lower longitude)  [v1 s.4, unchanged].
    2. Otherwise [v1.1 B]: fewest invalid pixels inside the target ellipse; then most
       valid pixels in the field; then nearest field longitude; then lowest field longitude.
    A map with no valid pixel at all is never chosen (None if no map has one).
    """
    n = len(n_valid)
    complete = [i for i in range(n) if n_valid[i] == n_total]
    if complete:
        return min(complete, key=lambda i: (abs(tile_lon[i] - lon), tile_lon[i]))
    ok = [i for i in range(n) if n_valid[i] > 0]
    if not ok:
        return None
    return min(ok, key=lambda i: (n_inv_ell[i], -n_valid[i], abs(tile_lon[i] - lon), tile_lon[i]))


def choose_index_v1(n_valid: Sequence[int], tile_lon: Sequence[float], lon: float,
                    n_total: int = NTOT) -> Optional[int]:
    """The pilot / v1 rule: nearest complete map, else the map with most valid pixels
    (ties: nearest, then lower longitude); None when no map has a valid pixel."""
    n = len(n_valid)
    complete = [i for i in range(n) if n_valid[i] == n_total]
    if complete:
        return min(complete, key=lambda i: (abs(tile_lon[i] - lon), tile_lon[i]))
    ok = [i for i in range(n) if n_valid[i] > 0]
    if not ok:
        return None
    return min(ok, key=lambda i: (-n_valid[i], abs(tile_lon[i] - lon), tile_lon[i]))


def pick_maps(cand: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Vectorised choice for a candidate table with columns pid, band, tile_lon, parent_lon,
    n_valid, n_invalid_ellipse.  Returns the chosen row per (pid, band) (rows with
    n_valid == 0 are dropped: no usable map).  ``mode``: 'B' or 'v1'."""
    d = cand.copy()
    d["dl"] = (d.tile_lon - d.parent_lon).abs()
    complete = d.n_valid == NTOT
    d["k1"] = (~complete).astype(int)
    if mode == "B":
        d["k2"] = np.where(complete, 0, d.n_invalid_ellipse)
        d["k3"] = np.where(complete, 0, -d.n_valid)
    elif mode == "v1":
        d["k2"] = np.where(complete, 0, -d.n_valid)
        d["k3"] = 0
    else:
        raise ValueError(mode)
    d = d[d.n_valid > 0]
    d = d.sort_values(["pid", "band", "k1", "k2", "k3", "dl", "tile_lon"], kind="mergesort")
    return d.groupby(["pid", "band"], sort=False).head(1).drop(columns=["k1", "k2", "k3"])


# ----------------------------------------------------------------------------
# Vectorised, validity-only evaluation of all candidate maps of one band
# ----------------------------------------------------------------------------
def ellipse_masks(parents: pd.DataFrame) -> np.ndarray:
    """(N, 2500) bool: grid-pixel centres inside the target FWHM ellipse, per parent."""
    dx, dy = L.pixel_offsets()
    out = np.empty((len(parents), NTOT), bool)
    for i, r in enumerate(parents.itertuples(index=False)):
        out[i] = L.ellipse_inside(dx, dy, float(r.FWHMA), float(r.FWHMB), float(r.PA), 1.0).ravel()
    return out


def eval_band_candidates(band: int, tiles: Sequence, valid_provider, ext_provider, parents: pd.DataFrame,
                         ra: np.ndarray, dec: np.ndarray, ellipses: np.ndarray, chunk: int = 800,
                         with_ext4: bool = True, log=None) -> Tuple[pd.DataFrame, np.ndarray]:
    """Evaluate every candidate map of ``band`` for every parent (validity only).

    ``valid_provider(tile)`` -> bool source validity; ``ext_provider(tile, connectivity)`` ->
    exterior mask; ``ra, dec``: (N, 2500) tile-frame coordinates of the grid pixel centres.
    A tile is a candidate for a parent when its nominal longitude is within 4 deg and at
    least one grid pixel centre falls inside the array (the pilot builder's rule).  Returns
    (candidate table, n_missing_union per parent): the table has one row per
    (parent, candidate map): pid (position in ``parents``), band, tile, tile_lon, parent_lon,
    n_valid, n_invalid_ellipse, n_edge, n_interior, n_edge4, n_edge_in_ellipse.
    """
    n = len(parents)
    plon = parents.pmw_glon_deg.to_numpy()
    union = np.zeros((n, NTOT), bool)
    rows = []
    mid = NTOT // 2 + NPIX // 2
    for tile in tiles:
        ny, nx = tile.shape
        scale = tile.pixel_scale_arcsec
        margin = (L.FIELD / scale) + 4.0
        cx, cy = tile.wcs.wcs_world2pix(ra[:, mid], dec[:, mid], 0)
        near = ((np.abs(tile.longitude - plon) <= MAX_DLON) & (cx >= -margin) & (cx <= nx - 1 + margin)
                & (cy >= -margin) & (cy <= ny - 1 + margin))
        cand = np.flatnonzero(near)
        if cand.size == 0:
            continue
        valid32 = np.asarray(valid_provider(tile)).astype(np.float32)
        ext8 = ext_provider(tile, 8)
        ext4 = ext_provider(tile, 4) if with_ext4 else None
        for c0 in range(0, cand.size, chunk):
            ids = cand[c0:c0 + chunk]
            px, py = L.tile_pixels(tile, ra[ids].ravel(), dec[ids].ravel())
            px = px.reshape(len(ids), NTOT)
            py = py.reshape(len(ids), NTOT)
            inside_any = ((px >= 0) & (px <= nx - 1) & (py >= 0) & (py <= ny - 1)).any(1)
            if not inside_any.any():
                continue
            ids, px, py = ids[inside_any], px[inside_any], py[inside_any]
            w = validity_weights(valid32, px, py)
            good = w >= WEIGHT_MIN
            union[ids] |= good
            edge8, interior8 = stencil_edge_flags(px, py, good, ext8, tile.shape)
            ell = ellipses[ids]
            rec = {
                "pid": ids, "band": band, "tile": tile.image_path.name, "tile_lon": float(tile.longitude),
                "parent_lon": plon[ids], "n_valid": good.sum(1).astype(int),
                "n_invalid_ellipse": invalid_in_ellipse(good, ell, axis=1).astype(int),
                "n_edge": edge8.sum(1).astype(int), "n_interior": interior8.sum(1).astype(int),
                "n_edge_in_ellipse": (edge8 & ell).sum(1).astype(int),
            }
            if ext4 is not None:
                e4, _ = stencil_edge_flags(px, py, good, ext4, tile.shape)
                rec["n_edge4"] = e4.sum(1).astype(int)
            else:
                rec["n_edge4"] = -1
            rows.append(pd.DataFrame(rec))
        if log:
            log(f"  band {band} tile {tile.image_path.name}: {cand.size} near parents")
    cand_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["pid", "band", "tile", "tile_lon", "parent_lon", "n_valid", "n_invalid_ellipse", "n_edge",
                 "n_interior", "n_edge_in_ellipse", "n_edge4"])
    return cand_df, (~union).sum(1).astype(int)


# ----------------------------------------------------------------------------
# Builder side: one clump, pixel extraction, option-B map choice
# ----------------------------------------------------------------------------
def candidate_info(c: "L.Candidate", ellipse: np.ndarray, ext_store) -> dict:
    """Validity statistics of one sampled candidate (builder side; same definitions as the table)."""
    good = c.good
    inv = ~good
    ext8 = ext_store.get(c.tile, 8)
    edge, interior = stencil_edge_flags(c.px, c.py, good, ext8, c.tile.shape)
    return {"n_valid": int(good.sum()), "n_invalid_ellipse": int(invalid_in_ellipse(good, ellipse)),
            "n_edge": int(edge.sum()), "n_interior": int(interior.sum()),
            "n_edge_in_ellipse": int((edge & ellipse).sum()), "edge": edge, "interior": interior}


def assemble_band_b(band: int, candidates: Sequence["L.Candidate"], lon: float, ellipse: np.ndarray,
                    ext_store) -> Tuple["L.BandResult", dict]:
    """Single-map band assembly with the spec v1.1 section B map choice (never stitches).

    Returns the pilot-style ``BandResult`` (status ok / no_single_map / partial as in the
    pilot, so strict-complete bands equal the pilot's) and an info dict with the option-B
    quantities and the map the v1 rule would have used.
    """
    cands = list(candidates)
    infos = [candidate_info(c, ellipse, ext_store) for c in cands]
    n_valid = [i["n_valid"] for i in infos]
    n_inv_ell = [i["n_invalid_ellipse"] for i in infos]
    tl = [c.tile.longitude for c in cands]
    ib = choose_index_b(n_valid, n_inv_ell, tl, lon)
    iv = choose_index_v1(n_valid, tl, lon)
    union = np.zeros((NPIX, NPIX), bool)
    for c in cands:
        union |= c.good
    union_complete = bool(union.all())
    counts = {L.tile_key(c.tile): c.n_valid for c in cands}
    n_complete = int(sum(1 for v in n_valid if v == NTOT))
    if ib is None:
        res = L.BandResult(band, "partial", np.full((NPIX, NPIX), np.nan, np.float32),
                           np.zeros((NPIX, NPIX), bool), None, 0, union_complete, int((~union).sum()),
                           len(cands), 0, counts)
        info = {"map_rule": "none", "n_valid": 0, "n_invalid": NTOT, "n_invalid_ellipse": int(ellipse.sum()),
                "n_edge": 0, "n_interior": 0, "edge": np.zeros((NPIX, NPIX), bool),
                "interior": np.zeros((NPIX, NPIX), bool), "v1_rule_tile": None, "differs_from_v1": False}
        return res, info
    c = cands[ib]
    img = c.img.copy()
    mask = np.isfinite(img)
    assert np.array_equal(mask, c.good), "mask must equal finite pixels of the single source map"
    if n_valid[ib] == NTOT:
        status = "ok"
    else:
        status = "no_single_map" if union_complete else "partial"
    res = L.BandResult(band, status, img, mask, c.tile, int(mask.sum()), union_complete,
                       int((~union).sum()), len(cands), n_complete, counts, c.px, c.py)
    inf = infos[ib]
    info = {"map_rule": "complete_nearest" if n_valid[ib] == NTOT else "B_order",
            "n_valid": inf["n_valid"], "n_invalid": NTOT - inf["n_valid"],
            "n_invalid_ellipse": inf["n_invalid_ellipse"], "n_edge": inf["n_edge"],
            "n_interior": inf["n_interior"], "edge": inf["edge"], "interior": inf["interior"],
            "v1_rule_tile": cands[iv].tile.image_path.name if iv is not None else None,
            "differs_from_v1": iv != ib}
    return res, info


def build_clump_product_b(row, parents: pd.DataFrame, index: Dict[int, List], store, ext_store,
                          ra_dec: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> dict:
    """Like the pilot's ``build_clump_product`` but with the section-B map choice and the
    option-B statistics.  Pixels stay NaN where invalid; nothing is filled here."""
    cid = int(row["clump_id"])
    lon, lat = float(row["pmw_glon_deg"]), float(row["pmw_glat_deg"])
    A, B, PA = float(row["FWHMA"]), float(row["FWHMB"]), float(row["PA"])
    w = L.grid_wcs(lon, lat)
    lg, bg = L.grid_lonlat(w)
    if ra_dec is None:
        ra, dec = L.galactic_to_tile_frame(lg, bg, index[BANDS[0]][0])
    else:
        ra, dec = ra_dec
    dx, dy = L.pixel_offsets()
    ellipse = L.ellipse_inside(dx, dy, A, B, PA, 1.0)
    nb = L.neighbour_table(parents, cid, w)
    geoms = {"1p5": L.background_geometry(dx, dy, (A, B, PA), nb, 1.5, True),
             "2p0": L.background_geometry(dx, dy, (A, B, PA), nb, 2.0, True),
             "nonb": L.background_geometry(dx, dy, (A, B, PA), nb, 1.5, False)}
    bands, bkg, stats, binfo = {}, {}, {}, {}
    for band in BANDS:
        cands = L.sample_candidates(index[band], store, ra, dec, lon)
        res, info = assemble_band_b(band, cands, lon, ellipse, ext_store)
        bands[band], binfo[band] = res, info
        bkg[band] = L.band_background_set(res.img, res.mask, geoms)
        est = bkg[band]["1p5"]
        valid_vals = res.img[res.mask].astype(np.float64)
        stats[band] = {
            "valid_fraction": res.n_valid / NTOT,
            "invalid_inside_ellipse": int((ellipse & ~res.mask).sum()),
            "invalid_class": L.classify_invalid(~res.mask),
            "peak_offset_arcsec": L.peak_offset_arcsec(res.img, res.mask),
            "neg_fraction_before": float(np.mean(valid_vals < 0)) if valid_vals.size else float("nan"),
            "neg_fraction_after": (float(np.mean((valid_vals - est["value"]) < 0))
                                   if est["sufficient"] and valid_vals.size else float("nan")),
            "n_negative_after": (int(np.sum((valid_vals - est["value"]) < 0))
                                 if est["sufficient"] and valid_vals.size else -1),
            "peak_value": float(np.nanmax(res.img)) if res.mask.any() else float("nan"),
        }
    return {"clump_id": cid, "lon": lon, "lat": lat, "A": A, "B": B, "PA": PA, "wcs": w,
            "ellipse": ellipse, "geoms": geoms, "neighbours": nb, "bands": bands, "bkg": bkg,
            "stats": stats, "binfo": binfo, "n_centres_in_field": L.centres_in_field(nb),
            "n_reaching_field": L.neighbours_reaching(dx, dy, nb, 1.5)}


def option_b_decision(product: dict) -> dict:
    """Spec v1.1 A.1/A.2 from a builder product: per-band flags and the clump verdict (coverage part)."""
    out = {"hole_in_ellipse_bands": [], "map_edge_bands": [], "no_valid_bands": [], "incomplete_bands": []}
    for b in BANDS:
        bi = product["binfo"][b]
        if bi["n_valid"] == 0:
            out["no_valid_bands"].append(b)
            continue
        if bi["n_invalid"] > 0:
            out["incomplete_bands"].append(b)
        if bi["n_invalid_ellipse"] > 0:
            out["hole_in_ellipse_bands"].append(b)
        if bi["n_edge"] > 0:
            out["map_edge_bands"].append(b)
    out["strict_coverage"] = not (out["incomplete_bands"] or out["no_valid_bands"])
    out["B_coverage"] = not (out["hole_in_ellipse_bands"] or out["map_edge_bands"] or out["no_valid_bands"])
    return out


def fits_header_cards_for_b(product: dict, b: int) -> dict:
    bi = product["binfo"][b]
    return {"MAPRULE": (bi["map_rule"], "complete_nearest|B_order|none"),
            "NINVALID": (bi["n_invalid"], "invalid grid pixels of 2500"),
            "NINVELL": (bi["n_invalid_ellipse"], "invalid, inside FWHM ellipse"),
            "NEDGE": (bi["n_edge"], "invalid, tied to map exterior"),
            "NINTER": (bi["n_interior"], "invalid, interior holes"),
            "FILLFRAC": (bi["n_invalid"] / NTOT, "fraction a model input fills")}


def write_option_b_fits(product: dict, path: Path, policy_sha: str, policy11_sha: str, status: str,
                        reasons: List[str], section: str, section_pass: bool,
                        orig_units: Dict[int, str], conv_factor: Dict[int, float],
                        verdict: Optional[dict] = None) -> None:
    """The pilot FITS layout (adapted from ``cutout_lib.write_clump_fits``): PRIMARY metadata,
    B70..B500 float32 MJy/sr unsubtracted with NaN where invalid, M70..M500 uint8,
    ELLIPSE, BKGMASK; CHECKSUM/DATASUM in every HDU.  Extra cards record the option-B
    quantities.  Pixels are never filled in the file."""
    w = product["wcs"]
    wh = w.to_header()
    prim = fits.Header()
    prim["CLUMPID"] = (product["clump_id"], "accepted parent clump id")
    prim["GLON"] = (product["lon"], "deg, PMW centre = tangent point")
    prim["GLAT"] = (product["lat"], "deg, PMW centre = tangent point")
    prim["FWHMA"] = (product["A"], "arcsec, full FWHM, catalogue order")
    prim["FWHMB"] = (product["B"], "arcsec, full FWHM, catalogue order")
    prim["PA"] = (product["PA"], "deg, raw catalogue PA")
    prim["PACONV"] = "A axis at PA CCW from Galactic west toward north"
    prim["FOV"] = (L.FIELD, "arcsec, square field")
    prim["NPIX"] = (NPIX, "pixels per side")
    prim["PIXSCALE"] = (L.PIXSCALE, "arcsec per pixel, same for all bands")
    prim["ORIENT"] = "Galactic north up, west right (CDELT1<0)"
    prim["POLICY"] = "image_cutout_policy_v1 + v1.1 (option B)"
    prim["POLSHA"] = policy_sha
    prim["POLSHA11"] = policy11_sha
    prim["STATUS"] = status
    prim["REASONS"] = ";".join(reasons) if reasons else "none"
    prim["SECTION"] = section
    prim["SECTPASS"] = bool(section_pass)
    prim["NOSTITCH"] = (True, "each band from one source map only")
    prim["UNSUBTR"] = (True, "stored pixels are NOT background subtracted")
    prim["NOFILL"] = (True, "NaN kept; fill only in model_input")
    if verdict is not None:
        prim["INCL_A"] = (bool(verdict.get("strict_coverage")), "strict: all bands complete")
        prim["INCL_B"] = (bool(verdict.get("B_coverage")), "option B coverage rule")
    prim["NNBCENT"] = (product["n_centres_in_field"], "other parent centres in field")
    prim["NNBREACH"] = (product["n_reaching_field"], "other parents reaching the field")
    prim["BUNIT"] = "MJy/sr"
    hdus = [fits.PrimaryHDU(header=prim)]
    for b in BANDS:
        res = product["bands"][b]
        h = fits.Header(wh)
        h["BUNIT"] = "MJy/sr"
        h["ORIGUNIT"] = orig_units[b]
        if b in L.SUBTRACT_BANDS:
            h["CONVFAC"] = (conv_factor[b], "Jy/pix->MJy/sr, applied pre-interp")
        h["BAND"] = (b, "wavelength, micron")
        h["RESAMP"] = "bilinear"
        h["BANDSTAT"] = res.status
        h["NSRCMAP"] = (1 if res.tile is not None else 0, "number of source maps used")
        h["SRCFILE"] = res.tile.image_path.name if res.tile is not None else "NONE"
        h["SRCCOV"] = res.tile.coverage_path.name if res.tile is not None else "NONE"
        h["SRCFLD"] = (L._hval(res.tile.longitude) if res.tile is not None else None,
                       "nominal field longitude, deg")
        h["NVALID"] = (res.n_valid, "valid pixels of 2500")
        h["UNIONOK"] = (res.union_complete, "union of maps would be complete")
        for k, (v, c) in fits_header_cards_for_b(product, b).items():
            h[k] = (v, c)
        est = product["bkg"][b]["1p5"]
        h["BKGVAL"] = (L._hval(est["value"]), "bkg: clipped median, 1.5x mask")
        h["BKGSIG"] = (L._hval(est["scatter"]), "robust scatter of kept pixels")
        h["BKGNPIX"] = (est["n_input"], "eligible bkg pixels before clip")
        h["BKGNKEEP"] = (est["n_kept"], "pixels kept after sigma clipping")
        h["BKGOK"] = (bool(est["sufficient"]), ">=500 eligible pixels")
        h["SUBTRACT"] = (b in L.SUBTRACT_BANDS, "subtract bkg at model-input time")
        hdus.append(fits.ImageHDU(data=res.img.astype(np.float32), header=h, name=f"B{b}"))
    for b in BANDS:
        res = product["bands"][b]
        h = fits.Header(wh)
        h["BUNIT"] = "boolean"
        h["MASKDEF"] = "1 = valid (weight>=1-1e-6 and finite); equals isfinite(B)"
        hdus.append(fits.ImageHDU(data=res.mask.astype(np.uint8), header=h, name=f"M{b}"))
    h = fits.Header(wh)
    h["BUNIT"] = "boolean"
    h["MASKDEF"] = "1 = pixel centre inside target FWHM ellipse"
    hdus.append(fits.ImageHDU(data=product["ellipse"].astype(np.uint8), header=h, name="ELLIPSE"))
    h = fits.Header(wh)
    h["BUNIT"] = "boolean"
    h["MASKDEF"] = "1 = eligible background pixel, geometry only (spec s.6)"
    h["BKGSCALE"] = (1.5, "ellipse scale for target and other parents")
    hdus.append(fits.ImageHDU(data=product["geoms"]["1p5"].astype(np.uint8), header=h, name="BKGMASK"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fits.HDUList(hdus).writeto(tmp, overwrite=True, checksum=True)
    tmp.replace(path)


# ----------------------------------------------------------------------------
# Misc helpers
# ----------------------------------------------------------------------------
def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def atomic_to_csv(df: pd.DataFrame, path: Path, **kw) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp" + "".join(path.suffixes[-1:]))
    df.to_csv(tmp, index=False, **kw)
    tmp.replace(path)


def exact_ci(k: int, n: int, level: float = 0.95) -> Tuple[float, float]:
    """Clopper-Pearson exact binomial interval."""
    from scipy import stats
    if n == 0:
        return (float("nan"), float("nan"))
    ci = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=level, method="exact")
    return float(ci.low), float(ci.high)


def sha256_file(path: Path) -> str:
    return L.sha256_file(Path(path))


def json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def load_components() -> pd.DataFrame:
    return pd.read_csv(COMPONENTS_CSV)


def zero_buffer_membership() -> pd.DataFrame:
    """ids of the 17,505 zero-buffer set and their partition (ids files only, no labels)."""
    frames = []
    for split in ("train", "validation", "test"):
        ids = pd.read_csv(L.V2_OUT / f"ids_{split}_buffer_0arcmin.csv", usecols=["clump_id"])
        ids["zero_buffer_partition"] = split
        frames.append(ids)
    out = pd.concat(frames, ignore_index=True)
    if len(out) != 17505 or out.clump_id.duplicated().any():
        raise ValueError(f"expected 17,505 unique zero-buffer ids, got {len(out)}")
    return out


def v1_incomplete_ids() -> np.ndarray:
    """The 47 clumps whose November v1 cutouts were incomplete (``all5valid`` false)."""
    m = pd.read_csv(L.V1_MANIFEST, usecols=["clump_id", "all5valid"])
    ok = m.all5valid.astype(str).str.lower().eq("true")
    return m.clump_id[~ok].to_numpy()
