#!/usr/bin/env python3
"""Shared library for the Hi-GAL 150-arcsec image-cutout pilot (policy v1).

Implements ``Policies/image_cutout_policy_v1.md`` (sections cited as "spec s.N").
Nothing here writes outside the run directory except an optional tile-mask cache
whose location is chosen by the caller.

Credit and reuse
----------------
* ``Runs/2026-11-15_spatial_datasets_v1/scripts/build_cutouts.py`` (v1): the tile
  index (``make_tile_index``), the PACS Jy/pixel -> MJy/sr conversion, the
  ellipse bounding half-width and the bilinear-sampler convention (coverage
  weight >= 1 - 1e-6, ``map_coordinates`` order 1, constant mode) are imported
  or adapted from v1.  The v1 file is loaded by path and never modified.
* ``Runs/2026-11-15_spatial_datasets_v1/scripts/build_splits.py`` (v1): the
  section rule (validation [10,17), train [17,47), test [47,60]) and the
  conservative "support lies inside the section" rule are adapted in
  ``assign_section`` / ``support_within_section``.

Conventions
-----------
* Image arrays are indexed ``[y, x]``.  ``x`` increases to the right = Galactic
  WEST (``CDELT1 < 0``), ``y`` increases upward = Galactic NORTH (``CDELT2 > 0``).
* Grid: 50 x 50 pixels of 3.0 arcsec.  Pixel edges span exactly 150 arcsec; the
  tangent point (catalogue position) is the grid centre, FITS ``CRPIX = 25.5``
  (0-based pixel coordinate 24.5).
* Ellipse: full FWHM axes A, B in catalogue order; the A axis lies at ``PA``
  counter-clockwise from Galactic west toward Galactic north.
  ``u = dx cos P + dy sin P`` (along A), ``v = -dx sin P + dy cos P`` (along B),
  inside when ``(u/(s A/2))^2 + (v/(s B/2))^2 <= 1`` for scale ``s``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
SPEC_PATH = ROOT / "Policies/image_cutout_policy_v1.md"
V1_RUN = ROOT / "Runs/2026-11-15_spatial_datasets_v1"
V1_SCRIPT = V1_RUN / "scripts/build_cutouts.py"
V1_MANIFEST = V1_RUN / "outputs/footprint_coverage_manifest.csv"
V1_CUTOUTS = V1_RUN / "outputs/cutouts"
PARENT_CSV = ROOT / (
    "Maps & Catalog/Data Exploration and Visualization Scripts/"
    "Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv"
)
V2_OUT = ROOT / "Runs/2026-11-21_model_ready_assembly_v2/outputs"

SEED = 20261125
BANDS = (70, 160, 250, 350, 500)
SUBTRACT_BANDS = (70, 160)          # spec s.6: subtract at 70 and 160 um only
NPIX = 50
PIXSCALE = 3.0                       # arcsec
FIELD = NPIX * PIXSCALE              # 150 arcsec
HALF = FIELD / 2.0                   # 75 arcsec
CENTRE_PIX = (NPIX - 1) / 2.0        # 24.5 (0-based)
WEIGHT_MIN = 1.0 - 1.0e-6            # spec s.5 validity threshold
MIN_BKG_PIXELS = 500                 # spec s.6
PEAK_FLAG_ARCSEC = 15.0              # spec s.10
SECTION_BOUNDS = {"validation": (10.0, 17.0, False),
                  "train": (17.0, 47.0, False),
                  "test": (47.0, 60.0, True)}


# ----------------------------------------------------------------------------
# v1 import
# ----------------------------------------------------------------------------
_V1 = None


def load_v1():
    """Load the frozen v1 builder module by path (read-only reuse)."""
    global _V1
    if _V1 is None:
        spec = importlib.util.spec_from_file_location("v1_build_cutouts", V1_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["v1_build_cutouts"] = mod
        spec.loader.exec_module(mod)
        _V1 = mod
    return _V1


def guard_arcsec() -> float:
    """v1 interpolation guard: 1.5 * sqrt(2) * largest native pixel (14 arcsec) = 29.698."""
    v1 = load_v1()
    return 1.5 * math.sqrt(2.0) * max(spec[0] for spec in v1.SPECS.values())


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Parents, sections, support bounds
# ----------------------------------------------------------------------------
def load_parents(path: Path = PARENT_CSV) -> pd.DataFrame:
    """All accepted parents (17,596). Returns the columns the pipeline needs."""
    cols = ["clump_id", "pmw_glon_deg", "pmw_glat_deg", "FWHMA", "FWHMB", "PA"]
    df = pd.read_csv(path, usecols=cols)
    df["clump_id"] = df["clump_id"].astype(int)
    if len(df) != 17596 or df.clump_id.nunique() != 17596:
        raise ValueError(f"expected 17,596 unique parents, got {len(df)}")
    return df.sort_values("clump_id").reset_index(drop=True)


def assign_section(lon: float) -> str:
    """Centre rule (adapted from v1 build_splits): validation [10,17), train [17,47), test [47,60]."""
    if not np.isfinite(lon):
        return "outside"
    if 10 <= lon < 17:
        return "validation"
    if 17 <= lon < 47:
        return "train"
    if 47 <= lon <= 60:
        return "test"
    return "outside"


def support_within_section(section: str, lon_min: float, lon_max: float) -> bool:
    """Whole conservative support inside the centre's section (adapted from v1)."""
    if section not in SECTION_BOUNDS or not (np.isfinite(lon_min) and np.isfinite(lon_max)):
        return False
    lo, hi, include_hi = SECTION_BOUNDS[section]
    return bool(lon_min >= lo and (lon_max <= hi if include_hi else lon_max < hi))


def support_bounds(lon: np.ndarray, lat: np.ndarray,
                   half_arcsec: float = HALF, guard: Optional[float] = None
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised conservative support box: 150" square + 29.7" guard (spec s.9).

    Same construction as v1: four corners at distance sqrt(2)*(half+guard) on
    position angles 45/135/225/315 deg (north through east) from the centre.
    """
    if guard is None:
        guard = guard_arcsec()
    lon = np.atleast_1d(np.asarray(lon, float))
    lat = np.atleast_1d(np.asarray(lat, float))
    n = lon.size
    pas = np.tile(np.array([45.0, 135.0, 225.0, 315.0]), n)
    centre = SkyCoord(l=np.repeat(lon, 4) * u.deg, b=np.repeat(lat, 4) * u.deg, frame="galactic")
    corners = centre.directional_offset_by(pas * u.deg,
                                           math.sqrt(2.0) * (half_arcsec + guard) * u.arcsec)
    cl = np.asarray(corners.l.deg).reshape(n, 4)
    cb = np.asarray(corners.b.deg).reshape(n, 4)
    return cl.min(1), cl.max(1), cb.min(1), cb.max(1)


# ----------------------------------------------------------------------------
# Grid and ellipse geometry
# ----------------------------------------------------------------------------
def grid_wcs(lon: float, lat: float) -> WCS:
    """Shared 50 x 50 x 3" Galactic TAN grid, tangent point at the grid centre."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["GLON-TAN", "GLAT-TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crval = [float(lon), float(lat)]
    w.wcs.crpix = [(NPIX + 1) / 2.0, (NPIX + 1) / 2.0]
    w.wcs.cdelt = [-PIXSCALE / 3600.0, PIXSCALE / 3600.0]
    return w


def pixel_offsets() -> Tuple[np.ndarray, np.ndarray]:
    """Pixel-centre offsets (dx_west, dy_north) in arcsec from the grid centre; arrays [y, x]."""
    ix = (np.arange(NPIX) - CENTRE_PIX) * PIXSCALE
    dx, dy = np.meshgrid(ix, ix)          # dx varies along x (columns), dy along y (rows)
    return dx, dy


def grid_lonlat(w: WCS) -> Tuple[np.ndarray, np.ndarray]:
    """Galactic (l, b) of all 2500 pixel centres, shape (50, 50)."""
    yy, xx = np.mgrid[0:NPIX, 0:NPIX]
    lg, bg = w.pixel_to_world_values(xx, yy)
    return np.asarray(lg, float), np.asarray(bg, float)


def ellipse_inside(dx: np.ndarray, dy: np.ndarray, a_fwhm: float, b_fwhm: float,
                   pa_deg: float, scale: float = 1.0, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    """Membership in the (scaled) FWHM ellipse centred at (cx, cy); axes [west, north] arcsec."""
    if not (np.isfinite(a_fwhm) and np.isfinite(b_fwhm) and np.isfinite(pa_deg)):
        raise ValueError("ellipse geometry must be finite")
    p = math.radians(pa_deg % 180.0)
    x = np.asarray(dx, float) - cx
    y = np.asarray(dy, float) - cy
    along_a = x * math.cos(p) + y * math.sin(p)
    along_b = -x * math.sin(p) + y * math.cos(p)
    a, b = scale * a_fwhm / 2.0, scale * b_fwhm / 2.0
    return (along_a / a) ** 2 + (along_b / b) ** 2 <= 1.0 + 1e-12


def ellipse_halfwidth(a_fwhm: float, b_fwhm: float, pa_deg: float, scale: float = 1.0) -> float:
    """Half-width of the axis-aligned square enclosing the scaled ellipse (v1 formula)."""
    p = math.radians(pa_deg % 180.0)
    a, b = scale * a_fwhm / 2.0, scale * b_fwhm / 2.0
    return max(math.hypot(a * math.cos(p), b * math.sin(p)),
               math.hypot(a * math.sin(p), b * math.cos(p)))


def ellipse_halfwidth_array(a_fwhm, b_fwhm, pa_deg, scale: float = 1.0) -> np.ndarray:
    """Vectorised ``ellipse_halfwidth``."""
    p = np.radians(np.asarray(pa_deg, float) % 180.0)
    a, b = scale * np.asarray(a_fwhm, float) / 2.0, scale * np.asarray(b_fwhm, float) / 2.0
    return np.maximum(np.hypot(a * np.cos(p), b * np.sin(p)), np.hypot(a * np.sin(p), b * np.cos(p)))


def neighbour_table(parents: pd.DataFrame, clump_id: int, w: WCS) -> pd.DataFrame:
    """Other parents with centres projected onto this clump's grid.

    Columns: clump_id, dx (arcsec west), dy (arcsec north), A, B, PA, hw15 (bounding
    half-width of the 1.5x ellipse).  Only parents that could reach the field (bounding
    box of the 1.5x ellipse) are returned; the sign convention is x = west, y = north.
    """
    lon = parents.pmw_glon_deg.to_numpy()
    lat = parents.pmw_glat_deg.to_numpy()
    x, y = w.wcs_world2pix(lon, lat, 0)
    dx = (np.asarray(x) - CENTRE_PIX) * PIXSCALE
    dy = (np.asarray(y) - CENTRE_PIX) * PIXSCALE
    a = parents.FWHMA.to_numpy()
    b = parents.FWHMB.to_numpy()
    pa = parents.PA.to_numpy()
    hw = ellipse_halfwidth_array(np.where(np.isfinite(a), a, 0.0), np.where(np.isfinite(b), b, 0.0),
                                 np.where(np.isfinite(pa), pa, 0.0), 1.5)
    ok = (parents.clump_id.to_numpy() != clump_id) & np.isfinite(dx) & np.isfinite(dy)
    near = ok & (np.abs(dx) <= HALF + hw) & (np.abs(dy) <= HALF + hw)
    out = pd.DataFrame({"clump_id": parents.clump_id.to_numpy()[near], "dx": dx[near],
                        "dy": dy[near], "A": a[near], "B": b[near], "PA": pa[near],
                        "hw15": hw[near]})
    return out.reset_index(drop=True)


def background_geometry(dx: np.ndarray, dy: np.ndarray, target: Tuple[float, float, float],
                        neighbours: Optional[pd.DataFrame], scale: float = 1.5,
                        mask_neighbours: bool = True) -> np.ndarray:
    """Eligible-background pixels, geometry part of spec s.6 (validity is applied per band).

    True = outside the target ellipse scaled by ``scale`` and (optionally) outside the
    same scaled ellipse of every other parent in ``neighbours``.
    """
    a, b, pa = target
    elig = ~ellipse_inside(dx, dy, a, b, pa, scale)
    if mask_neighbours and neighbours is not None:
        for r in neighbours.itertuples(index=False):
            elig &= ~ellipse_inside(dx, dy, r.A, r.B, r.PA, scale, cx=r.dx, cy=r.dy)
    return elig


def neighbours_reaching(dx, dy, neighbours: Optional[pd.DataFrame], scale: float = 1.5) -> int:
    """Number of other parents whose scaled ellipse contains at least one pixel centre."""
    if neighbours is None or len(neighbours) == 0:
        return 0
    n = 0
    for r in neighbours.itertuples(index=False):
        if ellipse_inside(dx, dy, r.A, r.B, r.PA, scale, cx=r.dx, cy=r.dy).any():
            n += 1
    return n


def centres_in_field(neighbours: Optional[pd.DataFrame]) -> int:
    """Number of other parent *centres* inside the 150" square (|dx|,|dy| <= 75)."""
    if neighbours is None or len(neighbours) == 0:
        return 0
    return int(((neighbours.dx.abs() <= HALF) & (neighbours.dy.abs() <= HALF)).sum())


# ----------------------------------------------------------------------------
# Background estimator (spec s.6)
# ----------------------------------------------------------------------------
MAD_SCALE = 1.4826


def robust_scatter(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if x.size == 0:
        return float("nan")
    med = np.median(x)
    return float(MAD_SCALE * np.median(np.abs(x - med)))


def clipped_median(x: np.ndarray, nsigma: float = 3.0, maxiter: int = 5) -> dict:
    """3-sigma clipped median, at most five iterations (spec s.6).

    sigma is the robust scatter 1.4826*MAD of the currently kept sample; the kept set
    only shrinks.  Returns estimate, robust scatter of the final kept sample, number of
    eligible input pixels (``n_input``), number kept and iterations used.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n_in = int(x.size)
    if n_in == 0:
        return {"value": float("nan"), "scatter": float("nan"), "n_input": 0, "n_kept": 0, "n_iter": 0}
    keep = np.ones(n_in, bool)
    n_iter = 0
    for _ in range(maxiter):
        med = np.median(x[keep])
        sig = robust_scatter(x[keep])
        new_keep = keep & (np.abs(x - med) <= nsigma * sig)
        n_iter += 1
        if new_keep.sum() == keep.sum():
            break
        keep = new_keep
        if keep.sum() == 0:      # cannot happen (median element always kept) but be safe
            keep = np.ones(n_in, bool)
            break
    kept = x[keep]
    return {"value": float(np.median(kept)), "scatter": robust_scatter(kept),
            "n_input": n_in, "n_kept": int(kept.size), "n_iter": n_iter}


def background_estimate(img: np.ndarray, valid: np.ndarray, geom: np.ndarray,
                        min_pixels: int = MIN_BKG_PIXELS) -> dict:
    """Background of one band: eligible = geometry & valid & finite.

    If fewer than ``min_pixels`` eligible pixels remain the estimate is withheld
    (``sufficient=False``, value NaN) -- no extrapolation (spec s.6).
    """
    sel = geom & valid & np.isfinite(img)
    est = clipped_median(img[sel])
    est["sufficient"] = bool(est["n_input"] >= min_pixels)
    if not est["sufficient"]:
        est = dict(est, value=float("nan"), scatter=float("nan"))
    return est


# ----------------------------------------------------------------------------
# Invalid-region classification (spec s.5)
# ----------------------------------------------------------------------------
def classify_invalid(invalid: np.ndarray) -> dict:
    """Hole-vs-edge classification of the invalid pixels of one cutout band.

    Connected components (8-connectivity) of the invalid mask.  A component that
    contains any pixel of the outermost ring of the cutout is ``edge``; one fully
    enclosed by valid pixels is an ``interior_hole``.  Class: none | edge |
    interior_hole | edge_and_hole.
    """
    invalid = np.asarray(invalid, bool)
    if not invalid.any():
        return {"class": "none", "n_components": 0, "n_edge_components": 0,
                "n_hole_components": 0, "n_edge_pixels": 0, "n_hole_pixels": 0}
    lab, n = ndi.label(invalid, structure=np.ones((3, 3), int))
    ring = np.zeros_like(invalid)
    ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
    edge_labels = set(np.unique(lab[ring & invalid]).tolist()) - {0}
    sizes = ndi.sum(invalid, lab, index=np.arange(1, n + 1))
    n_edge_px = int(sum(sizes[i - 1] for i in edge_labels))
    n_hole_px = int(invalid.sum()) - n_edge_px
    n_edge, n_hole = len(edge_labels), n - len(edge_labels)
    if n_edge and n_hole:
        cls = "edge_and_hole"
    elif n_edge:
        cls = "edge"
    else:
        cls = "interior_hole"
    return {"class": cls, "n_components": int(n), "n_edge_components": n_edge,
            "n_hole_components": n_hole, "n_edge_pixels": n_edge_px, "n_hole_pixels": n_hole_px}


# ----------------------------------------------------------------------------
# Sources: tile index, validity cache, sampler
# ----------------------------------------------------------------------------
def tile_key(tile) -> str:
    return tile.image_path.stem


def _read_raw(tile):
    """Raw (unconverted) science image (DS9-ready, as in v1) as float32."""
    with fits.open(tile.image_path, memmap=False) as hd:
        return np.asarray(hd[0].data, dtype=np.float32)


def compute_valid_mask(image_path: Path, coverage_path: Path, check_wcs_tolerance_arcsec: float = 1e-3
                       ) -> Tuple[np.ndarray, dict]:
    """valid = (coverage > 0) & isfinite(image), exactly the v1 definition.

    Also verifies that the science and coverage WCS agree and compares the DS9-ready
    science image with the 'image' extension of the gzipped source (bit-identical?).
    """
    with fits.open(image_path, memmap=False) as hd:
        data = np.asarray(hd[0].data, dtype=np.float32)
        hdr = hd[0].header.copy()
    with fits.open(coverage_path, memmap=False) as hd:
        cov = np.asarray(hd["coverage"].data)
        cov_hdr = hd["coverage"].header.copy()
        gz_img = np.asarray(hd["image"].data, dtype=np.float32)
    if cov.shape != data.shape:
        raise ValueError(f"science/coverage shape mismatch: {image_path}")
    w1, w2 = WCS(hdr).celestial, WCS(cov_hdr).celestial
    ix = np.array([0.0, data.shape[1] - 1.0, data.shape[1] - 1.0, 0.0])
    iy = np.array([0.0, 0.0, data.shape[0] - 1.0, data.shape[0] - 1.0])
    s1, s2 = w1.pixel_to_world(ix, iy), w2.pixel_to_world(ix, iy)
    if float(np.max(s1.separation(s2).arcsec)) > check_wcs_tolerance_arcsec:
        raise ValueError(f"science/coverage WCS mismatch: {image_path}")
    finite_data = np.isfinite(data)
    valid = (cov > 0) & finite_data
    same = bool(np.array_equal(gz_img, data, equal_nan=True))
    meta = {
        "shape": list(data.shape),
        "n_pixels": int(data.size),
        "n_valid": int(valid.sum()),
        "n_image_nan": int((~finite_data).sum()),
        "n_cov_zero": int((cov == 0).sum()),
        "n_cov_nan": int(np.isnan(cov).sum()),
        "n_cov_pos_image_nan": int(((cov > 0) & ~finite_data).sum()),
        "n_cov_zero_image_finite": int(((cov <= 0) & finite_data).sum()),
        "ds9_image_equals_gz_image": same,
        "image_path": str(image_path), "coverage_path": str(coverage_path),
    }
    return valid, meta


def _mask_cache_file(cache_dir: Path, tile) -> Path:
    return Path(cache_dir) / f"valid_{tile_key(tile)}.npz"


def _signature(tile) -> str:
    out = []
    for p in (tile.image_path, tile.coverage_path):
        st = Path(p).stat()
        out.append(f"{Path(p).name}:{st.st_size}:{st.st_mtime_ns}")
    return "|".join(out)


def _worker_compute(args):
    image_path, coverage_path, out_file, signature = args
    valid, meta = compute_valid_mask(Path(image_path), Path(coverage_path))
    packed = np.packbits(valid.ravel())
    np.savez(out_file, packed=packed, shape=np.array(valid.shape),
             meta=json.dumps(meta), signature=signature)
    return out_file, meta


def precompute_valid_masks(index: Dict[int, List], cache_dir: Path, workers: int = 8,
                           verbose: bool = True) -> None:
    """Fill the per-tile validity cache (gzipped coverage reads are slow: ~13 s per PACS tile)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for band in BANDS:
        for tile in index[band]:
            f = _mask_cache_file(cache_dir, tile)
            sig = _signature(tile)
            if f.exists():
                try:
                    with np.load(f) as z:
                        if str(z["signature"]) == sig:
                            continue
                except Exception:
                    pass
            todo.append((str(tile.image_path), str(tile.coverage_path), str(f), sig))
    if not todo:
        return
    if verbose:
        print(f"[cache] computing {len(todo)} tile validity masks with {workers} workers", flush=True)
    if workers <= 1:
        for a in todo:
            _worker_compute(a)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            for i, (f, meta) in enumerate(pool.imap_unordered(_worker_compute, todo), 1):
                if verbose and (i % 10 == 0 or i == len(todo)):
                    print(f"[cache] {i}/{len(todo)}", flush=True)


def load_valid_mask(tile, cache_dir: Path) -> Tuple[np.ndarray, dict]:
    f = _mask_cache_file(cache_dir, tile)
    if not f.exists():
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        valid, meta = compute_valid_mask(tile.image_path, tile.coverage_path)
        np.savez(f, packed=np.packbits(valid.ravel()), shape=np.array(valid.shape),
                 meta=json.dumps(meta), signature=_signature(tile))
        return valid, meta
    with np.load(f) as z:
        shape = tuple(int(s) for s in z["shape"])
        packed = z["packed"]
        meta = json.loads(str(z["meta"]))
    valid = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)
    return valid, meta


class TileStore:
    """LRU store of (science float32 in MJy/sr with 0 where invalid, validity float32).

    Semantics follow v1: invalid samples are zero-filled only *inside* the interpolation
    arrays; the sampler divides by the interpolated validity weight and the output keeps
    NaN wherever the weight is below ``1 - 1e-6`` (spec s.5).
    """

    def __init__(self, cache_dir: Path, max_open: int = 10):
        self.cache_dir = Path(cache_dir)
        self.max_open = max_open
        self.items: "OrderedDict[str, Tuple[np.ndarray, np.ndarray]]" = OrderedDict()
        self.meta: Dict[str, dict] = {}

    def get(self, tile) -> Tuple[np.ndarray, np.ndarray]:
        key = tile_key(tile)
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        valid, meta = load_valid_mask(tile, self.cache_dir)
        self.meta[key] = meta
        data = _read_raw(tile)
        if tile.band in (70, 160):
            data, _, _ = load_v1().convert_pacs_to_surface_brightness(data, tile.wcs)
        data = np.where(valid, data, 0.0).astype(np.float32, copy=False)
        self.items[key] = (data, valid.astype(np.float32))
        while len(self.items) > self.max_open:
            self.items.popitem(last=False)
        return self.items[key]

    def valid(self, tile) -> np.ndarray:
        return self.get(tile)[1] > 0.5


def bilinear_sample(data: np.ndarray, valid: np.ndarray, px: np.ndarray, py: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear sampling with a validity weight (v1 convention).

    Returns (image float32 with NaN where weight < 1-1e-6, good bool, weight float64).
    ``px, py`` are 0-based source pixel coordinates (same shape).
    """
    shp = px.shape
    coords = np.vstack([np.asarray(py, float).ravel(), np.asarray(px, float).ravel()])
    vals = map_coordinates(data, coords, order=1, mode="constant", cval=0.0,
                           prefilter=False, output=np.float64)
    wts = map_coordinates(valid, coords, order=1, mode="constant", cval=0.0,
                          prefilter=False, output=np.float64)
    good = wts >= WEIGHT_MIN
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    out[good] = vals[good] / wts[good]
    return out.astype(np.float32).reshape(shp), good.reshape(shp), wts.reshape(shp)


def galactic_to_tile_frame(l: np.ndarray, b: np.ndarray, frame_tile) -> Tuple[np.ndarray, np.ndarray]:
    """Convert Galactic to the (FK5 J2000) frame of the PACS/SPIRE tiles; degrees."""
    sky = SkyCoord(l=np.asarray(l) * u.deg, b=np.asarray(b) * u.deg, frame="galactic")
    from astropy.wcs.utils import wcs_to_celestial_frame
    fr = wcs_to_celestial_frame(frame_tile.wcs)
    c = sky.transform_to(fr)
    return np.asarray(c.spherical.lon.deg), np.asarray(c.spherical.lat.deg)


def tiles_share_frame(index: Dict[int, List]) -> bool:
    """True when every tile WCS is FK5 J2000 (so one coordinate conversion serves all)."""
    for band in index:
        for t in index[band]:
            if t.wcs.wcs.radesys != "FK5" or float(t.wcs.wcs.equinox) != 2000.0:
                return False
    return True


def tile_pixels(tile, ra: np.ndarray, dec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x, y = tile.wcs.wcs_world2pix(ra, dec, 0)
    return np.asarray(x), np.asarray(y)


def nearby_tiles(tiles: Sequence, lon: float, max_dlon: float = 4.0) -> List:
    return [t for t in tiles if abs(t.longitude - lon) <= max_dlon]


# ----------------------------------------------------------------------------
# Single-map band assembly (spec s.4, s.5): NEVER stitch
# ----------------------------------------------------------------------------
@dataclass
class Candidate:
    tile: object
    img: np.ndarray            # 50x50 float32, NaN where invalid
    good: np.ndarray           # 50x50 bool
    px: np.ndarray
    py: np.ndarray

    @property
    def n_valid(self) -> int:
        return int(self.good.sum())


@dataclass
class BandResult:
    band: int
    status: str                      # ok | no_single_map | partial
    img: np.ndarray                  # float32 50x50, NaN where invalid
    mask: np.ndarray                 # bool 50x50, == isfinite(img)
    tile: Optional[object]           # the single source map used (or None)
    n_valid: int
    union_complete: bool
    n_missing_everywhere: int
    n_candidates: int
    n_complete_candidates: int
    candidate_valid_counts: Dict[str, int] = field(default_factory=dict)
    px: Optional[np.ndarray] = None
    py: Optional[np.ndarray] = None


def sample_candidates(tiles: Sequence, store, ra: np.ndarray, dec: np.ndarray,
                      lon: float, max_dlon: float = 4.0) -> List[Candidate]:
    """Sample every nearby tile at the 2,500 grid points (ra/dec in the tile frame)."""
    out = []
    for tile in nearby_tiles(tiles, lon, max_dlon):
        px, py = tile_pixels(tile, ra, dec)
        ny, nx = tile.shape
        # skip tiles that cannot contribute any valid pixel (every point outside the array)
        if not (np.any((px >= 0) & (px <= nx - 1) & (py >= 0) & (py <= ny - 1))):
            continue
        data, valid = store.get(tile)
        img, good, _ = bilinear_sample(data, valid, px, py)
        out.append(Candidate(tile, img, good, px, py))
    return out


def assemble_band(band: int, candidates: Sequence[Candidate], lon: float,
                  n_total: int = NPIX * NPIX) -> BandResult:
    """Choose ONE source map for the band; never combine two maps.

    * Among maps with all pixels valid, use the one whose nominal longitude is nearest
      (ties: smaller nominal longitude) -> ``ok``.
    * Otherwise use the single map with the most valid pixels (ties: nearest longitude),
      NaN elsewhere.  ``no_single_map`` when the union of the candidate maps would be
      complete (the missing pixels exist in another map); ``partial`` when pixels are
      missing in every candidate map.
    """
    cands = list(candidates)
    counts = {tile_key(c.tile): c.n_valid for c in cands}
    union = np.zeros((NPIX, NPIX), bool)
    for c in cands:
        union |= c.good
    union_complete = bool(union.all())
    n_missing_everywhere = int((~union).sum())
    complete = [c for c in cands if c.n_valid == n_total]
    if complete:
        chosen = min(complete, key=lambda c: (abs(c.tile.longitude - lon), c.tile.longitude))
        status = "ok"
    elif cands and max(c.n_valid for c in cands) > 0:
        chosen = max(cands, key=lambda c: (c.n_valid, -abs(c.tile.longitude - lon), -c.tile.longitude))
        status = "no_single_map" if union_complete else "partial"
    else:
        chosen = None
        status = "partial"
    if chosen is None:
        img = np.full((NPIX, NPIX), np.nan, np.float32)
        mask = np.zeros((NPIX, NPIX), bool)
        return BandResult(band, status, img, mask, None, 0, union_complete, n_missing_everywhere,
                          len(cands), 0, counts)
    img = chosen.img.copy()
    mask = np.isfinite(img)
    assert np.array_equal(mask, chosen.good), "mask must equal finite pixels of the single source map"
    return BandResult(band, status, img, mask, chosen.tile, int(mask.sum()), union_complete,
                      n_missing_everywhere, len(cands), len(complete), counts, chosen.px, chosen.py)


# ----------------------------------------------------------------------------
# Per-clump product
# ----------------------------------------------------------------------------
def peak_offset_arcsec(img: np.ndarray, mask: np.ndarray) -> float:
    """Offset of the brightest valid pixel from the grid centre (arcsec).

    Subtracting a constant background never moves the peak, so this is the same
    before and after subtraction.
    """
    if not mask.any():
        return float("nan")
    flat = np.where(mask, img, -np.inf)
    j, i = np.unravel_index(int(np.argmax(flat)), flat.shape)
    return float(math.hypot(i - CENTRE_PIX, j - CENTRE_PIX) * PIXSCALE)


def band_background_set(img, mask, geoms: Dict[str, np.ndarray]) -> Dict[str, dict]:
    return {name: background_estimate(img, mask, g) for name, g in geoms.items()}


def build_clump_product(row, parents: pd.DataFrame, index: Dict[int, List], store,
                        ra_dec: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> dict:
    """Compute every array and statistic for one clump (no file output).

    ``row`` has clump_id, pmw_glon_deg, pmw_glat_deg, FWHMA, FWHMB, PA.
    ``index`` maps band -> list of tiles; ``store.get(tile)`` -> (data32, valid32).
    """
    cid = int(row["clump_id"])
    lon, lat = float(row["pmw_glon_deg"]), float(row["pmw_glat_deg"])
    A, B, PA = float(row["FWHMA"]), float(row["FWHMB"]), float(row["PA"])
    w = grid_wcs(lon, lat)
    lg, bg = grid_lonlat(w)
    if ra_dec is None:
        any_tile = index[BANDS[0]][0]
        ra, dec = galactic_to_tile_frame(lg, bg, any_tile)
    else:
        ra, dec = ra_dec
    dx, dy = pixel_offsets()

    ellipse = ellipse_inside(dx, dy, A, B, PA, 1.0)
    nb = neighbour_table(parents, cid, w)
    geoms = {
        "1p5": background_geometry(dx, dy, (A, B, PA), nb, 1.5, True),
        "2p0": background_geometry(dx, dy, (A, B, PA), nb, 2.0, True),
        "nonb": background_geometry(dx, dy, (A, B, PA), nb, 1.5, False),
    }
    bands: Dict[int, BandResult] = {}
    bkg: Dict[int, Dict[str, dict]] = {}
    stats: Dict[int, dict] = {}
    for band in BANDS:
        cands = sample_candidates(index[band], store, ra, dec, lon)
        res = assemble_band(band, cands, lon)
        bands[band] = res
        bkg[band] = band_background_set(res.img, res.mask, geoms)
        est = bkg[band]["1p5"]
        valid_vals = res.img[res.mask].astype(np.float64)
        neg_before = float(np.mean(valid_vals < 0)) if valid_vals.size else float("nan")
        if est["sufficient"] and valid_vals.size:
            neg_after = float(np.mean((valid_vals - est["value"]) < 0))
            n_neg_after = int(np.sum((valid_vals - est["value"]) < 0))
        else:
            neg_after, n_neg_after = float("nan"), -1
        stats[band] = {
            "valid_fraction": res.n_valid / (NPIX * NPIX),
            "invalid_inside_ellipse": int((ellipse & ~res.mask).sum()),
            "invalid_class": classify_invalid(~res.mask),
            "peak_offset_arcsec": peak_offset_arcsec(res.img, res.mask),
            "neg_fraction_before": neg_before,
            "neg_fraction_after": neg_after,
            "n_negative_after": n_neg_after,
            "peak_value": float(np.nanmax(res.img)) if res.mask.any() else float("nan"),
        }
    return {"clump_id": cid, "lon": lon, "lat": lat, "A": A, "B": B, "PA": PA, "wcs": w,
            "ellipse": ellipse, "geoms": geoms, "neighbours": nb, "bands": bands, "bkg": bkg,
            "stats": stats, "n_centres_in_field": centres_in_field(nb),
            "n_reaching_field": neighbours_reaching(dx, dy, nb, 1.5)}


def clump_status(product: dict) -> Tuple[str, List[str]]:
    """Clump-level status and reasons.  Priority: partial > no_single_map >
    background_insufficient > ok.  (Section support is a separate column.)"""
    reasons: List[str] = []
    st = {b: product["bands"][b].status for b in BANDS}
    for b in BANDS:
        if st[b] != "ok":
            reasons.append(f"{b}um:{st[b]}")
    insuff = [b for b in SUBTRACT_BANDS if not product["bkg"][b]["1p5"]["sufficient"]]
    for b in insuff:
        reasons.append(f"{b}um:background_insufficient")
    if any(s == "partial" for s in st.values()):
        status = "partial"
    elif any(s == "no_single_map" for s in st.values()):
        status = "no_single_map"
    elif insuff:
        status = "background_insufficient"
    else:
        status = "ok"
    return status, reasons


# ----------------------------------------------------------------------------
# FITS writing / reading helpers
# ----------------------------------------------------------------------------
def _hval(x):
    """Header-safe value: NaN/inf become None (undefined card)."""
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def write_clump_fits(product: dict, path: Path, policy_sha: str, status: str, reasons: List[str],
                     section: str, section_pass: bool, orig_units: Dict[int, str],
                     conv_factor: Dict[int, float]) -> None:
    w: WCS = product["wcs"]
    wh = w.to_header()
    prim = fits.Header()
    prim["CLUMPID"] = (product["clump_id"], "accepted parent clump id")
    prim["GLON"] = (product["lon"], "deg, PMW centre = tangent point")
    prim["GLAT"] = (product["lat"], "deg, PMW centre = tangent point")
    prim["FWHMA"] = (product["A"], "arcsec, full FWHM, catalogue order")
    prim["FWHMB"] = (product["B"], "arcsec, full FWHM, catalogue order")
    prim["PA"] = (product["PA"], "deg, raw catalogue PA")
    prim["PACONV"] = "A axis at PA CCW from Galactic west toward north"
    prim["FOV"] = (FIELD, "arcsec, square field")
    prim["NPIX"] = (NPIX, "pixels per side")
    prim["PIXSCALE"] = (PIXSCALE, "arcsec per pixel, same for all bands")
    prim["ORIENT"] = "Galactic north up, west right (CDELT1<0)"
    prim["POLICY"] = "image_cutout_policy_v1"
    prim["POLSHA"] = policy_sha
    prim["STATUS"] = status
    prim["REASONS"] = ";".join(reasons) if reasons else "none"
    prim["SECTION"] = section
    prim["SECTPASS"] = bool(section_pass)
    prim["NOSTITCH"] = (True, "each band from one source map only")
    prim["UNSUBTR"] = (True, "stored pixels are NOT background subtracted")
    prim["NNBCENT"] = (product["n_centres_in_field"], "other parent centres in field")
    prim["NNBREACH"] = (product["n_reaching_field"], "other parents reaching the field")
    prim["BUNIT"] = "MJy/sr"
    hdus = [fits.PrimaryHDU(header=prim)]
    for b in BANDS:
        res: BandResult = product["bands"][b]
        h = fits.Header(wh)
        h["BUNIT"] = "MJy/sr"
        h["ORIGUNIT"] = orig_units[b]
        if b in SUBTRACT_BANDS:
            h["CONVFAC"] = (conv_factor[b], "Jy/pix->MJy/sr, applied pre-interp")
        h["BAND"] = (b, "wavelength, micron")
        h["RESAMP"] = "bilinear"
        h["BANDSTAT"] = res.status
        h["NSRCMAP"] = (1 if res.tile is not None else 0, "number of source maps used")
        h["SRCFILE"] = res.tile.image_path.name if res.tile is not None else "NONE"
        h["SRCCOV"] = res.tile.coverage_path.name if res.tile is not None else "NONE"
        h["SRCFLD"] = (_hval(res.tile.longitude) if res.tile is not None else None,
                       "nominal field longitude, deg")
        h["NVALID"] = (res.n_valid, "valid pixels of 2500")
        h["UNIONOK"] = (res.union_complete, "union of maps would be complete")
        est = product["bkg"][b]["1p5"]
        h["BKGVAL"] = (_hval(est["value"]), "bkg: clipped median, 1.5x mask")
        h["BKGSIG"] = (_hval(est["scatter"]), "robust scatter of kept pixels")
        h["BKGNPIX"] = (est["n_input"], "eligible bkg pixels before clip")
        h["BKGNKEEP"] = (est["n_kept"], "pixels kept after sigma clipping")
        h["BKGOK"] = (bool(est["sufficient"]), ">=500 eligible pixels")
        h["SUBTRACT"] = (b in SUBTRACT_BANDS, "subtract bkg at model-input time")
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
    fits.HDUList(hdus).writeto(path, overwrite=True, checksum=True)


def array_hash(arrs: Sequence[np.ndarray]) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return h.hexdigest()
