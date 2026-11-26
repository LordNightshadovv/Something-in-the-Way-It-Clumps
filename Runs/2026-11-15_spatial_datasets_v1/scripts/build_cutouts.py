#!/usr/bin/env python3
"""Build five-band, same-sky-footprint cutouts around accepted Hi-GAL parents.

The output FITS arrays keep per-band native-ish sampling and surface-brightness
units.  Each band has its own WCS and finite-coverage mask; no normalization or
ellipse overlay is applied to the science values.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "Runs/2026-11-15_spatial_datasets_v1"
PARENT_CSV = ROOT / (
    "Maps & Catalog/Data Exploration and Visualization Scripts/"
    "Elia 2021 Molinari 2016 accepted parent clump table/"
    "higal_parent_clumps_v1.csv"
)
READY = ROOT / "Maps & Catalog/Map(DS9_Ready)"
PACS_MANIFEST = ROOT / "Maps & Catalog/Images/HiGAL_PACS_footprint/download_manifest.json"
SPIRE_MANIFEST = ROOT / "Maps & Catalog/Images/HiGAL_SPIRE_footprint/download_manifest.json"
SPECS = {
    70: (3.2, "Jy/pixel", "PACS"),
    160: (3.2, "Jy/pixel", "PACS"),
    250: (6.0, "MJy/sr", "SPIRE"),
    350: (10.0, "MJy/sr", "SPIRE"),
    500: (14.0, "MJy/sr", "SPIRE"),
}
BANDS = (70, 160, 250, 350, 500)
MANIFEST_FIELDS = [
    "clump_id", "glon_min_deg", "glon_max_deg", "glat_min_deg", "glat_max_deg",
    "cutout_file", "status", "all5valid", "valid_70um", "valid_160um",
    "valid_250um", "valid_350um", "valid_500um", "coverage_reason",
    "support_glon_min_deg", "support_glon_max_deg", "support_glat_min_deg",
    "support_glat_max_deg", "interpolation_guard_arcsec", "source_70um",
    "source_160um", "source_250um", "source_350um", "source_500um",
    "conversion_70um_jy_pixel_to_mjy_sr", "conversion_160um_jy_pixel_to_mjy_sr",
]


@dataclass
class Tile:
    band: int
    longitude: float
    image_path: Path
    coverage_path: Path
    wcs: WCS
    shape: Tuple[int, int]
    pixel_scale_arcsec: float


class TileCache:
    """Small LRU cache for science and coverage arrays."""
    def __init__(self, max_open: int = 15):
        self.max_open = max_open
        self.items: OrderedDict[str, Tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.validated: set[str] = set()

    def get(self, tile: Tile) -> Tuple[np.ndarray, np.ndarray]:
        key = str(tile.image_path)
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        with fits.open(tile.image_path, memmap=False) as hdus:
            data = np.asarray(hdus[0].data, dtype=np.float32)
        with fits.open(tile.coverage_path, memmap=False) as hdus:
            cov_hdu = hdus["coverage"]
            cov = np.asarray(cov_hdu.data)
            cov_header = cov_hdu.header.copy()
        if key not in self.validated:
            if cov.shape != data.shape or cov.shape != tile.shape:
                raise ValueError(f"science/coverage shape mismatch for {tile.image_path}")
            cov_wcs = WCS(cov_header).celestial
            ix = np.array([0.0, tile.shape[1] - 1.0, tile.shape[1] - 1.0, 0.0])
            iy = np.array([0.0, 0.0, tile.shape[0] - 1.0, tile.shape[0] - 1.0])
            science_sky = tile.wcs.pixel_to_world(ix, iy)
            coverage_sky = cov_wcs.pixel_to_world(ix, iy)
            if np.max(science_sky.separation(coverage_sky).arcsec) > 1e-3:
                raise ValueError(f"science/coverage WCS mismatch for {tile.image_path}")
            self.validated.add(key)
        finite_coverage = (cov > 0) & np.isfinite(data)
        if tile.band in (70, 160):
            data, _, _ = convert_pacs_to_surface_brightness(data, tile.wcs)
        data = np.where(finite_coverage, data, 0.0).astype(np.float32, copy=False)
        self.items[key] = (data, finite_coverage.astype(np.float32))
        while len(self.items) > self.max_open:
            self.items.popitem(last=False)
        return self.items[key]


def convert_pacs_to_surface_brightness(data: np.ndarray, wcs: WCS) -> Tuple[np.ndarray, float, float]:
    """Convert Jy/pixel to MJy/sr using nominal tangent-plane pixel area."""
    area_deg2 = abs(float(np.linalg.det(wcs.pixel_scale_matrix)))
    solid_angle_sr = area_deg2 * (math.pi / 180.0) ** 2
    factor = 1.0 / (solid_angle_sr * 1.0e6)
    return np.asarray(data, dtype=np.float32) * np.float32(factor), factor, solid_angle_sr


def ellipse_halfwidth_arcsec(a_fwhm: float, b_fwhm: float, pa_deg: float) -> float:
    """Half-width of the axis-aligned square enclosing the ellipse.

    ``pa_deg`` is the catalog's CuTEx first-width angle: CCW from Galactic
    west (the rightward image axis) toward north. A and B remain in catalog
    order; their FWHM semiaxes are A/2 and B/2, even when A < B.
    """
    if not (np.isfinite(a_fwhm) and np.isfinite(b_fwhm) and np.isfinite(pa_deg)):
        raise ValueError("ellipse geometry must be finite")
    if a_fwhm <= 0 or b_fwhm <= 0:
        raise ValueError("ellipse FWHM axes must be positive")
    p = math.radians(pa_deg % 180.0)
    a, b = a_fwhm / 2.0, b_fwhm / 2.0
    return max(math.hypot(a * math.cos(p), b * math.sin(p)),
               math.hypot(a * math.sin(p), b * math.cos(p)))


def galactic_wcs(lon: float, lat: float, halfwidth_arcsec: float,
                 native_scale_arcsec: float) -> Tuple[WCS, Tuple[int, int], float]:
    """Create an N-up, west-right Galactic TAN grid exactly within the square."""
    side = 2.0 * halfwidth_arcsec
    n = max(1, int(math.ceil(side / native_scale_arcsec)))
    scale = side / n
    w = WCS(naxis=2)
    w.wcs.ctype = ["GLON-TAN", "GLAT-TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crval = [lon, lat]
    w.wcs.crpix = [(n + 1.0) / 2.0, (n + 1.0) / 2.0]
    w.wcs.cdelt = [-scale / 3600.0, scale / 3600.0]
    return w, (n, n), scale


def footprint_bounds(wcs: WCS, shape: Tuple[int, int]) -> Tuple[float, float, float, float]:
    """Conservative Galactic lon/lat bounds of the pixel-edge rectangle."""
    ny, nx = shape
    x = np.array([-0.5, nx - 0.5, nx - 0.5, -0.5])
    y = np.array([-0.5, -0.5, ny - 0.5, ny - 0.5])
    lon, lat = wcs.pixel_to_world_values(x, y)
    lon = np.asarray(lon, float)
    # Keep the longitude interval local and non-wrapping for this 10-60 degree
    # project footprint.
    return float(lon.min()), float(lon.max()), float(np.min(lat)), float(np.max(lat))


def make_tile_index() -> Dict[int, List[Tile]]:
    pacs = json.loads(PACS_MANIFEST.read_text())
    spire = json.loads(SPIRE_MANIFEST.read_text())
    rows: Dict[int, List[dict]] = {70: [], 160: [], 250: [], 350: [], 500: []}
    for entry in pacs["files"]:
        rows[int(entry["band_um"])].append(entry)
    for entry in spire["files"]:
        rows[int(entry["wavelength_um"])].append(entry)
    result: Dict[int, List[Tile]] = {}
    for band, entries in rows.items():
        result[band] = []
        for entry in entries:
            lon = float(entry["longitude"])
            if band in (70, 160):
                image = Path(entry["ds9_path"])
                cov = ROOT / "Maps & Catalog/Images/HiGAL_PACS_footprint" / entry["path"]
            else:
                tag = "030" if abs(lon - 30.0) < 1e-6 else f"{lon:06.3f}"
                image = READY / f"HiGAL_l{tag}_{band}um_image.fits"
                cov = ROOT / "Maps & Catalog/Images/HiGAL_SPIRE_footprint" / entry["path"]
            if not image.exists():
                raise FileNotFoundError(f"missing DS9-ready input for {band}um tile {lon}: {image}")
            if not cov.exists():
                raise FileNotFoundError(f"missing coverage source for {band}um tile {lon}: {cov}")
            with fits.open(image, memmap=True) as hdus:
                hdr = hdus[0].header.copy()
                shape = (int(hdr["NAXIS2"]), int(hdr["NAXIS1"]))
            w = WCS(hdr).celestial
            result[band].append(Tile(band, lon, image, cov, w, shape, SPECS[band][0]))
    for band in BANDS:
        if len(result[band]) != 26:
            raise ValueError(f"expected 26 indexed tiles in {band}um, found {len(result[band])}")
    return result


def sample_tile(tile: Tile, cache: TileCache, lon_grid: np.ndarray,
                lat_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample one source tile; mask requires full finite support."""
    sky = SkyCoord(l=lon_grid * u.deg, b=lat_grid * u.deg, frame="galactic").icrs
    sx, sy = tile.wcs.world_to_pixel(sky)
    data, finite = cache.get(tile)
    coords = np.vstack([np.asarray(sy).ravel(), np.asarray(sx).ravel()])
    vals = map_coordinates(data, coords, order=1, mode="constant", cval=0.0,
                           prefilter=False).reshape(lon_grid.shape)
    weights = map_coordinates(finite, coords, order=1, mode="constant", cval=0.0,
                              prefilter=False).reshape(lon_grid.shape)
    good = weights >= (1.0 - 1e-6)
    out = np.full(lon_grid.shape, np.nan, dtype=np.float32)
    out[good] = vals[good] / weights[good]
    return out, good


def candidate_tiles(tiles: List[Tile], lon: float, lat: float,
                    halfwidth_arcsec: float, guard_arcsec: float) -> List[Tile]:
    """Order tiles by field longitude and remove clearly disjoint fields."""
    # Use the actual square corner radius plus the band-specific interpolation
    # guard. This avoids loading large unrelated maps while retaining boundary
    # tiles for a cutout that straddles a field edge.
    corners = SkyCoord(
        l=np.array([lon] * 4) * u.deg, b=np.array([lat] * 4) * u.deg,
        frame="galactic"
    ).directional_offset_by(
        np.array([45, 135, 225, 315]) * u.deg,
        math.sqrt(2.0) * (halfwidth_arcsec + guard_arcsec) * u.arcsec,
    ).icrs
    selected = []
    nearby = [t for t in tiles if abs(t.longitude - lon) <= 4.0]
    for tile in nearby:
        px, py = tile.wcs.world_to_pixel(corners)
        # Coordinate extrema of a small convex TAN square occur at its edges;
        # a two-pixel pad also accounts for bilinear interpolation contributors.
        if (np.max(px) >= -2 and np.min(px) <= tile.shape[1] + 1 and
                np.max(py) >= -2 and np.min(py) <= tile.shape[0] + 1):
            selected.append(tile)
    return sorted(selected, key=lambda tile: abs(tile.longitude - lon))


def cutout_one(row: dict, tiles: Dict[int, List[Tile]], cache: TileCache,
               outdir: Path) -> dict:
    cid = int(row["clump_id"])
    lon, lat = float(row["pmw_glon_deg"]), float(row["pmw_glat_deg"])
    a, b, pa = float(row["FWHMA"]), float(row["FWHMB"]), float(row["PA"])
    half = ellipse_halfwidth_arcsec(a, b, pa)
    path = outdir / f"clump_{cid:05d}.fits"
    primary = fits.Header()
    primary["CLUMPID"] = cid
    primary["GLON"] = lon
    primary["GLAT"] = lat
    primary["FWHMA"] = a
    primary["FWHMB"] = b
    primary["PA_RAW"] = pa
    primary["PA_CONV"] = "G3: CCW from Galactic west to north; A axis"
    primary["HALFW"] = (half, "Bounding-square halfwidth, arcsec")
    primary["BUNIT"] = "MJy/sr"
    primary["GRID"] = "per-band native-ish pixels, same Galactic TAN sky bounds"
    hdus = [fits.PrimaryHDU(header=primary)]
    valid_band: Dict[int, bool] = {}
    band_bounds: Dict[int, Tuple[float, float, float, float]] = {}
    used_tiles: Dict[int, List[str]] = {}
    conversion_factors: Dict[int, float] = {}
    max_guard = 0.0

    for band in BANDS:
        native, input_unit, instrument = SPECS[band]
        target_wcs, shape, scale = galactic_wcs(lon, lat, half, native)
        ny, nx = shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        lgrid, bgrid = target_wcs.pixel_to_world_values(xx, yy)
        output = np.full(shape, np.nan, dtype=np.float32)
        mask = np.zeros(shape, dtype=np.uint8)
        used = []
        band_guard = 1.5 * math.sqrt(2.0) * max(t.pixel_scale_arcsec for t in tiles[band])
        for tile in candidate_tiles(tiles[band], lon, lat, half, band_guard):
            sampled, good = sample_tile(tile, cache, lgrid, bgrid)
            take = good & (mask == 0)
            output[take] = sampled[take]
            mask[take] = 1
            if np.any(good):
                used.append(tile.image_path.name)
            if np.all(mask):
                break
        all_valid = bool(np.all(mask))
        valid_band[band] = all_valid
        used_tiles[band] = used
        bounds = footprint_bounds(target_wcs, shape)
        band_bounds[band] = bounds
        max_guard = max(max_guard, max(t.pixel_scale_arcsec for t in tiles[band]))
        hdu = fits.ImageHDU(data=output, header=target_wcs.to_header(), name=f"B{band}")
        hdu.header["BUNIT"] = "MJy/sr"
        hdu.header["ORIGUNIT"] = input_unit
        hdu.header["INSTRUME"] = instrument
        hdu.header["PIXSCL"] = (scale, "Output pixel scale, arcsec; exact same bounds")
        hdu.header["SRCPXSCL"] = (native, "Native pixel scale arcsec")
        hdu.header["RESAMP"] = "bilinear"
        if band in (70, 160):
            hdu.header["UNITCONV"] = "Jy/pixel->MJy/sr via WCS area"
            solid_angle_sr = abs(float(np.linalg.det(
                tiles[band][0].wcs.pixel_scale_matrix
            ))) * (math.pi / 180.0) ** 2
            factor = 1.0 / (solid_angle_sr * 1.0e6) if np.isfinite(solid_angle_sr) else float("nan")
            hdu.header["SRCSOL"] = (solid_angle_sr, "Input pixel solid angle sr")
            hdu.header["CONVFAC"] = (factor, "Multiply Jy/pixel by factor")
            conversion_factors[band] = factor
        else:
            conversion_factors[band] = 1.0
        hdu.header["COVEXT"] = f"M{band}"
        hdus.append(hdu)
        mhdu = fits.ImageHDU(data=mask, header=target_wcs.to_header(), name=f"M{band}")
        mhdu.header["BUNIT"] = "boolean"
        mhdu.header["MASKDEF"] = "1=all bilinear source support finite and covered"
        hdus.append(mhdu)

    # The requested grid has the same exact tangent-plane edge bounds for all
    # bands. Include all transformed corners to conservatively bound the sky.
    # Tiny sub-arcsecond numerical differences across WCS grids are absorbed by
    # the extrema over all five bands.
    all_bounds = [band_bounds[x] for x in BANDS]
    bounds = (min(x[0] for x in all_bounds), max(x[1] for x in all_bounds),
              min(x[2] for x in all_bounds), max(x[3] for x in all_bounds))
    all5 = all(valid_band.values())
    for hdu in hdus:
        if hdu.name == "PRIMARY":
            hdu.header["ALL5VAL"] = all5
            hdu.header["VALID70"] = valid_band[70]
            hdu.header["VALID160"] = valid_band[160]
            hdu.header["VALID250"] = valid_band[250]
            hdu.header["VALID350"] = valid_band[350]
            hdu.header["VALID500"] = valid_band[500]
    fits.HDUList(hdus).writeto(path, overwrite=True, checksum=True)

    # Conservative guard for source bilinear interpolation support outside the
    # image footprint. It is separately exposed for split-buffer construction.
    # Covers the worst square-grid center offset, bilinear source-center
    # contributors, and source-pixel footprint (sqrt(2) diagonal bound).
    interpolation_guard = 1.5 * math.sqrt(2.0) * max_guard
    support_half = half + interpolation_guard
    guard_corners = SkyCoord(
        l=np.array([lon, lon, lon, lon]) * u.deg,
        b=np.array([lat, lat, lat, lat]) * u.deg, frame="galactic"
    ).directional_offset_by(
        np.array([45, 135, 225, 315]) * u.deg,
        support_half * math.sqrt(2) * u.arcsec,
    )
    glon = np.asarray(guard_corners.galactic.l.deg)
    glat = np.asarray(guard_corners.galactic.b.deg)
    reasons = []
    for band in BANDS:
        if not valid_band[band]:
            reasons.append(f"{band}um_partial_or_missing")
    status = "complete" if all5 else "partial_coverage"
    return {
        "clump_id": cid,
        "glon_min_deg": bounds[0], "glon_max_deg": bounds[1],
        "glat_min_deg": bounds[2], "glat_max_deg": bounds[3],
        "cutout_file": str(path.relative_to(RUN)), "status": status,
        "all5valid": str(all5).lower(),
        **{f"valid_{band}um": str(valid_band[band]).lower() for band in BANDS},
        "coverage_reason": ";".join(reasons) if reasons else "",
        "support_glon_min_deg": float(glon.min()), "support_glon_max_deg": float(glon.max()),
        "support_glat_min_deg": float(glat.min()), "support_glat_max_deg": float(glat.max()),
        "interpolation_guard_arcsec": interpolation_guard,
        **{
            f"source_{band}um": ";".join(
                f"image={tile.image_path.relative_to(ROOT)}|coverage={tile.coverage_path.relative_to(ROOT)}"
                for tile in tiles[band] if tile.image_path.name in used_tiles[band]
            )
            for band in BANDS
        },
        "conversion_70um_jy_pixel_to_mjy_sr": conversion_factors[70],
        "conversion_160um_jy_pixel_to_mjy_sr": conversion_factors[160],
    }


def build(limit: Optional[int] = None, start: int = 0, force: bool = False) -> None:
    outdir = RUN / "outputs/cutouts"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = RUN / "outputs/footprint_coverage_manifest.csv"
    state_path = RUN / "outputs/run_state.json"
    parent_bytes = PARENT_CSV.read_bytes()
    source_manifest_bytes = [
        PACS_MANIFEST.read_bytes(), SPIRE_MANIFEST.read_bytes(),
        (ROOT / "Maps & Catalog/Images/HiGAL_SPIRE_footprint/ds9_manifest.json").read_bytes(),
    ]
    image_inventory = []
    for image in sorted(READY.glob("HiGAL_l*um_image.fits")):
        st = image.stat()
        image_inventory.append({
            "path": str(image.relative_to(ROOT)), "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        })
    script_bytes = Path(__file__).read_bytes()
    state = {
        "script_sha256": hashlib.sha256(script_bytes).hexdigest(),
        "parent_table_sha256": hashlib.sha256(parent_bytes).hexdigest(),
        "pacs_download_manifest_sha256": hashlib.sha256(source_manifest_bytes[0]).hexdigest(),
        "spire_download_manifest_sha256": hashlib.sha256(source_manifest_bytes[1]).hexdigest(),
        "spire_ds9_manifest_sha256": hashlib.sha256(source_manifest_bytes[2]).hexdigest(),
        "ds9_image_inventory": image_inventory,
        "parent_rows": sum(1 for _ in csv.DictReader(parent_bytes.decode("utf-8").splitlines())),
        "output_schema": 1,
    }
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        if previous != state:
            if not force:
                raise RuntimeError(
                    "builder/source fingerprints differ from run_state.json; "
                    "rerun with --force to invalidate and rebuild outputs"
                )
            # A changed algorithm or source inventory invalidates all previously
            # written cutouts and their footprint rows before a fresh run.
            for old in outdir.glob("clump_*.fits"):
                old.unlink()
            if manifest_path.exists():
                manifest_path.unlink()
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    index = make_tile_index()
    rows = list(csv.DictReader(PARENT_CSV.open(newline="", encoding="utf-8")))
    rows = rows[start: start + limit if limit is not None else None]
    cache = TileCache(max_open=15)
    prior = {}
    if manifest_path.exists() and not force:
        with manifest_path.open(newline="", encoding="utf-8") as f:
            prior = {int(r["clump_id"]): r for r in csv.DictReader(f)}
    for i, row in enumerate(rows, start=start + 1):
        cid = int(row["clump_id"])
        if cid in prior and (outdir / f"clump_{cid:05d}.fits").exists():
            continue
        record = cutout_one(row, index, cache, outdir)
        prior[cid] = record
        if i % 100 == 0 or i == start + len(rows):
            with manifest_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
                writer.writeheader()
                writer.writerows(prior[k] for k in sorted(prior))
            print(f"processed {i}/{state['parent_rows']}; "
                  f"all5={sum(r['all5valid']=='true' for r in prior.values())}; "
                  f"elapsed step={cid}", flush=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(prior[k] for k in sorted(prior))
    print(f"WROTE {len(prior)} rows to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="rebuild requested clumps")
    args = parser.parse_args()
    build(args.limit, args.start, args.force)


if __name__ == "__main__":
    main()
