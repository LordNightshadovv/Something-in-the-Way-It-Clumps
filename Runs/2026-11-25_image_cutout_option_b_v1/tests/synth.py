"""Synthetic sky and source-map helpers for the option-B tests.

Adapted from ``Runs/2026-11-25_image_cutout_pilot_v1/tests/synth.py`` (same construction: an RA/Dec TAN map
centred near a Galactic position whose pixel values are an exact function of the gnomonic offsets).  Adds
a fake exterior store so the builder side can run without disk caches.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import option_b_lib as O  # noqa: E402

L = O.L
V1 = L.load_v1()


def gnomonic_offsets(l, b, l0, b0):
    """(dx_west, dy_north) in arcsec of (l, b) about (l0, b0): exact gnomonic projection."""
    l, b = np.radians(np.asarray(l, float)), np.radians(np.asarray(b, float))
    l0, b0 = math.radians(l0), math.radians(b0)
    dl = l - l0
    d = np.sin(b0) * np.sin(b) + math.cos(b0) * np.cos(b) * np.cos(dl)
    xi = np.cos(b) * np.sin(dl) / d
    eta = (math.cos(b0) * np.sin(b) - math.sin(b0) * np.cos(b) * np.cos(dl)) / d
    return -np.degrees(xi) * 3600.0, np.degrees(eta) * 3600.0


def make_tile(band, tile_lon, centre_lb, scale=3.2, size=500, func=None, hole=None, name=None,
              constant=None, centre_pix=None):
    """A synthetic source map (RA/Dec TAN, FK5 J2000) whose reference pixel sits at ``centre_lb``
    (or elsewhere in the array when ``centre_pix`` is given, to place the field near a map edge).

    Returns (tile, data32, valid32).  ``hole``: boolean (ny, nx) array of invalid source pixels.
    """
    l0, b0 = centre_lb
    c = SkyCoord(l=l0 * u.deg, b=b0 * u.deg, frame="galactic").fk5
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crval = [c.ra.deg, c.dec.deg]
    cp = centre_pix if centre_pix is not None else (size / 2.0 + 0.5, size / 2.0 + 0.5)
    w.wcs.crpix = list(cp)
    w.wcs.cdelt = [-scale / 3600.0, scale / 3600.0]
    w.wcs.radesys = "FK5"
    w.wcs.equinox = 2000.0
    yy, xx = np.mgrid[0:size, 0:size]
    ra, dec = w.wcs_pix2world(xx.astype(float), yy.astype(float), 0)
    g = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="fk5").galactic
    dx, dy = gnomonic_offsets(g.l.deg, g.b.deg, l0, b0)
    data = np.zeros((size, size), float) if func is None else func(dx, dy)
    if constant is not None:
        data = data + constant
    valid = np.ones((size, size), bool) if hole is None else ~hole
    data32 = np.where(valid, data, 0.0).astype(np.float32)
    nm = name or f"synth_{band}_{tile_lon:g}"
    tile = V1.Tile(band, float(tile_lon), Path(f"{nm}_image.fits"), Path(f"{nm}_cov.fits.gz"), w,
                   (size, size), scale)
    return tile, data32, valid.astype(np.float32)


class FakeStore:
    def __init__(self):
        self.d = {}

    def add(self, tile, data32, valid32):
        self.d[L.tile_key(tile)] = (data32, valid32)

    def get(self, tile):
        return self.d[L.tile_key(tile)]

    def valid(self, tile):
        return self.d[L.tile_key(tile)][1] > 0.5


class FakeExt:
    """Exterior store computed on the fly from the fake store's validity."""

    def __init__(self, store):
        self.store = store

    def get(self, tile, connectivity=8):
        return O.exterior_invalid(self.store.valid(tile), connectivity)


def synthetic_world(clump_lb=(30.0, 0.3), func=None, holes=None, tile_lons=(30.0,), scale=3.2, size=500,
                    constant=None, centre_pix=None):
    """Index + store + exterior store: every band gets one tile per entry of ``tile_lons``.

    ``holes``: {(band, tile_lon): bool array} of invalid source pixels.
    """
    holes = holes or {}
    index = {b: [] for b in L.BANDS}
    store = FakeStore()
    for b in L.BANDS:
        for tl in tile_lons:
            tile, d, v = make_tile(b, tl, clump_lb, scale=scale if b in (70, 160) else max(scale, 3.2),
                                   size=size, func=func, hole=holes.get((b, tl)),
                                   name=f"synth_b{b}_l{tl:g}", constant=constant, centre_pix=centre_pix)
            index[b].append(tile)
            store.add(tile, d, v)
    return index, store, FakeExt(store)


def parents_table(rows):
    """rows: list of dicts with clump_id, lon, lat, A, B, PA."""
    return pd.DataFrame([{"clump_id": r["clump_id"], "pmw_glon_deg": r["lon"], "pmw_glat_deg": r["lat"],
                          "FWHMA": r["A"], "FWHMB": r["B"], "PA": r["PA"]} for r in rows])


def gaussian(dx0, dy0, sigma_a, sigma_b, pa_deg, amp=100.0):
    p = math.radians(pa_deg)

    def f(dx, dy):
        x, y = dx - dx0, dy - dy0
        ua = x * math.cos(p) + y * math.sin(p)
        vb = -x * math.sin(p) + y * math.cos(p)
        return amp * np.exp(-0.5 * ((ua / sigma_a) ** 2 + (vb / sigma_b) ** 2))
    return f


def hole_from_offsets(tile, centre_lb, dx_w, dy_n, radius_arcsec):
    """Invalid source pixels within ``radius_arcsec`` of the sky position (dx_w west, dy_n north) of the clump."""
    size = tile.shape[0]
    yy, xx = np.mgrid[0:size, 0:size]
    ra, dec = tile.wcs.wcs_pix2world(xx.astype(float), yy.astype(float), 0)
    g = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="fk5").galactic
    dx, dy = gnomonic_offsets(g.l.deg, g.b.deg, centre_lb[0], centre_lb[1])
    return np.hypot(dx - dx_w, dy - dy_n) <= radius_arcsec


def world_with_sky_holes(clump_lb=(30.0, 0.3), sky_holes=None, tile_lons=(30.0,), func=None, scale=3.2, size=500,
                         constant=None, centre_pix=None, bands=None):
    """Like ``synthetic_world`` but the holes are given on the sky: {(band, tile_lon): [(dx_w, dy_n, radius), ...]}."""
    sky_holes = sky_holes or {}
    index = {b: [] for b in L.BANDS}
    store = FakeStore()
    for b in L.BANDS:
        for tl in tile_lons:
            sc = scale if b in (70, 160) else max(scale, 3.2)
            name = f"synth_b{b}_l{tl:g}"
            tile, d, v = make_tile(b, tl, clump_lb, scale=sc, size=size, func=func, name=name, constant=constant,
                                   centre_pix=centre_pix)
            specs = sky_holes.get((b, tl))
            if specs:
                hole = np.zeros((size, size), bool)
                for (dxw, dyn, rad) in specs:
                    hole |= hole_from_offsets(tile, clump_lb, dxw, dyn, rad)
                tile, d, v = make_tile(b, tl, clump_lb, scale=sc, size=size, func=func, hole=hole, name=name,
                                       constant=constant, centre_pix=centre_pix)
            index[b].append(tile)
            store.add(tile, d, v)
    return index, store, FakeExt(store)
