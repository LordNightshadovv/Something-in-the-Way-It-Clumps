"""Synthetic sky and source-map helpers for the cutout tests (independent of the builder)."""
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
import cutout_lib as L  # noqa: E402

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


def make_tile(band, tile_lon, centre_lb, scale=3.2, size=500, func=None, hole=None,
              name=None, offset_arcsec=(0.0, 0.0), constant=None):
    """A synthetic source map (RA/Dec TAN, FK5 J2000) centred near ``centre_lb``.

    ``func(dx_west, dy_north)`` gives the sky brightness about ``centre_lb`` (the clump); the
    map value is ``func`` sampled at source pixel centres (plus ``constant``).  ``hole`` is
    a boolean (ny, nx) array of invalid source pixels.
    Returns (tile, data32, valid32).
    """
    l0, b0 = centre_lb
    c = SkyCoord(l=l0 * u.deg, b=b0 * u.deg, frame="galactic").fk5
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crval = [c.ra.deg, c.dec.deg]
    w.wcs.crpix = [size / 2.0 + 0.5, size / 2.0 + 0.5]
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


def synthetic_world(clump_lb=(30.0, 0.3), func=None, holes=None, tile_lons=(30.0,), scale=3.2, size=500,
                    constant=None):
    """Index + store for one clump: every band gets one tile per entry of ``tile_lons``.

    ``holes``: {(band, tile_lon): bool array} of invalid source pixels.
    """
    holes = holes or {}
    index = {b: [] for b in L.BANDS}
    store = FakeStore()
    for b in L.BANDS:
        for tl in tile_lons:
            tile, d, v = make_tile(b, tl, clump_lb, scale=scale if b in (70, 160) else max(scale, 3.2),
                                   size=size, func=func, hole=holes.get((b, tl)),
                                   name=f"synth_b{b}_l{tl:g}", constant=constant)
            index[b].append(tile)
            store.add(tile, d, v)
    return index, store


def parents_table(rows):
    """rows: list of dicts with clump_id, lon, lat, A, B, PA."""
    return pd.DataFrame([{"clump_id": r["clump_id"], "pmw_glon_deg": r["lon"], "pmw_glat_deg": r["lat"],
                          "FWHMA": r["A"], "FWHMB": r["B"], "PA": r["PA"]} for r in rows])


def gaussian(dx0, dy0, sigma_a, sigma_b, pa_deg, amp=100.0):
    """Elliptical Gaussian; A axis at pa_deg CCW from west toward north (explicit vectors)."""
    p = math.radians(pa_deg)

    def f(dx, dy):
        x, y = dx - dx0, dy - dy0
        ua = x * math.cos(p) + y * math.sin(p)
        vb = -x * math.sin(p) + y * math.cos(p)
        return amp * np.exp(-0.5 * ((ua / sigma_a) ** 2 + (vb / sigma_b) ** 2))
    return f
