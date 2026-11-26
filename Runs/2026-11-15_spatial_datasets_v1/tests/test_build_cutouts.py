import math
import sys
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_cutouts import (Tile, candidate_tiles, convert_pacs_to_surface_brightness,
                           make_tile_index,
                           ellipse_halfwidth_arcsec, galactic_wcs, sample_tile)


def test_catalog_axis_order_and_full_fwhm_semiaxes_are_preserved():
    # A<B is not sorted: at PA=0 the y half-extent is B/2, x is A/2.
    assert ellipse_halfwidth_arcsec(20.0, 40.0, 0.0) == 20.0
    # At 90 degrees, the same catalog axes rotate; enclosing square remains B/2.
    assert ellipse_halfwidth_arcsec(20.0, 40.0, 90.0) == 20.0
    assert ellipse_halfwidth_arcsec(40.0, 20.0, 0.0) == 20.0
    assert np.isclose(ellipse_halfwidth_arcsec(40.0, 20.0, 45.0),
                      math.hypot(20 / math.sqrt(2), 10 / math.sqrt(2)))


def test_grid_is_west_right_north_up_and_shares_bounds_at_band_sampling():
    half = 23.7
    outputs = [galactic_wcs(32.0, -0.3, half, scale) for scale in (3.2, 6, 10, 14)]
    for w, shape, actual_scale in outputs:
        assert w.wcs.cdelt[0] < 0  # pixel x right maps toward Galactic west
        assert w.wcs.cdelt[1] > 0  # pixel y up maps toward Galactic north
        assert np.isclose(shape[0] * actual_scale, 2 * half)
        assert np.isclose(abs(w.wcs.cdelt[0]) * 3600, actual_scale)
        assert np.isclose(abs(w.wcs.cdelt[1]) * 3600, actual_scale)
    # Four output bands have distinct sampling, while all have the same exact
    # tangent-plane side length and center.
    assert len({x[1][0] for x in outputs}) > 1
    assert len({x[2] for x in outputs}) == 4


class _SyntheticCache:
    def __init__(self, data, valid):
        self.data, self.valid = data, valid

    def get(self, tile):
        return self.data, self.valid.astype(np.float32)


def test_bilinear_sampling_returns_finite_values_and_rejects_partial_support():
    w = WCS(naxis=2)
    w.wcs.ctype = ["GLON-TAN", "GLAT-TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crval = [20.0, 0.0]
    w.wcs.crpix = [3.0, 3.0]
    w.wcs.cdelt = [-1 / 3600, 1 / 3600]
    tile = Tile(350, 20.0, Path("synthetic.fits"), Path("synthetic_cov.fits"), w,
                (5, 5), 1.0)
    y, x = np.mgrid[0:5, 0:5]
    data = (10 * y + x).astype(np.float32)
    valid = np.ones((5, 5), dtype=bool)
    valid[2, 3] = False
    cache = _SyntheticCache(data, valid)
    # Pixel x=2,y=2: exact sample is finite and must return its original value.
    lon0, lat0 = w.pixel_to_world_values(2.0, 2.0)
    sampled, good = sample_tile(tile, cache, np.array([[lon0]]), np.array([[lat0]]))
    assert good[0, 0]
    assert sampled[0, 0] == data[2, 2]
    # Half-pixel position mixes the invalid (2,3) contributor, so mask is false.
    lon1, lat1 = w.pixel_to_world_values(2.5, 2.0)
    sampled, good = sample_tile(tile, cache, np.array([[lon1]]), np.array([[lat1]]))
    assert not good[0, 0]
    assert np.isnan(sampled[0, 0])


def test_pacs_conversion_uses_nominal_wcs_pixel_solid_angle():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [10.0, 0.0]
    w.wcs.crpix = [1.0, 1.0]
    w.wcs.cdelt = [-3.2 / 3600.0, 3.2 / 3600.0]
    converted, factor, solid_angle = convert_pacs_to_surface_brightness(
        np.array([1.0, 2.0]), w
    )
    expected = (3.2 / 3600.0 * math.pi / 180.0) ** 2
    assert np.isclose(solid_angle, expected, rtol=1e-12)
    assert np.isclose(factor, 1e-6 / expected, rtol=1e-12)
    assert np.allclose(converted, np.array([1.0, 2.0]) * factor, rtol=1e-7)


def test_candidate_tiles_retains_tile_near_large_cutout_edge():
    # Source tile spans about 320 arcsec. The parent center is close to its
    # left edge; a large square plus interpolation guard still intersects it.
    w = WCS(naxis=2)
    w.wcs.ctype = ["GLON-TAN", "GLAT-TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crval = [20.0, 0.0]
    w.wcs.crpix = [50.5, 50.5]
    w.wcs.cdelt = [-3.2 / 3600.0, 3.2 / 3600.0]
    tile = Tile(70, 20.0, Path("synthetic.fits"), Path("synthetic_cov.fits"),
                w, (100, 100), 3.2)
    lon, lat = w.pixel_to_world_values(20.0, 50.0)
    assert tile in candidate_tiles([tile], float(lon), float(lat), 55.0, 7.0)


def test_actual_source_index_has_all_26_tiles_per_band():
    index = make_tile_index()
    assert set(index) == {70, 160, 250, 350, 500}
    assert {band: len(tiles) for band, tiles in index.items()} == {
        70: 26, 160: 26, 250: 26, 350: 26, 500: 26
    }
    assert all(any("l30.000" in str(t.image_path) for t in index[b]) for b in (70, 160))
