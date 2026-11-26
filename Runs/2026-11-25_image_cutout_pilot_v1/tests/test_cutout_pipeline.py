"""Unit and synthetic end-to-end tests for the 150-arcsec cutout pipeline (policy v1).

All tests use synthetic sky/maps (tests/synth.py) except where noted; none needs the
Herschel maps.  Truth values are computed with independent formulas in this file.
"""
from __future__ import annotations

import math
import types

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

import cutout_lib as L
import synth as S

CLUMP = (30.0, 0.3)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def run_pipeline(index, store, A=20.0, B=20.0, PA=0.0, extra_parents=(), clump=CLUMP, cid=1):
    rows = [{"clump_id": cid, "lon": clump[0], "lat": clump[1], "A": A, "B": B, "PA": PA}]
    rows += list(extra_parents)
    parents = S.parents_table(rows)
    row = parents.iloc[0].to_dict()
    return L.build_clump_product(row, parents, index, store)


def principal_axis_deg(mask):
    """Major-axis angle of a mask, CCW from +x (west) toward +y (north), in [0,180)."""
    dx, dy = L.pixel_offsets()
    x, y = dx[mask], dy[mask]
    c = np.cov(np.vstack([x, y]))
    vals, vecs = np.linalg.eigh(c)
    v = vecs[:, np.argmax(vals)]
    return math.degrees(math.atan2(v[1], v[0])) % 180.0


def ang_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


# ----------------------------------------------------------------------------
# grid
# ----------------------------------------------------------------------------
def test_grid_is_50x50x3_arcsec_with_edges_spanning_150_and_centre_at_tangent_point():
    lon, lat = 30.123456, 0.654321
    w = L.grid_wcs(lon, lat)
    assert L.NPIX == 50 and L.PIXSCALE == 3.0
    assert list(w.wcs.crpix) == [25.5, 25.5]             # tangent point = grid centre
    assert list(w.wcs.crval) == [lon, lat]
    assert w.wcs.ctype[0] == "GLON-TAN" and w.wcs.ctype[1] == "GLAT-TAN"

    def sky(x, y):
        l, b = w.pixel_to_world_values(x, y)
        return SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic")

    centre = sky(24.5, 24.5)
    assert centre.separation(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")).arcsec < 0.01
    # opposite pixel EDGES (-0.5 and 49.5) are 150" apart through the centre
    assert sky(-0.5, 24.5).separation(sky(49.5, 24.5)).arcsec == pytest.approx(150.0, abs=2e-3)
    assert sky(24.5, -0.5).separation(sky(24.5, 49.5)).arcsec == pytest.approx(150.0, abs=2e-3)
    # adjacent pixel centres are 3" apart (both axes)
    assert sky(24.5, 24.5).separation(sky(25.5, 24.5)).arcsec == pytest.approx(3.0, abs=2e-3)
    assert sky(24.5, 24.5).separation(sky(24.5, 25.5)).arcsec == pytest.approx(3.0, abs=2e-3)
    # 51 edges -> 50 pixels
    assert len(np.arange(-0.5, 50.0, 1.0)) == 51


def test_grid_is_north_up_west_right():
    w = L.grid_wcs(30.0, 0.3)
    assert w.wcs.cdelt[0] < 0 < w.wcs.cdelt[1]
    l_left, b_mid = w.pixel_to_world_values(0, 24.5)
    l_right, _ = w.pixel_to_world_values(49, 24.5)
    _, b_bottom = w.pixel_to_world_values(24.5, 0)
    _, b_top = w.pixel_to_world_values(24.5, 49)
    assert l_left > l_right          # longitude increases to the LEFT => west is to the right
    assert b_top > b_bottom          # row index increases to the north


def test_pixel_offsets_axes():
    dx, dy = L.pixel_offsets()
    assert dx.shape == (50, 50)
    assert dx[0, 0] == pytest.approx(-73.5) and dx[0, 49] == pytest.approx(73.5)
    assert dy[0, 0] == pytest.approx(-73.5) and dy[49, 0] == pytest.approx(73.5)
    assert np.all(np.diff(dx, axis=1) == 3.0) and np.all(np.diff(dy, axis=0) == 3.0)


# ----------------------------------------------------------------------------
# orientation of image and ellipse
# ----------------------------------------------------------------------------
def test_orientation_asymmetric_sources_land_at_expected_pixels():
    # peak 1 : 22.5" west, 13.5" north  -> x = 24.5 + 7.5 = 32, y = 24.5 + 4.5 = 29
    # peak 2 : 31.5" east, 7.5" south   -> x = 24.5 - 10.5 = 14, y = 24.5 - 2.5 = 22
    g1, g2 = S.gaussian(22.5, 13.5, 10, 10, 0, 100.0), S.gaussian(-31.5, -7.5, 10, 10, 0, 40.0)
    index, store = S.synthetic_world(CLUMP, func=lambda dx, dy: g1(dx, dy) + g2(dx, dy))
    prod = run_pipeline(index, store)
    for b in L.BANDS:
        img = prod["bands"][b].img
        assert prod["bands"][b].status == "ok"
        j, i = np.unravel_index(np.nanargmax(img), img.shape)
        assert (j, i) == (29, 32), (b, j, i)
        masked = img.copy()
        masked[24:35, 27:38] = np.nan
        j2, i2 = np.unravel_index(np.nanargmax(masked), masked.shape)
        assert (j2, i2) == (22, 14), (b, j2, i2)


@pytest.mark.parametrize("A,B,PA", [(60.0, 30.0, 30.0), (30.0, 60.0, 30.0), (60.0, 30.0, 150.0),
                                    (60.0, 30.0, -300.0), (60.0, 30.0, 0.0), (60.0, 30.0, 90.0)])
def test_ellipse_mask_principal_axis_matches_pa_convention(A, B, PA):
    dx, dy = L.pixel_offsets()
    m = L.ellipse_inside(dx, dy, A, B, PA)
    expected_major = (PA if A > B else PA + 90.0) % 180.0
    assert ang_diff(principal_axis_deg(m), expected_major) < 2.0


@pytest.mark.parametrize("A,B,PA", [(60.0, 30.0, 30.0), (30.0, 60.0, 30.0), (60.0, 36.0, 110.0)])
def test_ellipse_channel_overlaps_asymmetric_source_at_known_pa(A, B, PA):
    """The FWHM region of an elliptical Gaussian built from explicit (cos PA, sin PA) vectors
    in (west, north) must coincide with the ELLIPSE channel after the whole pipeline."""
    k = 2.0 * math.sqrt(2.0 * math.log(2.0))
    f = S.gaussian(0, 0, A / k, B / k, PA, 100.0)
    index, store = S.synthetic_world(CLUMP, func=f)
    prod = run_pipeline(index, store, A=A, B=B, PA=PA)
    img = prod["bands"][350].img
    src = img > 0.5 * np.nanmax(img)
    ell = prod["ellipse"]
    iou = (src & ell).sum() / (src | ell).sum()
    assert iou > 0.88, iou
    # and a wrong PA (rotated by 40 degrees) is clearly worse
    wrong = L.ellipse_inside(*L.pixel_offsets(), A, B, PA + 40.0)
    iou_wrong = (src & wrong).sum() / (src | wrong).sum()
    assert iou_wrong < iou - 0.15


def test_ellipse_pixel_centre_rule_and_inclusive_edge():
    dx, dy = L.pixel_offsets()
    m = L.ellipse_inside(dx, dy, 12.0, 12.0, 0.0)          # radius 6": centres at +-1.5, +-4.5
    assert m.sum() == 12                                   # 4x4 central block minus its 4 corners (r=6.36)
    assert m[24, 24] and m[25, 25] and not m[30, 30] and not m[29, 29]
    # a pixel centre exactly on the boundary counts as inside
    assert L.ellipse_inside(np.array([4.5]), np.array([0.0]), 9.0, 9.0, 0.0)[0]
    assert not L.ellipse_inside(np.array([4.51]), np.array([0.0]), 9.0, 9.0, 0.0)[0]
    # scaling by 1.5 about the same centre keeps A:B and the angle
    m15 = L.ellipse_inside(dx, dy, 12.0, 12.0, 0.0, 1.5)
    assert m15.sum() > m.sum() and (m & ~m15).sum() == 0


# ----------------------------------------------------------------------------
# background estimator
# ----------------------------------------------------------------------------
def test_clipped_median_on_known_distribution():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(10.0, 1.0, 5000), np.full(50, 110.0)])
    est = L.clipped_median(x)
    assert est["value"] == pytest.approx(10.0, abs=0.08)
    assert est["scatter"] == pytest.approx(1.0, rel=0.1)
    assert est["n_input"] == 5050 and est["n_kept"] <= 5000 and est["n_iter"] <= 5


def test_clipped_median_is_exactly_translation_covariant():
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.normal(0.0, 3.0, 2000), rng.normal(40.0, 1.0, 40)])
    a, b = L.clipped_median(x), L.clipped_median(x + 1234.5)
    assert b["value"] - a["value"] == pytest.approx(1234.5, abs=1e-9)
    assert b["scatter"] == pytest.approx(a["scatter"], abs=1e-9)
    assert b["n_kept"] == a["n_kept"]


def test_background_constant_offset_invariance_through_pipeline():
    ripple = lambda dx, dy: 0.5 * np.sin(dx / 7.0) * np.cos(dy / 9.0)
    blob = S.gaussian(0, 0, 8, 8, 0, 100.0)
    f = lambda dx, dy: blob(dx, dy) + ripple(dx, dy) + 3.0
    i0, s0 = S.synthetic_world(CLUMP, func=f)
    i1, s1 = S.synthetic_world(CLUMP, func=f, constant=250.0)
    p0, p1 = run_pipeline(i0, s0, 20, 20, 0), run_pipeline(i1, s1, 20, 20, 0)
    for b in L.BANDS:
        e0, e1 = p0["bkg"][b]["1p5"], p1["bkg"][b]["1p5"]
        assert e0["sufficient"] and e1["sufficient"]
        assert e1["value"] - e0["value"] == pytest.approx(250.0, abs=2e-3)
        assert e1["scatter"] == pytest.approx(e0["scatter"], rel=1e-3, abs=1e-3)
        sub0 = p0["bands"][b].img - e0["value"]
        sub1 = p1["bands"][b].img - e1["value"]
        np.testing.assert_allclose(sub1, sub0, atol=3e-3)


def test_background_insufficient_pixels_withheld_not_extrapolated():
    rng = np.random.default_rng(3)
    img = rng.normal(5.0, 1.0, (50, 50)).astype(np.float32)
    valid = np.ones((50, 50), bool)
    geom = np.zeros((50, 50), bool)
    geom.ravel()[:499] = True
    est = L.background_estimate(img, valid, geom)
    assert est["n_input"] == 499 and not est["sufficient"] and np.isnan(est["value"])
    geom.ravel()[:500] = True
    est = L.background_estimate(img, valid, geom)
    assert est["n_input"] == 500 and est["sufficient"] and est["value"] == pytest.approx(5.0, abs=0.2)
    # invalid pixels never count toward the 500
    valid2 = valid.copy()
    valid2.ravel()[:10] = False
    assert L.background_estimate(img, valid2, geom)["n_input"] == 490


def test_background_pixels_exclude_invalid_and_nan():
    img = np.full((50, 50), 7.0, np.float32)
    img[0, :] = np.nan
    valid = np.isfinite(img)
    est = L.background_estimate(img, valid, np.ones((50, 50), bool))
    assert est["n_input"] == 2450 and est["value"] == 7.0


# ----------------------------------------------------------------------------
# neighbour masking
# ----------------------------------------------------------------------------
def _neighbour_world():
    w = L.grid_wcs(*CLUMP)
    x2, y2 = 24.5 + 30.0 / 3.0, 24.5 - 15.0 / 3.0            # 30" west, 15" south
    l2, b2 = w.wcs_pix2world(x2, y2, 0)
    l3, b3 = CLUMP[0] + 1.0, CLUMP[1]                          # a parent a degree away
    rows = [{"clump_id": 2, "lon": float(l2), "lat": float(b2), "A": 24.0, "B": 12.0, "PA": 40.0},
            {"clump_id": 3, "lon": l3, "lat": b3, "A": 30.0, "B": 30.0, "PA": 0.0}]
    return w, rows


def test_neighbour_table_positions_and_exclusion_of_self_and_far_parents():
    w, rows = _neighbour_world()
    parents = S.parents_table([{"clump_id": 1, "lon": CLUMP[0], "lat": CLUMP[1], "A": 20, "B": 20, "PA": 0}] + rows)
    nb = L.neighbour_table(parents, 1, w)
    assert list(nb.clump_id) == [2]                      # self and the far parent are absent
    assert nb.dx.iloc[0] == pytest.approx(30.0, abs=1e-3) and nb.dy.iloc[0] == pytest.approx(-15.0, abs=1e-3)
    assert L.centres_in_field(nb) == 1


def test_neighbour_ellipse_is_masked_out_of_background_geometry():
    w, rows = _neighbour_world()
    parents = S.parents_table([{"clump_id": 1, "lon": CLUMP[0], "lat": CLUMP[1], "A": 20, "B": 20, "PA": 0}] + rows)
    nb = L.neighbour_table(parents, 1, w)
    dx, dy = L.pixel_offsets()
    geom = L.background_geometry(dx, dy, (20.0, 20.0, 0.0), nb, 1.5, True)
    nonb = L.background_geometry(dx, dy, (20.0, 20.0, 0.0), nb, 1.5, False)
    # independent re-computation of the neighbour's 1.5x ellipse (explicit vectors)
    p = math.radians(40.0)
    ux, uy = dx - 30.0, dy + 15.0
    along_a = ux * math.cos(p) + uy * math.sin(p)
    along_b = -ux * math.sin(p) + uy * math.cos(p)
    inside_nb = (along_a / (1.5 * 12.0)) ** 2 + (along_b / (1.5 * 6.0)) ** 2 <= 1.0
    inside_tg = (dx ** 2 + dy ** 2) <= (1.5 * 10.0) ** 2 + 1e-9
    assert inside_nb.sum() > 10
    assert not geom[inside_nb].any() and not geom[inside_tg].any()
    assert nonb[inside_nb & ~inside_tg].any()                       # without masking they are eligible
    np.testing.assert_array_equal(geom, ~(inside_nb | inside_tg))
    assert L.neighbours_reaching(dx, dy, nb, 1.5) == 1


def test_bright_neighbour_does_not_contaminate_masked_background():
    w, rows = _neighbour_world()
    k = 2.0 * math.sqrt(2.0 * math.log(2.0))
    blob = S.gaussian(30.0, -15.0, 24.0 / k, 12.0 / k, 40.0, 5000.0)   # matches neighbour 2's FWHM ellipse
    index, store = S.synthetic_world(CLUMP, func=lambda dx, dy: 5.0 + blob(dx, dy))
    prod = run_pipeline(index, store, extra_parents=rows)
    img = prod["bands"][350].img
    g_masked, g_open = prod["geoms"]["1p5"], prod["geoms"]["nonb"]
    # the 1.5x FWHM ellipse boundary sits at 21% of the peak: nothing brighter survives the mask
    assert np.nanmax(img[g_masked]) < 0.23 * 5000.0 + 5.0
    assert np.nanmax(img[g_open]) > 4000.0           # without the neighbour mask the core is eligible
    assert prod["bkg"][350]["1p5"]["value"] == pytest.approx(5.0, abs=1.0)
    assert prod["n_centres_in_field"] == 1 and prod["n_reaching_field"] == 1


# ----------------------------------------------------------------------------
# bilinear sampler, NaN handling
# ----------------------------------------------------------------------------
def test_bilinear_sampler_exact_on_linear_ramp_and_axis_order():
    ny, nx = 120, 100
    yy, xx = np.mgrid[0:ny, 0:nx]
    data = (2.5 * xx - 1.5 * yy + 7.0).astype(np.float32)
    valid = np.ones((ny, nx), np.float32)
    rng = np.random.default_rng(4)
    px = rng.uniform(5, nx - 6, (10, 10))
    py = rng.uniform(5, ny - 6, (10, 10))
    out, good, _ = L.bilinear_sample(data, valid, px, py)
    assert good.all()
    np.testing.assert_allclose(out, 2.5 * px - 1.5 * py + 7.0, rtol=2e-6, atol=2e-4)


def test_invalid_samples_are_nan_never_zero():
    data = np.zeros((60, 60), np.float32)           # zero-filled where invalid, as in the store
    valid = np.ones((60, 60), np.float32)
    data[20:30, 20:30] = 0.0
    valid[20:30, 20:30] = 0.0
    data[valid > 0] = 5.0
    px, py = np.meshgrid(np.arange(10.0, 45.0), np.arange(10.0, 45.0))
    out, good, w = L.bilinear_sample(data, valid, px, py)
    assert np.isnan(out[~good]).all() and not (out[~good] == 0).any()
    assert np.all(out[good] == pytest.approx(5.0, rel=1e-6))
    assert (~good).sum() == 100                           # exactly the 10x10 invalid block
    # a point that leans on one invalid neighbour is invalid, however small its weight
    out2, good2, _ = L.bilinear_sample(data, valid, np.array([19.6]), np.array([25.0]))
    assert not good2[0] and np.isnan(out2[0])
    out3, good3, _ = L.bilinear_sample(data, valid, np.array([18.9]), np.array([25.0]))
    assert good3[0] and out3[0] == pytest.approx(5.0, rel=1e-6)


def test_pipeline_masks_equal_finite_and_invalid_pixels_are_nan(tmp_path):
    hole = np.zeros((500, 500), bool)
    hole[240:262, 238:246] = True                       # a hole in the 250 um source map near the centre
    index, store = S.synthetic_world(CLUMP, func=S.gaussian(0, 0, 8, 8, 0, 100.0), holes={(250, 30.0): hole})
    prod = run_pipeline(index, store)
    assert prod["bands"][250].status == "partial" and prod["bands"][250].n_valid < 2500
    path = tmp_path / "clump_00001.fits"
    L.write_clump_fits(prod, path, "0" * 64, "partial", ["250um:partial"], "train", True,
                       {70: "Jy/pixel", 160: "Jy/pixel", 250: "MJy/sr", 350: "MJy/sr", 500: "MJy/sr"},
                       {70: 4154.8, 160: 4154.8})
    with fits.open(path) as hd:
        for b in L.BANDS:
            img, m = hd[f"B{b}"].data, hd[f"M{b}"].data
            assert img.dtype.kind == "f" and img.dtype.itemsize == 4 and m.dtype.itemsize == 1 and m.dtype.kind == "u"
            assert img.shape == (50, 50) and m.shape == (50, 50)
            np.testing.assert_array_equal(m.astype(bool), np.isfinite(img))
            assert np.isnan(img[m == 0]).all() and not (img[m == 0] == 0).any()
        assert (hd["M250"].data == 0).sum() > 0 and (hd["M350"].data == 0).sum() == 0


# ----------------------------------------------------------------------------
# single map, never stitched
# ----------------------------------------------------------------------------
def _two_tile_world(hole1, hole2, lons=(28.0, 32.0), c1=100.0, c2=200.0, band_holes=(160,)):
    index, store = {b: [] for b in L.BANDS}, S.FakeStore()
    for b in L.BANDS:
        for k, (lon_t, c, hole) in enumerate(zip(lons, (c1, c2), (hole1, hole2))):
            h = hole if b in band_holes else None
            tile, d, v = S.make_tile(b, lon_t, CLUMP, constant=c, hole=h, name=f"t{k}_{b}")
            index[b].append(tile)
            store.add(tile, d, v)
    return index, store


def _strip(x0, x1, y0=200, y1=300):
    h = np.zeros((500, 500), bool)
    h[y0:y1, x0:x1] = True
    return h


def test_union_complete_but_no_single_map_never_stitches():
    hole1 = _strip(236, 252)           # bigger hole in the 28-deg map
    hole2 = _strip(256, 264)           # smaller, disjoint hole in the 32-deg map
    index, store = _two_tile_world(hole1, hole2)
    prod = run_pipeline(index, store)
    r = prod["bands"][160]
    assert r.status == "no_single_map" and r.union_complete and r.n_missing_everywhere == 0
    assert r.tile.longitude == 32.0                       # the single map with the MOST valid pixels
    vals = np.unique(r.img[np.isfinite(r.img)])
    assert vals.size == 1 and vals[0] == pytest.approx(200.0)   # no pixel from the other map
    assert not np.any(r.img == pytest.approx(100.0))
    assert (~r.mask).sum() > 0                            # the 32-deg map's own hole stays NaN (not filled from 28)
    status, reasons = L.clump_status(prod)
    assert status == "no_single_map" and "160um:no_single_map" in reasons
    # all other bands are untouched
    assert all(prod["bands"][b].status == "ok" for b in L.BANDS if b != 160)


def test_overlapping_holes_give_partial_not_no_single_map():
    index, store = _two_tile_world(_strip(236, 252), _strip(246, 262))
    prod = run_pipeline(index, store)
    r = prod["bands"][160]
    assert r.status == "partial" and not r.union_complete and r.n_missing_everywhere > 0
    assert L.clump_status(prod)[0] == "partial"
    assert set(np.unique(r.img[np.isfinite(r.img)])) <= {100.0, 200.0}
    assert len(set(np.unique(r.img[np.isfinite(r.img)]).round(3))) == 1     # still a single map


def test_complete_far_map_beats_incomplete_near_map_and_nearest_complete_wins():
    # near (28.5, distance 1.5) has a hole; far (32.0, distance 2.0) is complete -> far, status ok
    index, store = _two_tile_world(_strip(236, 252), None, lons=(28.5, 32.0))
    r = run_pipeline(index, store)["bands"][160]
    assert r.status == "ok" and r.tile.longitude == 32.0 and np.all(r.img == pytest.approx(200.0))
    # both complete: nearest nominal longitude wins
    index, store = _two_tile_world(None, None, lons=(28.5, 32.0))
    r = run_pipeline(index, store)["bands"][160]
    assert r.status == "ok" and r.tile.longitude == 28.5 and np.all(r.img == pytest.approx(100.0))
    assert r.n_complete_candidates == 2
    # tie in distance -> smaller nominal longitude
    index, store = _two_tile_world(None, None, lons=(28.0, 32.0))
    assert run_pipeline(index, store)["bands"][160].tile.longitude == 28.0


def test_each_band_may_use_a_different_field_and_header_records_one_source(tmp_path):
    index, store = _two_tile_world(_strip(236, 252), None, lons=(28.5, 32.0))
    prod = run_pipeline(index, store)
    assert prod["bands"][160].tile.longitude == 32.0 and prod["bands"][350].tile.longitude == 28.5
    path = tmp_path / "c.fits"
    L.write_clump_fits(prod, path, "0" * 64, "ok", [], "train", True,
                       {70: "Jy/pixel", 160: "Jy/pixel", 250: "MJy/sr", 350: "MJy/sr", 500: "MJy/sr"},
                       {70: 4154.8, 160: 4154.8})
    with fits.open(path) as hd:
        assert hd["B160"].header["NSRCMAP"] == 1 and hd["B160"].header["SRCFLD"] == 32.0
        assert hd["B350"].header["SRCFLD"] == 28.5


def test_no_tile_covers_the_field_gives_all_nan_partial():
    full = np.ones((500, 500), bool)
    index, store = S.synthetic_world(CLUMP, func=S.gaussian(0, 0, 8, 8, 0, 100.0), holes={(70, 30.0): full})
    r = run_pipeline(index, store)["bands"][70]
    assert r.status == "partial" and r.tile is None and r.n_valid == 0 and np.isnan(r.img).all()


# ----------------------------------------------------------------------------
# PACS conversion, tile validity, parity with v1 sampler
# ----------------------------------------------------------------------------
def test_pacs_jy_per_pixel_to_mjy_per_sr():
    v1 = L.load_v1()
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-3.2 / 3600.0, 3.2 / 3600.0]
    w.wcs.crpix = [10, 10]
    omega = (3.2 / (180.0 / math.pi * 3600.0)) ** 2           # sr per pixel
    out, factor, sol = v1.convert_pacs_to_surface_brightness(np.ones((4, 4), np.float32), w)
    assert sol == pytest.approx(omega, rel=1e-9)
    assert factor == pytest.approx(1e-6 / omega, rel=1e-9) and factor == pytest.approx(4154.8, rel=1e-5)
    # round trip: 1 MJy/sr over a pixel carries 1e6*omega Jy
    jy = 1e6 * omega
    out, _, _ = v1.convert_pacs_to_surface_brightness(np.array([[jy]], np.float32), w)
    assert float(out[0, 0]) == pytest.approx(1.0, rel=1e-5)


def test_tile_store_converts_pacs_and_zero_fills_only_inside_interpolation_arrays(tmp_path):
    n = 40
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.cdelt = [-3.2 / 3600.0, 3.2 / 3600.0]
    w.wcs.crpix = [20.5, 20.5]
    w.wcs.crval = [280.0, -3.0]
    w.wcs.radesys = "FK5"
    w.wcs.equinox = 2000.0
    img = np.full((n, n), 2.0)
    img[10:12, 10:12] = np.nan                     # NaN pixels with positive coverage
    cov = np.full((n, n), 5.0)
    cov[30:33, 30:33] = 0.0                        # zero coverage with finite image values
    hdr = w.to_header()
    fits.PrimaryHDU(img, header=hdr).writeto(tmp_path / "m_image.fits")
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(img, header=hdr, name="image"),
                  fits.ImageHDU(cov, header=hdr, name="coverage")]).writeto(tmp_path / "m_cov.fits.gz")
    tile = L.load_v1().Tile(70, 30.0, tmp_path / "m_image.fits", tmp_path / "m_cov.fits.gz", w, (n, n), 3.2)
    store = L.TileStore(tmp_path / "cache")
    data, valid = store.get(tile)
    factor = 1e-6 / (3.2 / (180.0 / math.pi * 3600.0)) ** 2
    assert valid[10, 10] == 0 and valid[31, 31] == 0 and valid[0, 0] == 1
    assert data[0, 0] == pytest.approx(2.0 * factor, rel=1e-5)
    assert data[10, 10] == 0.0 and data[31, 31] == 0.0         # zero only in the interpolation array
    out, good, _ = L.bilinear_sample(data, valid, np.array([10.0, 31.0, 5.0]), np.array([10.0, 31.0, 5.0]))
    assert np.isnan(out[0]) and np.isnan(out[1]) and out[2] == pytest.approx(2.0 * factor, rel=1e-5)
    assert store.meta["m_image"]["ds9_image_equals_gz_image"] is True
    # cache round trip
    store2 = L.TileStore(tmp_path / "cache")
    np.testing.assert_array_equal(store2.get(tile)[1], valid)


def test_sampler_matches_v1_sample_tile_on_synthetic_map():
    v1 = L.load_v1()
    hole = np.zeros((500, 500), bool)
    hole[245:252, 255:262] = True
    index, store = S.synthetic_world(CLUMP, func=S.gaussian(5, -4, 9, 14, 35, 100.0), holes={(350, 30.0): hole})
    tile = index[350][0]
    w = L.grid_wcs(*CLUMP)
    lg, bg = L.grid_lonlat(w)
    ra, dec = L.galactic_to_tile_frame(lg, bg, tile)
    px, py = L.tile_pixels(tile, ra, dec)
    ref, ref_good = v1.sample_tile(tile, store, lg, bg)          # v1 sampler, same cache contract
    out, good, _ = L.bilinear_sample(*store.get(tile), px, py)
    np.testing.assert_array_equal(good, ref_good)
    np.testing.assert_allclose(out[good], ref[good], rtol=1e-5, atol=1e-6)
    # sky->pixel path used here equals the v1 SkyCoord(.icrs) path to well under a milli-pixel
    sky = SkyCoord(l=lg * u.deg, b=bg * u.deg, frame="galactic").icrs
    sx, sy = tile.wcs.world_to_pixel(sky)
    assert np.max(np.abs(sx - px)) < 1e-3 and np.max(np.abs(sy - py)) < 1e-3


# ----------------------------------------------------------------------------
# hole vs edge
# ----------------------------------------------------------------------------
def _m(*cells):
    m = np.zeros((50, 50), bool)
    for (y0, y1, x0, x1) in cells:
        m[y0:y1, x0:x1] = True
    return m


def test_hole_vs_edge_classifier():
    assert L.classify_invalid(np.zeros((50, 50), bool))["class"] == "none"
    r = L.classify_invalid(_m((20, 25, 20, 25)))
    assert r["class"] == "interior_hole" and r["n_hole_pixels"] == 25 and r["n_edge_pixels"] == 0
    r = L.classify_invalid(_m((0, 50, 0, 3)))
    assert r["class"] == "edge" and r["n_edge_components"] == 1 and r["n_edge_pixels"] == 150
    r = L.classify_invalid(_m((0, 1, 0, 1)))                      # single corner pixel
    assert r["class"] == "edge"
    r = L.classify_invalid(_m((45, 50, 10, 20), (20, 24, 20, 24)))
    assert r["class"] == "edge_and_hole" and r["n_edge_pixels"] == 50 and r["n_hole_pixels"] == 16
    r = L.classify_invalid(_m((1, 49, 1, 49)))                   # large hole one pixel inside the border
    assert r["class"] == "interior_hole"
    # diagonal contact with the border counts as touching (8-connectivity): a hole that touches
    # only through a diagonal chain
    m = _m((1, 5, 1, 5))
    m[0, 0] = True
    assert L.classify_invalid(m)["class"] == "edge"
    assert L.classify_invalid(np.ones((50, 50), bool))["class"] == "edge"


# ----------------------------------------------------------------------------
# sections and support
# ----------------------------------------------------------------------------
def test_support_bounds_and_section_rule_including_outer_edges():
    lo, hi, bl, bh = L.support_bounds(np.array([30.0]), np.array([0.3]))
    half_deg = (75.0 + L.guard_arcsec()) / 3600.0
    assert L.guard_arcsec() == pytest.approx(29.698484809835, rel=1e-12)
    assert hi[0] - 30.0 == pytest.approx(half_deg / math.cos(math.radians(0.3)), rel=2e-3)
    assert 30.0 - lo[0] == pytest.approx(half_deg / math.cos(math.radians(0.3)), rel=2e-3)
    assert bh[0] - 0.3 == pytest.approx(half_deg, rel=2e-3)
    ok = L.support_within_section
    assert ok("validation", 10.0, 16.999) and not ok("validation", 9.999, 10.06)
    assert not ok("validation", 16.9, 17.0)                 # upper bound exclusive for validation
    assert ok("train", 17.0, 46.999) and not ok("train", 16.99, 17.06) and not ok("train", 46.95, 47.0)
    assert ok("test", 47.0, 60.0) and not ok("test", 46.99, 47.05) and not ok("test", 59.99, 60.0001)
    assert not ok("outside", 0, 1) and not ok("train", float("nan"), 20.0)
    # a clump 0.02 deg from l=10 cannot pass (support reaches 0.029 deg further)
    lo2, hi2, _, _ = L.support_bounds(np.array([10.02]), np.array([0.0]))
    assert not ok("validation", lo2[0], hi2[0])
    lo3, hi3, _, _ = L.support_bounds(np.array([10.05]), np.array([0.0]))
    assert ok("validation", lo3[0], hi3[0])
    assert L.assign_section(10.0) == "validation" and L.assign_section(17.0) == "train" \
        and L.assign_section(47.0) == "test" and L.assign_section(60.0) == "test" \
        and L.assign_section(60.0001) == "outside" and L.assign_section(9.99) == "outside"


# ----------------------------------------------------------------------------
# FITS product: WCS identity, centre, checksums, hashes
# ----------------------------------------------------------------------------
def test_written_product_wcs_identity_centre_checksums_and_hashes(tmp_path):
    f = S.gaussian(10, -6, 9, 5, 70, 100.0)
    index, store = S.synthetic_world(CLUMP, func=f)
    prod = run_pipeline(index, store, A=30, B=16, PA=70)
    path = tmp_path / "clump_00001.fits"
    L.write_clump_fits(prod, path, "a" * 64, "ok", [], "train", True,
                       {70: "Jy/pixel", 160: "Jy/pixel", 250: "MJy/sr", 350: "MJy/sr", 500: "MJy/sr"},
                       {70: 4154.8, 160: 4154.8})
    keys = ["WCSAXES", "CRPIX1", "CRPIX2", "CDELT1", "CDELT2", "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2",
            "LONPOLE", "LATPOLE", "CUNIT1", "CUNIT2"]
    with fits.open(path, checksum=True) as hd:
        names = [h.name for h in hd]
        assert names == ["PRIMARY", "B70", "B160", "B250", "B350", "B500", "M70", "M160", "M250", "M350",
                         "M500", "ELLIPSE", "BKGMASK"]
        ref = {k: hd["B350"].header[k] for k in keys}
        for h in hd[1:]:
            assert {k: h.header[k] for k in keys} == ref, h.name
            assert h.verify_checksum() == 1 and h.verify_datasum() == 1
            w = WCS(h.header)
            c = SkyCoord(*w.pixel_to_world_values(24.5, 24.5), unit="deg", frame="galactic")
            assert c.separation(SkyCoord(l=CLUMP[0] * u.deg, b=CLUMP[1] * u.deg, frame="galactic")).arcsec < 0.01
        assert hd[0].header["POLSHA"] == "a" * 64 and hd[0].header["NOSTITCH"] is True
        assert hd["B70"].header["BUNIT"] == "MJy/sr" and hd["B70"].header["ORIGUNIT"] == "Jy/pixel"
        assert hd["B350"].header["NSRCMAP"] == 1
        np.testing.assert_array_equal(hd["ELLIPSE"].data, prod["ellipse"].astype(np.uint8))
        np.testing.assert_array_equal(hd["BKGMASK"].data, prod["geoms"]["1p5"].astype(np.uint8))
        a = L.array_hash([hd[f"B{b}"].data for b in L.BANDS])
    # corrupt one data byte -> the data checksum no longer verifies
    with fits.open(path) as hd:
        data_loc = hd["B350"].fileinfo()["datLoc"]
    raw = bytearray(path.read_bytes())
    raw[data_loc + 5000 // 4 * 2] ^= 0x01                     # one bit inside the B350 data block
    bad = tmp_path / "bad.fits"
    bad.write_bytes(bytes(raw))
    with fits.open(bad) as hd:
        assert hd["B350"].verify_datasum() != 1 and hd["B350"].verify_checksum() != 1
        assert hd["B160"].verify_datasum() == 1 and hd["B160"].verify_checksum() == 1
    # hashing: identical arrays collide, different arrays do not
    x = np.arange(5, dtype=np.float32)
    assert L.array_hash([x]) == L.array_hash([x.copy()]) and L.array_hash([x]) != L.array_hash([x + 1])
    assert a == L.array_hash([prod["bands"][b].img for b in L.BANDS])


def test_status_priority_and_background_insufficient():
    mk = lambda st, ok=True: types.SimpleNamespace(status=st)
    base_bkg = {b: {"1p5": {"sufficient": True}} for b in L.BANDS}
    prod = {"bands": {b: mk("ok") for b in L.BANDS}, "bkg": base_bkg}
    assert L.clump_status(prod) == ("ok", [])
    prod["bkg"] = {**base_bkg, 70: {"1p5": {"sufficient": False}}}
    assert L.clump_status(prod)[0] == "background_insufficient"
    prod["bands"][250] = mk("no_single_map")
    assert L.clump_status(prod)[0] == "no_single_map"
    prod["bands"][350] = mk("partial")
    assert L.clump_status(prod)[0] == "partial"


def test_peak_offset():
    img = np.zeros((50, 50), np.float32)
    img[29, 32] = 5.0                                     # 7.5 px east... x offset 7.5, y offset 4.5
    m = np.ones((50, 50), bool)
    assert L.peak_offset_arcsec(img, m) == pytest.approx(math.hypot(7.5, 4.5) * 3.0)
    m[29, 32] = False
    img[29, 32] = np.nan
    img[10, 10] = 6.0
    assert L.peak_offset_arcsec(img, m) == pytest.approx(math.hypot(14.5, 14.5) * 3.0)
    assert math.isnan(L.peak_offset_arcsec(img, np.zeros((50, 50), bool)))
