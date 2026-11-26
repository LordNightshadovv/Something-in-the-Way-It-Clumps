"""Fill rule, validity channel, and 'filled pixels never feed statistics' (policy v1.1 A.3-A.5)."""
from __future__ import annotations

import hashlib
import itertools

import numpy as np
import pytest
from astropy.io import fits

import model_input as M
import option_b_lib as O
import synth as S

L = O.L
CLUMP = (30.0, 0.3)


def brute_nearest(img, valid):
    """Independent loop implementation: nearest valid pixel, ties -> lowest row, then lowest column."""
    out = img.copy()
    n = img.shape[0]
    for y, x in itertools.product(range(n), range(n)):
        if valid[y, x]:
            continue
        best, bv = None, None
        for yy in range(n):
            for xx in range(n):
                if not valid[yy, xx]:
                    continue
                d = (yy - y) ** 2 + (xx - x) ** 2
                key = (d, yy, xx)
                if best is None or key < best:
                    best, bv = key, img[yy, xx]
        out[y, x] = bv
    return out


def test_fill_matches_independent_brute_force_on_random_masks():
    rng = np.random.default_rng(1)
    for _ in range(3):
        img = rng.normal(size=(50, 50)).astype(np.float32)
        valid = rng.random((50, 50)) > 0.3
        valid[0, 0] = True
        filled, fm = M.nearest_valid_fill(img, valid)
        assert np.array_equal(filled, brute_nearest(img, valid))
        assert np.array_equal(fm, ~valid)


@pytest.mark.parametrize("valid_cells,expected", [
    # four axis neighbours at distance 1 -> lowest row wins
    ({(9, 10): 1.0, (10, 9): 2.0, (10, 11): 3.0, (11, 10): 4.0}, 1.0),
    # same row, equal distance -> lowest column
    ({(10, 9): 2.0, (10, 11): 3.0}, 2.0),
    # same column, equal distance -> lowest row
    ({(8, 10): 5.0, (12, 10): 6.0}, 5.0),
    # four diagonals at d^2 = 2 -> (9, 9): lowest row then lowest column
    ({(9, 9): 7.0, (9, 11): 8.0, (11, 9): 9.0, (11, 11): 10.0}, 7.0),
    # different rows and columns at the same d^2 = 4: (8,10) before (10,8)
    ({(8, 10): 11.0, (10, 8): 12.0}, 11.0),
    # a nearer pixel beats several farther ones regardless of order
    ({(10, 12): 13.0, (9, 9): 14.0, (30, 30): 15.0}, 14.0),
])
def test_fill_ties_go_to_lowest_row_then_lowest_column(valid_cells, expected):
    img = np.zeros((50, 50), np.float32)
    valid = np.zeros((50, 50), bool)
    for (y, x), v in valid_cells.items():
        img[y, x] = v
        valid[y, x] = True
    filled, _ = M.nearest_valid_fill(img, valid)
    assert (10, 10) not in valid_cells and filled[10, 10] == expected
    # exactly the nearest-valid rule, same as the brute force
    assert np.array_equal(filled, brute_nearest(img, valid))


def test_fill_is_deterministic_and_independent_of_values():
    rng = np.random.default_rng(7)
    valid = rng.random((50, 50)) > 0.5
    valid[25, 25] = True
    a = rng.normal(size=(50, 50)).astype(np.float32)
    f1, _ = M.nearest_valid_fill(a, valid)
    f2, _ = M.nearest_valid_fill(a.copy(), valid.copy())
    assert f1.tobytes() == f2.tobytes()
    # all valid pixels carry the same value: the index rule still decides which pixel is read (no value-dependence)
    b = np.where(valid, 1.0, 0.0).astype(np.float32)
    f3, _ = M.nearest_valid_fill(b, valid)
    assert np.all(f3 == 1.0)
    # the source index of every filled pixel does not depend on the values
    idx = np.arange(2500, dtype=np.float64).reshape(50, 50)
    fi, _ = M.nearest_valid_fill(idx, valid)
    fi2, _ = M.nearest_valid_fill(idx * 3.0 + 1.0, valid)
    assert np.array_equal((fi2 - 1.0) / 3.0, fi)


def test_fill_never_touches_valid_pixels_and_returns_no_nan():
    rng = np.random.default_rng(3)
    img = rng.normal(size=(50, 50)).astype(np.float32)
    valid = rng.random((50, 50)) > 0.4
    valid[3, 3] = True
    stored = np.where(valid, img, np.nan).astype(np.float32)        # what the FITS holds
    filled, fm = M.nearest_valid_fill(stored, valid)
    assert filled[valid].tobytes() == stored[valid].tobytes()       # bit-identical valid pixels
    assert np.isfinite(filled).all()                                  # NaN never survives as a fill
    assert fm.sum() == (~valid).sum()
    # every filled value is a value that occurs among the valid pixels
    assert set(np.unique(filled[fm])).issubset(set(np.unique(stored[valid])))
    assert np.isnan(stored[~valid]).all()                             # input untouched


def test_fill_unfillable_band_and_bad_inputs_raise():
    with pytest.raises(ValueError):
        M.nearest_valid_fill(np.full((50, 50), np.nan, np.float32), np.zeros((50, 50), bool))
    img = np.ones((50, 50), np.float32)
    img[5, 5] = np.nan
    with pytest.raises(ValueError):
        M.nearest_valid_fill(img, np.ones((50, 50), bool))           # a "valid" pixel that is NaN
    with pytest.raises(ValueError):
        M.nearest_valid_fill(np.ones((50, 50)), np.ones((50, 49), bool))     # shape mismatch


def _build(tmp_path, sky_holes, A=24.0, B=24.0, PA=0.0, func=None, **kw):
    index, store, ext = S.world_with_sky_holes(CLUMP, sky_holes=sky_holes,
                                               func=func or S.gaussian(0, 0, 8, 8, 0, 100.0), **kw)
    parents = S.parents_table([{"clump_id": 1, "lon": CLUMP[0], "lat": CLUMP[1], "A": A, "B": B, "PA": PA}])
    prod = O.build_clump_product_b(parents.iloc[0].to_dict(), parents, index, store, ext)
    verdict = O.option_b_decision(prod)
    path = tmp_path / "clump_00001.fits"
    O.write_option_b_fits(prod, path, "0" * 64, "1" * 64, "included_B_recovered", [], "train", True,
                          {70: "Jy/pixel", 160: "Jy/pixel", 250: "MJy/sr", 350: "MJy/sr", 500: "MJy/sr"},
                          {70: 4154.8, 160: 4154.8}, verdict)
    return prod, verdict, path


def test_fits_keeps_nan_never_stores_fill_and_model_input_does_not_modify_the_file(tmp_path):
    # holes outside the 12-arcsec-radius target ellipse in two different bands
    holes = {(250, 30.0): [(45.0, 20.0, 7.0)], (160, 30.0): [(-50.0, -30.0, 6.0)]}
    prod, verdict, path = _build(tmp_path, holes)
    assert verdict["B_coverage"] and not verdict["strict_coverage"]
    sha0 = hashlib.sha256(path.read_bytes()).hexdigest()
    with fits.open(path) as hd:
        for b in L.BANDS:
            img, m = hd[f"B{b}"].data, hd[f"M{b}"].data
            np.testing.assert_array_equal(m.astype(bool), np.isfinite(img))
            assert np.isnan(img[m == 0]).all()
        assert (hd["M250"].data == 0).sum() > 0 and (hd["M160"].data == 0).sum() > 0
        assert (hd["M70"].data == 0).sum() == 0
        assert hd[0].header["NOFILL"] is True and hd[0].header["INCL_B"] is True and hd[0].header["INCL_A"] is False
    mi = M.model_input_from_fits(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha0          # reading + filling never writes back
    assert np.isfinite(mi.x).all() and mi.x.shape == (7, 50, 50) and mi.x.dtype == np.float32
    assert np.array_equal(M.filled_masks_from_fits(path), mi.filled) and mi.filled.shape == (5, 50, 50)
    assert mi.normalized is False and M.NORMALIZATION_FITTED is False
    # validity channel: 0 exactly where any band was filled
    with fits.open(path) as hd:
        anyinv = np.any([hd[f"M{b}"].data == 0 for b in L.BANDS], axis=0)
    assert np.array_equal(mi.x[6] == 0, anyinv) and np.array_equal(mi.validity == 0, anyinv)
    assert set(np.unique(mi.x[6])) == {0.0, 1.0}
    # ellipse channel equals the stored ELLIPSE
    with fits.open(path) as hd:
        assert np.array_equal(mi.x[5].astype(bool), hd["ELLIPSE"].data.astype(bool))
    # valid pixels bit-identical to stored (SPIRE: no subtraction), PACS: stored - BKGVAL
    with fits.open(path) as hd:
        for i, b in enumerate(L.BANDS):
            img = hd[f"B{b}"].data
            m = hd[f"M{b}"].data.astype(bool)
            if b in M.SUBTRACT_BANDS:
                bk = hd[f"B{b}"].header["BKGVAL"]
                np.testing.assert_array_equal(mi.x[i][m], (img[m].astype(np.float64) - bk).astype(np.float32))
            else:
                assert mi.x[i][m].tobytes() == np.asarray(img[m], dtype="<f4").tobytes()
            assert mi.filled[i].sum() == (~m).sum()


def test_validity_channel_is_all_ones_for_a_complete_clump(tmp_path):
    prod, verdict, path = _build(tmp_path, {})
    assert verdict["strict_coverage"]
    mi = M.model_input_from_fits(path)
    assert np.all(mi.x[6] == 1.0) and not mi.filled.any()
    assert all(v == 0 for v in mi.n_filled.values())


def test_subtraction_happens_after_fill_and_only_in_70_and_160(tmp_path):
    holes = {(70, 30.0): [(40.0, 0.0, 6.0)], (350, 30.0): [(-40.0, 10.0, 6.0)]}
    prod, verdict, path = _build(tmp_path, holes, func=S.gaussian(0, 0, 8, 8, 0, 100.0), constant=500.0)
    s = M.read_stored_clump(path)
    mi = M.make_model_input(s["img"], s["valid"], s["ellipse"], {b: s["background"][b] for b in L.BANDS})
    for i, b in enumerate(L.BANDS):
        f, _ = M.nearest_valid_fill(s["img"][b], s["valid"][b])
        want = f.astype(np.float64) - (float(s["background"][b]) if b in (70, 160) else 0.0)
        np.testing.assert_array_equal(mi.x[i], want.astype(np.float32))
    # a missing background for a subtracted band refuses to build the input
    with pytest.raises(ValueError):
        M.make_model_input(s["img"], s["valid"], s["ellipse"], {70: None, 160: 1.0})


def test_statistics_ignore_filled_pixels():
    rng = np.random.default_rng(5)
    img = rng.normal(100.0, 5.0, size=(50, 50)).astype(np.float64)
    img[8:16, 8:16] = 5000.0                                     # a bright patch (8 x 8 pixels)
    valid = np.ones((50, 50), bool)
    valid[11:13, 10:14] = False                                  # hole of 8 pixels inside the patch
    valid[40:44, 5:9] = False                                    # hole in ordinary sky
    stored = np.where(valid, img, np.nan)
    filled, fm = M.nearest_valid_fill(stored, valid)
    # the fill copies 5000 into the hole: totals on the FILLED array would count 8 invented pixels
    assert int((stored[8:16, 8:16] == 5000.0).sum()) == 56
    assert int((filled[8:16, 8:16] == 5000.0).sum()) == 64
    ell = np.zeros((50, 50), bool)
    ell[8:16, 8:16] = True
    naive_total = float(filled[ell].sum())
    assert M.valid_only_total(filled, fm, ell) == pytest.approx(np.nansum(np.where(ell, stored, np.nan)))
    assert naive_total - M.valid_only_total(filled, fm, ell) == pytest.approx(8 * 5000.0)
    assert M.valid_only_total(filled, fm) == pytest.approx(np.nansum(stored))
    # peak: valid-only peak equals the peak of the stored (NaN) array, also when the fill value is poisoned
    poisoned = filled.copy()
    poisoned[fm] = 1.0e9
    assert M.valid_only_peak(poisoned, fm) == np.nanmax(stored)
    assert M.valid_only_total(poisoned, fm) == pytest.approx(np.nansum(stored))
    # background: the pilot estimator on stored NaN pixels == valid-only estimator on the filled / poisoned array
    geom = np.ones((50, 50), bool)
    geom[8:16, 8:16] = False
    ref = L.background_estimate(stored, valid, geom)
    for arr in (filled, poisoned):
        got = M.valid_only_background(arr, fm, geom)
        assert got["value"] == ref["value"] and got["n_input"] == ref["n_input"] and got["scatter"] == ref["scatter"]
    # while a naive estimate on the filled array uses more pixels (the filled ones)
    naive = L.background_estimate(filled, np.ones((50, 50), bool), geom)
    assert naive["n_input"] == ref["n_input"] + int((fm & geom).sum())
    assert L.background_estimate(poisoned, np.ones((50, 50), bool), geom)["n_input"] == naive["n_input"]   # the mask is what excludes them
    # peak offset: uses the mask
    assert L.peak_offset_arcsec(poisoned, ~fm) == L.peak_offset_arcsec(stored, valid)


def test_header_background_equals_valid_only_background(tmp_path):
    holes = {(160, 30.0): [(60.0, 40.0, 9.0)], (250, 30.0): [(-55.0, 35.0, 9.0)]}
    prod, verdict, path = _build(tmp_path, holes)
    s = M.read_stored_clump(path)
    for b in L.BANDS:
        f, fm = M.nearest_valid_fill(s["img"][b], s["valid"][b])
        est = M.valid_only_background(f, fm, prod["geoms"]["1p5"])
        assert est["value"] == pytest.approx(s["background"][b], rel=1e-12, abs=0)   # FITS card keeps ~15 digits
