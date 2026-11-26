"""Regression against the pilot: strict inclusion of its 100 clumps, and bit-identical pixels for complete clumps.

The first test needs ``outputs/rule_b_all.csv``; the second also needs the tile-validity cache
(environment variable OPTION_B_CACHE_DIR) and rebuilds clumps from the real source maps (pilot clumps are
all in the training / validation sections, l < 47).  Both are skipped with an explicit reason if their inputs
are missing; ``run_checks.py`` fails if they were skipped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

import conftest
import option_b_lib as O

L = O.L
OUT = O.RUN / "outputs"


def _need_rb():
    f = OUT / "rule_b_all.csv"
    if not f.exists():
        pytest.skip("outputs/rule_b_all.csv not built yet")
    return pd.read_csv(f).set_index("clump_id", drop=False)


def test_strict_rule_reproduces_pilot_inclusion_and_maps_for_the_100_clumps():
    rb = _need_rb()
    man = pd.read_csv(O.PILOT_MANIFEST)
    assert len(man) == 100 and (man.pmw_glon_deg < 47.0).all()
    n_ok = 0
    for r in man.itertuples():
        row = rb.loc[r.clump_id]
        assert bool(row.strict_A) == bool(r.in_main_sample), r.clump_id
        assert row.section == r.section and bool(row.section_support_pass) == bool(r.section_support_pass)
        for b in L.BANDS:
            ok = getattr(r, f"band_status_{b}") == "ok"
            assert bool(row[f"complete_{b}"]) == ok, (r.clump_id, b)
            pilot_map = getattr(r, f"src_file_{b}")
            assert row[f"v1_map_{b}"] == pilot_map, (r.clump_id, b)            # the pilot/v1 rule is reproduced
            if ok:
                assert row[f"map_{b}"] == pilot_map and row[f"n_invalid_{b}"] == 0
                n_ok += 1
            elif row[f"map_{b}"] == pilot_map:
                assert row[f"n_invalid_{b}"] == pytest.approx(round((1 - getattr(r, f"valid_fraction_{b}")) * 2500))
                assert row[f"n_invalid_ellipse_{b}"] == getattr(r, f"invalid_in_ellipse_{b}")
    assert man.in_main_sample.sum() == 86
    assert n_ok == 500 - 20      # 20 clump-bands are incomplete in the pilot (14 partial clumps)


def test_rebuilding_pilot_clumps_gives_bit_identical_pixels_for_complete_bands():
    cache = conftest.real_cache_dir()
    if cache is None or not cache.exists():
        pytest.skip("set OPTION_B_CACHE_DIR to the tile-validity cache directory")
    man = pd.read_csv(O.PILOT_MANIFEST)
    sel = pd.read_csv(O.PILOT_SELECTION)
    ids = []
    ids += sel[sel.group == "stress_stitched160_v1"].clump_id.tolist()[:3]     # 160 um stitched in v1
    ids += sel[sel.group == "train_rep"].clump_id.tolist()[:2]
    ids += sel[sel.group == "val_rep"].clump_id.tolist()[:2]
    ids += man[man.status == "partial"].clump_id.tolist()[:3]                  # incomplete clumps: complete bands only
    parents = L.load_parents()
    pidx = parents.set_index("clump_id")
    index = L.load_v1().make_tile_index()
    store = L.TileStore(cache, max_open=12)
    ext = O.ExteriorStore(cache)
    n_compared = 0
    for cid in ids:
        prow = pidx.loc[cid]
        row = {"clump_id": int(cid), "pmw_glon_deg": float(prow.pmw_glon_deg), "pmw_glat_deg": float(prow.pmw_glat_deg),
               "FWHMA": float(prow.FWHMA), "FWHMB": float(prow.FWHMB), "PA": float(prow.PA)}
        prod = O.build_clump_product_b(row, parents, index, store, ext)
        with fits.open(O.PILOT_OUT / "cutouts" / f"clump_{cid:05d}.fits", memmap=False) as hd:
            for b in L.BANDS:
                res = prod["bands"][b]
                pilot_img = np.asarray(hd[f"B{b}"].data, np.float32)
                pilot_mask = np.asarray(hd[f"M{b}"].data, np.uint8)
                if hd[f"B{b}"].header["SRCFILE"] != (res.tile.image_path.name if res.tile is not None else "NONE"):
                    assert prod["binfo"][b]["differs_from_v1"]               # a recorded map-choice difference
                    continue
                assert np.array_equal(res.img, pilot_img, equal_nan=True)
                assert res.img[np.isfinite(res.img)].tobytes() == pilot_img[np.isfinite(pilot_img)].tobytes()
                assert np.array_equal(res.mask.astype(np.uint8), pilot_mask)
                assert hd[f"B{b}"].header["BKGVAL"] == prod["bkg"][b]["1p5"]["value"] or (
                    hd[f"B{b}"].header["BKGVAL"] is None and not np.isfinite(prod["bkg"][b]["1p5"]["value"]))
                n_compared += 1
            assert np.array_equal(prod["ellipse"].astype(np.uint8), np.asarray(hd["ELLIPSE"].data))
            assert np.array_equal(prod["geoms"]["1p5"].astype(np.uint8), np.asarray(hd["BKGMASK"].data))
    assert n_compared >= 4 * len(ids)
