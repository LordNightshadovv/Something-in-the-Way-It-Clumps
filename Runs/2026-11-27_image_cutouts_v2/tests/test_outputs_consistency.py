"""The 17,596 cutouts, manifest, consolidated arrays and the comparison with the earlier tested products (real outputs)."""
import json

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

import cutouts_v2_lib as C

import compare_prior as CP

L = C.L
BANDS = C.BANDS


@pytest.fixture(scope="module")
def man(out_dir):
    return pd.read_csv(out_dir / "cutout_manifest.csv", float_precision="round_trip")


def test_manifest_has_all_parents_in_ascending_id_order(man):
    assert len(man) == 17596 and man.clump_id.is_unique
    assert (man.clump_id.to_numpy() == np.sort(man.clump_id.to_numpy())).all()
    assert (man.row.to_numpy() == np.arange(17596)).all()
    parents = L.load_parents()
    assert (man.clump_id.to_numpy() == parents.clump_id.to_numpy()).all()


def test_every_cutout_file_exists_and_verifies(man, out_dir):
    shas = C.policy_hashes()
    bid = C.code_fingerprint()
    rng = np.random.default_rng(1)
    for cid in rng.choice(man.clump_id.to_numpy(), size=60, replace=False):
        assert C.verify_existing(C.fits_path(out_dir, int(cid)), int(cid), bid, shas)
    assert len(list((out_dir / "cutouts").glob("clump_*.fits"))) == 17596
    assert not list((out_dir / "cutouts").glob("*.tmp"))


def test_samples_are_nested_and_count_matches_flags(man):
    assert (man.incl_A & ~man.incl_B).sum() == 0 and (man.incl_B & ~man.incl_C).sum() == 0
    assert (man["sample"] == "A").sum() == man.incl_A.sum()
    assert (man["sample"] == "B").sum() == (man.incl_B & ~man.incl_A).sum()
    assert (man["sample"] == "C").sum() == (man.incl_C & ~man.incl_B).sum()
    assert (man["sample"] == "none").sum() == (~man.incl_C).sum()
    assert man[~man.incl_C].reason_C.eq("section_support_fail").all()


def test_manifest_decisions_reproduce_option_b_rule_b_all(man):
    rb = pd.read_csv(CP.OBR / "rule_b_all.csv", float_precision="round_trip")
    summ, diffs = CP.compare_decisions(man, rb)
    assert summ["n_mismatching_cells"] == 0, summ["mismatches_per_column"]
    assert not diffs


def test_prior_comparison_json_records_bit_identity(out_dir):
    r = json.loads((out_dir / "prior_comparison.json").read_text())
    assert r["pilot_100"]["n_clumps"] == 100 and r["pilot_100"]["hdus_not_bit_identical"] == 0
    assert r["option_b_151"]["n_clumps"] == 151 and r["option_b_151"]["hdus_not_bit_identical"] == 0
    assert r["pilot_100"]["hdus_with_data_compared"] == 1200 and r["option_b_151"]["hdus_with_data_compared"] == 1812
    assert r["manifest_vs_rule_b_all"]["n_mismatching_cells"] == 0


def test_arrays_equal_the_fits_for_random_rows(man, out_dir):
    arr = out_dir / "arrays"
    raw = np.load(arr / "raw_bands.npy", mmap_mode="r")
    val = np.load(arr / "valid.npy", mmap_mode="r")
    ell = np.load(arr / "ellipse.npy", mmap_mode="r")
    bkg = np.load(arr / "background.npy")
    assert raw.shape == (17596, 5, 50, 50) and raw.dtype == np.float32
    assert val.shape == (17596, 5, 50, 50) and val.dtype == np.uint8
    assert ell.shape == (17596, 50, 50) and ell.dtype == np.uint8
    assert bkg.shape == (17596, 5) and bkg.dtype == np.float32
    rng = np.random.default_rng(2)
    for i in rng.choice(17596, size=40, replace=False):
        cid = int(man.clump_id.iloc[i])
        with fits.open(C.fits_path(out_dir, cid), memmap=False) as hd:
            for j, b in enumerate(BANDS):
                assert np.asarray(raw[i, j]).tobytes() == np.asarray(hd[f"B{b}"].data, np.float32).tobytes()
                assert np.array_equal(val[i, j], hd[f"M{b}"].data)
                bk = hd[f"B{b}"].header.get("BKGVAL")
                assert (np.isnan(bkg[i, j]) if bk is None else bkg[i, j] == np.float32(bk))
            assert np.array_equal(ell[i], hd["ELLIPSE"].data)
    assert json.loads((arr / "arrays_manifest.json").read_text())["verification"]["passed"]


def test_valid_equals_isfinite_everywhere_and_invalid_is_nan_not_zero(out_dir):
    raw = np.load(out_dir / "arrays" / "raw_bands.npy", mmap_mode="r")
    val = np.load(out_dir / "arrays" / "valid.npy", mmap_mode="r")
    bad = 0
    for s in range(0, 17596, 2000):
        r, v = np.asarray(raw[s:s + 2000]), np.asarray(val[s:s + 2000]).astype(bool)
        bad += int((np.isfinite(r) != v).sum())
    assert bad == 0


def test_index_csv_matches_manifest(man, out_dir):
    idx = pd.read_csv(out_dir / "arrays" / "index.csv")
    assert (idx.clump_id == man.clump_id).all() and (idx.row == man.row).all() and (idx.section == man.section).all()
    for S in "ABC":
        assert (idx[f"incl_{S}"] == man[f"incl_{S}"]).all()
    for b in BANDS:
        assert (idx[f"n_filled_{b}"] == man[f"n_invalid_{b}"]).all()


def test_automatic_checks_all_pass(out_dir):
    r = json.loads((out_dir / "automatic_checks.json").read_text())
    assert r["overall_pass"] and r["n_clumps_checked"] == 17596
    for name, c in r["checks"].items():
        assert c["passed"], (name, list(c["failures"].items())[:3])
    assert r["checks"]["spot_resample_independent_formula"]["max_relative_error_seen"] < 1e-5
