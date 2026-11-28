"""M1: the two normalisation variants (v1 and allsub): constants, z_bkg, mirror of the original definitions.

Synthetic tests use a dataset whose SPIRE background depends on longitude (the validation section, l < 17, has the higher
background, as in the real data).  Real-data tests read the saved outputs of ``build_normalization.py`` and a small number of
train / validation rows of the real arrays (never a held-out row).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import v2_data as D
import v2_norm as N
import v2_upstream as UP

RUN = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def upstream_fit_one():
    mod = UP.load_module("fit_normalization_upstream", UP.DATA_RUN_REL + "/scripts/fit_normalization.py")
    return mod.fit_one


@pytest.fixture(scope="module")
def upstream_loader():
    return UP.load_cutouts_loader()


def _arrays(syn):
    a = syn["out"] / "arrays"
    raw = np.load(a / "raw_bands.npy")
    valid = np.load(a / "valid.npy")
    bkg = np.load(a / "background.npy")
    sig = np.load(a / "background_scatter.npy").astype(np.float64)
    return raw, valid, bkg, sig


def _rows(syn, section):
    return np.flatnonzero(syn["section"] == section)


# ------------------------------------------------------------------------------------------------ constants mirror the original
def test_v1_constants_equal_the_original_fit_one_on_synthetic_data(syn, upstream_fit_one):
    raw, valid, bkg, sig = _arrays(syn)
    rows = _rows(syn, "train")
    mine = N.fit_constants(raw, valid, bkg, sig, rows, N.VARIANTS["v1"])
    ref = upstream_fit_one(raw, valid, bkg, sig, rows)
    for k in ("s_band", "mu_band", "sigma_band", "n_pixels", "n_clumps_for_s_band"):
        assert mine[k] == ref[k], k
    assert mine["n_clumps_used_for_mu_sigma"] == ref["n_clumps_used_for_mu_sigma"]


def test_allsub_constants_differ_from_v1_only_in_the_spire_bands(syn):
    raw, valid, bkg, sig = _arrays(syn)
    rows = _rows(syn, "train")
    v1 = N.fit_constants(raw, valid, bkg, sig, rows, N.VARIANTS["v1"])
    al = N.fit_constants(raw, valid, bkg, sig, rows, N.VARIANTS["allsub"])
    ns = N.fit_constants(raw, valid, bkg, sig, rows, N.VARIANTS["nosub"])
    assert v1["s_band"] == al["s_band"] == ns["s_band"]              # s_band does not depend on the subtraction
    for b in ("70", "160"):
        assert v1["mu_band"][b] == al["mu_band"][b] and v1["sigma_band"][b] == al["sigma_band"][b]
    for b in ("250", "350", "500"):
        assert abs(v1["mu_band"][b] - al["mu_band"][b]) > 0.5        # the arcsinh of the (large) unsubtracted SPIRE level
        assert v1["mu_band"][b] == ns["mu_band"][b] and v1["sigma_band"][b] == ns["sigma_band"][b]
    assert al["subtract_bands"] == [70, 160, 250, 350, 500] and ns["subtract_bands"] == []


def test_constants_use_training_rows_only(syn):
    """Adding validation rows to the 'training' rows changes the constants: the function uses exactly the rows it is given."""
    raw, valid, bkg, sig = _arrays(syn)
    tr = _rows(syn, "train")
    both = np.concatenate([tr, _rows(syn, "validation")])
    a = N.fit_constants(raw, valid, bkg, sig, tr, N.VARIANTS["allsub"])
    b = N.fit_constants(raw, valid, bkg, sig, both, N.VARIANTS["allsub"])
    assert a["n_clumps_used_for_mu_sigma"] == len(tr) and b["n_clumps_used_for_mu_sigma"] == len(both)
    assert a["mu_band"]["250"] != b["mu_band"]["250"]


def test_withheld_background_in_any_subtracted_band_excludes_the_clump():
    n = 5
    raw = np.random.default_rng(0).normal(100, 5, (n, 5, 50, 50)).astype(np.float32)
    valid = np.ones((n, 5, 50, 50), np.uint8)
    bkg = np.full((n, 5), 90.0, np.float32)
    bkg[2, 3] = np.nan                                              # 350 um withheld for clump 2
    sig = np.full((n, 5), 5.0)
    v1 = N.fit_constants(raw, valid, bkg, sig, np.arange(n), N.VARIANTS["v1"])
    al = N.fit_constants(raw, valid, bkg, sig, np.arange(n), N.VARIANTS["allsub"])
    assert v1["n_clumps_used_for_mu_sigma"] == 5                    # SPIRE background not needed in v1
    assert al["n_clumps_used_for_mu_sigma"] == 4
    with pytest.raises(ValueError):
        N.normalize_stack(raw, valid, bkg, N.band_arrays(al), N.VARIANTS["allsub"], lambda *a: (a[0], ~a[1]))


# ------------------------------------------------------------------------------------------------ transform mirrors the loader
def test_v1_normalize_stack_equals_the_original_loader_function_bitwise(syn, upstream_loader):
    raw, valid, bkg, sig = _arrays(syn)
    rows = np.concatenate([_rows(syn, "train")[:40], _rows(syn, "validation")[:40]])
    c = N.fit_constants(raw, valid, bkg, sig, _rows(syn, "train"), N.VARIANTS["v1"])
    const = N.band_arrays(c)
    z, filled = N.normalize_stack(raw[rows], valid[rows], bkg[rows], const, N.VARIANTS["v1"], upstream_loader.nearest_valid_fill)
    zr, fr = upstream_loader.normalize_stack(raw[rows], valid[rows], bkg[rows], const)
    assert np.array_equal(z, zr) and np.array_equal(filled, fr)
    assert filled.any(), "the synthetic dataset must exercise the nearest-valid fill"


def test_allsub_equals_an_independent_per_pixel_formula(syn, upstream_loader):
    raw, valid, bkg, sig = _arrays(syn)
    tr = _rows(syn, "train")
    c = N.fit_constants(raw, valid, bkg, sig, tr, N.VARIANTS["allsub"])
    const = N.band_arrays(c)
    r = _rows(syn, "validation")[:25]
    z, filled = N.normalize_stack(raw[r], valid[r], bkg[r], const, N.VARIANTS["allsub"], upstream_loader.nearest_valid_fill)
    for i, row in enumerate(r):
        for j, b in enumerate(N.BANDS):
            img = raw[row, j].astype(np.float64)
            v = valid[row, j].astype(bool)
            if (~v).any():
                img = upstream_loader.nearest_valid_fill(raw[row, j], v)[0].astype(np.float64)
            x = img - float(bkg[row, j])
            y = np.arcsinh(x / c["s_band"][str(b)])
            expect = (y - c["mu_band"][str(b)]) / c["sigma_band"][str(b)]
            assert np.max(np.abs(z[i, j] - expect)) < 2e-5       # float32 output
    # v1 and allsub agree at 70 and 160 um and differ in SPIRE
    z1, _ = N.normalize_stack(raw[r], valid[r], bkg[r], N.band_arrays(N.fit_constants(raw, valid, bkg, sig, tr, N.VARIANTS["v1"])),
                              N.VARIANTS["v1"], upstream_loader.nearest_valid_fill)
    assert np.array_equal(z1[:, :2], z[:, :2]) and not np.allclose(z1[:, 2:], z[:, 2:])


# ------------------------------------------------------------------------------------------------ z_bkg across splits (M1)
def _zbkg(syn, variant):
    raw, valid, bkg, sig = _arrays(syn)
    tr, va = _rows(syn, "train"), _rows(syn, "validation")
    const = N.band_arrays(N.fit_constants(raw, valid, bkg, sig, tr, N.VARIANTS[variant]))
    return {"train": N.z_background(bkg[tr], const, N.VARIANTS[variant]), "validation": N.z_background(bkg[va], const, N.VARIANTS[variant])}


def test_allsub_gives_equal_z_bkg_across_splits_and_v1_does_not(syn):
    """Synthetic regional background offset: allsub -> identical z_bkg in train and validation (zero shift, zero spread);
    v1 -> a SPIRE shift of several tenths of a sigma; 70 and 160 um (subtracted in both) are identical."""
    v1, al = _zbkg(syn, "v1"), _zbkg(syn, "allsub")
    cmp_v1, cmp_al = N.split_comparison(v1), N.split_comparison(al)
    for b in ("70", "160", "250", "350", "500"):
        assert abs(cmp_al[b]["shift_validation_minus_train"]) < 1e-12, b
        assert cmp_al[b]["train"]["std"] < 1e-9 and cmp_al[b]["validation"]["std"] < 1e-9, b
    for b in ("70", "160"):
        assert abs(cmp_v1[b]["shift_validation_minus_train"]) < 1e-12
    for b in ("250", "350", "500"):
        assert abs(cmp_v1[b]["shift_validation_minus_train"]) > 0.2, (b, cmp_v1[b]["shift_validation_minus_train"])
        assert cmp_v1[b]["train"]["std"] > 0.05
    # the value of the constant: -mu/sigma of the band
    raw, valid, bkg, sig = _arrays(syn)
    c = N.fit_constants(raw, valid, bkg, sig, _rows(syn, "train"), N.VARIANTS["allsub"])
    assert abs(al["train"][0, 2] - (-c["mu_band"]["250"] / c["sigma_band"]["250"])) < 1e-12


def test_field_mean_z_shift_is_smaller_with_allsub(syn):
    raw, valid, bkg, sig = _arrays(syn)
    tr, va = _rows(syn, "train"), _rows(syn, "validation")
    shifts = {}
    for v in N.VARIANT_ORDER:
        const = N.band_arrays(N.fit_constants(raw, valid, bkg, sig, tr, N.VARIANTS[v]))
        a = N.field_mean_z(raw, valid, bkg, const, N.VARIANTS[v], tr)
        b = N.field_mean_z(raw, valid, bkg, const, N.VARIANTS[v], va)
        shifts[v] = np.abs(b.mean(axis=0) - a.mean(axis=0))
    assert (shifts["allsub"][2:] < 0.25 * shifts["v1"][2:]).all()


def test_zbkg_is_exactly_the_zscore_of_the_background_level(syn):
    raw, valid, bkg, sig = _arrays(syn)
    tr = _rows(syn, "train")
    c = N.fit_constants(raw, valid, bkg, sig, tr, N.VARIANTS["v1"])
    const = N.band_arrays(c)
    z = N.z_background(bkg[tr], const, N.VARIANTS["v1"])
    for j, b in enumerate(N.BANDS):
        x = float(bkg[tr[0], j]) if b in (250, 350, 500) else 0.0
        assert abs(z[0, j] - (np.arcsinh(x / c["s_band"][str(b)]) - c["mu_band"][str(b)]) / c["sigma_band"][str(b)]) < 1e-12


# ------------------------------------------------------------------------------------------------ real saved outputs
@pytest.fixture(scope="module")
def real_consts():
    return json.loads((RUN / "outputs/normalization_constants_v2.json").read_text())


def test_real_v1_constants_reproduce_the_dataset_runs_file_exactly(real_consts):
    ref = json.loads(D.DataSource().constants_path.read_text())
    assert UP.sha256_file(D.DataSource().constants_path) == UP.PINS["Runs/2026-11-27_image_cutouts_v2/outputs/normalization_constants.json"]
    n = 0
    for S, per_b in real_consts["variants"]["v1"]["samples"].items():
        for b, fit in per_b.items():
            for k in ("s_band", "mu_band", "sigma_band", "n_pixels"):
                assert fit[k] == ref["samples"][S][b][k], (S, b, k)
            n += 1
    assert n == 6                                                    # samples A, B x buffers 0, 1, 5
    assert real_consts["reproduction_of_dataset_run_constants_by_variant_v1"]["max_abs_difference"]["mu_band"] == 0.0
    assert set(real_consts["variants"]) == {"v1", "allsub", "nosub"}


def test_real_allsub_and_nosub_constants(real_consts):
    for S, per_b in real_consts["variants"]["allsub"]["samples"].items():
        for b, fit in per_b.items():
            assert fit["n_clumps_used_for_mu_sigma"] == fit["n_clumps_in_training_set"]
            assert fit["subtract_bands"] == [70, 160, 250, 350, 500]
            v1 = real_consts["variants"]["v1"]["samples"][S][b]
            assert fit["s_band"] == v1["s_band"] and fit["mu_band"]["70"] == v1["mu_band"]["70"]
            assert fit["mu_band"]["250"] < 1.0 < v1["mu_band"]["250"]         # background removed: mu falls from about 3.4 to about 0.3
            ns = real_consts["variants"]["nosub"]["samples"][S][b]
            assert ns["n_clumps_used_for_mu_sigma"] == ns["n_clumps_in_training_set"]
            assert ns["subtract_bands"] == [] and ns["s_band"] == v1["s_band"]
            for band in ("250", "350", "500"):
                assert ns["mu_band"][band] == v1["mu_band"][band] and ns["sigma_band"][band] == v1["sigma_band"][band]
            for band in ("70", "160"):
                assert ns["mu_band"][band] != v1["mu_band"][band]


def test_real_z_bkg_report_allsub_has_zero_shift_and_v1_reproduces_the_audit():
    rep = json.loads((RUN / "outputs/z_bkg_report.json").read_text())
    assert rep["partitions"] == ["train", "validation"]
    assert "not computed" in rep["held_out_partition"]
    for S in ("A", "B"):
        for b in ("0", "1", "5"):
            al = rep["samples"][S][b]["allsub"]["z_bkg"]
            v1 = rep["samples"][S][b]["v1"]["z_bkg"]
            for band in ("70", "160", "250", "350", "500"):
                assert abs(al[band]["shift_validation_minus_train"]) < 1e-9, (S, b, band)
                assert al[band]["train"]["std"] < 1e-9 and al[band]["validation"]["std"] < 1e-9
            for band in ("250", "350", "500"):
                assert v1[band]["shift_validation_minus_train"] > 0.25, (S, b, band)
    d = rep["abs_difference_to_audit_reference"]
    assert max(max(x.values()) for x in d.values()) < 2e-3          # audit: validation +0.3104 / +0.2593 / +0.2231; train -0.0603 / -0.0665 / -0.0617


def test_real_rows_v1_normalisation_equals_the_loader_bitwise(real_consts, upstream_loader):
    """200 real validation rows (including every one with filled pixels among the first 700) through my v1 path and through the
    original loader's function with the dataset run's own constants."""
    src = D.DataSource()
    index = D.read_index(src)
    ids, rows = D.load_ids_rows(src, "B", 0, "validation", index)
    raw = np.load(src.arrays / "raw_bands.npy", mmap_mode="r")
    valid = np.load(src.arrays / "valid.npy", mmap_mode="r")
    bkg = np.load(src.arrays / "background.npy")
    cand = rows[:700]
    has_fill = np.array([(np.asarray(valid[r]) == 0).any() for r in cand])
    sel = np.concatenate([cand[has_fill], cand[~has_fill][: 200 - int(has_fill.sum())]])
    assert has_fill.sum() >= 1
    const = N.band_arrays(real_consts["variants"]["v1"]["samples"]["B"]["0"])
    z, f = N.normalize_stack(raw[sel], valid[sel], bkg[sel], const, N.VARIANTS["v1"], upstream_loader.nearest_valid_fill)
    zr, fr = upstream_loader.normalize_stack(raw[sel], valid[sel], bkg[sel],
                                             upstream_loader.band_constants(json.loads(src.constants_path.read_text()), "B", 0))
    assert np.array_equal(z, zr) and np.array_equal(f, fr)
