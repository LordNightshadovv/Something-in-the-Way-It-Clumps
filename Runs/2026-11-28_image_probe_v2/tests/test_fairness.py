"""M3: Ridge clipping parity, extended penalty grid and edge flags, area control, ellipse-free brightness, representation plans."""
import re
from pathlib import Path

import numpy as np
import pytest

import fit_probe_v2 as FP
import probe_lib_v1 as PL
import repr_plans as RP
import v2_lib as V

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]


# ------------------------------------------------------------------------------------------------ M3a clipping
def test_clip_matches_the_tabular_convention_exactly():
    raw = np.array([0.3789, 0.9999, 1.0, 1.2, 1.9999, 2.0, 2.0001, 2.7, 1.5])
    got = V.clip_mean_class(raw)
    assert np.array_equal(got, np.clip(raw, 1.0, 2.0))
    assert got.min() >= 1.0 and got.max() <= 2.0
    assert V.n_clipped(raw) == int(np.count_nonzero(raw != np.clip(raw, 1.0, 2.0))) == 4        # 0.3789, 0.9999, 2.0001, 2.7


def test_tabular_regressors_use_the_same_clip_expression():
    """Read-only look at the tabular code: its prediction clip is np.clip(..., 1.0, 2.0) and the clipped count raw != predicted."""
    model = (ROOT / "Runs/2026-11-21_week9_maruccia/scripts/model.py").read_text()
    rerun = (ROOT / "Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02_catalogue_fit.py").read_text()
    assert "np.clip(predicted, 1.0, 2.0)" in model
    assert "np.clip(raw, 1.0, 2.0)" in rerun
    assert V.MEAN_CLASS_RANGE == (1.0, 2.0)


def test_finalize_prediction_clips_only_the_regression_task():
    raw = np.array([0.4, 1.3, 2.6])
    assert np.array_equal(V.finalize_prediction("mean_class", raw), [1.0, 1.3, 2.0])
    assert np.array_equal(V.finalize_prediction("mean_class", raw, clipped=False), raw)
    p = np.array([0.0, 0.5, 1.0])
    assert np.array_equal(V.finalize_prediction("presence", p), p)


def test_selection_on_clipped_predictions_can_differ_from_selection_on_raw_ones():
    """A penalty whose raw predictions are wild but clip to the truth wins under clipped selection and loses under raw selection."""
    y = np.array([1.0, 1.0, 2.0, 2.0, 1.5, 1.5])
    wild = np.array([0.2, 1.0, 2.0, 2.9, 1.5, 1.5])           # outside [1, 2] at two clumps, otherwise perfect
    mild = np.array([1.2, 1.2, 1.8, 1.8, 1.5, 1.5])
    rmse = lambda p: PL.rmse(y, p)
    assert rmse(V.clip_mean_class(wild)) < rmse(V.clip_mean_class(mild))        # clipped: wild is the better penalty
    assert rmse(wild) > rmse(mild)                                               # raw: it is the worse one
    assert V.select_best([rmse(V.clip_mean_class(wild)), rmse(V.clip_mean_class(mild))]) == 0
    assert V.select_best([rmse(wild), rmse(mild)]) == 1


# ------------------------------------------------------------------------------------------------ M3b grid
def test_grid_extends_to_1e7_and_has_the_unregularised_option_for_low_dim_models():
    hi = V.penalty_grid(low_dim=False)
    lo = V.penalty_grid(low_dim=True)
    assert len(hi) == 19 and hi[0] == pytest.approx(1e-7) and hi[-1] == pytest.approx(1e2)
    assert np.allclose(np.diff(np.log10(hi)), 0.5)
    assert len(lo) == 20 and lo[0] == V.UNREG == 0.0 and np.array_equal(lo[1:], hi)
    assert (np.diff(lo) > 0).all() and (np.diff(hi) > 0).all()


def test_v1_grid_is_a_subset_of_the_new_grid():
    new = V.penalty_grid(False)
    for lam in PL.PENALTY_GRID:
        assert np.isclose(new, lam, rtol=1e-12).any()
    assert V.is_low_dim(20) and V.is_low_dim(64) and not V.is_low_dim(65) and not V.is_low_dim(5120)


def test_sk_param_of_unregularised_is_none_and_others_follow_v1():
    assert V.sk_param("clf", 0.0, 1000) is None and V.sk_param("reg", 0.0, 1000) is None
    assert V.sk_param("clf", 1e-7, 1000) == pytest.approx(1.0 / (1000 * 1e-7))
    assert V.sk_param("reg", 1e-3, 1000) == pytest.approx(1.0)


@pytest.mark.parametrize("best,side", [(0, "weak"), (5, ""), (18, "strong")])
def test_edge_flagging_high_dim(best, side):
    info = V.edge_info(best, V.penalty_grid(False))
    assert info["edge_side"] == side and info["at_grid_edge"] == bool(side) and not info["selected_unregularised"]


def test_edge_flagging_low_dim_marks_the_unregularised_selection():
    g = V.penalty_grid(True)
    info = V.edge_info(0, g)
    assert info["at_grid_edge"] and info["edge_side"] == "weak" and info["selected_unregularised"] and info["selected_lambda"] == 0.0
    assert not V.edge_info(1, g)["selected_unregularised"] and V.edge_info(1, g)["at_grid_edge"] is False
    assert V.edge_info(len(g) - 1, g)["edge_side"] == "strong"


def test_select_best_ties_go_to_the_stronger_penalty_and_ignore_nan():
    assert V.select_best([0.5, 0.4, 0.4, 0.6]) == 2
    assert V.select_best([np.nan, 0.7, 0.6]) == 2


def test_unregularised_logistic_and_least_squares_fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = (X @ np.array([1.0, -1.0, 0.5, 0.0, 0.0]) + rng.normal(size=400) > 0).astype(float)
    pv0, pt0, it, conv, _ = FP.fit_predict("clf", 0.0, 400, X, y, X[:50], 500, 1e-8)
    pv1, *_ = FP.fit_predict("clf", 1e-7, 400, X, y, X[:50], 500, 1e-8)
    assert conv and np.allclose(pv0, pv1, atol=1e-3) and ((pv0 > 0) & (pv0 < 1)).all()
    yr = X @ np.array([1.0, 2.0, 0.0, 0.0, -1.0]) + 1.5
    pr0, *_ = FP.fit_predict("reg", 0.0, 400, X, yr, X[:50], 0, 0)
    assert np.allclose(pr0, yr[:50], atol=1e-8)                    # exact least squares on noiseless data
    pr1, *_ = FP.fit_predict("reg", 1e-7, 400, X, yr, X[:50], 0, 0)
    assert np.allclose(pr0, pr1, atol=1e-4)


@pytest.mark.parametrize("kind", ["clf", "reg"])
def test_fit_predict_equals_v1_fit_probe_for_every_value_of_the_v1_grid(kind):
    """The v2 fit is v1's fit with a wider grid: identical predictions (bit for bit, same scikit-learn call) for the v1 lambdas."""
    import v2_upstream as UP
    v1 = UP.load_module("fit_probe_v1_upstream", "Runs/2026-11-27_image_probe_v1/scripts/fit_probe.py")
    rng = np.random.default_rng(3)
    Xtr, Xva = rng.normal(size=(300, 12)), rng.normal(size=(60, 12))
    w = rng.normal(size=12)
    ytr = ((Xtr @ w + rng.normal(size=300)) > 0).astype(float) if kind == "clf" else Xtr @ w * 0.1 + 1.5 + rng.normal(0, 0.1, 300)
    for lam in PL.PENALTY_GRID:
        mine = FP.fit_predict(kind, lam, 300, Xtr, ytr, Xva, 1000, 1e-4)
        ref = v1.fit_predict(kind, PL.sk_param(kind, lam, 300), Xtr, ytr, Xva, 1000, 1e-4)
        assert np.array_equal(mine[0], ref[0]) and np.array_equal(mine[1], ref[1]) and mine[2] == ref[2] and mine[3] == ref[3]


def test_grid_record_stores_clipped_and_unclipped_metrics_for_the_mean_class():
    y = np.array([1.0, 1.5, 2.0, 1.2])
    raw = np.array([0.5, 1.5, 2.4, 1.2])
    rec = FP.grid_record("mean_class", 1e-3, 1.0, y, y, raw, raw, 0, True, 0.1)
    assert rec["val"]["rmse"] == pytest.approx(PL.rmse(y, [1.0, 1.5, 2.0, 1.2]))
    assert rec["val_unclipped"]["rmse"] == pytest.approx(PL.rmse(y, raw))
    assert rec["n_clipped_val"] == 2
    rec = FP.grid_record("presence", 1e-3, 1.0, np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.2, 0.7]), np.array([0.2, 0.7]), 5, True, 0.1)
    assert "val_unclipped" not in rec and set(rec["val"]) >= {"log_loss", "accuracy"}


# ------------------------------------------------------------------------------------------------ M3c area control, ellipse-free brightness
def test_log_n_ellipse_counts_mask_pixels():
    e = np.zeros((3, 50, 50), np.uint8)
    e[0, :2, :5] = 1
    e[1, :10, :10] = 1
    e[2] = 1
    assert np.allclose(V.log_n_ellipse(e), np.log([10, 100, 2500]))
    with pytest.raises(ValueError):
        V.log_n_ellipse(np.zeros((1, 50, 50)))


def test_area_column_is_appended_last_standardised_on_training_and_scaled():
    rng = np.random.default_rng(1)
    Ftr, Fva = rng.normal(5, 2, (200, 3)), rng.normal(5, 2, (50, 3))
    Ltr, Lva = rng.normal(4, 0.5, 200), rng.normal(4.2, 0.5, 50)
    ztr, zva = V.standardize_with_area(Ftr, Fva, Ltr, Lva, "logN")
    assert ztr.shape == (200, 4) and zva.shape == (50, 4)
    assert abs(ztr[:, -1].mean()) < 1e-12 and abs(ztr[:, -1].std() - 1) < 1e-12
    assert np.allclose(zva[:, -1], (Lva - Ltr.mean()) / Ltr.std())
    zf, zvf = V.standardize_with_area(Ftr, Fva, Ltr, Lva, "logN_free")
    assert np.allclose(zf[:, -1], 100 * ztr[:, -1]) and np.allclose(zf[:, :3], ztr[:, :3])
    zn, _ = V.standardize_with_area(Ftr, Fva, None, None, "none")
    assert zn.shape == (200, 3)
    za, _ = V.standardize_with_area(None, None, Ltr, Lva, "logN")                  # area-only control
    assert za.shape == (200, 1)
    with pytest.raises(ValueError):
        V.standardize_with_area(Ftr, Fva, None, None, "other")


def test_ellipse_free_brightness_columns_are_exactly_the_field_columns():
    names = PL.brightness_feature_names()
    ell, fld = V.brightness_columns("ell"), V.brightness_columns("field")
    assert len(ell) == 20 and len(fld) == 10
    assert all("_field_" in names[i] for i in fld) and all("_ellipse_" not in names[i] for i in fld)


def test_ellipse_free_brightness_does_not_depend_on_the_ellipse_but_the_full_set_does():
    rng = np.random.default_rng(2)
    raw = rng.gamma(2.0, 5.0, (6, 5, 50, 50)).astype(np.float32)
    valid = np.ones_like(raw, dtype=np.uint8)
    bkg = rng.uniform(1, 2, (6, 5))
    e1 = np.zeros((6, 50, 50), np.uint8)
    e1[:, 20:30, 20:30] = 1
    e2 = np.zeros((6, 50, 50), np.uint8)
    e2[:, 10:40, 15:35] = 1
    f1 = PL.brightness_features(raw, valid, bkg, e1)
    f2 = PL.brightness_features(raw, valid, bkg, e2)
    assert np.array_equal(f1[:, V.brightness_columns("field")], f2[:, V.brightness_columns("field")])
    assert not np.allclose(f1[:, V.brightness_columns("ell")], f2[:, V.brightness_columns("ell")])


def test_full_brightness_set_encodes_the_area_but_the_field_only_set_cannot():
    """log(ellipse total) - log(ellipse peak) grows with the mask size (area leaks into the v1 control); the field-only set is blind to it."""
    raw = np.full((2, 5, 50, 50), 3.0, np.float32)
    valid = np.ones_like(raw, dtype=np.uint8)
    bkg = np.zeros((2, 5))
    small = np.zeros((2, 50, 50), np.uint8)
    small[:, 24:26, 24:26] = 1
    big = np.zeros((2, 50, 50), np.uint8)
    big[:, 10:40, 10:40] = 1
    fs, fb = PL.brightness_features(raw, valid, bkg, small), PL.brightness_features(raw, valid, bkg, big)
    ell = V.brightness_columns("ell")
    assert not np.allclose(fs[:, ell], fb[:, ell])
    assert np.allclose(fs[:, V.brightness_columns("field")], fb[:, V.brightness_columns("field")])


# ------------------------------------------------------------------------------------------------ M3d representations
def _z(m=3, seed=0):
    return np.random.default_rng(seed).normal(0.0, 2.5, (m, 5, 50, 50)).astype(np.float32) + 1.0


def test_gray_representation_reproduces_v1_three_identical_channels_per_band():
    z = _z()
    im = RP.build_images(z, "gray")
    assert im.shape == (3, 5, 3, 50, 50) and im.dtype == np.float32 and RP.n_images("gray") == 5
    for c in range(3):
        assert np.array_equal(im[:, :, c], z)


def test_clip_representation_stays_in_the_imagenet_range():
    z = _z()
    assert z.max() > RP.IMAGENET_Z_HI and z.min() < RP.IMAGENET_Z_LO
    im = RP.build_images(z, "gray_clip")
    assert im.min() >= RP.IMAGENET_Z_LO - 1e-6 and im.max() <= RP.IMAGENET_Z_HI + 1e-6
    assert RP.IMAGENET_Z_LO == pytest.approx(-2.1179, abs=1e-3) and RP.IMAGENET_Z_HI == pytest.approx(2.64, abs=1e-3)
    inside = (z > RP.IMAGENET_Z_LO) & (z < RP.IMAGENET_Z_HI)
    assert np.array_equal(im[:, :, 0][inside], z[inside])


def test_imagenet_representation_equals_the_standard_colour_normalisation_of_a_fixed_window():
    z = _z()
    im = RP.build_images(z, "gray_imagenet")
    u = np.clip((z.astype(np.float64) - RP.Z_WINDOW[0]) / (RP.Z_WINDOW[1] - RP.Z_WINDOW[0]), 0, 1)
    for c in range(3):
        assert np.allclose(im[:, :, c], (u - RP.IMAGENET_MEAN[c]) / RP.IMAGENET_STD[c], atol=1e-6)
    assert im.min() >= RP.IMAGENET_Z_LO - 1e-5 and im.max() <= RP.IMAGENET_Z_HI + 1e-5


def test_rgb_stacks_take_the_declared_band_to_channel_assignment():
    z = _z()
    im = RP.build_images(z, "rgb2")
    assert im.shape == (3, 2, 3, 50, 50) and RP.n_images("rgb2") == RP.n_images("rgb2_clip") == RP.n_images("rgb2_imagenet") == 2
    B = RP.BANDS
    assert np.array_equal(im[:, 0, 0], z[:, B.index(350)]) and np.array_equal(im[:, 0, 1], z[:, B.index(160)]) and np.array_equal(im[:, 0, 2], z[:, B.index(70)])
    assert np.array_equal(im[:, 1, 0], z[:, B.index(500)]) and np.array_equal(im[:, 1, 1], z[:, B.index(350)]) and np.array_equal(im[:, 1, 2], z[:, B.index(250)])
    assert {b for s in RP.STACKS for b in s} == set(B)                       # every band is used


def test_unknown_representation_and_bad_shape_are_rejected():
    with pytest.raises(ValueError):
        RP.build_images(_z(), "gray_other")
    with pytest.raises(ValueError):
        RP.build_images(np.zeros((2, 3, 50, 50), np.float32), "gray")


def test_every_representation_named_in_the_default_config_exists():
    cfg = V.load_config(RUN / "configs/rerun_config.json")
    for t in cfg["tiers"].values():
        for rep in t.get("reps", []):
            assert rep in RP.REPS
