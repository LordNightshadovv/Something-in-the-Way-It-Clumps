"""Tests of the standardisation patch of issue A3 (2026-11-29): the bug on synthetic data, the patch, and its identity when off.

Train and validation only; nothing here reads a held-out file (the last test scans this run's scripts and tests for the fragments that
would).  Imports the ORIGINAL ``v2_lib`` / ``fit_probe_v2`` / ``probe_lib_v1`` by path (``conftest.py``).
"""
import json
import re
from pathlib import Path

import numpy as np
import pytest

import fit_probe_v2 as FP
import probe_lib_v1 as PL
import robust_std as RS
import v2_lib as V

RUN = Path(__file__).resolve().parents[1]
HELD = "te" + "st"


@pytest.fixture(autouse=True)
def _restore_original():
    orig = V.standardize_with_area
    yield
    RS.uninstall(V)
    V.standardize_with_area = orig


def _data(seed=0, n=400, p=30, nv=120):
    """Dense ReLU-like features; column 0 is nearly dead in the training rows (one tiny non-zero value) and one validation row
    activates it by an ordinary amount."""
    rng = np.random.default_rng(seed)
    Ftr = np.abs(rng.normal(size=(n, p)))
    Fva = np.abs(rng.normal(size=(nv, p)))
    Ftr[:, 0] = 0.0
    Ftr[3, 0] = 1e-5
    Fva[:, 0] = 0.0
    Fva[7, 0] = 0.2
    return Ftr, Fva


# ---- the bug -------------------------------------------------------------------------------------------------------------------
def test_original_standardisation_explodes_on_a_nearly_dead_column():
    Ftr, Fva = _data()
    ztr, zva = V.standardize_with_area(Ftr, Fva, None, None, "none")
    assert 0 < Ftr[:, 0].std() < 1e-6                      # not exactly zero, so the original's 'sd > 0' guard does not fire
    assert abs(zva[7, 0]) > 1e5                            # an ordinary 0.2 activation becomes a z-score of several 1e5
    assert np.abs(ztr[:, 0]).max() == pytest.approx(np.sqrt(len(Ftr) - 1), rel=0.01)   # the single training row reaches sqrt(n-1) at most
    assert np.abs(zva[:, 1:]).max() < 10                    # the dense columns are fine: the flaw is local to the nearly dead column


def test_the_patch_bounds_the_z_scores_of_training_and_validation_rows():
    Ftr, Fva = _data()
    ztr, zva = RS.robust_standardize(V.standardize_with_area, Ftr, Fva, None, None, "none", clip=10.0)
    assert np.abs(ztr).max() <= 10.0 and np.abs(zva).max() <= 10.0
    assert zva[7, 0] == 10.0                                # the offending value is bounded, not removed (sign kept)


def test_a_logistic_head_is_wrecked_by_the_bug_and_not_by_the_patch():
    """A validation clump that activates the nearly dead column: the original standardisation gives it a z of several 1e5, the head's
    weight on that column (fitted on the one training row that has it) turns this into an extreme logit, and the validation log loss
    suffers; the patched z is bounded (the mechanism of the anomalous configuration, in miniature).  The validation label of the
    offending row is set AFTER seeing the original prediction (adversarial on purpose: the sign of the extreme logit is arbitrary)."""
    rng = np.random.default_rng(1)
    n, nv, p = 600, 200, 30
    Ftr = np.abs(rng.normal(size=(n, p)))
    Fva = np.abs(rng.normal(size=(nv, p)))
    w = rng.normal(size=p) * 0.4
    s_tr, s_va = Ftr @ w, Fva @ w
    ytr = (s_tr - np.median(s_tr) + rng.logistic(size=n) > 0).astype(float)
    yva = (s_va - np.median(s_tr) + rng.logistic(size=nv) > 0).astype(float)
    Ftr[:, 0], Fva[:, 0] = 0.0, 0.0
    Ftr[5, 0] = 2e-6                                       # one tiny activation among 600 training rows ...
    ytr[5] = 1.0 - float(s_tr[5] - np.median(s_tr) > 0)    # ... on a row the dense features get wrong, so the head uses the column
    Fva[11, 0] = 0.3                                       # an ordinary activation of one validation row
    z0, zv0 = V.standardize_with_area(Ftr, Fva, None, None, "none")
    p0 = FP.fit_predict("clf", 1e-3, n, z0, ytr, zv0, 1000, 1e-4)[0]
    yva[11] = 0.0 if p0[11] > 0.5 else 1.0                 # the sign of the extreme logit is arbitrary: take the unlucky label
    ll = {}
    for name, clip in (("orig", None), ("patched", 10.0)):
        ztr, zva = RS.robust_standardize(V.standardize_with_area, Ftr, Fva, None, None, "none", clip=clip)
        pv = FP.fit_predict("clf", 1e-3, n, ztr, ytr, zva, 1000, 1e-4)[0]
        ll[name] = PL.log_loss(yva, pv)
        ll[name + "_row11"] = float(-np.log(max(pv[11] if yva[11] == 1 else 1 - pv[11], 1e-15)))
    assert ll["orig_row11"] > 3 * ll["patched_row11"] and ll["orig_row11"] > 20.0, ll       # one row: ~35 nats (probability at the 1e-15 clamp) against ~5
    assert ll["orig"] > ll["patched"] + 0.02, ll


# ---- the patch is the identity when off, and where nothing exceeds the bound -----------------------------------------------------
@pytest.mark.parametrize("area", ["none", "logN", "logN_free"])
def test_patch_off_is_bit_identical_to_the_original(area):
    Ftr, Fva = _data()
    Ltr, Lva = np.linspace(2, 6, len(Ftr)), np.linspace(2.5, 5.5, len(Fva))
    a = V.standardize_with_area(Ftr, Fva, Ltr, Lva, area)
    b = RS.robust_standardize(V.standardize_with_area, Ftr, Fva, Ltr, Lva, area, clip=None, floor_rel=None)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_clip_is_the_identity_when_no_z_score_exceeds_it():
    rng = np.random.default_rng(3)
    Ftr, Fva = rng.normal(size=(300, 12)), rng.normal(size=(80, 12))
    a = V.standardize_with_area(Ftr, Fva, None, None, "none")
    assert max(np.abs(a[0]).max(), np.abs(a[1]).max()) < 10
    b = RS.robust_standardize(V.standardize_with_area, Ftr, Fva, None, None, "none", clip=10.0)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_the_log_n_column_is_never_clipped_or_floored():
    Ftr, Fva = _data()
    Ltr, Lva = np.linspace(2, 6, len(Ftr)), np.linspace(2.5, 5.5, len(Fva))
    base = V.standardize_with_area(Ftr, Fva, Ltr, Lva, "logN_free")
    out = RS.robust_standardize(V.standardize_with_area, Ftr, Fva, Ltr, Lva, "logN_free", clip=10.0, floor_rel=0.01)
    assert np.abs(base[0][:, -1]).max() > 100                         # x100 after standardisation, as in the original
    assert np.array_equal(base[0][:, -1], out[0][:, -1]) and np.array_equal(base[1][:, -1], out[1][:, -1])
    assert out[0].shape == base[0].shape and out[1].shape == base[1].shape


def test_statistics_come_from_the_training_rows_only():
    Ftr, Fva = _data()
    a = RS.robust_standardize(V.standardize_with_area, Ftr, Fva, None, None, "none", clip=10.0, floor_rel=0.01)
    Fva2 = Fva * 3.0 + 1.0                                            # a different validation set must not change the training z
    b = RS.robust_standardize(V.standardize_with_area, Ftr, Fva2, None, None, "none", clip=10.0, floor_rel=0.01)
    assert np.array_equal(a[0], b[0])


def test_floor_shrinks_only_the_columns_below_it_and_leaves_constant_columns_alone():
    rng = np.random.default_rng(4)
    Ftr = np.abs(rng.normal(size=(500, 8)))
    Fva = np.abs(rng.normal(size=(60, 8)))
    Ftr[:, 0], Fva[:, 0] = 0.0, 0.5                                     # exactly constant (zero) in training: original divides by 1
    Ftr[:, 1], Fva[:, 1] = 0.0, 0.0
    Ftr[9, 1], Fva[4, 1] = 1e-6, 0.4                                    # nearly dead
    orig = V.standardize_with_area(Ftr, Fva, None, None, "none")
    out = RS.robust_standardize(V.standardize_with_area, Ftr, Fva, None, None, "none", clip=None, floor_rel=0.1)
    fl = RS.column_floor(Ftr, 0.1)
    assert fl > 0
    assert np.array_equal(orig[1][:, 0], out[1][:, 0]) and np.array_equal(orig[1][:, 2:], out[1][:, 2:])   # untouched columns
    sd1 = Ftr[:, 1].std()
    assert sd1 < fl and out[1][4, 1] == pytest.approx(orig[1][4, 1] * sd1 / fl)
    assert abs(out[1][4, 1]) < 0.4 / fl * 1.0001                        # at most value / floor


# ---- the gray_imagenet transform itself is bounded (it is not the source of the outliers) -------------------------------------------------
def test_gray_imagenet_images_are_bounded_for_any_input_and_follow_the_declared_window():
    import repr_plans as RP
    rng = np.random.default_rng(6)
    z = rng.normal(0.0, 3.0, size=(4, 5, 50, 50)).astype(np.float32)
    z[0, 4, :10, :10] = 1e6                                            # absurd values saturate; they do not blow up
    z[1, 0, :10, :10] = -1e6
    img = RP.build_images(z, "gray_imagenet")
    assert img.shape == (4, 5, 3, 50, 50) and np.isfinite(img).all()
    assert img.min() >= RP.IMAGENET_Z_LO - 1e-6 and img.max() <= RP.IMAGENET_Z_HI + 1e-6          # [-2.118, +2.640]
    # exact mapping at the window edges and the centre: u = 0, 0.5, 1 -> (u - mean_c) / std_c per channel
    zz = np.zeros((1, 5, 2, 2), dtype=np.float32)
    zz[0, 0] = -3.0
    zz[0, 1] = 1.0                                                     # u = 0.5
    zz[0, 2] = 5.0
    im = RP.build_images(zz, "gray_imagenet")[0]
    for j, u in ((0, 0.0), (1, 0.5), (2, 1.0)):
        for c in range(3):
            assert im[j, c, 0, 0] == pytest.approx((u - RP.IMAGENET_MEAN[c]) / RP.IMAGENET_STD[c], rel=1e-6)


# ---- install / uninstall ------------------------------------------------------------------------------------------------------------
def test_install_replaces_and_uninstall_restores_the_original_and_install_is_idempotent():
    orig = V.standardize_with_area
    RS.install(V, clip=10.0)
    RS.install(V, clip=5.0)                                           # second install wraps the TRUE original, not the first patch
    assert V.standardize_with_area is not orig and V.standardize_with_area.robust_settings == {"clip": 5.0, "floor_rel": None}
    Ftr, Fva = _data()
    ztr, zva = V.standardize_with_area(Ftr, Fva, None, None, "none")
    assert np.abs(zva).max() <= 5.0
    RS.uninstall(V)
    assert V.standardize_with_area is orig


def test_run_spec_with_the_patch_writes_a_fit_in_the_original_format(tmp_path):
    """Original ``run_spec`` + patch on small synthetic features: same json keys as without the patch, validation z bounded."""
    rng = np.random.default_rng(5)
    n_all = 420
    F = np.abs(rng.normal(size=(n_all, 24))).astype(np.float32)
    F[:, 0] = 0.0
    F[3, 0] = 1e-5
    F[330, 0] = 0.3
    logn = rng.normal(4, 1, size=n_all)
    y = (F[:, 1] + 0.5 * F[:, 2] + rng.logistic(size=n_all) > 1.0).astype(float)
    tr, va = np.arange(300), np.arange(300, n_all)
    spec = V.Spec("B", 0, "cnn", "v1", "gray_imagenet", "resnet18", "none", "field", "none", "binary_class")
    out_o, out_p = tmp_path / "orig", tmp_path / "patched"
    out_o.mkdir(), out_p.mkdir()
    ro = FP.run_spec(spec, F, logn, tr, va, y, out_o, 1, 400, 1e-4, None, "synthetic", None, None, "allsub")
    RS.install(V, clip=10.0)
    rp = FP.run_spec(spec, F, logn, tr, va, y, out_p, 1, 400, 1e-4, None, "synthetic", None, None, "allsub")
    assert set(ro) == set(rp) and ro["key"] == rp["key"] == spec.key()
    assert (out_p / f"{spec.key()}.json").exists() and (out_p / f"{spec.key()}.npz").exists()
    lo = [g["val"]["log_loss"] for g in ro["grid"]]
    lp = [g["val"]["log_loss"] for g in rp["grid"]]
    assert lo != lp                                                   # the patch changes the fit ...
    assert min(lp) <= min(lo) + 0.02                                  # ... and does not make the best validation loss worse here


# ---- this run's own scripts ------------------------------------------------------------------------------------------------------------
def test_the_refit_driver_refuses_to_write_into_the_frozen_fits_directory():
    t = (RUN / "scripts/refit_resnet18.py").read_text()
    assert "refusing to write into the work directory's own fits/" in t and "saver=None" in t   # no heads, no Models/ writes
    for p in sorted((RUN / "scripts").glob("*.py")):
        s = p.read_text()
        assert "Models/round" not in s or p.name in ("compare_before_after.py",), p                 # nothing writes below Models/


def test_scripts_and_tests_do_not_open_held_out_files():
    for p in sorted((RUN / "scripts").glob("*.py")) + sorted((RUN / "tests").glob("*.py")):
        t = p.read_text()
        assert ("allow_" + HELD) not in t, p
        for frag in ("y_" + HELD, "ids_" + HELD, HELD + "_buffer", "X_" + HELD, "cutouts_" + HELD, "labels_" + HELD):
            assert frag not in t, (p, frag)
        assert re.search(r"[\"']" + HELD + r"[\"']", t) is None, p
        assert re.search(r"partition\s*==\s*[\"'](?!train|validation)", t) is None, p
