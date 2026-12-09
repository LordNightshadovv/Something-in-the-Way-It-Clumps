"""The ablation's models equal the round-3 harness's: vendored files byte-identical, same parameters, same predictions; CPU only."""
import sys

import numpy as np
import pytest

import abl_features as F
import abl_models as M
from conftest import HARNESS_SCRIPTS, ROOT, RUN, HAVE_REPO, load_reference_module

pytestmark = pytest.mark.skipif(not HAVE_REPO, reason="upstream runs not present")


@pytest.fixture(scope="module")
def harness():
    """The round-3 harness modules (imported with the harness's scripts directory at the END of sys.path)."""
    mods = {}
    for name in ("tfc_models", "tfc_common"):
        mods[name] = load_reference_module("ref_" + name, HARNESS_SCRIPTS, name + ".py")
    return mods


def test_vendored_modules_are_byte_identical_to_the_harness_and_week9():
    import build_inputs as BI
    for name, rel in BI.VENDORED.items():
        assert (RUN / "code" / name).read_bytes() == (ROOT / rel).read_bytes(), name


def test_frozen_model_hash_is_the_one_the_harness_pins(harness):
    assert M.FROZEN_MODEL_SHA256 == harness["tfc_common"].FROZEN_SHA256["model.py"]
    assert M.sha256_file(RUN / "code" / "maruccia_model_frozen.py") == M.FROZEN_MODEL_SHA256
    M.load_frozen_model()


def test_settings_equal_the_round3_comparators(harness):
    tm = harness["tfc_models"]
    for task in ("presence", "binary_class"):
        assert tm.COMPARATOR_SETTINGS[task]["lgbm_logloss_optimal"] == "shallow"
        assert tm.COMPARATOR_SETTINGS[task]["rf_logloss_optimal"] == "leaf15"
    assert tm.LGBM_BASE == M.LGBM_BASE and tm.LGBM_GRID["shallow"] == M.LGBM_SHALLOW
    assert tm.RF_GRID_FROZEN["leaf15"] == M.RF_LEAF15 and tm.RF_N_ESTIMATORS == M.RF_N_ESTIMATORS
    assert M.MODELS["lgbm_logloss_optimal"]["setting"] == "shallow" and M.MODELS["rf_logloss_optimal"]["setting"] == "leaf15"


@pytest.mark.parametrize("seed,jobs", [(42, 4), (17, 1), (103, 12)])
def test_lightgbm_parameters_equal_the_harness_cpu_parameters(harness, seed, jobs):
    assert M.lightgbm_params(seed, jobs) == harness["tfc_models"].lightgbm_params("shallow", device="cpu", seed=seed, n_jobs=jobs)
    p = M.lightgbm_params(seed, jobs)
    assert p["device_type"] == "cpu" and p["deterministic"] is True and p["force_col_wise"] is True and p["n_jobs"] == jobs


def test_only_the_cpu_is_accepted_and_the_thread_count_must_be_fixed():
    for dev in ("cuda", "gpu", "CUDA", "opencl"):
        with pytest.raises(ValueError, match="CPU only"):
            M.lightgbm_params(42, 4, device=dev)
    for bad in (0, -1, None, True, 2.5):
        with pytest.raises(ValueError):
            M.lightgbm_params(42, bad)


def test_cpu_count_is_a_positive_int():
    assert isinstance(M.cpu_count(), int) and M.cpu_count() >= 1


def test_random_forest_equals_the_harness_forest_bitwise(harness, inputs):
    tr, va = inputs.split("presence")
    tr = tr.iloc[:3000]
    Xtr, Xva = F.build_frame(tr, "full"), F.build_frame(va, "full")
    ours, _ = M.fit_model("rf_logloss_optimal", Xtr, tr.y.to_numpy().astype(int), tr.component.to_numpy(), 42, 2)
    theirs, _ = harness["tfc_models"].fit_random_forest(Xtr, tr.y.to_numpy().astype(int), tr.component.to_numpy(), "leaf15", 42, jobs=2)
    assert np.max(np.abs(M.predict_pos(ours, Xva) - theirs.predict_proba(Xva)[:, 1])) < 1e-12


def test_linear_model_equals_the_harness_linear_fit(inputs):
    import tfc_linear
    tr, va = inputs.split("binary_class")
    Xtr, Xva = F.build_frame(tr, "full"), F.build_frame(va, "full")
    ours, meta = M.fit_model("linear_l2_missing_ind", Xtr, tr.y.to_numpy().astype(int), tr.component.to_numpy(), None, 2,
                             folds=inputs.folds_for("binary_class", tr))          # the pinned folds (plan revision 4); equal to GroupKFold's in the Mac environment
    ref = tfc_linear.fit_linear(Xtr, tr.y.to_numpy().astype(int), tr.component.to_numpy(), add_indicators=True)
    assert meta["selected_C"] == ref.c and meta["blas_threads"] == 2
    assert np.max(np.abs(M.predict_pos(ours, Xva) - ref.predict_proba(Xva)[:, 1])) < 1e-3     # the pinned fit differs from an unpinned one by BLAS noise only


def test_lightgbm_equals_the_harness_fit_when_installed(harness, inputs):
    pytest.importorskip("lightgbm")
    tr, va = inputs.split("presence")
    Xtr, Xva = F.build_frame(tr, "full"), F.build_frame(va, "full")
    y = tr.y.to_numpy().astype(int)
    ours, _ = M.fit_model("lgbm_logloss_optimal", Xtr, y, tr.component.to_numpy(), 42, 4)
    theirs, _ = harness["tfc_models"].fit_lightgbm(Xtr, y, tr.component, "shallow", 42, device="cpu", jobs=4)
    assert np.array_equal(M.predict_pos(ours, Xva), theirs.predict_proba(Xva)[:, 1])


def test_models_refuse_forbidden_columns(inputs):
    tr, _ = inputs.split("binary_class")
    X = F.build_frame(tr, "full").assign(f24=1.0)
    for name in M.MODEL_NAMES:
        if name == "lgbm_logloss_optimal":
            continue                       # needs LightGBM; the assertion runs before the import in the code path below
        with pytest.raises(AssertionError):
            M.fit_model(name, X, tr.y.to_numpy().astype(int), tr.component.to_numpy(), 42, 1)
    with pytest.raises(AssertionError):
        M.fit_lightgbm(X, tr.y.to_numpy().astype(int), tr.component.to_numpy(), 42, 1)
