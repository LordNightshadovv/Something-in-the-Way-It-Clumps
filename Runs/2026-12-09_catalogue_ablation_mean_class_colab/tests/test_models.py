"""The ablation's models are the round-2 mean-class models: vendored file byte-identical, frozen settings, CPU only, clipping to [1, 2], seeds."""
import json
import shutil
import sys

import numpy as np
import pytest

import abl_features as F
import abl_models_mc as M
from conftest import CODE, PT10, ROOT, RUN, HAVE_REPO

repo = pytest.mark.skipif(not HAVE_REPO, reason="upstream runs not present")
R2 = ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1" / "outputs"


@repo
def test_vendored_modules_are_byte_identical_to_the_harness_and_week9():
    import build_inputs as BI
    for name, rel in BI.VENDORED.items():
        assert (CODE / name).read_bytes() == (ROOT / rel).read_bytes(), name


@repo
def test_frozen_model_hash_is_the_one_round_2_recorded():
    prov = json.loads((R2 / "provenance.json").read_text())
    assert prov["pt10_files_sha256"]["frozen/model.py"] == M.FROZEN_MODEL_SHA256 == M.sha256_file(CODE / "maruccia_model_frozen.py")
    env = json.loads((R2 / "env_catalogue.json").read_text())
    assert env["frozen_model_py_sha256"] == M.FROZEN_MODEL_SHA256
    M.load_frozen_model()


def test_load_frozen_model_refuses_a_modified_file(tmp_path):
    d = tmp_path / "code"
    shutil.copytree(CODE, d)
    (d / "maruccia_model_frozen.py").write_text((CODE / "maruccia_model_frozen.py").read_text() + "\n# edited\n")
    with pytest.raises(ValueError, match="not the frozen model.py"):
        M.load_frozen_model(d)


@repo
def test_settings_equal_the_round_2_frozen_configs():
    cfgs = json.loads((PT10 / "frozen_configs.json").read_text())["configs"]
    lg, rf = cfgs["regression_lightgbm"], cfgs["regression_random_forest"]
    assert lg["estimator"] == "lightgbm" and lg["setting"] == "shallow" and lg["overrides"] == M.LGBM_SHALLOW == M.OVERRIDES["lgbm_regressor"]
    assert rf["estimator"] == "random_forest" and rf["setting"] == "leaf15" and rf["overrides"] == M.RF_LEAF15 == M.OVERRIDES["rf_regressor"]
    assert rf["parameters"] == {"n_estimators": M.RF_N_ESTIMATORS, **M.RF_LEAF15}
    for c in (lg, rf):
        assert c["task"] == "regression" and c["seed"] == 42 == M.MAIN_SEED and c["feature_set"] == "base" and c["selection"] == "all"
    assert lg["device"] == "cuda" and rf["device"] == "cpu"                         # the round-2 LightGBM was a CUDA fit; this run is CPU only
    assert lg["parameters"] == M.LGBM_SHALLOW and set(M.LGBM_SHALLOW) <= set(M.lightgbm_params(42, 1))
    assert M.MODELS["lgbm_regressor"]["setting"] == "shallow" and M.MODELS["rf_regressor"]["setting"] == "leaf15"
    sweep = json.loads((ROOT / "Runs" / "2026-11-21_week9_maruccia" / "cell_D_sweep_v1" / "sweep.json").read_text())["selected"]
    assert sweep["regression_lightgbm"]["model"]["device"] == "cuda" and sweep["regression_random_forest"]["model"]["device"] == "cpu"


@repo
def test_round_2_sidecars_say_cuda_for_lightgbm_and_cpu_for_the_forest():
    for model, dev in (("lightgbm", "cuda"), ("random_forest", "cpu")):
        meta = json.loads((R2 / "cat_preds" / f"shared_B__mean_class__{model}.json").read_text())
        assert meta["device"] == dev and meta["seed"] == 42 and meta["n_train"] == 2199 and meta["n_predict"] == 436 and meta["task"] == "regression"
        from tfc_features import BASE_FEATURES
        assert meta["selected_features"] == list(BASE_FEATURES)


@pytest.mark.parametrize("seed,jobs", [(42, 4), (17, 1), (103, 12)])
def test_lightgbm_parameters_equal_what_the_frozen_function_passes(fake_lightgbm, synth_inputs, seed, jobs):
    tr, _ = synth_inputs.split()
    f, meta = M.fit_model("lgbm_regressor", F.build_frame(tr, "full"), tr["y"].to_numpy(), tr["component"].to_numpy(), seed, jobs)
    passed = fake_lightgbm.StandInRegressor.last_params
    assert passed == M.lightgbm_params(seed, jobs) == meta["parameters"]
    assert passed["device_type"] == "cpu" and passed["deterministic"] is True and passed["force_col_wise"] is True and passed["n_jobs"] == jobs
    assert passed["objective"] == "regression" and passed["random_state"] == seed and passed["learning_rate"] == 0.03
    assert passed["n_estimators"] == 100 and passed["num_leaves"] == 7 and passed["min_child_samples"] == 50
    assert meta["device"] == "cpu" and meta["estimator"] == "lightgbm" and f.task == "regression"


def test_random_forest_parameters(synth_inputs):
    tr, _ = synth_inputs.split()
    f, meta = M.fit_model("rf_regressor", F.build_frame(tr, "full"), tr["y"].to_numpy(), tr["component"].to_numpy(), 17, 3)
    forest = f.estimator.steps[-1][1]
    assert type(forest).__name__ == "RandomForestRegressor"
    p = forest.get_params()
    assert p["n_estimators"] == 100 and p["min_samples_leaf"] == 15 and p["random_state"] == 17 and p["n_jobs"] == 3
    assert f.estimator.steps[0][1].strategy == "median"                              # training-median imputation of the frozen pipeline
    assert meta["parameters"] == {"n_estimators": 100, "min_samples_leaf": 15} and meta["device"] == "cpu"


def test_only_the_cpu_is_accepted_and_the_thread_count_must_be_fixed(synth_inputs):
    for dev in ("cuda", "gpu", "CUDA", "opencl"):
        with pytest.raises(ValueError, match="CPU only"):
            M.lightgbm_params(42, 4, device=dev)
    for bad in (0, -1, None, True, 2.5):
        with pytest.raises(ValueError):
            M.lightgbm_params(42, bad)
    tr, _ = synth_inputs.split()
    X = F.build_frame(tr, "full")
    for name in M.MODEL_NAMES:
        with pytest.raises(ValueError, match="CPU only"):
            M.fit_model(name, X, tr["y"].to_numpy(), tr["component"].to_numpy(), 42, 2, device="cuda")
        for bad in (0, None, 1.5):
            with pytest.raises(ValueError):
                M.fit_model(name, X, tr["y"].to_numpy(), tr["component"].to_numpy(), 42, bad)


def test_cpu_count_is_a_positive_int():
    assert isinstance(M.cpu_count(), int) and M.cpu_count() >= 1


def test_the_source_never_asks_for_a_gpu():
    import ast
    for name in ("abl_models_mc.py", "abl_pipeline_mc.py"):
        tree = ast.parse((CODE / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg in ("device", "device_type") and isinstance(node.value, ast.Constant):
                assert node.value.value == "cpu", (name, node.arg, node.value.value)
    assert M.lightgbm_params(1, 1)["device_type"] == "cpu"


def test_predictions_are_clipped_to_1_2_and_the_clip_count_is_reported():
    class Fake:
        def predict_raw(self, X):
            return np.array([0.5, 1.0, 1.7, 2.0, 2.6])
    p, n = M.predict(Fake(), None)
    assert np.array_equal(p, [1.0, 1.0, 1.7, 2.0, 2.0]) and n == 2


def test_fitted_model_prediction_is_the_clipped_raw_prediction(fake_lightgbm, synth_inputs):
    tr, va = synth_inputs.split()
    for name in M.MODEL_NAMES:
        f, _ = M.fit_model(name, F.build_frame(tr, "full"), tr["y"].to_numpy(), tr["component"].to_numpy(), 42, 2)
        raw = f.predict_raw(F.build_frame(va, "full"))
        p, n = M.predict(f, F.build_frame(va, "full"))
        # (the forest's parallel prediction sum can differ in the last bit between two calls: compare with a 1e-12 tolerance)
        assert np.allclose(p, np.clip(raw, 1, 2), rtol=0, atol=1e-12) and np.allclose(p, f.predict(F.build_frame(va, "full")), rtol=0, atol=1e-12)
        assert 0 <= n <= len(p) and p.min() >= 1.0 and p.max() <= 2.0


def test_models_refuse_forbidden_columns_and_bad_labels(synth_inputs):
    tr, _ = synth_inputs.split()
    y, g = tr["y"].to_numpy(), tr["component"].to_numpy()
    X = F.build_frame(tr, "full").assign(f24=1.0)
    for name in M.MODEL_NAMES:
        with pytest.raises(AssertionError):
            M.fit_model(name, X, y, g, 42, 1)                                        # the assertion runs before LightGBM is imported
    X = F.build_frame(tr, "full")
    for bad in (np.where(np.arange(len(y)) == 0, 2.5, y), np.where(np.arange(len(y)) == 0, np.nan, y), np.where(np.arange(len(y)) == 0, 0.9, y)):
        with pytest.raises(ValueError, match=r"\[1, 2\]"):
            M.fit_model("rf_regressor", X, bad, g, 42, 1)
    with pytest.raises(KeyError):
        M.fit_model("ridge", X, y, g, 42, 1)


def test_random_forest_is_reproducible_and_seeded_lightgbm_stand_in_seeds_coincide(fake_lightgbm, synth_inputs):
    tr, va = synth_inputs.split()
    X, Xv = F.build_frame(tr, "full"), F.build_frame(va, "full")
    y, g = tr["y"].to_numpy(), tr["component"].to_numpy()
    a = M.predict(M.fit_model("rf_regressor", X, y, g, 42, 1)[0], Xv)[0]
    b = M.predict(M.fit_model("rf_regressor", X, y, g, 42, 3)[0], Xv)[0]
    c = M.predict(M.fit_model("rf_regressor", X, y, g, 17, 1)[0], Xv)[0]
    assert np.allclose(a, b, rtol=0, atol=1e-12) and not np.allclose(a, c, rtol=0, atol=1e-6)   # n_jobs does not matter (up to the last bit); the seed does
    l1 = M.predict(M.fit_model("lgbm_regressor", X, y, g, 42, 1)[0], Xv)[0]
    l2 = M.predict(M.fit_model("lgbm_regressor", X, y, g, 103, 1)[0], Xv)[0]
    assert np.array_equal(l1, l2)


def test_models_and_seeds_of_the_plan(plan_template):
    assert tuple(plan_template["models"]) == tuple(sorted(M.MODEL_NAMES)) or set(plan_template["models"]) == set(M.MODEL_NAMES)
    assert M.MODEL_NAMES == ("lgbm_regressor", "rf_regressor") == M.DECISION_MODELS
    assert M.SEEDS == (42, 17, 103) and M.MAIN_SEED == 42 and plan_template["seeds"] == [42, 17, 103]
    assert M.seeds_for("lgbm_regressor") == M.SEEDS == M.seeds_for("rf_regressor")
    assert "ridge" not in json.dumps(plan_template) and "linear" not in " ".join(M.MODEL_NAMES)       # no comparator beyond the two round-2 models
