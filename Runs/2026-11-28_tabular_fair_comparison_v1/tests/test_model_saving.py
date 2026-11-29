"""Every fitted model is saved: round trips (reload -> identical predictions), npz without pickle, hashes, and the rule that a
smoke run never writes below a `Models` directory."""
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tfc_common as C
import tfc_features as F
import tfc_linear as LIN
import tfc_modelio as MIO
import tfc_models as M

RUN_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = RUN_DIR / "scripts"
COLS = list(F.BASE_FEATURES)


def toy(n=400, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.lognormal(0.0, 1.0, size=(n, len(COLS))), columns=COLS)
    X.loc[rng.uniform(size=n) < 0.3, "f70_1kpc"] = np.nan
    X.loc[X.f70_1kpc.isna(), "color_70_250"] = np.nan
    y = ((X.mass.to_numpy() * 0.5 + rng.normal(size=n)) > 1.0).astype(int)
    groups = pd.Series(np.arange(n).astype(str))
    return X, y, groups


def sidecar(dest, stem, saved, **kw):
    args = dict(label_version="v3.2", label_receipt={"label_version": "v3.2"}, inputs_sha256={"x": "0" * 64}, code_sha256={},
                versions={"python": sys.version.split()[0]}, run_id="unit", smoke=True)
    args.update(kw)
    return MIO.write_sidecar(dest, stem, saved, **args)


# ------------------------------------------------------------------------------------------------------------- round trips
def test_random_forest_roundtrip_gives_identical_predictions_and_a_checked_hash(tmp_path):
    X, y, g = toy()
    model, meta = M.fit_random_forest(X, y, g, "leaf15", seed=42, jobs=1)
    stem = "A__presence__full__p1-none__rf_frozen__native__s42"
    meta = {**meta, "n_train": len(y), "seed": 42, "family": "random_forest"}
    saved = MIO.save_tree(model, meta, tmp_path, stem, family="random_forest")
    sidecar(tmp_path, stem, saved)
    MIO.write_manifest(tmp_path)
    man = MIO.read_manifest(tmp_path)
    assert set(man) == {f"{stem}.joblib", f"{stem}.json"} and all(len(h) == 64 for h in man.values())
    back = MIO.load_tree(tmp_path / f"{stem}.joblib", man[f"{stem}.joblib"])
    X2, _, _ = toy(120, seed=5)
    np.testing.assert_array_equal(back.predict_proba(X2), model.predict_proba(X2))
    np.testing.assert_array_equal(back.predict(X2), model.predict(X2))
    side = json.loads((tmp_path / f"{stem}.json").read_text())
    assert side["label_version"] == "v3.2" and side["n_train"] == len(y) and side["seed"] == 42 and side["run_id"] == "unit"
    assert side["model_files_sha256"] == {f"{stem}.joblib": man[f"{stem}.joblib"]} and side["inputs_sha256"] == {"x": "0" * 64}
    # the z-score parameters are in the sidecar (usable without unpickling)
    t = side["transform"]
    assert t["usable_features"] == list(model.transform.usable_features) and np.array_equal(t["mean"], model.transform.scaler.mean_)
    X3, _, _ = toy(60, seed=11)
    np.testing.assert_allclose(MIO.apply_transform_params(t, X3).to_numpy(), model.transform.transform(X3).to_numpy(), rtol=0, atol=1e-15)
    # an edited pickle is refused before it is unpickled
    blob = (tmp_path / f"{stem}.joblib").read_bytes()
    (tmp_path / f"{stem}.joblib").write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(MIO.ModelDirError, match="refusing to load"):
        MIO.load_tree(tmp_path / f"{stem}.joblib", man[f"{stem}.joblib"])


@pytest.mark.parametrize("indicators", [False, True])
def test_linear_model_is_saved_as_a_pickle_free_npz_and_reloads_to_identical_predictions(tmp_path, indicators):
    X, y, g = toy()
    model = LIN.fit_linear(X, y, g, add_indicators=indicators, c_grid=(0.01, 1.0), n_splits=3)
    stem = f"B__presence__full__p1-none__linear__{'ind' if indicators else 'plain'}__sNA"
    saved = MIO.save_linear(model, {"n_train": len(y), "family": "logistic_l2", "selected_C": model.c}, tmp_path, stem)
    sidecar(tmp_path, stem, saved)
    path = tmp_path / f"{stem}.npz"
    with np.load(path, allow_pickle=False) as z:                           # raises on any object array
        keys = set(z.files)
        assert all(z[k].dtype != object for k in z.files)
        assert {"coef", "intercept", "classes", "C", "penalty", "median", "center", "scale", "columns", "feature_names_out"} <= keys
        assert str(z["penalty"]) == "l2" and float(z["C"]) == model.c and list(z["classes"]) == [0, 1]
        assert z["coef"].shape == (1, len(z["feature_names_out"])) and list(z["columns"]) == COLS
        assert (len(z["indicator_columns"]) > 0) == indicators and len(z["feature_names_out"]) == len(COLS) + len(z["indicator_columns"])
    back = MIO.load_linear(path)
    X2, _, _ = toy(150, seed=9)
    np.testing.assert_array_equal(back.predict_proba(X2), model.predict_proba(X2))
    np.testing.assert_array_equal(back.predict(X2), model.predict(X2))
    np.testing.assert_array_equal(back.coef, model.clf.coef_)
    side = json.loads((tmp_path / f"{stem}.json").read_text())
    assert side["selected_C"] == model.c and side["n_train"] == len(y) and side["model_files_sha256"] == {f"{stem}.npz": C.sha256_file(path)}
    with pytest.raises(MIO.ModelDirError):
        MIO.load_linear(path, "0" * 64)


class _Booster:
    def save_model(self, path):
        Path(path).write_text("tree\nversion=v-stub\nnum_leaves=3\n")


class _StubLGBM:
    """lightgbm.LGBMClassifier stand-in (not installed on the Mac): a scikit-learn booster with a `booster_.save_model`."""
    def __init__(self, **kw):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.kw, self.booster_ = kw, _Booster()
        self._m = HistGradientBoostingClassifier(max_iter=10, random_state=kw["random_state"])

    def fit(self, X, y):
        self._m.fit(X, y)
        self.classes_ = self._m.classes_
        return self

    def predict(self, X):
        return self._m.predict(X)

    def predict_proba(self, X):
        return self._m.predict_proba(X)


def test_lightgbm_is_saved_as_native_text_and_joblib_plumbing_with_a_stub(tmp_path, monkeypatch):
    stub = types.ModuleType("lightgbm")
    stub.LGBMClassifier = _StubLGBM
    monkeypatch.setitem(sys.modules, "lightgbm", stub)
    X, y, g = toy()
    model, meta = M.fit_lightgbm(X, y, g, "shallow", seed=42, device="cpu", jobs=2)
    stem = "B__presence__full__p1-none__lgbm_logloss_optimal__native__s42"
    saved = MIO.save_tree(model, {**meta, "n_train": len(y), "family": "lightgbm"}, tmp_path, stem, family="lightgbm")
    sidecar(tmp_path, stem, saved)
    assert set(saved["files"]) == {f"{stem}.lgbm.txt", f"{stem}.joblib"}
    assert (tmp_path / f"{stem}.lgbm.txt").read_text().startswith("tree\nversion=v-stub")        # booster.save_model wrote it
    back = MIO.load_tree(tmp_path / f"{stem}.joblib", saved["files"][f"{stem}.joblib"])
    X2, _, _ = toy(100, seed=3)
    np.testing.assert_array_equal(back.predict_proba(X2), model.predict_proba(X2))
    assert json.loads((tmp_path / f"{stem}.json").read_text())["parameters"]["deterministic"] is True
    MIO.write_manifest(tmp_path)
    kinds = pd.read_csv(tmp_path / "manifest.csv").set_index("path").kind
    assert kinds[f"{stem}.lgbm.txt"] == "lightgbm_native_text" and kinds[f"{stem}.joblib"] == "joblib_pickle" and kinds[f"{stem}.json"] == "sidecar_json"


def test_saving_never_overwrites_and_leaves_no_partial_file(tmp_path):
    X, y, g = toy(200)
    model = LIN.fit_linear(X, y, g, add_indicators=False, c_grid=(1.0,), n_splits=2)
    MIO.save_linear(model, {}, tmp_path, "s")
    with pytest.raises(FileExistsError):
        MIO.save_linear(model, {}, tmp_path, "s")
    MIO.save_linear(model, {}, tmp_path, "s", overwrite=True)                 # (resume of an unfinished job)
    assert not list(tmp_path.glob("*.part"))


def test_manifest_lists_every_file_with_its_sha256_and_the_refresh_script_checks_sidecars(tmp_path):
    X, y, g = toy(200)
    model = LIN.fit_linear(X, y, g, add_indicators=True, c_grid=(1.0,), n_splits=2)
    saved = MIO.save_linear(model, {"n_train": 200}, tmp_path, "s1")
    sidecar(tmp_path, "s1", saved)
    spec = importlib.util.spec_from_file_location("model_manifest_script", SCRIPTS / "06_model_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check_sidecars(tmp_path, "v3.2") == []
    assert any("label_version" in p for p in mod.check_sidecars(tmp_path, "v3.1"))
    MIO.write_manifest(tmp_path)
    man = pd.read_csv(tmp_path / "manifest.csv")
    assert set(man.path) == {"s1.npz", "s1.json"} and list(man.columns) == ["path", "sha256", "bytes", "kind", "stem"]
    for r in man.itertuples():
        assert C.sha256_file(tmp_path / r.path) == r.sha256 and (tmp_path / r.path).stat().st_size == r.bytes
    (tmp_path / "s1.npz").write_bytes(b"changed")
    assert any("different SHA-256" in p for p in mod.check_sidecars(tmp_path, "v3.2"))


# ------------------------------------------------------------------------------------------------------------- where models go
def test_default_model_directory_and_the_smoke_rules(tmp_path):
    run_id = MIO.default_run_id("v3.2")
    assert run_id == "2026-11-28_tabular_fair_comparison_v1__label_v3_2"
    real = MIO.resolve_models_dir(None, smoke=False, out_dir=C.preds_dir(), out_dir_is_default=True, run_id=run_id)
    assert real == C.ROOT / "Models" / "round3_post_antigravity" / "catalogue" / run_id
    other = MIO.resolve_models_dir(None, smoke=False, out_dir=tmp_path / "p", out_dir_is_default=False, run_id=run_id)
    assert other == tmp_path / "p" / "saved_models" and not MIO.is_models_path(other)         # tests and smoke runs never reach Models/
    assert MIO.resolve_models_dir(None, smoke=True, out_dir=tmp_path / "p", out_dir_is_default=False, run_id=run_id) == tmp_path / "p" / "saved_models"
    for bad in (real, C.ROOT / "Models", tmp_path / "Models" / "x", tmp_path / "models" / "x"):
        with pytest.raises(MIO.ModelDirError, match="smoke"):
            MIO.resolve_models_dir(bad, smoke=True, out_dir=tmp_path / "p", out_dir_is_default=False, run_id=run_id)
    with pytest.raises(MIO.ModelDirError, match="smoke"):                                 # an out-dir below a Models directory
        MIO.resolve_models_dir(None, smoke=True, out_dir=tmp_path / "Models" / "p", out_dir_is_default=False, run_id=run_id)
    # a non-smoke run may be pointed anywhere explicitly
    assert MIO.resolve_models_dir(real, smoke=False, out_dir=tmp_path, out_dir_is_default=False, run_id=run_id) == real


def run_cli(*args, check=False):
    env = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, "-B", str(SCRIPTS / "02_fit_tabular.py"), *map(str, args)], capture_output=True, text=True,
                          env=env, check=check)


def test_smoke_flag_needs_an_explicit_prediction_directory_and_refuses_models_directories(tmp_path):
    base = ("--samples", "A", "--tasks", "binary_class", "--feature-sets", "full", "--comparators", "rf_frozen", "--jobs", 2)
    r = run_cli(*base, "--smoke")
    assert r.returncode != 0 and "--smoke needs an explicit --out-dir" in r.stderr
    r = run_cli(*base, "--no-save-models")
    assert r.returncode != 0 and "every fitted model of a real run is saved" in r.stderr
    r = run_cli(*base, "--smoke", "--out-dir", tmp_path / "p", "--models-dir", C.ROOT / "Models" / "round3_post_antigravity" / "catalogue" / "smoke_x")
    assert r.returncode != 0 and "ModelDirError" in r.stderr and "smoke" in r.stderr
    assert not (C.ROOT / "Models" / "round3_post_antigravity" / "catalogue" / "smoke_x").exists()
    assert not (tmp_path / "p").exists() or not list((tmp_path / "p").glob("*.csv"))
    r = run_cli(*base, "--smoke", "--out-dir", tmp_path / "Models" / "p")
    assert r.returncode != 0 and "ModelDirError" in r.stderr
    r = run_cli(*base, "--smoke", "--out-dir", C.preds_dir())                              # the default prediction directory is refused too
    assert r.returncode != 0 and "default prediction directory" in r.stderr and not C.preds_dir().exists()


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke") / "preds"
    r = run_cli("--smoke", "--samples", "A", "--tasks", "binary_class", "--feature-sets", "full", "--comparators", "rf_frozen",
                "linear_l2_missing_ind", "--jobs", 2, "--out-dir", out)
    assert r.returncode == 0, r.stderr
    return out, r


def test_a_smoke_run_saves_every_model_below_its_own_directory_with_manifest_and_sidecars(smoke_run):
    out, r = smoke_run
    models = out / "saved_models"
    assert not MIO.is_models_path(models) and "saved 4 models" in r.stdout
    names = sorted(p.name for p in models.iterdir())
    rf = [n for n in names if "__rf_frozen__native__s" in n]
    assert sorted(rf) == sorted(f"A__binary_class__full__p1-none__rf_frozen__native__s{s}.{e}" for s in (17, 42, 103) for e in ("joblib", "json"))
    assert "A__binary_class__full__p1-none__linear_l2_missing_ind__log_indicator_median_standardise__sNA.npz" in names and "manifest.csv" in names
    man = MIO.read_manifest(models)
    assert set(man) == set(names) - {"manifest.csv"} and all(C.sha256_file(models / k) == v for k, v in man.items())
    for jp in models.glob("*.json"):
        side = json.loads(jp.read_text())
        assert side["label_version"] == "v3.2" and side["smoke"] is True and side["n_train"] == 2187 and side["sample"] == "A"
        assert side["label_receipt"]["assembly_summary_sha256"].startswith("b6cb1d74")
        assert set(side["inputs_sha256"]) >= {"catalogue_binary_class_train.csv", "membership.csv", "bundle_manifest.json"}
        assert {k: v for k, v in side["model_files_sha256"].items()} == {k: man[k] for k in side["model_files_sha256"]}
    # nothing of this run is below Models/ of the repository
    assert not [p for p in out.rglob("*") if MIO.is_models_path(p)]


def test_saved_models_reproduce_the_saved_predictions_exactly(smoke_run):
    out, _ = smoke_run
    models = out / "saved_models"
    man = MIO.read_manifest(models)
    import tfc_cohort as K
    va = K.shared_frame("A", "binary_class", "validation")
    X = va[COLS]
    stem = "A__binary_class__full__p1-none__rf_frozen__native__s42"
    pred = pd.read_csv(out / f"{stem}.csv", float_precision="round_trip")
    rf = MIO.load_tree(models / f"{stem}.joblib", man[f"{stem}.joblib"])
    p, yhat = M.predict_both(rf, X)
    # a forest predicting with n_jobs > 1 adds its trees' probabilities in thread-dependent order: equal to the last bit or two
    np.testing.assert_allclose(p, pred.probability_class_1.to_numpy(), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(yhat, pred.predicted.to_numpy())
    lstem = "A__binary_class__full__p1-none__linear_l2_missing_ind__log_indicator_median_standardise__sNA"
    lpred = pd.read_csv(out / f"{lstem}.csv", float_precision="round_trip")
    lin = MIO.load_linear(models / f"{lstem}.npz", man[f"{lstem}.npz"])
    np.testing.assert_array_equal(lin.predict_proba(X)[:, 1], lpred.probability_class_1.to_numpy())
    np.testing.assert_array_equal(lin.predict(X), lpred.predicted.to_numpy())
    assert json.loads((out / f"{stem}.json").read_text())["label_version"] == "v3.2"


def test_resume_refuses_to_skip_a_fit_whose_model_was_not_saved(smoke_run, tmp_path):
    out, _ = smoke_run
    import shutil
    shutil.copytree(out, tmp_path / "copy")
    for p in (tmp_path / "copy" / "saved_models").glob("A__binary_class__full__p1-none__rf_frozen__native__s42.*"):
        p.unlink()
    r = run_cli("--smoke", "--samples", "A", "--tasks", "binary_class", "--feature-sets", "full", "--comparators", "rf_frozen", "--jobs", 2,
                "--out-dir", tmp_path / "copy", "--resume")
    assert r.returncode != 0 and "no saved model" in r.stderr
