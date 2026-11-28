"""Audit M6c: LightGBM parameter builder (no lightgbm import), RF grid duplicates, CUDA repeat rule, fit plumbing via a stub."""
import ast
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tfc_common as C
import tfc_models as M
import tfc_metrics as T

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_importing_the_models_module_does_not_import_lightgbm():
    code = f"import sys; sys.path.insert(0, {str(SCRIPTS)!r}); import tfc_models, tfc_compare, tfc_cohort; " \
           "assert 'lightgbm' not in sys.modules, 'lightgbm imported at module level'; print('ok')"
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_cpu_params_are_deterministic_and_fixed():
    p = M.lightgbm_params("original", device="cpu", seed=42, n_jobs=4)
    assert p["deterministic"] is True and p["force_col_wise"] is True
    assert p["device_type"] == "cpu" and p["n_jobs"] == 4 and p["random_state"] == 42
    assert p["objective"] == "binary" and p["verbosity"] == -1
    assert (p["learning_rate"], p["n_estimators"], p["num_leaves"]) == (0.2, 800, 25)


def test_cuda_params_have_no_determinism_flags_and_need_three_repeats():
    p = M.lightgbm_params("shallow", device="cuda", n_jobs=2)
    assert p["device_type"] == "cuda" and "deterministic" not in p and "force_col_wise" not in p
    for n in (1, 2):
        with pytest.raises(ValueError, match="n_repeats >= 3"):
            M.require_cuda_repeats("cuda", n)
    assert M.require_cuda_repeats("cuda", 3) == 3 and M.require_cuda_repeats("cpu", 1) == 1
    with pytest.raises(ValueError):
        M.require_cuda_repeats("cpu", 0)


@pytest.mark.parametrize("bad", [0, -1, None, 2.5, True])
def test_thread_count_must_be_a_fixed_positive_integer(bad):
    with pytest.raises(ValueError):
        M.lightgbm_params("original", n_jobs=bad)


def test_unknown_setting_or_device_rejected():
    with pytest.raises(KeyError):
        M.lightgbm_params("nope")
    with pytest.raises(ValueError):
        M.lightgbm_params("original", device="gpu")


def test_hyperparameters_equal_the_frozen_week9_ones():
    fm = C.load_frozen("model")
    assert M.LGBM_BASE == fm.PAPER_BASE["base"]
    src = (C.WEEK9_SCRIPTS / "sweep_cell_d.py").read_text()
    grid = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "GRID")
    assert grid["lightgbm"] == M.LGBM_GRID and grid["random_forest"] == M.RF_GRID_FROZEN
    for name, setting in M.COMPARATOR_SETTINGS["presence"].items():
        fam = M.COMPARATOR_FAMILY[name]
        assert setting in (M.LGBM_GRID if fam == "lightgbm" else M.RF_GRID_FROZEN)


def test_leaf5_sqrt_is_a_duplicate_for_classifiers_only():
    assert M.duplicate_rf_settings("classification", M.RF_GRID_FROZEN) == [("leaf5_sqrt", "leaf5")]
    assert M.duplicate_rf_settings("regression", M.RF_GRID_FROZEN) == []
    for task in ("presence", "binary_class", "classification"):
        assert "leaf5_sqrt" not in M.rf_grid(task) and M.duplicate_rf_settings("classification", M.rf_grid(task)) == []
    assert "leaf5_sqrt" in M.rf_grid("regression")
    with pytest.raises(KeyError):
        M.fit_random_forest(pd.DataFrame({"mass": [1.0, 2.0]}), [0, 1], pd.Series(["a", "b"]), "leaf5_sqrt", seed=0)


def test_comparator_settings_and_aliases():
    p, b = M.COMPARATOR_SETTINGS["presence"], M.COMPARATOR_SETTINGS["binary_class"]
    assert (p["lgbm_frozen"], p["rf_frozen"]) == ("original", "original")
    assert (p["lgbm_logloss_optimal"], p["rf_logloss_optimal"]) == ("shallow", "leaf15")
    assert M.comparator_alias_of("lgbm_logloss_optimal", "presence") is None
    assert M.comparator_alias_of("rf_logloss_optimal", "binary_class") == "rf_frozen"
    assert M.comparator_alias_of("lgbm_frozen", "binary_class") is None
    assert b["lgbm_frozen"] == b["lgbm_logloss_optimal"] == "shallow"


def test_probability_spread():
    m = np.array([[0.1, 0.5, 0.9], [0.1, 0.6, 0.7], [0.1, 0.4, 0.8]])
    s = M.probability_spread(m)
    assert s["max_spread"] == pytest.approx(0.2) and s["n_rows_bit_identical"] == 1 and s["n_repeats"] == 3
    with pytest.raises(ValueError):
        M.probability_spread(m[:1])


class _StubLGBM:
    """Stands in for lightgbm.LGBMClassifier: records its kwargs and delegates to a scikit-learn booster."""
    last_kwargs = None

    def __init__(self, **kw):
        from sklearn.ensemble import HistGradientBoostingClassifier       # accepts NaN like LightGBM
        _StubLGBM.last_kwargs = dict(kw)
        self._m = HistGradientBoostingClassifier(max_iter=20, random_state=kw["random_state"])
        self.classes_ = None

    def fit(self, X, y):
        self._m.fit(X, y)
        self.classes_ = self._m.classes_
        return self

    def predict(self, X):
        return self._m.predict(X)

    def predict_proba(self, X):
        return self._m.predict_proba(X)


def test_fit_lightgbm_plumbing_with_a_stub(monkeypatch):
    stub = types.ModuleType("lightgbm")
    stub.LGBMClassifier = _StubLGBM
    monkeypatch.setitem(sys.modules, "lightgbm", stub)
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.lognormal(size=(300, 3)), columns=["mass", "temp", "f70_1kpc"])
    X.loc[::3, "f70_1kpc"] = np.nan
    y = (rng.uniform(size=300) < 0.3).astype(int)
    model, meta = M.fit_lightgbm(X, y, pd.Series(np.arange(300).astype(str)), "shallow", seed=17, device="cpu", jobs=3)
    kw = _StubLGBM.last_kwargs
    assert kw["deterministic"] is True and kw["force_col_wise"] is True and kw["n_jobs"] == 3 and kw["random_state"] == 17
    assert (kw["learning_rate"], kw["n_estimators"], kw["num_leaves"], kw["min_child_samples"]) == (0.03, 100, 7, 50)
    assert meta["missing_treatment"] == "lightgbm_native" and meta["parameters"] == kw
    p, yhat = M.predict_both(model, X)
    assert p.shape == (300,) and ((p >= 0) & (p <= 1)).all()
    np.testing.assert_array_equal(yhat, T.hard_labels(p))
    with pytest.raises(AssertionError):
        M.fit_lightgbm(X.assign(f24=1.0), y, pd.Series(np.arange(300).astype(str)), "shallow", seed=0)
