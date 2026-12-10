"""Preprocessing uses TRAIN statistics only; the ridge / logistic mappings equal the frozen image-probe convention (`v2_heads` / `fit_probe_v2`)."""
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

import nbtools
from conftest import ROOT, partial_run

PROBE_SCRIPTS = ROOT / "Runs/2026-11-28_image_probe_v2/scripts"


# ---- preprocessing: train-only statistics -------------------------------------------------------------------------------------------
def test_preprocessing_statistics_come_from_training_rows_only(synthetic, synthetic_notebook, tmp_path):
    nb = synthetic_notebook
    pre_idx = nbtools.cell_containing(nb, "median = logged.iloc[tr].median()")
    ns, _, _ = partial_run(nb, synthetic, tmp_path / "a", pre_idx - 1)
    src = nbtools.source(nb["cells"][pre_idx])
    base = {k: v for k, v in ns.items() if not k.startswith("__")}

    def run_pre(joined):
        local = dict(base)
        local["joined"] = joined
        local["E"] = base["E"].copy()
        exec(compile(src, "<pre>", "exec"), local)
        return local

    joined = base["joined"]
    va = base["va"]
    shifted = joined.copy()
    shifted.loc[va, base["features"]] = shifted.loc[va, base["features"]] * 1000.0 + 5.0           # change ONLY the validation rows
    shifted_e = base["E"].copy()
    a = run_pre(joined)
    b = run_pre(shifted)
    for name in ("median", "center", "scale"):
        pd.testing.assert_series_equal(a[name], b[name])
    np.testing.assert_array_equal(a["cat"][base["tr"]], b["cat"][base["tr"]])
    assert not np.allclose(a["cat"][va], b["cat"][va]), "validation rows must be transformed with the (unchanged) training statistics"
    # independent recomputation (pandas) of the train-only transform
    feats = base["features"]
    raw = joined[feats].astype(float)
    logged = raw.copy()
    for k in feats[:12]:
        logged[k] = np.sign(raw[k]) * np.log1p(np.abs(raw[k]))
    tr = base["tr"]
    med = logged.iloc[tr].median()
    filled = logged.fillna(med)
    mu, sd = filled.iloc[tr].mean(), filled.iloc[tr].std(ddof=0)
    expect = ((filled - mu) / sd).to_numpy()
    np.testing.assert_allclose(a["cat"], expect, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a["cat"][tr].mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(a["cat"][tr].std(axis=0), 1, atol=1e-10)
    assert a["cat"].shape[1] == 14 and not np.isnan(a["cat"]).any()
    assert a["X64"]["image_catalogue"].shape[1] == a["X64"]["image"].shape[1] + 14
    assert a["X32"]["image"].dtype == np.float32 and a["X64"]["image"].dtype == np.float64
    # image columns: the frozen head's standardisation, not re-fitted
    h = base["heads"]["binary_class"]
    np.testing.assert_allclose(a["image"], (base["E"].astype("float64") - h["mean"]) / h["scale"], rtol=0, atol=0)


def test_missing_values_are_imputed_with_the_training_median_and_no_indicators(full_run, synthetic):
    ns = full_run["ns"]
    assert ns["flags"] == [] and ns["cat"].shape[1] == 14
    prep = __import__("json").loads((full_run["run_dir"] / "binary_class/preprocessing.json").read_text())
    assert prep["missing_indicators"] == [] and prep["fit_rows"].startswith("training partition")
    assert prep["n_train"] == synthetic.n_train and len(prep["median"]) == 14
    assert prep["mean_class_target_centering"] is None
    prep_mean = __import__("json").loads((full_run["run_dir"] / "mean_class/preprocessing.json").read_text())
    assert abs(prep_mean["mean_class_target_centering"]["train_mean"] - synthetic.expected["mean_class"]["train_mean"]) < 1e-12


# ---- linear heads --------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def linear_ns(real_notebook):
    ns = {"np": np, "LogisticRegression": LogisticRegression, "Ridge": Ridge}
    exec(compile(nbtools.defs_source(real_notebook, "linear"), "<linear defs>", "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def probe_v2():
    sys.path.insert(0, str(PROBE_SCRIPTS))
    try:
        import fit_probe_v2 as FP
        import v2_lib as V
    except Exception as e:                                                     # noqa: BLE001
        pytest.skip(f"image-probe scripts not importable here: {e}")
    return FP, V


def _data(n=150, p=400, nv=60, seed=3):
    rs = np.random.RandomState(seed)
    X = rs.normal(size=(n + nv, p))
    X = (X - X[:n].mean(0)) / X[:n].std(0)
    w = rs.normal(size=p) * 0.05
    y = np.clip(1.45 + X @ w + 0.3 * rs.normal(size=n + nv), 1, 2)
    return X[:n], y[:n], X[n:], y[n:]


def test_ridge_alpha_is_n_times_lambda_and_equals_the_image_probe_fit(linear_ns, probe_v2):
    FP, V = probe_v2
    Xtr, ytr, Xva, _ = _data()
    lam = 31.6227766
    model, param = linear_ns["fit_linear"]("mean_class", Xtr, ytr, lam)
    assert param["alpha"] == len(ytr) * lam == V.sk_param("reg", lam, len(ytr)) and model.alpha == param["alpha"]
    pv, pt, n_iter, conv, sec, coef, icpt = FP.fit_predict_model("reg", lam, len(ytr), Xtr, ytr, Xva, 1000, 1e-4)
    np.testing.assert_allclose(linear_ns["predict_linear"]("mean_class", model, Xva), pv, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.coef_, coef, rtol=0, atol=1e-12)
    assert abs(float(model.intercept_) - icpt) < 1e-12


def test_logistic_C_is_one_over_n_lambda_and_equals_the_image_probe_fit(linear_ns, probe_v2):
    FP, V = probe_v2
    Xtr, ytr, Xva, _ = _data()
    yb = (ytr > 1.45).astype(int)
    lam = 3.1622776601683795
    model, param = linear_ns["fit_linear"]("binary_class", Xtr, yb, lam)
    assert param["C"] == 1 / (len(yb) * lam) == V.sk_param("clf", lam, len(yb))
    pv, *_ = FP.fit_predict_model("clf", lam, len(yb), Xtr, yb, Xva, 1000, 1e-6)                 # same solver settings as the notebook (tol 1e-6)
    np.testing.assert_allclose(linear_ns["predict_linear"]("binary_class", model, Xva), pv, rtol=0, atol=1e-12)
    assert model.max_iter == 1000 and model.tol == 1e-6 and model.solver == "lbfgs" and model.penalty == "l2"


def test_ridge_intercept_is_unpenalised_and_target_shift_moves_predictions_exactly(linear_ns):
    Xtr, ytr, Xva, _ = _data()
    m1, _ = linear_ns["fit_linear"]("mean_class", Xtr, ytr, 31.6227766)
    m2, _ = linear_ns["fit_linear"]("mean_class", Xtr, ytr + 7.0, 31.6227766)
    d = linear_ns["predict_linear"]("mean_class", m2, Xva) - linear_ns["predict_linear"]("mean_class", m1, Xva)
    np.testing.assert_allclose(d, 7.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(m1.coef_, m2.coef_, rtol=0, atol=1e-9)


def test_logistic_nonconvergence_raises(real_notebook):
    class OneIteration(LogisticRegression):
        def __init__(self, **kw):
            kw["max_iter"] = 1
            super().__init__(**kw)

    ns = {"np": np, "LogisticRegression": OneIteration, "Ridge": Ridge}
    exec(compile(nbtools.defs_source(real_notebook, "linear"), "<linear defs, one iteration>", "exec"), ns)
    Xtr, ytr, *_ = _data()
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="did not converge"):
            ns["fit_linear"]("binary_class", Xtr, (ytr > 1.45).astype(int), 1e-4)


def test_linear_fits_use_float64_inputs(full_run):
    ns = full_run["ns"]
    assert ns["X64"]["image"].dtype == np.float64 and ns["X64"]["image_catalogue"].dtype == np.float64
