"""Audit M6b: was-missing indicators before median imputation, log1p before standardisation, train-only statistics."""
import numpy as np
import pandas as pd
import pytest

import tfc_linear as L
import tfc_metrics as T
from tfc_preprocess import INDICATOR_SUFFIX, MissingnessPreprocessor, signed_log1p


def frame(n=400, seed=0, miss_rate=0.6):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({
        "mass": rng.lognormal(3, 1.2, n),
        "f70_1kpc": rng.lognormal(5, 1.5, n),
        "color_70_250": rng.normal(0, 1, n),
        "temp": rng.uniform(10, 30, n),
    })
    X.loc[rng.uniform(size=n) < miss_rate, ["f70_1kpc", "color_70_250"]] = np.nan
    return X


def test_indicator_equals_the_missing_mask_and_is_computed_before_imputation():
    X = frame()
    pre = MissingnessPreprocessor().fit(X)
    Z = pre.transform(X)
    for c in ("f70_1kpc", "color_70_250"):
        assert Z[c + INDICATOR_SUFFIX].tolist() == X[c].isna().astype(float).tolist()
    assert not Z.isna().any().any()
    assert set(pre.indicator_cols_) == {"f70_1kpc", "color_70_250"}       # only columns with a train NaN
    assert pre.feature_names_out_ == list(X.columns) + ["f70_1kpc__missing", "color_70_250__missing"]


def test_missing_rows_get_the_train_median_of_the_detected_clumps_after_the_log():
    X = frame()
    pre = MissingnessPreprocessor().fit(X)
    Z = pre.transform(X)
    med = np.nanmedian(signed_log1p(X["f70_1kpc"].to_numpy()))
    expected_z = (med - pre.center_["f70_1kpc"]) / pre.scale_["f70_1kpc"]
    assert Z.loc[X["f70_1kpc"].isna(), "f70_1kpc"].to_numpy() == pytest.approx(expected_z)
    # ...and WITHOUT the indicator those rows are indistinguishable from a detected clump at the median:
    plain = MissingnessPreprocessor(add_indicators=False).fit(X).transform(X)
    assert [c for c in plain.columns if c.endswith(INDICATOR_SUFFIX)] == []


def test_log_then_standardise_fitted_on_train_only():
    X = frame(seed=1)
    pre = MissingnessPreprocessor().fit(X)
    Z = pre.transform(X)
    # imputed train columns are standardised: mean 0, population sd 1
    assert Z["mass"].mean() == pytest.approx(0, abs=1e-9) and Z["mass"].std(ddof=0) == pytest.approx(1, abs=1e-9)
    assert Z["f70_1kpc"].mean() == pytest.approx(0, abs=1e-9)
    # the log really is applied before standardising: a lognormal column becomes ~symmetric
    skew = lambda s: float(((s - s.mean()) ** 3).mean() / s.std(ddof=0) ** 3)
    assert abs(skew(Z["mass"])) < 0.3 < skew(X["mass"])
    # colours are NOT log-transformed (they can be negative): equal to a plain z-score of the median-filled column
    col = X["color_70_250"].fillna(X["color_70_250"].median())
    assert Z["color_70_250"].to_numpy() == pytest.approx(((col - col.mean()) / col.std(ddof=0)).to_numpy())


def test_no_leakage_from_validation():
    tr, va = frame(seed=2), frame(seed=3, miss_rate=0.2)
    a = MissingnessPreprocessor().fit(tr)
    b = MissingnessPreprocessor().fit(tr)
    _ = a.transform(va)
    for attr in ("median_", "center_", "scale_"):
        pd.testing.assert_series_equal(getattr(a, attr), getattr(b, attr))
    assert a.indicator_cols_ == b.indicator_cols_
    # changing the validation rows changes nothing that was fitted
    va2 = va.copy()
    va2["mass"] *= 100
    pd.testing.assert_frame_equal(a.transform(va).drop(columns="mass"), a.transform(va2).drop(columns="mass"))


def test_column_missing_only_in_validation_gets_no_indicator_but_is_reported():
    tr = frame(seed=4)
    va = tr.copy()
    va.loc[:4, "temp"] = np.nan
    pre = MissingnessPreprocessor().fit(tr)
    assert "temp" not in pre.indicator_cols_
    assert pre.unseen_missing_counts(va) == {"temp": 5}
    assert not pre.transform(va).isna().any().any()


def test_inf_is_treated_as_missing_and_columns_must_match():
    X = frame(seed=5)
    X.loc[0, "mass"] = np.inf
    pre = MissingnessPreprocessor().fit(X)
    assert "mass" in pre.indicator_cols_ and pre.transform(X).loc[0, "mass" + INDICATOR_SUFFIX] == 1.0
    with pytest.raises(ValueError):
        pre.transform(X[["mass", "temp"]])
    with pytest.raises(ValueError):
        MissingnessPreprocessor().fit(pd.DataFrame({"mass": [np.nan, np.nan], "temp": [1.0, 2.0]}))


def test_standardised_indicators_option_and_constant_column_scale():
    X = frame(seed=6)
    X["const"] = 3.0
    Z = MissingnessPreprocessor(standardize_indicators=True).fit_transform(X)
    assert Z["f70_1kpc" + INDICATOR_SUFFIX].mean() == pytest.approx(0, abs=1e-9)
    assert (Z["const"] == 0).all()                                           # zero variance: centred, scale 1


def test_indicator_lets_a_linear_model_use_the_missingness_signal():
    """Starless clumps have no 70 um flux: a model with indicators must beat the same model without them."""
    rng = np.random.RandomState(11)
    n = 3000
    mass = rng.lognormal(3, 1, n)
    has70 = rng.uniform(size=n) < 0.4
    y = np.where(has70, rng.uniform(size=n) < 0.55, rng.uniform(size=n) < 0.05).astype(int)   # detected -> YSO-rich
    f70 = np.where(has70, rng.lognormal(5, 1, n), np.nan)
    X = pd.DataFrame({"mass": mass, "f70_1kpc": f70})
    groups = np.arange(n)
    tr, va = slice(0, 2000), slice(2000, n)
    losses = {}
    for variant, flag in L.VARIANTS.items():
        m = L.fit_linear(X.iloc[tr], y[tr], groups[tr], add_indicators=flag)
        losses[variant] = T.log_loss(y[va], m.predict_proba(X.iloc[va])[:, 1])
    assert losses["linear_l2_missing_ind"] < losses["linear_l2_plain"] - 0.02, losses
