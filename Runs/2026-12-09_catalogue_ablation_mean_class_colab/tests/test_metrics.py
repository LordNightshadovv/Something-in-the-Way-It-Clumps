"""Metrics: RMSE / MAE / R^2 against the train-mean constant, clipping to [1, 2], the weighted versions used by the bootstrap."""
import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error

import abl_metrics_mc as R


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = np.clip(1.45 + rng.normal(0, 0.4, n), 1, 2)
    p = np.clip(1.4 + 0.5 * (y - 1.45) + rng.normal(0, 0.2, n), 1, 2)
    labels = rng.integers(0, 25, n)
    return y, p, labels


def test_point_metrics_equal_scikit_learn():
    y, p, _ = _toy()
    assert R.rmse(y, p) == pytest.approx(np.sqrt(mean_squared_error(y, p)), abs=1e-14)
    assert R.mae(y, p) == pytest.approx(mean_absolute_error(y, p), abs=1e-14)
    c = 1.4516
    assert R.r2_vs_constant(y, p, c) == pytest.approx(1 - mean_squared_error(y, p) / mean_squared_error(y, np.full_like(y, c)), abs=1e-14)
    s = R.score_regression(y, p, c)
    assert s["n"] == len(y) and s["bias"] == pytest.approx(np.mean(p - y)) and s["mean_prediction"] == pytest.approx(np.mean(p))


def test_constant_predictor_scores_and_r2_is_zero_for_the_constant_and_negative_for_worse():
    y, _, _ = _toy()
    c = 1.4516
    cs = R.constant_scores(y, c)
    assert cs["rmse"] == pytest.approx(np.sqrt(np.mean((y - c) ** 2))) and cs["mae"] == pytest.approx(np.mean(np.abs(y - c)))
    assert cs["r2_vs_constant"] == pytest.approx(0.0, abs=1e-14)
    assert R.r2_vs_constant(y, np.full_like(y, 1.9), c) < 0            # worse than the train mean: negative R^2 is allowed


def test_r2_uses_the_given_constant_not_the_validation_mean():
    y = np.array([1.0, 1.2, 1.8, 1.9])
    p = np.array([1.1, 1.3, 1.6, 1.9])
    assert R.r2_vs_constant(y, p, 1.6) != pytest.approx(R.r2_vs_constant(y, p, float(y.mean())))
    assert R.r2_vs_constant(y, p, 1.6) == pytest.approx(1 - np.sum((p - y) ** 2) / np.sum((y - 1.6) ** 2))


def test_clip_pred_is_the_frozen_scoring_clip():
    assert np.array_equal(R.clip_pred([0.2, 1.0, 1.5, 2.0, 2.7]), [1.0, 1.0, 1.5, 2.0, 2.0])
    assert R.LOW == 1.0 and R.HIGH == 2.0


def test_weighted_metrics_equal_the_metric_of_the_replicated_sample():
    y, p, labels = _toy()
    from abl_boot import group_bootstrap_counts
    W = group_bootstrap_counts(labels, 20, 4)
    c = 1.4516
    d = R.draw_metrics(y, p, c, W)
    for i in range(20):
        idx = np.repeat(np.arange(len(y)), W[i].astype(int))
        assert d["rmse"][i] == pytest.approx(R.rmse(y[idx], p[idx]), abs=1e-13)
        assert d["mae"][i] == pytest.approx(R.mae(y[idx], p[idx]), abs=1e-13)
        assert d["r2_vs_constant"][i] == pytest.approx(R.r2_vs_constant(y[idx], p[idx], c), abs=1e-12)


def test_replicate_rmse_is_the_square_root_of_the_weighted_mean_squared_error():
    y = np.array([1.0, 1.5, 2.0])
    p = np.array([1.2, 1.5, 1.5])
    W = np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 0.0], [1.0, 1.0, 1.0]])
    e2 = (p - y) ** 2
    got = R.weighted_rmse(y, p, W)
    assert got == pytest.approx(np.sqrt((W * e2).sum(axis=1) / W.sum(axis=1)))
    assert got[1] == 0.0 and got[2] == pytest.approx(R.rmse(y, p))
    assert got[0] == pytest.approx(np.sqrt((2 * 0.04 + 0.25) / 3))


def test_weighted_r2_is_nan_when_a_resample_has_no_spread_around_the_constant():
    y = np.array([1.5, 1.5, 1.8])
    p = np.array([1.4, 1.6, 1.7])
    W = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    r = R.weighted_r2_vs_constant(y, p, 1.5, W)
    assert np.isnan(r[0]) and np.isfinite(r[1])


def test_metric_names_are_the_planned_ones(plan_template):
    assert list(R.METRICS) == plan_template["bootstrap"]["statistics"] == ["rmse", "mae", "r2_vs_constant"]
