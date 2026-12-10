"""Paired cluster bootstrap (log-loss difference for binary class, per-draw RMSE difference for mean class) and the score helpers, from the notebook's own definitions."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

import nbtools


@pytest.fixture(scope="module")
def ns(real_notebook):
    space = {"np": np, "pd": pd, "log_loss": log_loss, "average_precision_score": average_precision_score, "brier_score_loss": brier_score_loss, "roc_auc_score": roc_auc_score}
    exec(compile(nbtools.defs_source(real_notebook, "scoring"), "<scoring defs>", "exec"), space)
    return space


def _problem(seed=1, n=120):
    rs = np.random.RandomState(seed)
    cluster = np.repeat(np.arange(40), 3)[:n]
    rs.shuffle(cluster)
    y = np.clip(1.45 + 0.35 * rs.normal(size=n), 1, 2)
    a = np.clip(y + 0.25 * rs.normal(size=n), 1, 2)
    b = np.clip(y + 0.40 * rs.normal(size=n), 1, 2)
    return cluster, y, a, b


def _manual_rmse_draws(cluster, la, lb, draws, seed):
    ids = np.unique(cluster)
    members = {c: np.flatnonzero(cluster == c) for c in ids}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick = rng.integers(len(ids), size=len(ids))
        rows = np.concatenate([members[ids[k]] for k in pick])
        out.append(np.sqrt(la[rows].mean()) - np.sqrt(lb[rows].mean()))
    return np.asarray(out)


def test_mean_class_delta_rmse_is_the_per_draw_rmse_difference_and_the_point_estimate_is_the_full_sample_difference(ns):
    cluster, y, a, b = _problem()
    loss = {"a": ns["row_loss"]("mean_class", y, a), "b": ns["row_loss"]("mean_class", y, b)}
    res = ns["paired_bootstrap"]("mean_class", loss, [("a", "b")], cluster, 300, 42).iloc[0]
    assert res.delta == pytest.approx(ns["rmse"](y, a) - ns["rmse"](y, b), abs=1e-14)
    draws = _manual_rmse_draws(cluster, loss["a"], loss["b"], 300, 42)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    assert res.lower == pytest.approx(lo, abs=1e-12) and res.upper == pytest.approx(hi, abs=1e-12)
    assert res.metric == "rmse_difference" and res.delta < 0                                # a is the better model: negative favours the first


def test_binary_class_delta_is_the_mean_row_log_loss_difference_with_cluster_resampling(ns):
    cluster, y, a, b = _problem(2)
    yb = (y > 1.45).astype(int)
    pa, pb = np.clip(0.5 + 0.4 * (yb - 0.5) + 0.2 * np.random.RandomState(0).normal(size=len(y)), 0.02, 0.98), np.full(len(y), yb.mean())
    loss = {"a": ns["row_loss"]("binary_class", yb, pa), "b": ns["row_loss"]("binary_class", yb, pb)}
    res = ns["paired_bootstrap"]("binary_class", loss, [("a", "b")], cluster, 200, 42).iloc[0]
    assert res.delta == pytest.approx(log_loss(yb, pa) - log_loss(yb, pb), abs=1e-12)
    ids = np.unique(cluster)
    members = {c: np.flatnonzero(cluster == c) for c in ids}
    rng = np.random.default_rng(42)
    d = []
    for _ in range(200):
        pick = rng.integers(len(ids), size=len(ids))
        rows = np.concatenate([members[ids[k]] for k in pick])
        d.append((loss["a"][rows] - loss["b"][rows]).mean())
    lo, hi = np.quantile(d, [0.025, 0.975])
    assert res.lower == pytest.approx(lo, abs=1e-12) and res.upper == pytest.approx(hi, abs=1e-12) and res.metric == "mean_row_log_loss_difference"


@pytest.mark.parametrize("task", ["binary_class", "mean_class"])
def test_swapping_the_pair_flips_sign_and_interval(ns, task):
    cluster, y, a, b = _problem(3)
    yy = (y > 1.45).astype(int) if task == "binary_class" else y
    pa, pb = (np.clip(a - 1, 0.03, 0.97), np.clip(b - 1, 0.03, 0.97)) if task == "binary_class" else (a, b)
    loss = {"a": ns["row_loss"](task, yy, pa), "b": ns["row_loss"](task, yy, pb)}
    f = ns["paired_bootstrap"](task, loss, [("a", "b"), ("b", "a")], cluster, 200, 42)
    ab, ba = f.iloc[0], f.iloc[1]
    assert ab.delta == pytest.approx(-ba.delta, abs=1e-13)
    assert ab.lower == pytest.approx(-ba.upper, abs=1e-12) and ab.upper == pytest.approx(-ba.lower, abs=1e-12)


def test_pairing_is_preserved_row_permutation_invariant_and_breaking_it_changes_the_answer(ns):
    cluster, y, a, b = _problem(4)
    la, lb = ns["row_loss"]("mean_class", y, a), ns["row_loss"]("mean_class", y, b)
    base = ns["paired_bootstrap"]("mean_class", {"a": la, "b": lb}, [("a", "b")], cluster, 200, 42).iloc[0]
    perm = np.random.RandomState(9).permutation(len(y))
    same = ns["paired_bootstrap"]("mean_class", {"a": la[perm], "b": lb[perm]}, [("a", "b")], cluster[perm], 200, 42).iloc[0]
    assert (base.delta, base.lower, base.upper) == pytest.approx((same.delta, same.lower, same.upper), abs=1e-13)
    # permuting only model b's losses breaks the row pairing (the per-cluster sums no longer line up)
    broken = ns["paired_bootstrap"]("mean_class", {"a": la, "b": lb[perm]}, [("a", "b")], cluster, 200, 42).iloc[0]
    assert abs(broken.lower - base.lower) > 1e-6 or abs(broken.upper - base.upper) > 1e-6


def test_identical_models_give_a_zero_interval_and_one_cluster_gives_a_degenerate_one(ns):
    cluster, y, a, _ = _problem(5)
    la = ns["row_loss"]("mean_class", y, a)
    r = ns["paired_bootstrap"]("mean_class", {"a": la, "b": la.copy()}, [("a", "b")], cluster, 100, 42).iloc[0]
    assert (r.delta, r.lower, r.upper) == (0.0, 0.0, 0.0)
    lb = ns["row_loss"]("mean_class", y, np.clip(a + 0.1, 1, 2))
    one = ns["paired_bootstrap"]("mean_class", {"a": la, "b": lb}, [("a", "b")], np.zeros(len(y), dtype=int), 100, 42).iloc[0]
    assert one.lower == pytest.approx(one.delta, abs=1e-12) and one.upper == pytest.approx(one.delta, abs=1e-12)


def test_every_pair_uses_the_same_resampling_seed_so_results_do_not_depend_on_the_pair_list(ns):
    cluster, y, a, b = _problem(6)
    loss = {k: ns["row_loss"]("mean_class", y, v) for k, v in {"a": a, "b": b, "c": np.clip(a + 0.05, 1, 2)}.items()}
    both = ns["paired_bootstrap"]("mean_class", loss, [("a", "b"), ("c", "b")], cluster, 100, 42)
    alone = ns["paired_bootstrap"]("mean_class", loss, [("c", "b")], cluster, 100, 42)
    assert both.iloc[1].to_dict() == alone.iloc[0].to_dict()


def test_mean_class_losses_and_scores_use_predictions_clipped_to_1_2(ns):
    y = np.array([1.0, 1.5, 2.0, 1.25])
    raw = np.array([0.4, 1.5, 2.6, 1.25])
    np.testing.assert_allclose(ns["row_loss"]("mean_class", y, raw), np.array([0.0, 0.0, 0.0, 0.0]))
    s = ns["score_row"]("mean_class", "m", y, raw, 1.5)
    assert s["rmse"] == 0.0 and s["mae"] == 0.0 and s["n_clipped"] == 2 and s["r2_vs_train_mean"] == 1.0
    const = ns["score_row"]("mean_class", "c", y, np.full(4, 1.5), 1.5)
    assert const["r2_vs_train_mean"] == pytest.approx(0.0, abs=1e-15) and const["rmse"] == pytest.approx(np.sqrt(np.mean((y - 1.5) ** 2)))


def test_binary_scores_match_scikit_learn_and_accuracy_uses_the_strict_threshold(ns):
    rs = np.random.RandomState(0)
    y = rs.randint(0, 2, 200)
    p = np.clip(0.5 + 0.3 * (y - 0.5) + 0.25 * rs.normal(size=200), 0.01, 0.99)
    p[:3] = 0.5
    s = ns["score_row"]("binary_class", "m", y, p, None)
    assert s["log_loss"] == pytest.approx(log_loss(y, p)) and s["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert s["average_precision"] == pytest.approx(average_precision_score(y, p)) and s["brier"] == pytest.approx(brier_score_loss(y, p))
    assert s["accuracy_at_0_5"] == pytest.approx(np.mean((p > 0.5) == (y == 1)))
    const = ns["score_row"]("binary_class", "c", y, np.full(200, y.mean()), None)
    assert const["roc_auc"] == 0.5 and const["average_precision"] == pytest.approx(y.mean())
