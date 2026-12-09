"""Bootstrap: copies equal their originals, weighted metrics equal scikit-learn, groups are taken whole, differences are paired."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

import abl_boot as B
from conftest import PROBE_V2_SCRIPTS, load_reference_module


def _toy(n=500, seed=3, ties=True):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    p = rng.random(n) * 0.6 + 0.3 * y
    if ties:
        p = np.round(p, 2)
    labels = rng.integers(0, 45, n)
    return y, np.clip(p, 0.01, 0.99), labels


def test_copied_functions_equal_the_image_probe_v2_originals():
    if not PROBE_V2_SCRIPTS.exists():
        pytest.skip("image probe v2 not present")
    gate = load_reference_module("ref_v2_gate", PROBE_V2_SCRIPTS, "v2_gate.py")
    lib = load_reference_module("ref_v2_lib", PROBE_V2_SCRIPTS, "v2_lib.py")
    rng = np.random.default_rng(0)
    for _ in range(5):
        l = rng.uniform(10, 47, 300)
        b = rng.uniform(-1, 1, 300)
        assert np.array_equal(B.sky_blocks(l, b, 0.5, 0.5), gate.sky_blocks(l, b, 0.5, 0.5))
    labels = rng.integers(0, 30, 200)
    for seed in (1, 20261209):
        assert np.array_equal(B.group_bootstrap_counts(labels, 40, seed), lib.group_bootstrap_counts(labels, 40, seed))
    v = rng.normal(size=1000)
    v[::50] = np.nan
    assert B.interval(v) == lib.interval(v)


def test_sky_blocks_of_the_real_validation_positions(inputs):
    va = inputs.frames[("presence", "validation")]
    blocks = B.sky_blocks(va.pmw_glon_deg.to_numpy(), va.pmw_glat_deg.to_numpy(), 0.5, 0.5)
    assert len(blocks) == len(va) and blocks.min() == 0
    assert 20 < len(np.unique(blocks)) < len(va)
    # two clumps in one block are within 0.5 degrees in both coordinates
    for b in np.unique(blocks)[:10]:
        s = va[blocks == b]
        assert np.ptp(s.pmw_glon_deg) < 0.5 + 1e-9 and np.ptp(s.pmw_glat_deg) < 0.5 + 1e-9


def test_weighted_metrics_equal_scikit_learn_with_sample_weight_and_with_replication():
    y, p, labels = _toy()
    W = B.group_bootstrap_counts(labels, 25, 11)
    ap, auc, ll = B.weighted_average_precision(y, p, W), B.weighted_roc_auc(y, p, W), B.weighted_log_loss(y, p, W)
    for i in range(25):
        assert ap[i] == pytest.approx(average_precision_score(y, p, sample_weight=W[i]), abs=1e-12)
        assert auc[i] == pytest.approx(roc_auc_score(y, p, sample_weight=W[i]), abs=1e-12)
        idx = np.repeat(np.arange(len(y)), W[i].astype(int))
        assert ap[i] == pytest.approx(average_precision_score(y[idx], p[idx]), abs=1e-12)
        assert auc[i] == pytest.approx(roc_auc_score(y[idx], p[idx]), abs=1e-12)
        assert ll[i] == pytest.approx(-np.mean(y[idx] * np.log(p[idx]) + (1 - y[idx]) * np.log(1 - p[idx])), abs=1e-12)


def test_one_class_resamples_give_nan_for_ap_and_auc_not_a_number_that_looks_real():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    W = np.array([[1, 1, 1, 0, 0, 0.0], [1, 1, 1, 1, 1, 1.0], [0, 0, 0, 1, 1, 1.0]])
    assert np.isnan(B.weighted_roc_auc(y, p, W)[[0, 2]]).all() and np.isnan(B.weighted_average_precision(y, p, W)[[0, 2]]).all()
    assert B.weighted_roc_auc(y, p, W)[1] == 1.0 and B.weighted_average_precision(y, p, W)[1] == 1.0
    assert np.isfinite(B.weighted_log_loss(y, p, W)).all()


def test_groups_are_resampled_whole_and_a_resample_draws_K_groups():
    _, _, labels = _toy()
    W = B.group_bootstrap_counts(labels, 30, 5)
    uniq = np.unique(labels)
    for g in uniq:
        assert (W[:, labels == g] == W[:, labels == g][:, :1]).all()          # one weight per group and replicate
    per_group = np.stack([W[:, labels == g][:, 0] for g in uniq], axis=1)
    assert (per_group.sum(axis=1) == len(uniq)).all() and (per_group == per_group.astype(int)).all()


def test_log_loss_clip_is_1e_15_like_the_harness():
    from tfc_metrics import log_loss
    y = np.array([1, 0, 1, 0])
    p = np.array([0.0, 1.0, 0.7, 0.2])
    W = np.ones((1, 4))
    assert B.weighted_log_loss(y, p, W)[0] == pytest.approx(log_loss(y, p), abs=1e-12)


def test_delta_is_paired_formed_replicate_by_replicate_from_the_same_weights():
    y, p, labels = _toy(seed=8)
    p2 = np.clip(p + np.random.default_rng(1).normal(0, 0.05, len(p)), 0.01, 0.99)
    W = B.group_bootstrap_counts(labels, 200, 9)
    d_full, d_set = B.draw_metrics(y, p, W), B.draw_metrics(y, p2, W)
    from tfc_metrics import log_loss
    out = B.paired_delta(d_set["log_loss"], d_full["log_loss"], log_loss(y, p2), log_loss(y, p))
    diff = d_set["log_loss"] - d_full["log_loss"]
    assert (out["lo"], out["hi"]) == pytest.approx(tuple(np.quantile(diff, [0.025, 0.975])))
    assert out["delta"] == pytest.approx(log_loss(y, p2) - log_loss(y, p))
    # the interval of the paired difference is narrower than the difference of the two unpaired intervals' half-widths
    lo1, hi1 = B.interval(d_full["log_loss"])
    lo2, hi2 = B.interval(d_set["log_loss"])
    assert (out["hi"] - out["lo"]) < (hi1 - lo1) + (hi2 - lo2)
    same = B.paired_delta(d_full["log_loss"], d_full["log_loss"], 0.3, 0.3)       # identical predictions: exactly zero
    assert same["lo"] == same["hi"] == same["delta"] == 0.0


def test_seed_formula():
    assert B.bootstrap_seed(20261209, 0, "block") == 20261209
    assert B.bootstrap_seed(20261209, 0, "component") == 20261209 + 100
    assert B.bootstrap_seed(20261209, 1, "block") == 20261209 + 1000
    assert B.bootstrap_seed(20261209, 1, "component") == 20261209 + 1100


def test_run_bootstrap_is_paired_deterministic_and_records_its_seeds(inputs):
    import abl_pipeline as P
    cfg = P.Config(tasks=("presence",), feature_sets=("full", "drop_group_G3_70um", "only_group_G3_70um"),
                   models=("linear_l2_missing_ind", "rf_logloss_optimal"), n_boot=60, repeats=2, n_jobs=2)
    cache = P.FitCache(inputs.root / "tmpcache_boot", {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()})
    preds = P.run_fits(inputs, cfg, cache, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    d1 = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    d2 = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    assert d1.equals(d2)
    assert "full" not in set(d1.feature_set)
    for scheme, seed in (("block", 20261209), ("component", 20261209 + 100)):
        assert set(d1[d1.scheme == scheme].bootstrap_seed) == {seed}         # one weight matrix per (task, scheme), shared by all models and sets
    sel = d1[(d1.metric == "log_loss") & (d1.aggregation == "mean3")]
    for r in sel.itertuples():                                               # the point difference is set minus full
        a = agg[(agg.feature_set == r.feature_set) & (agg.model == r.model) & (agg.aggregation == "mean3")].log_loss.iloc[0]
        f = agg[(agg.feature_set == "full") & (agg.model == r.model) & (agg.aggregation == "mean3")].log_loss.iloc[0]
        assert r.delta == pytest.approx(a - f, abs=1e-12) and r.lo <= r.hi
    n_blocks = len(np.unique(P.task_groups(inputs, "presence")["block"]))
    assert set(d1[d1.scheme == "block"].n_groups) == {n_blocks}
