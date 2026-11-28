"""M5: cluster bootstrap over shared_entity_component_id, tile and sky-block sensitivities, paired differences."""
import numpy as np
import pytest

import probe_lib_v1 as PL
import v2_gate as G
import v2_lib as V
import v2_metrics as M


def _clusters(n=300, size=5, seed=0):
    """n rows in clusters of ``size`` (the last one smaller); returns labels."""
    lab = np.repeat(np.arange((n + size - 1) // size), size)[:n]
    return lab


def test_cluster_bootstrap_resamples_whole_clusters():
    lab = _clusters(300, 5)
    W = V.group_bootstrap_counts(lab, 400, seed=1)
    assert W.shape == (400, 300)
    K = len(np.unique(lab))
    for b in range(0, 400, 37):
        w = W[b]
        for c in np.unique(lab)[::7]:                                   # every member of a cluster carries the same weight
            assert len(np.unique(w[lab == c])) == 1
        per_cluster = np.array([w[lab == c][0] for c in np.unique(lab)])
        assert per_cluster.sum() == K and np.array_equal(per_cluster, per_cluster.astype(int))
        assert w.sum() == (per_cluster * np.array([(lab == c).sum() for c in np.unique(lab)])).sum()
    # rows in one cluster are either all in or all out: a row's weight is never fractional and clusters are never split
    assert ((W == np.round(W)) & (W >= 0)).all()


def test_cluster_bootstrap_with_singleton_clusters_is_an_iid_bootstrap():
    n = 400
    W = V.group_bootstrap_counts(np.arange(n), 600, seed=3)
    assert (W.sum(axis=1) == n).all()
    assert abs(W.mean() - 1.0) < 1e-12
    assert abs(W.var(axis=0).mean() - (1 - 1.0 / n)) < 0.06            # multinomial counts: variance about 1 - 1/n


def test_group_bootstrap_is_deterministic_and_seed_dependent():
    lab = _clusters()
    a, b, c = (V.group_bootstrap_counts(lab, 50, s) for s in (5, 5, 6))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_cluster_interval_is_wider_than_iid_when_labels_are_correlated_within_clusters():
    rng = np.random.default_rng(4)
    n_cl, size = 120, 8
    lab = np.repeat(np.arange(n_cl), size)
    cl_effect = rng.uniform(0.05, 0.95, n_cl)
    y = (rng.uniform(size=n_cl * size) < np.repeat(cl_effect, size)).astype(float)       # strong within-cluster correlation
    p = np.full(len(y), y.mean())
    widths = {}
    for scheme, labels in (("iid", None), ("cluster", lab)):
        W = V.bootstrap_weights(scheme, len(y), 1000, 11, labels)
        ll = V.weighted_metrics_safe("presence", y, p, W)["log_loss"]
        lo, hi = V.interval(ll)
        widths[scheme] = hi - lo
    assert widths["cluster"] > 1.3 * widths["iid"], widths


def test_cluster_weights_with_single_member_clusters_match_the_v1_iid_function_in_distribution():
    n = 250
    iid = PL.bootstrap_counts(n, 800, 9)
    clu = V.group_bootstrap_counts(np.arange(n), 800, 9)
    assert abs(iid.std() - clu.std()) < 0.03


def test_paired_difference_of_identical_predictions_is_exactly_zero_for_every_scheme():
    rng = np.random.default_rng(5)
    n = 200
    lab = np.repeat(np.arange(40), 5)
    y = (rng.uniform(size=n) < 0.3).astype(float)
    p = np.clip(rng.uniform(size=n), 0.05, 0.95)
    for scheme in V.SCHEMES:
        W = V.bootstrap_weights(scheme, n, 100, 2, None if scheme == "iid" else lab)
        a = V.weighted_metrics_safe("presence", y, p, W)["log_loss"]
        b = V.weighted_metrics_safe("presence", y, p, W)["log_loss"]
        assert np.array_equal(a - b, np.zeros(100))


def test_weighted_metrics_match_the_plain_metric_for_unit_weights():
    rng = np.random.default_rng(6)
    y = (rng.uniform(size=150) < 0.4).astype(float)
    p = rng.uniform(0.02, 0.98, 150)
    m = V.weighted_metrics_safe("presence", y, p, np.ones((1, 150)))
    pm = M.all_metrics("presence", y, p)                        # v2's metrics: hard labels with the strict p > 0.5 rule
    for k in ("log_loss", "accuracy", "average_precision", "brier"):
        assert m[k][0] == pytest.approx(pm[k], rel=1e-12)
    # no exact 0.5 here, so the verbatim v1 library (rule p >= 0.5) agrees too; the case where they differ is in test_metrics_strict.py
    v1 = PL.all_metrics("presence", y, p)
    for k in ("log_loss", "accuracy", "average_precision", "brier"):
        assert m[k][0] == pytest.approx(v1[k], rel=1e-12)


def test_metrics_that_need_both_classes_are_nan_in_one_class_resamples():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    p = np.array([0.2, 0.3, 0.7, 0.8])
    W = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    m = V.weighted_metrics_safe("binary_class", y, p, W)
    assert np.isnan(m["average_precision"][:2]).all() and np.isnan(m["balanced_accuracy"][:2]).all()
    assert np.isfinite(m["average_precision"][2]) and np.isfinite(m["log_loss"]).all()
    lo, hi = V.interval(np.array([np.nan, 1.0, 2.0, 3.0, np.nan]))
    assert 1.0 <= lo <= hi <= 3.0


def test_bootstrap_weights_need_labels_for_group_schemes_and_matching_lengths():
    with pytest.raises(ValueError):
        V.bootstrap_weights("cluster", 10, 5, 1, None)
    with pytest.raises(ValueError):
        V.bootstrap_weights("tile", 10, 5, 1, np.arange(9))


def test_sky_blocks_group_nearby_clumps_and_tile_groups_are_few():
    l = np.array([10.1, 10.3, 10.6, 11.2, 16.9])
    b = np.array([0.1, 0.2, 0.1, -0.1, 0.4])
    blk = G.sky_blocks(l, b, 0.5, 0.5)
    assert blk[0] == blk[1] and blk[0] != blk[2] and blk[3] != blk[2] and len(np.unique(blk)) == 4
    tiles = np.repeat([11.0, 13.2, 15.4, 17.6], 50)
    W = V.group_bootstrap_counts(tiles, 200, 1)
    assert len(np.unique(W[:, ::50], axis=0)) < 100               # only 4 groups: few distinct resamples (a stress test, wide interval)


def test_seed_is_independent_of_buffer_and_variant_so_that_differences_are_paired(tmp_path):
    import aggregate_v2 as A
    assert A.seed_for("B", "presence", "iid") == 20261127                       # v1's seed for (B, presence)
    assert A.seed_for("A", "mean_class", "iid") == 20261127 + 1000 + 20
    seeds = {(s, t, sc): A.seed_for(s, t, sc) for s in ("A", "B") for t in V.TASKS for sc in V.SCHEMES}
    assert len(set(seeds.values())) == len(seeds)
