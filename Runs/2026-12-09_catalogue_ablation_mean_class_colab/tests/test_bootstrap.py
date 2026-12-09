"""Bootstrap: copies equal their originals, groups are taken whole, differences are paired, replicate RMSE is sqrt(weighted MSE), seeds are fixed and recorded."""
import numpy as np
import pytest

import abl_boot as B
import abl_metrics_mc as R
import abl_models_mc as M
import abl_pipeline_mc as P
from conftest import PROBE_V2_SCRIPTS, load_reference_module


def _labels(n=500, seed=3, k=45):
    return np.random.default_rng(seed).integers(0, k, n)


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
    va = inputs.frames["validation"]
    blocks = B.sky_blocks(va.pmw_glon_deg.to_numpy(), va.pmw_glat_deg.to_numpy(), 0.5, 0.5)
    assert len(blocks) == len(va) == 436 and blocks.min() == 0
    assert len(np.unique(blocks)) == 44 == inputs.plan["scope"]["cohort_checks"]["validation_sky_blocks_0p5deg"]
    assert va["component"].nunique() == 428 == inputs.plan["scope"]["cohort_checks"]["validation_components"]
    for b in np.unique(blocks)[:10]:                      # two clumps in one block are within 0.5 degrees in both coordinates
        s = va[blocks == b]
        assert np.ptp(s.pmw_glon_deg) < 0.5 + 1e-9 and np.ptp(s.pmw_glat_deg) < 0.5 + 1e-9
    assert P.group_record(inputs) == {"n_train": 2199, "n_validation": 436, "n_blocks": 44, "n_components": 428}


def test_groups_are_resampled_whole_and_a_resample_draws_K_groups():
    labels = _labels()
    W = B.group_bootstrap_counts(labels, 30, 5)
    uniq = np.unique(labels)
    for g in uniq:
        assert (W[:, labels == g] == W[:, labels == g][:, :1]).all()          # one weight per group and replicate
    per_group = np.stack([W[:, labels == g][:, 0] for g in uniq], axis=1)
    assert (per_group.sum(axis=1) == len(uniq)).all() and (per_group == per_group.astype(int)).all()


def test_weights_are_reproducible_from_the_seed_and_differ_between_seeds():
    labels = _labels()
    assert np.array_equal(B.group_bootstrap_counts(labels, 25, 7), B.group_bootstrap_counts(labels, 25, 7))
    assert not np.array_equal(B.group_bootstrap_counts(labels, 25, 7), B.group_bootstrap_counts(labels, 25, 8))
    assert np.array_equal(B.make_weights("block", labels, labels[::-1], 10, 3), B.group_bootstrap_counts(labels, 10, 3))
    assert np.array_equal(B.make_weights("component", labels[::-1], labels, 10, 3), B.group_bootstrap_counts(labels, 10, 3))
    with pytest.raises(ValueError):
        B.make_weights("tile", labels, labels, 10, 3)


def test_delta_is_paired_formed_replicate_by_replicate_from_the_same_weights():
    rng = np.random.default_rng(8)
    n = 500
    y = np.clip(1.45 + rng.normal(0, 0.4, n), 1, 2)
    p = np.clip(1.4 + 0.5 * (y - 1.45) + rng.normal(0, 0.2, n), 1, 2)
    p2 = np.clip(p + rng.normal(0, 0.05, n), 1, 2)
    labels = _labels(n, 8)
    W = B.group_bootstrap_counts(labels, 200, 9)
    c = 1.4516
    d_full, d_set = R.draw_metrics(y, p, c, W), R.draw_metrics(y, p2, c, W)
    out = B.paired_delta(d_set["rmse"], d_full["rmse"], R.rmse(y, p2), R.rmse(y, p))
    diff = d_set["rmse"] - d_full["rmse"]
    assert (out["lo"], out["hi"]) == pytest.approx(tuple(np.quantile(diff, [0.025, 0.975])))
    assert out["delta"] == pytest.approx(R.rmse(y, p2) - R.rmse(y, p))
    lo1, hi1 = B.interval(d_full["rmse"])
    lo2, hi2 = B.interval(d_set["rmse"])
    assert (out["hi"] - out["lo"]) < (hi1 - lo1) + (hi2 - lo2)               # pairing narrows the interval
    same = B.paired_delta(d_full["rmse"], d_full["rmse"], 0.3, 0.3)          # identical predictions: exactly zero
    assert same["lo"] == same["hi"] == same["delta"] == 0.0


def test_seed_formula():
    assert B.bootstrap_seed(20261209, 0, "block") == 20261209
    assert B.bootstrap_seed(20261209, 0, "component") == 20261209 + 100
    assert B.SCHEMES == ("block", "component") and B.BLOCK_DEG == 0.5


def _small_cfg(models=M.MODEL_NAMES, n_boot=60):
    return P.Config(feature_sets=("full", "drop_group_G3_70um", "only_group_G3_70um"), models=models, n_boot=n_boot, repeats=2, n_jobs=2)


def test_run_bootstrap_is_paired_deterministic_and_records_its_seeds(fake_lightgbm, synth_inputs, sig, tmp_path):
    inputs, cfg = synth_inputs, _small_cfg()
    preds = P.run_fits(inputs, cfg, P.FitCache(tmp_path / "c", sig), progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    d1 = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    d2 = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    assert d1.equals(d2)
    assert "full" not in set(d1.feature_set)
    for scheme, seed in (("block", 20261209), ("component", 20261209 + 100)):
        assert set(d1[d1.scheme == scheme].bootstrap_seed) == {seed}         # one weight matrix per scheme, shared by all models and sets
    assert set(d1.metric) == {"rmse", "mae", "r2_vs_constant"} and set(d1.aggregation) == {"seed42", "mean3"}
    sel = d1[(d1.metric == "rmse") & (d1.aggregation == "mean3")]
    for r in sel.itertuples():                                               # the point difference is set minus full
        a = agg[(agg.feature_set == r.feature_set) & (agg.model == r.model) & (agg.aggregation == "mean3")].rmse.iloc[0]
        f = agg[(agg.feature_set == "full") & (agg.model == r.model) & (agg.aggregation == "mean3")].rmse.iloc[0]
        assert r.delta == pytest.approx(a - f, abs=1e-12) and r.lo <= r.hi and r.n_boot == 60
    blocks = P.validation_groups(inputs)["block"]
    assert set(d1[d1.scheme == "block"].n_groups) == {len(np.unique(blocks))}
    assert set(d1[d1.scheme == "component"].n_groups) == {inputs.frames["validation"]["component"].nunique()}


def test_run_bootstrap_matches_an_independent_loop_over_replicates(fake_lightgbm, synth_inputs, sig, tmp_path):
    """Recompute the primary interval of one (model, set) with explicit loops over the resampled rows."""
    inputs = synth_inputs
    cfg = _small_cfg(models=("rf_regressor",), n_boot=40)
    preds = P.run_fits(inputs, cfg, P.FitCache(tmp_path / "c", sig), progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    d = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    va = inputs.frames["validation"]
    y = va["y"].to_numpy()
    blocks = P.validation_groups(inputs)["block"]
    W = B.make_weights("block", blocks, va["component"].to_numpy(), 40, B.bootstrap_seed(20261209, 0, "block"))
    fs = "drop_group_G3_70um"
    diffs = []
    for i in range(40):
        idx = np.repeat(np.arange(len(y)), W[i].astype(int))             # the explicitly replicated sample
        rm = lambda f: np.mean([np.sqrt(np.mean((preds[(f, "rf_regressor", s)][idx] - y[idx]) ** 2)) for s in M.SEEDS])
        diffs.append(rm(fs) - rm("full"))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    row = d[(d.scheme == "block") & (d.model == "rf_regressor") & (d.feature_set == fs) & (d.metric == "rmse") & (d.aggregation == "mean3")].iloc[0]
    assert row.lo == pytest.approx(lo, abs=1e-12) and row.hi == pytest.approx(hi, abs=1e-12)


def test_two_models_share_the_weights_of_a_scheme(fake_lightgbm, synth_inputs, sig, tmp_path):
    """Pairing across models: the weights depend on the scheme only; two runs with different model lists use identical weights for the shared model."""
    inputs = synth_inputs
    cfg_a, cfg_b = _small_cfg(models=("rf_regressor",), n_boot=30), _small_cfg(models=M.MODEL_NAMES, n_boot=30)
    pa = P.run_fits(inputs, cfg_a, P.FitCache(tmp_path / "a", sig), progress=lambda *a: None)
    pb = P.run_fits(inputs, cfg_b, P.FitCache(tmp_path / "b", sig), progress=lambda *a: None)
    da = P.run_bootstrap(inputs, pa, cfg_a, P.point_tables(inputs, pa, cfg_a)[1], progress=lambda *a: None)
    db = P.run_bootstrap(inputs, pb, cfg_b, P.point_tables(inputs, pb, cfg_b)[1], progress=lambda *a: None)
    key = ["scheme", "model", "feature_set", "aggregation", "metric"]
    a = da.set_index(key).sort_index()
    b = db[db.model == "rf_regressor"].set_index(key).sort_index()
    # equal up to the last bit of the forest's parallel prediction sum (sklearn adds the trees' predictions in thread order)
    assert np.allclose(a[["lo", "hi", "delta"]].to_numpy(), b[["lo", "hi", "delta"]].to_numpy(), rtol=0, atol=1e-12)
