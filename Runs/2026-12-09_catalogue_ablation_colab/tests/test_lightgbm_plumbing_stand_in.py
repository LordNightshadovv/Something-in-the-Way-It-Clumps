"""LightGBM plumbing on a machine without LightGBM: a throw-away stand-in `lightgbm` module (scikit-learn histogram gradient boosting behind the
`LGBMClassifier` name, in sys.modules only for these tests) exercises the fit path, the determinism check, the gate code, the bootstrap
and the verdict for all three models.  It says NOTHING about LightGBM's numbers; those are checked by `test_reproduction_round3.py`
and `test_models_equivalence.py` where LightGBM is installed."""
import sys
import types

import numpy as np
import pytest

import abl_models as M
import abl_pipeline as P


class _StandIn:
    last_params = None
    seed_dependent = False                       # True: early stopping on a random validation split, so the seeds give different models

    def __init__(self, **params):
        _StandIn.last_params = dict(params)
        from sklearn.ensemble import HistGradientBoostingClassifier          # accepts NaN natively, like LightGBM
        self.est = HistGradientBoostingClassifier(max_iter=params["n_estimators"], learning_rate=params["learning_rate"],
                                                  max_leaf_nodes=params["num_leaves"], random_state=params["random_state"],
                                                  early_stopping=bool(_StandIn.seed_dependent), validation_fraction=0.1)

    def fit(self, X, y):
        self.est.fit(np.asarray(X, dtype=float), y)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(np.asarray(X))


@pytest.fixture()
def fake_lightgbm(monkeypatch):
    mod = types.ModuleType("lightgbm")
    mod.LGBMClassifier = _StandIn
    mod.__version__ = "0.0-stand-in"
    monkeypatch.setitem(sys.modules, "lightgbm", mod)
    return mod


def test_fit_path_passes_the_cpu_deterministic_parameters(fake_lightgbm, inputs):
    import abl_features as F
    tr, va = inputs.split("binary_class")
    f, meta = M.fit_model("lgbm_logloss_optimal", F.build_frame(tr, "full"), tr.y.to_numpy().astype(int), tr.component.to_numpy(), 17, 6)
    p = _StandIn.last_params
    assert p["device_type"] == "cpu" and p["deterministic"] is True and p["force_col_wise"] is True and p["n_jobs"] == 6 and p["random_state"] == 17
    assert p["learning_rate"] == 0.03 and p["n_estimators"] == 100 and p["num_leaves"] == 7 and p["min_child_samples"] == 50
    prob = M.predict_pos(f, F.build_frame(va, "full"))
    assert prob.shape == (len(va),) and np.isfinite(prob).all()
    assert meta["estimator"] == "lightgbm" and meta["parameters"]["device_type"] == "cpu"


def test_determinism_check_runs_and_records_thread_comparison(fake_lightgbm, inputs):
    cfg = P.config_from_plan(inputs.plan, n_jobs=3)
    det = P.lightgbm_determinism_check(inputs, cfg, progress=lambda *a: None)
    assert det["repeat_bit_identical"] is True and det["n_jobs"] == 3
    assert set(det["tasks"]) == {"presence", "binary_class"} and det["vs_4_threads_bit_identical"] is True      # stand-in ignores threads


def test_determinism_check_fails_loudly_when_fits_differ(fake_lightgbm, inputs, monkeypatch):
    cfg = P.config_from_plan(inputs.plan, n_jobs=3)
    calls = {"n": 0}
    orig = P.fit_predict

    def flaky(inp, task, fs, model, seed, n_jobs):
        p, m = orig(inp, task, fs, model, seed, n_jobs)
        calls["n"] += 1
        return (p + 1e-9 * (calls["n"] % 2), m)

    monkeypatch.setattr(P, "fit_predict", flaky)
    with pytest.raises(P.GateFailure, match="DETERMINISM"):
        P.lightgbm_determinism_check(inputs, cfg, progress=lambda *a: None)


def test_all_three_models_flow_through_the_pipeline_to_a_verdict(fake_lightgbm, inputs, tmp_path):
    cfg = P.smoke_config(P.config_from_plan(inputs.plan, 2))
    cfg = P.Config(**{**cfg.__dict__, "tasks": ("presence",), "n_boot": 30})
    assert P.lightgbm_available() and cfg.models == M.MODEL_NAMES
    cache = P.FitCache(tmp_path / "c", {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()})
    metas = {}
    preds = P.run_fits(inputs, cfg, cache, P.job_list(cfg, fs_names=("full",)), metas=metas, progress=lambda *a: None)
    gate = P.gate_table(inputs, preds, cfg, metas=metas)
    assert set(gate.model) == set(M.MODEL_NAMES)
    assert gate.passed.dtype == bool and len(gate) == 3        # (the stand-in's numbers are not LightGBM's; whether it passes the gate is irrelevant here)
    assert gate.loc[gate.model == "lgbm_logloss_optimal", "tolerance"].iloc[0] in (1e-3, 1e-6)
    P.run_fits(inputs, cfg, cache, P.job_list(cfg), preds, metas=metas, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    deltas = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    verdict = P.decide(deltas, inputs.plan, cfg.models)
    assert set(verdict.verdict) <= {"important", "not_important", "removal_improves"} and len(verdict) == 4
    assert {"lgbm_delta", "linear_delta", "lgbm_block_lo", "linear_block_hi"} <= set(verdict.columns)
    # LightGBM seeds of the stand-in differ (it has random_state-dependent subsampling off, so they coincide): the 3-seed mean path is exercised anyway
    assert (deltas.aggregation == "mean3").any() and (deltas.aggregation == "seed42").any()


def test_seed_check_versions_and_decision_flow_with_the_stand_in(fake_lightgbm, inputs, tmp_path):
    cfg = P.smoke_config(P.config_from_plan(inputs.plan, 2))
    cfg = P.Config(**{**cfg.__dict__, "tasks": ("presence",), "n_boot": 30})
    assert P.versions()["lightgbm"] == "0.0-stand-in"                              # the module in use, not installed metadata
    cache = P.FitCache(tmp_path / "c", {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()})
    preds = P.run_fits(inputs, cfg, cache, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    chk = P.seed_statistics_check(preds, agg, cfg)
    assert set(chk["model"]) == set(M.DECISION_MODELS) and chk["coincide"].all()
    assert (chk[chk.model == "lgbm_logloss_optimal"]["n_seeds"] == 3).all() and (chk[chk.model == "linear_l2_missing_ind"]["n_seeds"] == 1).all()
    P.assert_seed_statistics(chk)
    verdict = P.decide(P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None), inputs.plan, cfg.models)
    assert len(verdict) == 4 and not (verdict["verdict"] == "not_evaluated").any()


def test_a_seed_dependent_lightgbm_is_caught_by_the_seed_check(fake_lightgbm, inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(_StandIn, "seed_dependent", True)
    cfg = P.Config(tasks=("presence",), feature_sets=("full",), models=M.DECISION_MODELS, n_boot=10, repeats=2, n_jobs=2)
    cache = P.FitCache(tmp_path / "c", {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()})
    preds = P.run_fits(inputs, cfg, cache, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    chk = P.seed_statistics_check(preds, agg, cfg)
    bad = chk[~chk["coincide"]]
    assert list(bad["model"]) == ["lgbm_logloss_optimal"] and bad["max_abs_prob_diff_across_seeds"].iloc[0] > 0
    with pytest.raises(P.GateFailure, match="SEED CHECK FAILED"):
        P.assert_seed_statistics(chk)
