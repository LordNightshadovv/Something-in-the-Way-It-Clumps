"""Reproduction of the round-3 full-set validation numbers by the non-LightGBM models (always) and by LightGBM (when installed).

Real fits on the zip's rows.  In the library environment of round 3 (scikit-learn 1.3.0, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4) the
forest and the linear model reproduce the saved round-3 validation probabilities; elsewhere the plan's gate tolerances apply."""
import numpy as np
import pandas as pd
import pytest

import abl_models as M
import abl_pipeline as P
from tfc_metrics import score_binary


@pytest.fixture(scope="module")
def cfg(inputs):
    return P.config_from_plan(inputs.plan, n_jobs=4, models=("linear_l2_missing_ind", "rf_logloss_optimal"))


@pytest.fixture(scope="module")
def full_preds(inputs, cfg, tmp_path_factory):
    cache = P.FitCache(tmp_path_factory.mktemp("cache"), {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()})
    preds, metas = {}, {}
    P.run_fits(inputs, cfg, cache, P.job_list(cfg, fs_names=("full",)), preds, metas=metas, progress=lambda *a: None)
    return preds, metas


@pytest.mark.parametrize("task", ["presence", "binary_class"])
@pytest.mark.parametrize("model", ["linear_l2_missing_ind", "rf_logloss_optimal"])
def test_full_set_reproduces_round3_probabilities_and_log_loss(inputs, full_preds, task, model):
    preds, _ = full_preds
    vers = P.versions()
    matched = P.matched_environment(model, inputs.plan, vers)
    ref_p = inputs.ref_preds[inputs.ref_preds.task == task]
    va = inputs.frames[(task, "validation")]
    y = va.y.to_numpy().astype(int)
    seeds = M.seeds_for(model)
    lls, maxdiff = [], 0.0
    for s in seeds:
        p = preds[(task, "full", model, s)]
        col = f"{model}__s{s}" if s is not None else f"{model}__seedless"
        maxdiff = max(maxdiff, float(np.max(np.abs(p - ref_p[col].to_numpy()))))
        lls.append(score_binary(y, p)["log_loss"])
    ref = inputs.plan["reproduction_gate"]["reference"][task][model]
    tol = 1e-9 if matched else inputs.plan["reproduction_gate"]["tolerance_abs"][model]
    assert abs(np.mean(lls) - ref["log_loss_mean3"]) <= max(tol, 1e-9)
    if matched:
        assert maxdiff < 1e-9, f"probabilities differ from the saved round-3 predictions by {maxdiff}"


def test_the_numbers_of_the_brief(inputs, full_preds):
    preds, _ = full_preds
    got = {}
    for task in ("presence", "binary_class"):
        y = inputs.frames[(task, "validation")].y.to_numpy().astype(int)
        got[task, "linear"] = score_binary(y, preds[(task, "full", "linear_l2_missing_ind", None)])["log_loss"]
        got[task, "rf"] = np.mean([score_binary(y, preds[(task, "full", "rf_logloss_optimal", s)])["log_loss"] for s in M.SEEDS])
    assert [round(got["presence", "linear"], 4), round(got["presence", "rf"], 4)] == [0.4904, 0.4903]
    assert [round(got["binary_class", "linear"], 4), round(got["binary_class", "rf"], 4)] == [0.5628, 0.5656]


def test_gate_table_passes_and_selected_c_matches_round3(inputs, cfg, full_preds):
    preds, metas = full_preds
    gate = P.gate_table(inputs, preds, cfg, metas=metas)
    assert gate["passed"].all() and len(gate) == 4
    lin = gate[gate.model == "linear_l2_missing_ind"]
    assert (lin.selected_C == lin.round3_selected_C).all()
    P.raise_if_gate_failed(gate)


def test_gate_fails_loudly_for_a_wrong_pipeline(inputs, cfg, full_preds):
    """A linear model WITHOUT missingness indicators (a plausible bug) is 1.9e-3 worse: more than the 5e-4 tolerance."""
    import tfc_linear
    import abl_features as F
    preds, metas = full_preds
    bad = dict(preds)
    for task in ("presence", "binary_class"):
        tr, va = inputs.split(task)
        m = tfc_linear.fit_linear(F.build_frame(tr, "full"), tr.y.to_numpy().astype(int), tr.component.to_numpy(), add_indicators=False)
        bad[(task, "full", "linear_l2_missing_ind", None)] = m.predict_proba(F.build_frame(va, "full"))[:, 1]
    gate = P.gate_table(inputs, bad, cfg, metas=metas)
    assert not gate["passed"].all()
    with pytest.raises(P.GateFailure, match="REPRODUCTION GATE FAILED"):
        P.raise_if_gate_failed(gate)


def test_gate_tolerances_are_looser_outside_the_round3_environment(inputs, cfg, full_preds):
    preds, metas = full_preds
    other = {**P.versions(), "scikit-learn": "9.9.9"}
    gate = P.gate_table(inputs, preds, cfg, vers=other, metas=metas)
    tols = dict(zip(gate.model, gate.tolerance))
    assert tols["rf_logloss_optimal"] == 3e-3 and tols["linear_l2_missing_ind"] == 5e-4 and not gate.matched_environment.any()


def test_lightgbm_reproduces_round3_when_installed(inputs):
    pytest.importorskip("lightgbm")
    import lightgbm
    cfg = P.config_from_plan(inputs.plan, n_jobs=4, models=("lgbm_logloss_optimal",))
    for task in ("presence", "binary_class"):
        tr, va = inputs.split(task)
        import abl_features as F
        p = []
        for s in M.SEEDS:
            f, _ = M.fit_model("lgbm_logloss_optimal", F.build_frame(tr, "full"), tr.y.to_numpy().astype(int), tr.component.to_numpy(), s, 4)
            p.append(M.predict_pos(f, F.build_frame(va, "full")))
        ref = inputs.plan["reproduction_gate"]["reference"][task]["lgbm_logloss_optimal"]["log_loss_mean3"]
        tol = 1e-6 if lightgbm.__version__ == "4.6.0" else inputs.plan["reproduction_gate"]["tolerance_abs"]["lgbm_logloss_optimal"]
        ll = np.mean([score_binary(va.y.to_numpy().astype(int), q)["log_loss"] for q in p])
        assert abs(ll - ref) <= tol
        assert all(np.array_equal(p[0], q) for q in p[1:])                 # LightGBM has no bagging: the three seeds are one model
    det = P.lightgbm_determinism_check(inputs, cfg, progress=lambda *a: None)
    assert det["repeat_bit_identical"]


def test_a_forest_that_does_not_reproduce_is_a_warning_and_the_decision_models_still_gate(inputs, cfg, full_preds, capsys):
    """Plan revision 3: tamper with the forest's probabilities (a stand-in for a library difference); the linear model still passes."""
    preds, metas = full_preds
    bad = dict(preds)
    for task in ("presence", "binary_class"):
        for s in M.SEEDS:
            bad[(task, "full", "rf_logloss_optimal", s)] = np.clip(preds[(task, "full", "rf_logloss_optimal", s)] * 0.8 + 0.1, 1e-6, 1 - 1e-6)
    gate = P.gate_table(inputs, bad, cfg, metas=metas)
    rf, lin = gate[gate.model == "rf_logloss_optimal"], gate[gate.model == "linear_l2_missing_ind"]
    assert (~rf.passed).all() and lin.passed.all()
    assert (rf.status == P.STATUS_NOT).all() and (lin.status == P.STATUS_OK).all()
    warn = P.raise_if_gate_failed(gate)                       # no exception
    assert "WARNING" in warn and "WARNING" in capsys.readouterr().out
    cfg2 = P.Config(**{**cfg.__dict__})
    P.set_gate_status(cfg2, gate)
    assert {k: v for k, v in cfg2.gate_status.items() if k[1] == "rf_logloss_optimal"} == {("presence", "rf_logloss_optimal"): P.STATUS_NOT,
                                                                                          ("binary_class", "rf_logloss_optimal"): P.STATUS_NOT}
    # the same tampering of the linear model is still a stop
    bad2 = dict(preds)
    for task in ("presence", "binary_class"):
        bad2[(task, "full", "linear_l2_missing_ind", None)] = np.clip(preds[(task, "full", "linear_l2_missing_ind", None)] * 0.8 + 0.1, 1e-6, 1 - 1e-6)
    with pytest.raises(P.GateFailure, match="linear_l2_missing_ind"):
        P.raise_if_gate_failed(P.gate_table(inputs, bad2, cfg, metas=metas))
