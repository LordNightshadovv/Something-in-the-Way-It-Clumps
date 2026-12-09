"""Reproduction gate, determinism check, seed check: logic on synthetic data, reference values of the real plan against the saved round-2 predictions."""
import copy
import hashlib

import numpy as np
import pandas as pd
import pytest

import abl_metrics_mc as R
import abl_models_mc as M
import abl_pipeline_mc as P
from conftest import ROOT, HAVE_REPO

R2 = ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1" / "outputs"


def _full_preds(inputs, cfg, tmp_path, sig):
    preds, metas = {}, {}
    P.run_fits(inputs, cfg, P.FitCache(tmp_path / "c", sig), P.job_list(cfg, fs_names=("full",)), preds, metas=metas, progress=lambda *a: None)
    return preds, metas


@pytest.fixture()
def gate_setup(fake_lightgbm, synth_inputs, sig, tmp_path):
    cfg = P.config_from_plan(synth_inputs.plan, 2)
    preds, metas = _full_preds(synth_inputs, cfg, tmp_path, sig)
    return synth_inputs, cfg, preds


def test_the_gate_passes_when_the_fits_are_those_the_references_were_made_from(gate_setup):
    inputs, cfg, preds = gate_setup
    gate = P.gate_table(inputs, preds, cfg)
    assert list(gate["model"]) == list(M.MODEL_NAMES) and gate["passed"].all() and (gate["status"] == P.STATUS_OK).all()
    assert (gate["abs_diff"] < 1e-9).all() and gate["hard_stop"].all()
    assert P.raise_if_gate_failed(gate) == ""
    for col in ("rmse_seed42", "round2_rmse", "diff", "tolerance", "matched_environment", "rmse_mean3", "mae_seed42", "round2_mae", "max_abs_pred_diff",
                "mean_abs_pred_diff", "pred_correlation"):
        assert col in gate.columns


def test_the_gate_statistic_is_the_seed_42_validation_rmse(gate_setup):
    inputs, cfg, preds = gate_setup
    y = inputs.frames["validation"]["y"].to_numpy()
    gate = P.gate_table(inputs, preds, cfg).set_index("model")
    for m in M.MODEL_NAMES:
        assert gate.loc[m, "rmse_seed42"] == R.rmse(y, preds[("full", m, 42)])
        assert gate.loc[m, "rmse_mean3"] == pytest.approx(np.mean([R.rmse(y, preds[("full", m, s)]) for s in M.SEEDS]))
    # the seed-17 / 103 fits of the forest differ from seed 42, but only seed 42 is gated
    rf = {s: R.rmse(y, preds[("full", "rf_regressor", s)]) for s in M.SEEDS}
    assert len(set(rf.values())) == 3
    bad = dict(preds)
    bad[("full", "rf_regressor", 17)] = np.clip(preds[("full", "rf_regressor", 17)] + 0.3, 1, 2)
    bad[("full", "rf_regressor", 103)] = np.clip(preds[("full", "rf_regressor", 103)] - 0.3, 1, 2)
    assert P.gate_table(inputs, bad, cfg)["passed"].all()


@pytest.mark.parametrize("model", M.MODEL_NAMES)
@pytest.mark.parametrize("factor,expect_pass", [(0.9, True), (1.1, False)])
def test_gate_tolerance_boundaries_are_those_of_the_plan(gate_setup, model, factor, expect_pass):
    inputs, cfg, preds = gate_setup
    row = P.gate_table(inputs, preds, cfg).set_index("model").loc[model]
    tol = row["tolerance"]
    for sign in (+1, -1):
        plan = copy.deepcopy(inputs.plan)
        plan["reproduction_gate"]["reference"][model]["rmse"] = row["rmse_seed42"] + sign * tol * factor
        inp = copy.copy(inputs)
        inp.plan = plan
        g = P.gate_table(inp, preds, cfg).set_index("model")
        assert bool(g.loc[model, "passed"]) is expect_pass
        if not expect_pass:
            with pytest.raises(P.GateFailure, match="REPRODUCTION GATE FAILED") as e:
                P.raise_if_gate_failed(g.reset_index())
            assert model in str(e.value) and "No ablation result is produced" in str(e.value)
        other = [m for m in M.MODEL_NAMES if m != model][0]
        assert bool(g.loc[other, "passed"])                      # the other model is judged on its own


def test_both_models_are_hard_stops_and_a_failure_of_either_stops_the_run(gate_setup):
    inputs, cfg, preds = gate_setup
    assert P.HARD_GATE_MODELS == M.DECISION_MODELS == ("lgbm_regressor", "rf_regressor")
    for model in M.MODEL_NAMES:
        bad = dict(preds)
        bad[("full", model, 42)] = np.full_like(preds[("full", model, 42)], 1.9)          # a grossly wrong model
        gate = P.gate_table(inputs, bad, cfg)
        assert list(gate.loc[~gate.passed, "model"]) == [model] and (gate.loc[~gate.passed, "status"] == P.STATUS_FAIL).all()
        with pytest.raises(P.GateFailure, match=model):
            P.raise_if_gate_failed(gate)


def test_tolerances_depend_on_the_library_environment_only_for_the_forest(gate_setup):
    inputs, cfg, preds = gate_setup
    g = inputs.plan["reproduction_gate"]
    matched = {"scikit-learn": "1.3.0", "numpy": "1.26.3", "pandas": "2.1.4", "scipy": "1.11.4", "lightgbm": "4.6.0"}
    t1 = P.gate_table(inputs, preds, cfg, vers=matched).set_index("model")
    assert t1.loc["rf_regressor", "tolerance"] == 1e-6 and t1.loc["lgbm_regressor", "tolerance"] == 3e-3 and t1["matched_environment"].all()
    other = {**matched, "scikit-learn": "9.9.9", "lightgbm": "4.5.0"}
    t2 = P.gate_table(inputs, preds, cfg, vers=other).set_index("model")
    assert t2.loc["rf_regressor", "tolerance"] == 4e-3 and t2.loc["lgbm_regressor", "tolerance"] == 3e-3 and not t2["matched_environment"].any()
    assert g["tolerance_abs"] == {"lgbm_regressor": 3e-3, "rf_regressor": 4e-3}
    assert g["tolerance_abs_matched_environment"] == {"lgbm_regressor": 3e-3, "rf_regressor": 1e-6}
    t3 = P.gate_table(inputs, preds, cfg, vers={**matched, "numpy": "2.0.0"}).set_index("model")
    assert t3.loc["rf_regressor", "tolerance"] == 4e-3 and t3.loc["lgbm_regressor", "matched_environment"]      # LightGBM keyed on its own version only


def test_a_missing_lightgbm_leaves_only_the_forest_in_the_gate(fake_lightgbm, synth_inputs, sig, tmp_path):
    cfg = P.config_from_plan(synth_inputs.plan, 2, models=("rf_regressor",))
    preds, _ = _full_preds(synth_inputs, cfg, tmp_path, sig)
    gate = P.gate_table(synth_inputs, preds, cfg)
    assert list(gate["model"]) == ["rf_regressor"] and gate["passed"].all()
    assert cfg.missing_models(synth_inputs.plan) == ["lgbm_regressor"]


# --- determinism check -------------------------------------------------------------------------------------------------------------
def test_determinism_check_passes_and_records_the_thread_comparison(fake_lightgbm, synth_inputs):
    cfg = P.config_from_plan(synth_inputs.plan, 3)
    det = P.lightgbm_determinism_check(synth_inputs, cfg, progress=lambda *a: None)
    assert det["repeat_bit_identical"] is True and det["n_jobs"] == 3 and det["repeat_max_abs_diff"] == 0.0
    assert det["vs_4_threads_bit_identical"] is True and det["parameters"]["device_type"] == "cpu" and det["parameters"]["deterministic"] is True
    det4 = P.lightgbm_determinism_check(synth_inputs, P.config_from_plan(synth_inputs.plan, 4), progress=lambda *a: None)
    assert "vs_4_threads_bit_identical" not in det4                 # n_jobs is already 4: nothing to compare


def test_determinism_check_fails_loudly_when_two_identical_fits_differ(fake_lightgbm, synth_inputs, monkeypatch):
    cfg = P.config_from_plan(synth_inputs.plan, 3)
    calls = {"n": 0}
    orig = P.fit_predict

    def flaky(inp, fs, model, seed, n_jobs):
        p, m = orig(inp, fs, model, seed, n_jobs)
        calls["n"] += 1
        return (p + 1e-9 * (calls["n"] % 2), m)

    monkeypatch.setattr(P, "fit_predict", flaky)
    with pytest.raises(P.GateFailure, match="DETERMINISM CHECK FAILED"):
        P.lightgbm_determinism_check(synth_inputs, cfg, progress=lambda *a: None)


# --- seed check ----------------------------------------------------------------------------------------------------------------------
def test_seed_check_passes_for_a_seed_invariant_lightgbm_and_only_records_the_forest(fake_lightgbm, synth_inputs, sig, tmp_path):
    cfg = P.Config(feature_sets=("full", "drop_group_G3_70um"), n_boot=10, repeats=2, n_jobs=2)
    preds = P.run_fits(synth_inputs, cfg, P.FitCache(tmp_path / "c", sig), progress=lambda *a: None)
    per, agg = P.point_tables(synth_inputs, preds, cfg)
    chk = P.seed_statistics_check(preds, agg, cfg).set_index("model")
    assert chk.loc["lgbm_regressor", "coincide"] and chk.loc["lgbm_regressor", "max_abs_stat_diff_seed42_vs_mean3"] == 0.0
    assert chk.loc["lgbm_regressor", "n_statistic_comparisons"] == 3 * 2 and chk.loc["lgbm_regressor", "n_seeds"] == 3
    assert not chk.loc["rf_regressor", "coincide"] and not chk.loc["rf_regressor", "expected_to_coincide"]
    P.assert_seed_statistics(chk.reset_index())                    # the forest's seed spread is by design and does not stop the run


def test_a_seed_dependent_lightgbm_is_caught_by_the_seed_check(fake_lightgbm, synth_inputs, sig, tmp_path, monkeypatch):
    monkeypatch.setattr(fake_lightgbm.StandInRegressor, "seed_dependent", True)
    cfg = P.Config(feature_sets=("full",), models=("lgbm_regressor",), n_boot=10, repeats=2, n_jobs=2)
    preds = P.run_fits(synth_inputs, cfg, P.FitCache(tmp_path / "c", sig), progress=lambda *a: None)
    per, agg = P.point_tables(synth_inputs, preds, cfg)
    chk = P.seed_statistics_check(preds, agg, cfg)
    assert list(chk["model"]) == ["lgbm_regressor"] and not chk["coincide"].iloc[0] and chk["max_abs_pred_diff_across_seeds"].iloc[0] > 0
    with pytest.raises(P.GateFailure, match="SEED CHECK FAILED") as e:
        P.assert_seed_statistics(chk)
    assert "lgbm_regressor" in str(e.value)


# --- the real plan's reference values -----------------------------------------------------------------------------------------------
@pytest.mark.skipif(not HAVE_REPO, reason="upstream results not present")
def test_plan_reference_values_equal_the_saved_round_2_predictions(plan_template):
    ref = plan_template["reproduction_gate"]["reference"]
    for model, f in (("lgbm_regressor", "lightgbm"), ("rf_regressor", "random_forest")):
        path = R2 / "cat_preds" / f"shared_B__mean_class__{f}.csv"
        d = pd.read_csv(path, dtype={"clump_id": str}, float_precision="round_trip")
        e = d["predicted"].to_numpy() - d["y"].to_numpy()
        assert ref[model]["rmse"] == float(np.sqrt(np.mean(e ** 2))) and ref[model]["mae"] == float(np.mean(np.abs(e))) and ref[model]["n"] == len(d) == 436
        assert ref[model]["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert ref[model]["source_file"].endswith(f"cat_preds/shared_B__mean_class__{f}.csv")
        assert ref[model]["n_clipped_in_round2"] == 0
    assert [round(ref["lgbm_regressor"]["rmse"], 6), round(ref["rf_regressor"]["rmse"], 6)] == [0.418622, 0.420897]
    metrics = pd.read_csv(R2 / "results_metrics.csv")
    m = metrics[(metrics["sample"] == "B") & (metrics.task == "mean_class") & (metrics.group == "headline_shared_train") & (metrics.metric == "rmse")].set_index("method")
    assert m.loc["cat_lgbm", "value"] == pytest.approx(ref["lgbm_regressor"]["rmse"], abs=6e-7) and m.loc["cat_rf", "value"] == pytest.approx(ref["rf_regressor"]["rmse"], abs=6e-7)
    assert m.loc["constant", "value"] == pytest.approx(0.451832, abs=6e-7)


def test_the_tolerance_justification_numbers_in_plan_md_are_still_what_the_files_say():
    """CPU-vs-CUDA evidence quoted in PLAN.md section 6 (binary-class analogue on the same 436 validation clumps), recomputed from the saved predictions."""
    if not HAVE_REPO:
        pytest.skip("upstream results not present")
    a = pd.read_csv(R2 / "cat_preds" / "shared_B__binary_class__lightgbm.csv", dtype={"clump_id": str})
    b = pd.read_csv(ROOT / "Runs/2026-11-28_tabular_fair_comparison_v1/outputs/preds_v3_2/B__binary_class__full__p1-none__lgbm_frozen__native__s42.csv", dtype={"clump_id": str})
    assert (a.clump_id.values == b.clump_id.values).all()
    y, pa, pb = a.y.to_numpy(), a.probability_class_1.to_numpy(), b.probability_class_1.to_numpy()
    rm = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
    assert rm(pb) - rm(pa) == pytest.approx(1.35e-3, abs=5e-6)
    assert np.max(np.abs(pa - pb)) == pytest.approx(0.0625, abs=1e-4) and np.corrcoef(pa, pb)[0, 1] == pytest.approx(0.9949, abs=1e-4)
    md = (ROOT / "Runs/2026-12-09_catalogue_ablation_mean_class_colab/PLAN.md").read_text()
    for needle in ("1.35e-3", "0.0625", "0.9949", "2.8e-3", "3e-3", "2.2 times"):
        assert needle in md
