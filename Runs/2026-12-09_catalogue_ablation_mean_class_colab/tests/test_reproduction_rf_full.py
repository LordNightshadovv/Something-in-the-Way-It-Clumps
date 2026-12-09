"""The ONE real-data fit allowed on the Mac: the full-feature-set random forest (seed 42), which must reproduce round 2's validation RMSE of sample B.

Also: the guard really blocks every other fit on real data; the gate logic on the REAL references (no further fit: the LightGBM column uses the saved round-2
CUDA predictions as a stand-in for a CPU refit, which cannot be made here because LightGBM is not installed); the real validation groups and constant.
"""
import numpy as np
import pandas as pd
import pytest

import abl_features as F
import abl_metrics_mc as R
import abl_models_mc as M
import abl_pipeline_mc as P
import conftest
from conftest import HAVE_REPO

pytestmark = pytest.mark.skipif(not HAVE_REPO, reason="upstream runs not present")


@pytest.fixture(scope="module")
def rf42(inputs):
    conftest.ALLOW_REAL_RF_FULL[0] = True
    n_before = len(conftest.GUARD_LOG)
    try:
        p, meta = P.fit_predict(inputs, "full", "rf_regressor", 42, 4)
    finally:
        conftest.ALLOW_REAL_RF_FULL[0] = False
    return p, meta, conftest.GUARD_LOG[n_before:]


def test_the_allowed_fit_is_exactly_the_full_set_seed_42_random_forest(rf42):
    p, meta, log = rf42
    assert {(k, fs, m, s) for k, fs, m, s in log} == {("fit_predict", "full", "rf_regressor", 42), ("fit_model", "full", "rf_regressor", 42)}
    assert meta["feature_set"] == "full" and meta["model"] == "rf_regressor" and meta["n_train"] == 2199 and meta["n_val"] == 436 and meta["device"] == "cpu"
    assert meta["columns"] == list(F.build_frame(pd.DataFrame({c: [0.0] for c in F.BASE_FEATURES}), "full").columns) and len(p) == 436
    assert p.min() >= 1.0 and p.max() <= 2.0


def test_full_set_random_forest_reproduces_the_round2_validation_rmse(inputs, rf42):
    p, meta, _ = rf42
    y = inputs.frames["validation"]["y"].to_numpy()
    ref = inputs.plan["reproduction_gate"]["reference"]["rf_regressor"]
    rmse, mae = R.rmse(y, p), R.mae(y, p)
    vers = P.versions()
    matched = P.matched_environment("rf_regressor", inputs.plan, vers)
    tol = inputs.plan["reproduction_gate"]["tolerance_abs_matched_environment" if matched else "tolerance_abs"]["rf_regressor"]
    assert abs(rmse - ref["rmse"]) <= tol and abs(mae - ref["mae"]) <= max(tol, 1e-6)
    saved = inputs.ref_preds[P.REF_PRED_COLUMNS["rf_regressor"]].to_numpy()
    print(f"\nRF full seed 42: RMSE {rmse!r} (round 2 {ref['rmse']!r}, |diff| {abs(rmse - ref['rmse']):.3e}); MAE {mae!r} (round 2 {ref['mae']!r}); "
          f"max |pred - saved round-2 pred| {np.max(np.abs(p - saved)):.3e}; matched environment {matched}; "
          f"scikit-learn {vers['scikit-learn']}, numpy {vers['numpy']}, pandas {vers['pandas']}, scipy {vers['scipy']}")
    if matched:
        assert np.max(np.abs(p - saved)) < 1e-9, "the refit differs from the saved round-2 predictions in the matched environment"


def test_the_matched_environment_of_this_machine_is_reported(rf42):
    vers = P.versions()
    # not an assertion about the machine: it documents whether the strict (1e-6) or the general (4e-3) forest tolerance applied in the test above
    inputs_plan = conftest.json.loads((conftest.RUN / "plan.json").read_text())
    print("\nmatched environment (forest):", P.matched_environment("rf_regressor", inputs_plan, vers))


@pytest.mark.parametrize("fs,model,seed", [("full", "lgbm_regressor", 42), ("full", "rf_regressor", 17), ("full", "rf_regressor", 103),
                                          ("drop_group_G3_70um", "rf_regressor", 42), ("det70_only", "rf_regressor", 42), ("only_group_G1_sed_bulk", "rf_regressor", 42)])
def test_the_guard_blocks_every_other_fit_on_real_data(inputs, fs, model, seed):
    assert conftest.ALLOW_REAL_RF_FULL[0] is False
    with pytest.raises(conftest.RealDataFitForbidden):
        P.fit_predict(inputs, fs, model, seed, 2)


def test_the_guard_blocks_a_direct_fit_on_real_rows_and_a_forbidden_fit_after_the_allowed_one(inputs, rf42):
    tr, _ = inputs.split()
    X = F.build_frame(tr, "full")
    with pytest.raises(conftest.RealDataFitForbidden):
        M.fit_model("rf_regressor", X, tr["y"].to_numpy(), tr["component"].to_numpy(), 42, 2)         # the permission is off again after the allowed fit
    with pytest.raises(conftest.RealDataFitForbidden):
        M.fit_model("lgbm_regressor", X, tr["y"].to_numpy(), tr["component"].to_numpy(), 42, 2)
    sub = X.iloc[:500]
    with pytest.raises(conftest.RealDataFitForbidden):
        M.fit_model("rf_regressor", sub, tr["y"].to_numpy()[:500], tr["component"].to_numpy()[:500], 17, 2)


def test_the_guard_lets_synthetic_fits_through(fake_lightgbm, synth_inputs):
    p, meta = P.fit_predict(synth_inputs, "drop_group_G3_70um", "rf_regressor", 17, 2)
    assert len(p) == 120


def test_gate_logic_on_the_real_references_with_the_saved_round2_predictions_as_stand_in(inputs, rf42):
    p, _, _ = rf42
    saved_l = inputs.ref_preds[P.REF_PRED_COLUMNS["lgbm_regressor"]].to_numpy()
    cfg = P.config_from_plan(inputs.plan, 2)
    preds = {("full", "lgbm_regressor", s): saved_l for s in M.SEEDS}
    preds.update({("full", "rf_regressor", s): p for s in M.SEEDS})
    gate = P.gate_table(inputs, preds, cfg)
    row = gate.set_index("model")
    assert row.loc["lgbm_regressor", "abs_diff"] < 1e-12 and row.loc["lgbm_regressor", "tolerance"] == 3e-3
    assert row.loc["lgbm_regressor", "rmse_seed42"] == pytest.approx(0.4186219009061971, abs=1e-15) and row.loc["lgbm_regressor", "round2_rmse"] == 0.4186219009061971
    assert row.loc["rf_regressor", "round2_rmse"] == 0.42089696598713516
    assert gate["passed"].all() and P.raise_if_gate_failed(gate) == ""
    # a CPU LightGBM whose predictions are a constant 0.002 above the CUDA fit's moves the RMSE by far less than the 3e-3 tolerance and passes
    ok = dict(preds)
    ok[("full", "lgbm_regressor", 42)] = np.clip(saved_l + 0.002, 1, 2)
    g_ok = P.gate_table(inputs, ok, cfg).set_index("model")
    assert g_ok.loc["lgbm_regressor", "passed"] and 0 < g_ok.loc["lgbm_regressor", "abs_diff"] < 3e-3
    bad = dict(preds)
    bad[("full", "lgbm_regressor", 42)] = np.full_like(saved_l, 1.45)
    with pytest.raises(P.GateFailure, match="lgbm_regressor"):
        P.raise_if_gate_failed(P.gate_table(inputs, bad, cfg))
    bad2 = dict(preds)
    bad2[("full", "rf_regressor", 42)] = np.clip(p * 0.5 + 0.7, 1, 2)
    with pytest.raises(P.GateFailure, match="rf_regressor"):
        P.raise_if_gate_failed(P.gate_table(inputs, bad2, cfg))


def test_real_validation_groups_and_constant_baseline(inputs):
    rec = P.group_record(inputs)
    assert rec == {"n_train": 2199, "n_validation": 436, "n_blocks": 44, "n_components": 428}
    c = P.constant_baseline(inputs).iloc[0]
    assert c["train_mean"] == 1.4515916325602547 and round(c["rmse"], 6) == 0.451832 and round(c["mae"], 6) == 0.426661 and c["n_validation"] == 436
    g = P.validation_groups(inputs)
    assert len(g["block"]) == len(g["component"]) == 436
    # the round-2 LightGBM beats the constant by 0.0332 RMSE; the plan's tolerance (3e-3) is below that margin
    assert round(c["rmse"] - 0.4186219009061971, 4) == 0.0332


def test_the_real_inputs_have_only_train_and_validation_rows(inputs):
    assert set(inputs.frames) == {"train", "validation"}
    assert set(inputs.frames["train"]["partition"]) == {"train"} and set(inputs.frames["validation"]["partition"]) == {"validation"}
    assert len(inputs.frames["train"]) == 2199 and len(inputs.frames["validation"]) == 436
