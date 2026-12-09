"""Grouped permutation importance: rows are permuted jointly within a group, other columns untouched, fixed seeds, increase in RMSE."""
import numpy as np
import pytest

import abl_features as F
import abl_metrics_mc as R
import abl_models_mc as M
import abl_pipeline_mc as P
from tfc_features import BASE_FEATURES


@pytest.fixture()
def setup(fake_lightgbm, synth_inputs, sig, tmp_path):
    cfg = P.Config(feature_sets=("full",), models=M.MODEL_NAMES, n_boot=10, repeats=3, base_seed=20261209, n_jobs=2)
    preds = P.run_fits(synth_inputs, cfg, P.FitCache(tmp_path / "c", sig), progress=lambda *a: None)
    return synth_inputs, cfg, preds


def test_permutation_is_joint_within_a_group_and_leaves_other_columns_alone(setup, monkeypatch):
    inputs, cfg, preds = setup
    va = inputs.frames["validation"]
    Xva = F.build_frame(va, "full")
    seen = []
    orig = M.predict

    def spy(model, X):
        seen.append(X.copy())
        return orig(model, X)

    monkeypatch.setattr(M, "predict", spy)
    cfg1 = P.Config(**{**cfg.__dict__, "models": ("rf_regressor",)})
    P.permutation_importance(inputs, cfg1, preds, progress=lambda *a: None)
    units = F.permutation_units()
    assert len(seen) == 1 + len(units) * cfg.repeats                 # baseline, then 18 units x 3 repeats in the order of F.permutation_units()
    assert np.array_equal(seen[0].to_numpy(), Xva.to_numpy(), equal_nan=True)
    for ui, (unit, kind, cols) in enumerate(units):
        for r in range(cfg.repeats):
            Xp = seen[1 + ui * cfg.repeats + r]
            others = [c for c in BASE_FEATURES if c not in cols]
            assert np.array_equal(Xp[others].to_numpy(), Xva[others].to_numpy(), equal_nan=True), unit
            enc = lambda a: sorted(tuple(np.nan_to_num(row, nan=-1.234e99)) for row in a)
            assert enc(Xp[list(cols)].to_numpy()) == enc(Xva[list(cols)].to_numpy()), unit       # the same rows of the unit in another order
            # one row permutation for ALL columns of the unit: the columns move together
            new_rows = [tuple(np.nan_to_num(row, nan=-1.234e99)) for row in Xp[list(cols)].to_numpy()]
            old_rows = {tuple(np.nan_to_num(row, nan=-1.234e99)) for row in Xva[list(cols)].to_numpy()}
            assert set(new_rows) <= old_rows, unit
            assert not np.array_equal(Xp[list(cols)].to_numpy(), Xva[list(cols)].to_numpy(), equal_nan=True)


def test_fixed_seed_gives_identical_results_and_other_seed_differs(setup):
    inputs, cfg, preds = setup
    a = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    b = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    num = [c for c in a.columns if a[c].dtype.kind == "f" and c != "refit_vs_cached_max_abs_pred_diff"]
    assert np.allclose(a[num].to_numpy(), b[num].to_numpy(), rtol=0, atol=1e-12) and list(a.unit) == list(b.unit)            # (the refit-vs-cache column carries the forest's last-bit thread noise)
    c = P.permutation_importance(inputs, P.Config(**{**cfg.__dict__, "base_seed": 7}), preds, progress=lambda *a: None)
    assert not np.allclose(a.increase_mean, c.increase_mean)
    for m in M.MODEL_NAMES:
        assert list(a[a.model == m].unit) == list(F.GROUP_NAMES) + list(BASE_FEATURES)
    assert (a.repeats == 3).all() and set(a.unit_kind) == {"group", "feature"}
    assert (a.refit_vs_cached_max_abs_pred_diff < 1e-12).all()              # the refit equals the cached fit (up to the forest's last-bit thread noise)


def test_increase_is_the_rmse_difference_to_the_unpermuted_model(setup):
    inputs, cfg, preds = setup
    a = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    y = inputs.frames["validation"]["y"].to_numpy()
    for m in M.MODEL_NAMES:
        base = R.rmse(y, preds[("full", m, 42)])
        assert np.allclose(a[a.model == m].baseline_rmse, base)
    rf = a[(a.model == "rf_regressor")]
    assert rf[rf.unit == "G1_sed_bulk"].increase_mean.iloc[0] > 0           # permuting the SED bulk rows hurts a model that uses them (synthetic signal in surf_dens)
    assert (rf.increase_max >= rf.increase_mean).all() and (rf.increase_min <= rf.increase_mean).all()


def test_permutation_uses_the_planned_seed_and_the_main_seed_models(setup):
    inputs, cfg, preds = setup
    assert inputs.plan["permutation_importance"]["repeats"] == 20 and inputs.plan["permutation_importance"]["models"] == list(M.MODEL_NAMES)
    assert "seed 42" in inputs.plan["permutation_importance"]["fit"] and inputs.plan["permutation_importance"]["descriptive_only"] is True
