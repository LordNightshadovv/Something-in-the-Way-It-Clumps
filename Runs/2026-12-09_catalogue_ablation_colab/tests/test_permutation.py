"""Grouped permutation importance: rows are permuted jointly within a group, other columns untouched, fixed seeds."""
import numpy as np
import pytest

import abl_features as F
import abl_models as M
import abl_pipeline as P
from tfc_features import BASE_FEATURES


@pytest.fixture(scope="module")
def setup(inputs, tmp_path_factory):
    cfg = P.Config(tasks=("binary_class",), feature_sets=("full",), models=("linear_l2_missing_ind",), n_boot=10, repeats=3, base_seed=20261209, n_jobs=2)
    cache = P.FitCache(tmp_path_factory.mktemp("c"), {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()})
    preds = P.run_fits(inputs, cfg, cache, progress=lambda *a: None)
    return cfg, preds


def test_permutation_is_joint_within_a_group_and_leaves_other_columns_alone(inputs, setup, monkeypatch):
    cfg, preds = setup
    va = inputs.frames[("binary_class", "validation")]
    Xva = F.build_frame(va, "full")
    seen = []
    orig = M.predict_pos

    def spy(model, X):
        seen.append(X.copy())
        return orig(model, X)

    monkeypatch.setattr(M, "predict_pos", spy)
    P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    # call 0 is the baseline; then 18 units x 3 repeats in the order of F.permutation_units()
    units = F.permutation_units()
    assert len(seen) == 1 + len(units) * cfg.repeats
    base = Xva.to_numpy()
    assert np.array_equal(seen[0].to_numpy(), base, equal_nan=True)
    for ui, (unit, kind, cols) in enumerate(units):
        for r in range(cfg.repeats):
            Xp = seen[1 + ui * cfg.repeats + r]
            others = [c for c in BASE_FEATURES if c not in cols]
            assert np.array_equal(Xp[others].to_numpy(), Xva[others].to_numpy(), equal_nan=True), unit
            # the permuted columns, as ROWS, are the original rows in another order: one permutation for all columns of the unit
            orig_rows = {tuple(np.nan_to_num(row, nan=-1.234e99)) for row in Xva[list(cols)].to_numpy()}
            new_rows = [tuple(np.nan_to_num(row, nan=-1.234e99)) for row in Xp[list(cols)].to_numpy()]
            assert set(new_rows) <= orig_rows, unit
            assert sorted(new_rows) == sorted(tuple(np.nan_to_num(row, nan=-1.234e99)) for row in Xva[list(cols)].to_numpy())
            assert not np.array_equal(Xp[list(cols)].to_numpy(), Xva[list(cols)].to_numpy(), equal_nan=True)


def test_fixed_seed_gives_identical_results_and_other_seed_differs(inputs, setup):
    cfg, preds = setup
    a = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    b = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    assert a.equals(b)
    cfg2 = P.Config(**{**cfg.__dict__, "base_seed": 7})
    c = P.permutation_importance(inputs, cfg2, preds, progress=lambda *a: None)
    assert not np.allclose(a.increase_mean, c.increase_mean)
    assert list(a.unit) == list(F.GROUP_NAMES) + list(BASE_FEATURES) and (a.repeats == 3).all()
    assert (a.refit_vs_cached_max_abs_prob_diff == 0.0).all()               # the refit equals the cached fit


def test_increase_is_the_log_loss_difference_to_the_unpermuted_model(inputs, setup):
    cfg, preds = setup
    a = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    va = inputs.frames[("binary_class", "validation")]
    from tfc_metrics import log_loss
    base = log_loss(va.y.to_numpy(), preds[("binary_class", "full", "linear_l2_missing_ind", None)])
    assert np.allclose(a.baseline_log_loss, base)
    assert (a[a.unit == "G1_sed_bulk"].increase_mean > 0).all()             # permuting the SED bulk rows hurts a model that uses them
