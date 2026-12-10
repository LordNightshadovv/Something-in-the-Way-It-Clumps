"""The pre-registered verdict, on synthetic difference tables."""
import json

import pandas as pd
import pytest

import abl_features as F
import abl_pipeline_mc as P
from conftest import RUN

PLAN = json.loads((RUN / "plan.json").read_text())
LG, RF = "lgbm_regressor", "rf_regressor"


def table(spec, extra_rows=()):
    """spec: {(group, model): (block_lo, block_hi, comp_lo, comp_hi)}."""
    rows = []
    for (g, model), (bl, bh, cl, ch) in spec.items():
        for scheme, lo, hi in (("block", bl, bh), ("component", cl, ch)):
            rows.append({"model": model, "feature_set": f"drop_group_{g}", "metric": "rmse", "aggregation": "mean3",
                         "scheme": scheme, "delta": (lo + hi) / 2, "lo": lo, "hi": hi, "kind": "leave_one_group_out",
                         "n_finite": 2000, "n_boot": 2000})
    rows += list(extra_rows)
    return pd.DataFrame(rows)


def verdicts(spec, models=(LG, RF), extra=()):
    v = P.decide(table(spec, extra), PLAN, models)
    return dict(zip(v.group, v.verdict))


G = list(F.GROUP_NAMES)


def test_important_only_if_both_models_block_intervals_exclude_zero_from_above():
    spec = {(g, m): (0.002, 0.02, 0.0, 0.03) for g in G for m in (LG, RF)}
    assert set(verdicts(spec).values()) == {"important"}


def test_one_model_containing_zero_is_not_important():
    spec = {(g, m): (0.002, 0.02, 0.002, 0.02) for g in G for m in (LG, RF)}
    spec[(G[0], RF)] = (-0.001, 0.02, 0.002, 0.02)
    spec[(G[1], LG)] = (-0.001, 0.02, 0.002, 0.02)
    v = verdicts(spec)
    assert v[G[0]] == v[G[1]] == "not_important" and v[G[2]] == v[G[3]] == "important"


def test_both_below_zero_is_removal_improves_and_opposite_signs_are_not_important():
    spec = {(g, m): (-0.02, -0.002, -0.02, -0.002) for g in G for m in (LG, RF)}
    spec[(G[2], LG)] = (0.002, 0.02, 0.002, 0.02)                         # signs differ between the models
    spec[(G[3], RF)] = (-0.02, 0.005, -0.02, 0.005)
    v = verdicts(spec)
    assert v[G[0]] == v[G[1]] == "removal_improves" and v[G[2]] == "not_important" and v[G[3]] == "not_important"


def test_component_scheme_is_secondary_and_does_not_change_the_verdict():
    spec = {(g, m): (0.002, 0.02, -0.05, 0.05) for g in G for m in (LG, RF)}          # component interval contains 0
    assert set(verdicts(spec).values()) == {"important"}
    spec = {(g, m): (-0.002, 0.02, 0.001, 0.05) for g in G for m in (LG, RF)}         # component excludes 0, block does not
    assert set(verdicts(spec).values()) == {"not_important"}


def test_lower_bound_of_exactly_zero_is_not_important_and_so_is_an_upper_bound_of_exactly_zero():
    assert set(verdicts({(g, m): (0.0, 0.02, 0.0, 0.02) for g in G for m in (LG, RF)}).values()) == {"not_important"}
    assert set(verdicts({(g, m): (-0.02, 0.0, -0.02, 0.0) for g in G for m in (LG, RF)}).values()) == {"not_important"}


def test_a_missing_decision_model_gives_not_evaluated():
    spec = {(g, RF): (0.002, 0.02, 0.002, 0.02) for g in G}
    assert set(verdicts(spec, models=(RF,)).values()) == {"not_evaluated"}
    spec = {(g, LG): (0.002, 0.02, 0.002, 0.02) for g in G}
    assert set(verdicts(spec, models=(LG,)).values()) == {"not_evaluated"}
    v = P.decide(table(spec), PLAN, (LG,))
    assert all("not run" in r for r in v["reason"])


def test_only_mean3_rmse_rows_enter_the_verdict():
    spec = {(g, m): (-0.002, 0.02, -0.002, 0.02) for g in G for m in (LG, RF)}
    distractors = []
    for g in G:
        for m in (LG, RF):
            for kw in ({"metric": "mae"}, {"metric": "r2_vs_constant"}, {"aggregation": "seed42"}):
                row = {"model": m, "feature_set": f"drop_group_{g}", "metric": "rmse", "aggregation": "mean3", "scheme": "block", "delta": 0.01,
                       "lo": 0.005, "hi": 0.02, "kind": "leave_one_group_out", **kw}
                distractors.append(row)
    assert set(verdicts(spec, extra=distractors).values()) == {"not_important"}


def test_leave_one_feature_and_group_only_rows_never_enter_the_verdict():
    spec = {(g, m): (-0.002, 0.02, -0.002, 0.02) for g in G for m in (LG, RF)}
    extra = []
    for fs in ("drop_feat_mass", "only_group_G1_sed_bulk", "det70_only", "full_minus_G3_plus_det70"):
        for m in (LG, RF):
            for scheme in ("block", "component"):
                extra.append({"model": m, "feature_set": fs, "metric": "rmse", "aggregation": "mean3", "scheme": scheme, "delta": 0.05, "lo": 0.04,
                              "hi": 0.06, "kind": "x"})
    assert set(verdicts(spec, extra=extra).values()) == {"not_important"}


def test_decision_table_lists_the_four_groups_with_their_features_and_columns():
    spec = {(g, m): (0.002, 0.02, 0.002, 0.02) for g in G for m in (LG, RF)}
    v = P.decide(table(spec), PLAN, (LG, RF))
    assert list(v.group) == G and v.loc[v.group == "G3_70um", "features"].iloc[0] == "f70_1kpc, color_70_250"
    assert {"lgbm_delta", "lgbm_block_lo", "rf_component_hi", "reason", "verdict", "feature_set"} <= set(v.columns)


def test_decision_rule_in_the_plan_is_the_one_the_user_specified():
    r = PLAN["decision_rule"]
    assert r["task"] == "mean_class" and r["partition"] == "validation" and r["metric"] == "rmse" and r["statistic"].startswith("mean3")
    assert r["models"] == [LG, RF] and r["candidates"] == [f"drop_group_{g}" for g in G]
    assert r["primary_scheme"] == "block" and r["block_deg"] == 0.5 and r["level"] == 0.95
    assert r["secondary_scheme"].startswith("component") and "not in the verdict" in r["secondary_scheme"]
    for needle in ("leave-one-feature-out", "group-only sets", "70 micron controls", "permutation importance"):
        assert needle in r["descriptive_only"]
    md = (RUN / "PLAN.md").read_text()
    for needle in ("BOTH", "sky-block", "component-cluster", "Descriptive only", "wide intervals are expected", "not detected"):
        assert needle in md


def test_a_decision_table_row_missing_for_one_scheme_is_an_error_not_a_silent_verdict():
    spec = {(g, m): (0.002, 0.02, 0.002, 0.02) for g in G for m in (LG, RF)}
    t = table(spec)
    t = t[~((t.scheme == "component") & (t.model == LG) & (t.feature_set == f"drop_group_{G[0]}"))]
    with pytest.raises(ValueError, match="expected one block and one component row"):
        P.decide(t, PLAN, (LG, RF))
