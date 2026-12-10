"""The pre-registered verdict, on synthetic difference tables."""
import json

import pandas as pd
import pytest

import abl_features as F
import abl_pipeline as P
from conftest import RUN

PLAN = json.loads((RUN / "plan.json").read_text())
LG, LI = "lgbm_logloss_optimal", "linear_l2_missing_ind"


def table(spec, extra_rows=()):
    """spec: {(group, model): (block_lo, block_hi, comp_lo, comp_hi)}."""
    rows = []
    for (g, model), (bl, bh, cl, ch) in spec.items():
        for scheme, lo, hi in (("block", bl, bh), ("component", cl, ch)):
            rows.append({"task": "presence", "model": model, "feature_set": f"drop_group_{g}", "metric": "log_loss", "aggregation": "mean3",
                         "scheme": scheme, "delta": (lo + hi) / 2, "lo": lo, "hi": hi, "kind": "leave_one_group_out",
                         "n_finite": 2000, "n_boot": 2000})
    rows += list(extra_rows)
    return pd.DataFrame(rows)


def verdicts(spec, models=(LG, LI), extra=()):
    v = P.decide(table(spec, extra), PLAN, models)
    return dict(zip(v.group, v.verdict))


G = list(F.GROUP_NAMES)


def test_important_only_if_both_models_block_intervals_exclude_zero_from_above():
    spec = {}
    for g in G:
        for m in (LG, LI):
            spec[(g, m)] = (0.002, 0.02, 0.0, 0.03)
    assert set(verdicts(spec).values()) == {"important"}


def test_one_model_containing_zero_is_not_important():
    spec = {(g, m): (0.002, 0.02, 0.002, 0.02) for g in G for m in (LG, LI)}
    spec[(G[0], LI)] = (-0.001, 0.02, 0.002, 0.02)
    spec[(G[1], LG)] = (-0.001, 0.02, 0.002, 0.02)
    v = verdicts(spec)
    assert v[G[0]] == v[G[1]] == "not_important" and v[G[2]] == v[G[3]] == "important"


def test_both_below_zero_is_removal_improves_and_opposite_signs_are_not_important():
    spec = {(g, m): (-0.02, -0.002, -0.02, -0.002) for g in G for m in (LG, LI)}
    spec[(G[2], LG)] = (0.002, 0.02, 0.002, 0.02)                         # signs differ between the models
    spec[(G[3], LI)] = (-0.02, 0.005, -0.02, 0.005)
    v = verdicts(spec)
    assert v[G[0]] == v[G[1]] == "removal_improves" and v[G[2]] == "not_important" and v[G[3]] == "not_important"


def test_component_scheme_is_secondary_and_does_not_change_the_verdict():
    spec = {(g, m): (0.002, 0.02, -0.05, 0.05) for g in G for m in (LG, LI)}          # component interval contains 0
    assert set(verdicts(spec).values()) == {"important"}
    spec = {(g, m): (-0.002, 0.02, 0.001, 0.05) for g in G for m in (LG, LI)}         # component excludes 0, block does not
    assert set(verdicts(spec).values()) == {"not_important"}


def test_lower_bound_of_exactly_zero_is_not_important():
    spec = {(g, m): (0.0, 0.02, 0.0, 0.02) for g in G for m in (LG, LI)}
    assert set(verdicts(spec).values()) == {"not_important"}


def test_a_missing_decision_model_gives_not_evaluated():
    spec = {(g, LI): (0.002, 0.02, 0.002, 0.02) for g in G}
    assert set(verdicts(spec, models=(LI,)).values()) == {"not_evaluated"}


def test_only_presence_mean3_log_loss_rows_enter_the_verdict():
    spec = {(g, m): (-0.002, 0.02, -0.002, 0.02) for g in G for m in (LG, LI)}
    distractors = []
    for g in G:
        for m in (LG, LI):
            for kw in ({"task": "binary_class"}, {"metric": "roc_auc"}, {"aggregation": "seed42"}):
                row = {"task": "presence", "model": m, "feature_set": f"drop_group_{g}", "metric": "log_loss", "aggregation": "mean3",
                       "scheme": "block", "delta": 0.01, "lo": 0.005, "hi": 0.02, "kind": "leave_one_group_out", **kw}
                distractors.append(row)
    v = verdicts(spec, extra=distractors)
    assert set(v.values()) == {"not_important"}


def test_decision_table_lists_the_four_groups_with_their_features():
    spec = {(g, m): (0.002, 0.02, 0.002, 0.02) for g in G for m in (LG, LI)}
    v = P.decide(table(spec), PLAN, (LG, LI))
    assert list(v.group) == G and v.loc[v.group == "G3_70um", "features"].iloc[0] == "f70_1kpc, color_70_250"
    assert {"lgbm_delta", "lgbm_block_lo", "linear_component_hi", "reason"} <= set(v.columns)
