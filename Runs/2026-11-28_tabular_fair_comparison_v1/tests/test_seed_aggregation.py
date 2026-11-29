"""Matched seed aggregation: seed 42 and the 3-seed mean reported for every comparator; unmatched seeds are errors."""
import json

import numpy as np
import pandas as pd
import pytest

import tfc_common as C
import tfc_compare as P
import tfc_week9 as W
from tfc_metrics import METRICS, EXTRA_METRICS


def per_seed_frame():
    rows = []
    for comp, vals in {"rf_frozen": (0.60, 0.50, 0.40), "lgbm_logloss_optimal": (0.49, 0.49, 0.49)}.items():
        for seed, v in zip(C.SEEDS, vals):
            rows.append(dict(sample="B", task="presence", comparator=comp, family="x", setting="s", feature_set="full",
                             p1_mode="none", preprocessing="native", seed=seed, repeat=0, seed_invariant=False,
                             n_train=100, n_val=50, device="cpu", **{m: v for m in list(METRICS) + list(EXTRA_METRICS)}))
    rows.append(dict(sample="B", task="presence", comparator="constant", family="c", setting="-", feature_set="full",
                     p1_mode="none", preprocessing="native", seed=None, repeat=0, seed_invariant=True,
                     n_train=100, n_val=50, device="cpu", **{m: 0.55 for m in list(METRICS) + list(EXTRA_METRICS)}))
    return pd.DataFrame(rows)


def test_seed42_and_mean3_for_every_comparator():
    agg = P.aggregate_matched_seeds(per_seed_frame())
    got = agg.set_index(["comparator", "aggregation"])
    assert got.loc[("rf_frozen", "seed42"), "log_loss"] == pytest.approx(0.60)
    assert got.loc[("rf_frozen", "mean3"), "log_loss"] == pytest.approx(0.50)
    assert got.loc[("rf_frozen", "mean3"), "sd_log_loss"] == pytest.approx(0.1)
    assert got.loc[("lgbm_logloss_optimal", "seed42"), "log_loss"] == got.loc[("lgbm_logloss_optimal", "mean3"), "log_loss"]
    per_comp = {c: frozenset(g.aggregation) for c, g in agg.groupby("comparator")}
    assert set(per_comp.values()) == {frozenset(P.AGGREGATIONS)} and len(per_comp) == 3        # both, for every comparator
    c = got.loc[("constant", "seed42")]
    assert c["seed_invariant"] and c["n_seeds"] == 1 and got.loc[("constant", "mean3"), "log_loss"] == c["log_loss"]


def test_a_missing_seed_is_an_error_not_a_smaller_mean():
    df = per_seed_frame()
    df = df[~((df.comparator == "rf_frozen") & (df.seed == 103))]
    with pytest.raises(ValueError, match="unmatched seeds"):
        P.aggregate_matched_seeds(df)
    with pytest.raises(ValueError):
        P.assert_matched_seeds(df)


def test_repeats_of_one_seed_are_averaged_first():
    df = per_seed_frame()
    extra = df[(df.comparator == "rf_frozen") & (df.seed == 42)].copy()
    extra["repeat"] = 1
    extra[list(METRICS)] = 0.80
    agg = P.aggregate_matched_seeds(pd.concat([df, extra], ignore_index=True)).set_index(["comparator", "aggregation"])
    assert agg.loc[("rf_frozen", "seed42"), "log_loss"] == pytest.approx(0.70)       # mean of 0.60 and 0.80
    assert agg.loc[("rf_frozen", "mean3"), "log_loss"] == pytest.approx((0.70 + 0.50 + 0.40) / 3)
    assert agg.loc[("rf_frozen", "seed42"), "n_repeats"] == 2


def test_selection_by_mean_over_matched_seeds_and_tie_break():
    rows = []
    for setting, ll in {"a": (0.50, 0.50, 0.50), "b": (0.40, 0.60, 0.51), "c": (0.50, 0.50, 0.50)}.items():
        for seed, v in zip(C.SEEDS, ll):
            rows.append(dict(task="presence", family="rf", setting=setting, seed=seed, log_loss=v, macro_f1=1 - v))
    df = pd.DataFrame(rows)
    best = W.select_best(df, "rf", "log_loss", lower_is_better=True)
    assert best["setting"] == "a" and best["log_loss_mean3"] == pytest.approx(0.5)      # b's mean 0.5033 loses; a vs c: name
    assert W.select_best(df, "rf", "macro_f1", lower_is_better=False)["setting"] == "a"


def test_round_trip_through_sidecar_files(tmp_path):
    rng = np.random.RandomState(0)
    y = (rng.uniform(size=200) < 0.3).astype(int)
    for comp in ("rf_frozen",):
        for seed in C.SEEDS:
            p = np.clip(0.3 + rng.normal(0, 0.1, 200) + 0.2 * y, 0.01, 0.99)
            meta = dict(sample="B", task="presence", comparator=comp, family="random_forest", setting="original",
                        feature_set="full", p1_mode="none", preprocessing="native", seed=seed, repeat=0,
                        seed_invariant=False, n_train=1000, n_val=200, device="cpu", label_version="v3.2")
            stem = P.pred_stem(meta)
            pd.DataFrame({"clump_id": np.arange(200).astype(str), "y": y, "probability_class_1": p,
                          "predicted": (p > 0.5).astype(int)}).to_csv(tmp_path / f"{stem}.csv", index=False, float_format="%.17g")
            (tmp_path / f"{stem}.json").write_text(json.dumps(meta))
    per = P.collect_per_seed(tmp_path)
    assert len(per) == 3 and per.n_val.eq(200).all()
    agg = P.aggregate_matched_seeds(per)
    assert set(agg.aggregation) == {"seed42", "mean3"} and len(agg) == 2
    assert 0 < agg.log_loss.min() < 1
