"""Metric definitions against scikit-learn, the image comparators on identical clumps, and the external-comparator hook."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score)

import tfc_cohort as K
import tfc_common as C
import tfc_compare as P
import tfc_metrics as T
import tfc_week9 as W


def test_metrics_equal_scikit_learn():
    rng = np.random.RandomState(0)
    y = (rng.uniform(size=500) < 0.25).astype(int)
    p = np.clip(0.2 + 0.3 * y + rng.normal(0, 0.15, 500), 0.01, 0.99)
    s = T.score_binary(y, p)
    assert s["log_loss"] == pytest.approx(log_loss(y, p), abs=1e-12)
    assert s["log_loss_sklearn_eps"] == pytest.approx(log_loss(y, p), abs=1e-12)        # no saturated probability: definitions coincide
    assert s["brier"] == pytest.approx(brier_score_loss(y, p), abs=1e-12)
    assert s["average_precision"] == pytest.approx(average_precision_score(y, p))
    assert s["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert s["accuracy"] == pytest.approx(accuracy_score(y, p > 0.5))
    assert s["macro_f1"] == pytest.approx(f1_score(y, p > 0.5, average="macro"))
    assert s["n"] == 500 and s["class1_recall"] == pytest.approx(((p > 0.5) & (y == 1)).sum() / (y == 1).sum())


def test_invalid_probabilities_are_refused():
    with pytest.raises(ValueError):
        T.score_binary([0, 1], [0.2, 1.2])
    with pytest.raises(ValueError):
        T.score_binary([0, 1], [0.2, np.nan])


def test_image_comparators_reproduce_the_catalogue_rerun_headline_on_identical_clumps():
    va = K.shared_frame("B", "presence", "validation")
    img = P.image_metrics_table("B", "presence", va.clump_id.tolist(), va.y.to_numpy())
    got = img.set_index("comparator")
    assert got.loc["resnet18", "log_loss"] == pytest.approx(0.4832584062, abs=2e-9)
    assert got.loc["convnext_tiny", "log_loss"] == pytest.approx(0.4776, abs=5e-5)
    assert got.loc["brightness", "log_loss"] == pytest.approx(0.4702, abs=5e-5)
    assert got.loc["constant", "log_loss"] == pytest.approx(0.5549, abs=5e-5)
    assert (img.n == 1806).all() and set(img.comparator) == set(P.IMAGE_COMPARATORS)
    # row order of the cohort and of the prediction file agree, labels equal
    raw = P.load_image_comparators("B", "presence")
    assert raw.clump_id.tolist() == va.clump_id.tolist() and np.array_equal(raw.y.to_numpy(float), va.y.to_numpy(float))


def _external_csv(tmp_path, ids, y, name="ext.csv", col="p_v2"):
    f = tmp_path / name
    pd.DataFrame({"clump_id": ids, "y": y, col: np.linspace(0.05, 0.95, len(ids))}).to_csv(f, index=False)
    return f


def test_external_comparator_hook_accepts_the_identical_cohort_in_any_order(tmp_path):
    va = K.shared_frame("A", "presence", "validation")
    ids, y = va.clump_id.tolist(), va.y.to_numpy()
    order = np.random.RandomState(1).permutation(len(ids))
    f = _external_csv(tmp_path, np.array(ids)[order], y[order])
    sample, task, label, path, column = P.parse_external_spec(f"A/presence:image_probe_v2 ResNet-18={f}:p_v2")
    assert (sample, task) == ("A", "presence") and label == "image_probe_v2 ResNet-18" and column == "p_v2" and path == f
    assert P.parse_external_spec(f"x={f}")[:2] == ("B", "presence")
    assert P.parse_external_spec(f"B/binary_class:y={f}")[:2] == ("B", "binary_class")
    table = P.image_metrics_table("A", "presence", ids, y, [(label, path, column)])
    ext = table[table.comparator == "external:image_probe_v2 ResNet-18"].iloc[0]
    assert ext["n"] == len(ids) and 0 < ext["log_loss"] < 2
    p = P.load_external_comparator(label, f, column, ids, y)
    assert p.index.tolist() == ids and p.notna().all()


def test_external_comparator_hook_refuses_other_cohorts_and_wrong_labels(tmp_path):
    va = K.shared_frame("A", "presence", "validation")
    ids, y = va.clump_id.tolist(), va.y.to_numpy()
    short = _external_csv(tmp_path, ids[:-1], y[:-1], "short.csv")
    with pytest.raises(ValueError, match="clump set differs"):
        P.load_external_comparator("x", short, None, ids, y)
    flipped = _external_csv(tmp_path, ids, 1 - y, "flipped.csv")
    with pytest.raises(ValueError, match="labels differ"):
        P.load_external_comparator("x", flipped, None, ids, y)
    dup = _external_csv(tmp_path, ids[:5] + ids[:5], list(y[:5]) * 2, "dup.csv")
    with pytest.raises(ValueError, match="duplicate"):
        P.load_external_comparator("x", dup, None, ids, y)
    with pytest.raises(ValueError):
        P.parse_external_spec("no-equals-sign")


def test_week9_sweep_identifies_the_logloss_optimal_settings_from_saved_validation_outputs():
    m = pd.concat([W.sweep_metrics(t) for t in C.TASKS], ignore_index=True)
    pres = m[m.task == "presence"]
    ll = W.select_best(pres, "lightgbm", "log_loss", True)
    rf = W.select_best(pres, "random_forest", "log_loss", True)
    assert (ll["setting"], rf["setting"]) == ("shallow", "leaf15")
    assert ll["log_loss_mean3"] == pytest.approx(0.4871, abs=5e-5) and rf["log_loss_seed42"] == pytest.approx(0.4901, abs=5e-5)
    f1 = W.select_best(pres, "lightgbm", "macro_f1", False)
    assert f1["setting"] == "original" and f1["macro_f1_seed42"] == pytest.approx(0.6103, abs=5e-5)
    orig = pres[(pres.family == "lightgbm") & (pres.setting == "original") & (pres.seed == 42)].iloc[0]
    assert orig["log_loss"] == pytest.approx(0.7438, abs=5e-5)         # the overfitted, F1-selected LightGBM
    assert (pres.n == 1815).all()


def test_probe_own_training_numbers_are_reported_separately_and_match_the_rerun_secondary_rows():
    va = K.shared_frame("B", "presence", "validation")
    own = P.probe_own_predictions_on_shared_clumps("B", "presence", va.clump_id.tolist(), va.y.to_numpy()).set_index("comparator")
    # catalogue re-run README, "Secondary notes", sample B presence
    assert own.loc["resnet18", "log_loss"] == pytest.approx(0.4827, abs=5e-5)
    assert own.loc["convnext_tiny", "log_loss"] == pytest.approx(0.4770, abs=5e-5)
    assert own.loc["brightness", "log_loss"] == pytest.approx(0.4705, abs=5e-5)
    assert (own.n == 1806).all()
    head = P.probe_own_validation_headline("B", "presence").set_index("comparator")
    assert head.loc["resnet18", "log_loss"] == pytest.approx(0.4433489914, abs=1e-9)     # probe's recorded headline
    assert (head.n_val_probe_own == 2754).all() and (head.n_train_probe_own == 10835).all()
    for sample in ("A", "B"):
        for task in C.TASKS:
            assert len(P.probe_own_validation_headline(sample, task)) == 4
