"""Log loss: the PRIMARY definition (clip at 1e-15, the image probes' and the catalogue re-run's) and the scikit-learn-default
definition (clip at the float64 machine epsilon) are both implemented, both reported, and both checked against scikit-learn
on probabilities that are exactly 0 and 1 (where they differ).  README claim and code must agree."""
import ast
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss as sk_log_loss

import tfc_common as C
import tfc_compare as P
import tfc_metrics as T

RUN_DIR = Path(__file__).resolve().parents[1]
MACHINE_EPS = float(np.finfo(np.float64).eps)

# four wrong-and-confident rows (the case in which the two clips differ), two right-and-confident rows, interior rows
Y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
P_EXACT = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.25, 0.75])


def closed_form(y, p, eps):
    """-mean of log(prob of the observed class) with the probability clipped to [eps, 1 - eps] (plain math, no numpy clip)."""
    total = 0.0
    for yi, pi in zip(y, p):
        pi = min(max(float(pi), eps), 1.0 - eps)
        total += -math.log(pi) if yi == 1 else -math.log(1.0 - pi)
    return total / len(y)


def sk_with_eps(y, p, eps):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)      # scikit-learn 1.3 deprecates the eps argument
        return float(sk_log_loss(y, p, eps=eps, labels=[0, 1]))


def sk_default(y, p):
    return float(sk_log_loss(y, p, labels=[0, 1]))


def test_installed_scikit_learn_default_is_the_float64_machine_epsilon():
    """The column `log_loss_sklearn_eps` is only 'scikit-learn's default' if the installed default is that epsilon."""
    p = np.array([0.0, 1.0])
    y = np.array([1, 0])                                          # both rows wrong and fully confident
    assert sk_default(y, p) == pytest.approx(-math.log(MACHINE_EPS), rel=1e-12)
    assert T.EPS_SKLEARN_AUTO == MACHINE_EPS and T.EPS == 1e-15


def test_exact_zero_and_one_probabilities_for_both_definitions():
    primary = closed_form(Y, P_EXACT, 1e-15)
    skl = closed_form(Y, P_EXACT, MACHINE_EPS)
    # six saturated rows, four of them wrong; each wrong one costs about -log(eps): 34.54 (1e-15) against 36.04 (machine eps), so the
    # means differ by about 4 * 1.505 / 10 = 0.602 nats
    assert 0.601 < skl - primary < 0.603
    # the harness, with plain-math closed forms and with scikit-learn itself
    assert T.log_loss(Y, P_EXACT) == pytest.approx(primary, abs=1e-12)
    assert T.log_loss_sklearn_eps(Y, P_EXACT) == pytest.approx(skl, abs=1e-12)
    assert T.log_loss(Y, P_EXACT) == pytest.approx(sk_with_eps(Y, P_EXACT, 1e-15), abs=1e-12)       # primary == sklearn(eps=1e-15)
    assert T.log_loss_sklearn_eps(Y, P_EXACT) == pytest.approx(sk_default(Y, P_EXACT), abs=1e-12)    # extra column == sklearn default
    assert T.log_loss(Y, P_EXACT, eps=MACHINE_EPS) == T.log_loss_sklearn_eps(Y, P_EXACT)
    # the two reported numbers are NOT the same quantity
    assert abs(T.log_loss(Y, P_EXACT) - sk_default(Y, P_EXACT)) > 0.6
    # one wrong-and-confident row: y = 1 with p = 0 costs exactly -log(eps) under each definition ...
    one = ([1], [0.0])
    assert T.log_loss(*one) == pytest.approx(-math.log(1e-15), abs=1e-12)
    assert T.log_loss_sklearn_eps(*one) == pytest.approx(-math.log(MACHINE_EPS), abs=1e-12)
    # ... and y = 0 with p = 1 costs -log(1 - (1 - eps)); 1 - 1e-15 is not exactly representable, so that is 34.5396 rather than 34.5388
    one = ([0], [1.0])
    assert T.log_loss(*one) == pytest.approx(-math.log(1.0 - (1.0 - 1e-15)), abs=1e-12)
    assert T.log_loss_sklearn_eps(*one) == pytest.approx(-math.log(MACHINE_EPS), abs=1e-12)


def test_right_and_confident_exact_probabilities_cost_almost_nothing_under_both_definitions():
    y, p = np.array([1, 0, 1, 0]), np.array([1.0, 0.0, 1.0, 0.0])
    assert 0 <= T.log_loss(y, p) < 1e-14 and 0 <= T.log_loss_sklearn_eps(y, p) < 1e-14
    assert T.log_loss(y, p) == pytest.approx(sk_with_eps(y, p, 1e-15), abs=1e-14)
    assert T.log_loss_sklearn_eps(y, p) == pytest.approx(sk_default(y, p), abs=1e-14)


def test_definitions_coincide_when_no_probability_is_within_1e15_of_the_bounds():
    rng = np.random.RandomState(3)
    y = (rng.uniform(size=400) < 0.3).astype(int)
    p = np.clip(0.25 + 0.3 * y + rng.normal(0, 0.2, 400), 1e-6, 1 - 1e-6)
    assert T.log_loss(y, p) == T.log_loss_sklearn_eps(y, p)
    assert T.log_loss_sklearn_eps(y, p) == pytest.approx(sk_default(y, p), abs=1e-12)


def test_score_binary_reports_both_definitions_and_the_metric_lists_carry_the_extra_column():
    s = T.score_binary(Y, P_EXACT)
    assert s["log_loss"] == pytest.approx(T.log_loss(Y, P_EXACT)) and s["log_loss_sklearn_eps"] == pytest.approx(sk_default(Y, P_EXACT), abs=1e-12)
    assert s["log_loss_sklearn_eps"] > s["log_loss"]
    assert "log_loss" in T.METRICS and "log_loss_sklearn_eps" not in T.METRICS              # the six headline metrics are unchanged
    assert "log_loss_sklearn_eps" in T.EXTRA_METRICS and "log_loss_sklearn_eps" in P.METRIC_COLS
    assert T.REPORT_METRICS == T.METRICS + ("log_loss_sklearn_eps",)


def test_saved_smoke_forest_has_the_two_log_losses_quoted_in_the_readme():
    """The README example: frozen forest, seed 42, sample B presence validation: 0.542117 (= the catalogue re-run's 0.5421)
    with the 1e-15 clip, 0.543783 with scikit-learn's default (two wrong predictions that are exactly 0 or 1)."""
    d = pd.read_csv(RUN_DIR / "outputs/smoke/preds/B__presence__full__p1-none__rf_frozen__native__s42.csv", float_precision="round_trip")
    y, p = d["y"].to_numpy(), d["probability_class_1"].to_numpy()
    assert len(d) == 1806
    assert T.log_loss(y, p) == pytest.approx(0.542117, abs=5e-7)
    assert T.log_loss(y, p) == pytest.approx(sk_with_eps(y, p, 1e-15), abs=1e-12)
    assert T.log_loss_sklearn_eps(y, p) == pytest.approx(0.543783, abs=5e-7)
    assert T.log_loss_sklearn_eps(y, p) == pytest.approx(sk_default(y, p), abs=1e-12)
    assert int((((p == 0) & (y == 1)) | ((p == 1) & (y == 0))).sum()) == 2                   # the rows that make the difference


def test_aggregation_code_path_recomputes_both_columns_from_the_saved_file():
    s = P.metrics_from_prediction_file(RUN_DIR / "outputs/smoke/preds/B__presence__full__p1-none__rf_frozen__native__s42.csv")
    assert s["log_loss"] == pytest.approx(0.542117, abs=5e-7) and s["log_loss_sklearn_eps"] == pytest.approx(0.543783, abs=5e-7)


def test_readme_states_the_clip_correctly():
    text = (RUN_DIR / "README.md").read_text()
    assert "log_loss_sklearn_eps" in text
    assert "(the probe's and scikit-learn's definition)" not in text                          # the inaccurate claim is gone
    line = next(l for l in text.splitlines() if l.startswith("- **Metrics.**"))
    for needle in ("1e-15", "not scikit-learn's default", "log_loss_sklearn_eps", "machine epsilon"):
        assert needle in line, needle
    doc = ast.get_docstring(ast.parse((RUN_DIR / "scripts/tfc_metrics.py").read_text()))
    assert "NOT scikit-learn's default" in doc and "log_loss_sklearn_eps" in doc


def test_primary_clip_is_the_one_of_the_image_probe_library_when_that_library_is_present():
    """The primary definition must stay equal to `probe_lib.log_loss` of image probe v1 (the comparators it is tabulated with)."""
    import importlib.util
    path = C.PROBE_RUN / "scripts" / "probe_lib.py"
    spec = importlib.util.spec_from_file_location("_probe_lib_for_clip_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.EPS == T.EPS == 1e-15
    assert mod.log_loss(Y, P_EXACT) == T.log_loss(Y, P_EXACT)


def test_m2_difference_table_carries_the_extra_log_loss_column():
    rows = []
    for comparator, ll, ll_skl in (("rf_frozen", 0.60, 0.62), ("rf_logloss_optimal", 0.50, 0.51)):
        rows.append({"sample": "B", "task": "presence", "comparator": comparator, "family": "random_forest", "setting": "s",
                     "feature_set": "full", "p1_mode": "none", "aggregation": "seed42", **{m: 0.5 for m in T.METRICS},
                     "log_loss": ll, "log_loss_sklearn_eps": ll_skl})
    m2 = P.logloss_optimal_vs_frozen(pd.DataFrame(rows), "seed42")
    assert len(m2) == 1
    assert m2.iloc[0]["d_log_loss"] == pytest.approx(-0.10) and m2.iloc[0]["d_log_loss_sklearn_eps"] == pytest.approx(-0.11)
