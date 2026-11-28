"""Hard labels in v2 follow scikit-learn's strict rule ``p > 0.5`` (an exact 0.5 is class 0).

``probe_lib_v1`` (a verbatim, byte-pinned copy of image probe v1's library) uses ``p >= 0.5``.  It is kept unchanged on purpose:
v1 parity tests compare v2 against it where the comparison is intended (predictions, penalty grid, every threshold-free metric, and
accuracy when no probability is exactly 0.5).  Every v2 hard-label metric goes through ``v2_metrics``; the tests below pin that
(exact-0.5 cases, the v1 difference, the three call sites, and a static scan of the v2-owned scripts)."""
import ast
from pathlib import Path

import numpy as np
import pytest

import aggregate_v2 as A
import fit_probe_v2 as FP
import probe_lib_v1 as PL
import v2_lib as V
import v2_metrics as M

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
V1_OWNED = {"probe_lib_v1.py"}                       # the verbatim copy: the ONLY script allowed to keep the ``>=`` rule

# five clumps; three of the four hard-label decisions at p = 0.5 differ between the rules
Y = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
P_TIE = np.array([0.5, 0.5, 0.2, 0.5, 0.9])
# strict:  labels [0, 0, 0, 0, 1] -> accuracy 4/5, tpr 1/2, tnr 3/3 -> balanced accuracy 0.75
# v1 (>=): labels [1, 1, 0, 1, 1] -> accuracy 3/5, tpr 2/2, tnr 1/3 -> balanced accuracy 2/3


# ------------------------------------------------------------------------------------------------------------------------------
# exact 0.5
# ------------------------------------------------------------------------------------------------------------------------------
def test_exact_half_is_class_zero_under_v2_and_class_one_under_the_verbatim_v1_library():
    assert M.hard_labels(P_TIE).tolist() == [False, False, False, False, True]
    assert M.accuracy(Y, P_TIE) == pytest.approx(0.8)
    assert M.balanced_accuracy(Y, P_TIE) == pytest.approx(0.75)
    assert PL.accuracy(Y, P_TIE) == pytest.approx(0.6)                       # v1 behaviour, kept as the reference
    assert PL.balanced_accuracy(Y, P_TIE) == pytest.approx(2 / 3)
    just_below, just_above = np.nextafter(0.5, 0), np.nextafter(0.5, 1)
    assert M.hard_labels([just_below, 0.5, just_above]).tolist() == [False, False, True]
    assert M.accuracy([1.0, 1.0], [0.5, 0.5]) == 0.0 and PL.accuracy([1.0, 1.0], [0.5, 0.5]) == 1.0
    assert M.accuracy([0.0, 0.0], [0.5, 0.5]) == 1.0 and PL.accuracy([0.0, 0.0], [0.5, 0.5]) == 0.0


def test_all_metrics_with_exact_half_probabilities_differ_from_v1_only_in_the_hard_label_metrics():
    for task in ("presence", "binary_class"):
        v2, v1 = M.all_metrics(task, Y, P_TIE), PL.all_metrics(task, Y, P_TIE)
        assert list(v2) == list(v1)                                          # same keys, same order
        assert v2["accuracy"] == pytest.approx(0.8) and v1["accuracy"] == pytest.approx(0.6)
        for k in v2:
            if k not in ("accuracy", "balanced_accuracy"):
                assert v2[k] == v1[k], k                                     # threshold-free metrics are bit-identical to v1
    bc = M.all_metrics("binary_class", Y, P_TIE)
    assert bc["balanced_accuracy"] == pytest.approx(0.75)
    assert PL.all_metrics("binary_class", Y, P_TIE)["balanced_accuracy"] == pytest.approx(2 / 3)
    assert "balanced_accuracy" not in M.all_metrics("presence", Y, P_TIE)


def test_regression_metrics_are_untouched():
    y, p = np.array([1.0, 1.5, 2.0]), np.array([1.2, 1.5, 1.7])
    assert M.all_metrics("mean_class", y, p) == PL.all_metrics("mean_class", y, p)
    W = np.array([[1.0, 2.0, 0.0], [1.0, 1.0, 1.0]])
    a, b = M.weighted_metrics("mean_class", y, p, W), PL.weighted_metrics("mean_class", y, p, W)
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


def test_weighted_metrics_equal_the_plain_metrics_of_the_duplicated_rows_under_the_strict_rule():
    counts = np.array([[1.0, 2.0, 0.0, 3.0, 1.0], [0.0, 1.0, 1.0, 1.0, 2.0], [2.0, 0.0, 1.0, 0.0, 2.0]])
    for task in ("presence", "binary_class"):
        got = M.weighted_metrics(task, Y, P_TIE, counts)
        for b, c in enumerate(counts):
            idx = np.repeat(np.arange(len(Y)), c.astype(int))
            plain = M.all_metrics(task, Y[idx], P_TIE[idx])
            for k in ("accuracy", "balanced_accuracy"):
                if k in plain:
                    assert got[k][b] == pytest.approx(plain[k], abs=1e-12), (task, b, k)
    # and the unit-weight row reproduces the strict numbers, not the v1 ones
    one = M.weighted_metrics("binary_class", Y, P_TIE, np.ones((1, 5)))
    assert one["accuracy"][0] == pytest.approx(0.8) and one["balanced_accuracy"][0] == pytest.approx(0.75)
    v1 = PL.weighted_metrics("binary_class", Y, P_TIE, np.ones((1, 5)))
    assert v1["accuracy"][0] == pytest.approx(0.6) and v1["balanced_accuracy"][0] == pytest.approx(2 / 3)


def test_v1_parity_is_exact_when_no_probability_is_exactly_half():
    """The documented v1 parity: v2's metrics equal the verbatim v1 library bit for bit unless some p == 0.5 exactly."""
    rng = np.random.default_rng(11)
    y = (rng.uniform(size=400) < 0.35).astype(float)
    p = np.clip(0.35 + 0.25 * (y - 0.35) + rng.normal(0, 0.2, 400), 0.01, 0.99)
    assert not (p == 0.5).any()
    W = rng.multinomial(400, np.full(400, 1 / 400), size=20).astype(float)
    for task in ("presence", "binary_class"):
        assert M.all_metrics(task, y, p) == PL.all_metrics(task, y, p)
        a, b = M.weighted_metrics(task, y, p, W), PL.weighted_metrics(task, y, p, W)
        assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------------------------------------------------------------
# the three v2 call sites
# ------------------------------------------------------------------------------------------------------------------------------
def test_weighted_metrics_safe_uses_the_strict_rule():
    out = V.weighted_metrics_safe("binary_class", Y, P_TIE, np.ones((1, 5)))
    assert out["accuracy"][0] == pytest.approx(0.8) and out["balanced_accuracy"][0] == pytest.approx(0.75)


def test_grid_record_stores_strict_validation_and_train_accuracy():
    rec = FP.grid_record("presence", 1e-3, 1.0, Y, Y, P_TIE, P_TIE, 3, True, 0.1)
    assert rec["val"]["accuracy"] == pytest.approx(0.8)
    rec = FP.grid_record("binary_class", 1e-3, 1.0, Y, Y, P_TIE, P_TIE, 3, True, 0.1)
    assert rec["val"]["accuracy"] == pytest.approx(0.8) and rec["val"]["balanced_accuracy"] == pytest.approx(0.75)


def test_entry_stats_point_and_bootstrap_use_the_strict_rule():
    e = A.Entry("B", 0, "binary_class", "", None)
    e.pred = P_TIE.copy()
    A.entry_stats("binary_class", Y, e, {"cluster": np.ones((2, 5))}, "log_loss", all_metrics_scheme="cluster")
    assert e.point["accuracy"] == pytest.approx(0.8) and e.point["balanced_accuracy"] == pytest.approx(0.75)
    assert e.boot["cluster"]["accuracy"] == pytest.approx([0.8, 0.8]) and e.boot["cluster"]["balanced_accuracy"] == pytest.approx([0.75, 0.75])


# ------------------------------------------------------------------------------------------------------------------------------
# static scan of the v2-owned scripts
# ------------------------------------------------------------------------------------------------------------------------------
THRESHOLD_NAMES = {"thr", "threshold", "THRESHOLD", "cut", "cutoff"}


def _is_threshold(node) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value == 0.5
    if isinstance(node, ast.Name):
        return node.id in THRESHOLD_NAMES
    if isinstance(node, ast.Attribute):
        return node.attr in THRESHOLD_NAMES
    return False


def greater_equal_threshold_sites(source: str):
    """Line numbers where a probability is compared with 0.5 (or a threshold-named variable) using ``>=`` or ``<=``, or with
    ``np.greater_equal`` / ``np.less_equal``.  Docstrings and comments are not code and are ignored (the scan is on the AST)."""
    hits = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            for op, left, right in zip(node.ops, operands[:-1], operands[1:]):
                if isinstance(op, (ast.GtE, ast.LtE)) and (_is_threshold(left) or _is_threshold(right)):
                    hits.append(node.lineno)
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("greater_equal", "less_equal"):
            if any(_is_threshold(a) for a in node.args):
                hits.append(node.lineno)
    return hits


def test_the_scanner_itself_catches_the_v1_rule_and_ignores_text():
    assert greater_equal_threshold_sites("ph = pred >= 0.5") == [1]
    assert greater_equal_threshold_sites("ph = pred >= .5") == [1]
    assert greater_equal_threshold_sites("def f(p, thr=0.5):\n    return p >= thr") == [2]
    assert greater_equal_threshold_sites("ok = 0.5 <= p") == [1]
    assert greater_equal_threshold_sites("ok = np.greater_equal(p, 0.5)") == [1]
    assert greater_equal_threshold_sites("m = (np.asarray(p) >= THRESHOLD)") == [1]
    assert greater_equal_threshold_sites("ph = pred > 0.5\nn = len(p) >= 5\nx = d >= 0.25") == []
    assert greater_equal_threshold_sites('"""the rule p >= 0.5 is v1"""\n# p >= 0.5\nx = 1') == []
    # and it does see the verbatim v1 library
    assert len(greater_equal_threshold_sites((SCRIPTS / "probe_lib_v1.py").read_text())) >= 3


def test_no_v2_owned_script_uses_a_greater_or_equal_probability_threshold():
    v2_owned = sorted(p for p in SCRIPTS.glob("*.py") if p.name not in V1_OWNED)
    assert len(v2_owned) >= 15 and "v2_metrics.py" in {p.name for p in v2_owned}
    offenders = {p.name: greater_equal_threshold_sites(p.read_text()) for p in v2_owned}
    assert {k: v for k, v in offenders.items() if v} == {}


def test_v2_owned_scripts_take_hard_label_metrics_only_from_v2_metrics():
    """No v2-owned script (other than v2_metrics itself, which wraps them) calls probe_lib_v1's accuracy / balanced_accuracy /
    all_metrics / weighted_metrics, whatever the module alias."""
    banned = {"accuracy", "balanced_accuracy", "all_metrics", "weighted_metrics"}
    offenders = []
    for p in sorted(SCRIPTS.glob("*.py")):
        if p.name in V1_OWNED:
            continue
        tree = ast.parse(p.read_text())
        aliases = {"PL", "PL1", "probe_lib_v1"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                aliases |= {a.asname for a in node.names if a.name == "probe_lib_v1" and a.asname}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases and node.attr in banned:
                if p.name != "v2_metrics.py" or node.attr not in ("all_metrics", "weighted_metrics"):
                    offenders.append((p.name, node.lineno, node.attr))
    assert offenders == []


def test_the_verbatim_v1_library_still_has_the_greater_or_equal_rule_it_is_pinned_for():
    """Guard against 'fixing' probe_lib_v1 in place: the byte-pinned copy must keep v1's behaviour so v1 parity stays meaningful."""
    assert PL.accuracy([1.0], [0.5]) == 1.0 and PL.balanced_accuracy(Y, P_TIE) == pytest.approx(2 / 3)
    assert len(greater_equal_threshold_sites((SCRIPTS / "probe_lib_v1.py").read_text())) == 3
