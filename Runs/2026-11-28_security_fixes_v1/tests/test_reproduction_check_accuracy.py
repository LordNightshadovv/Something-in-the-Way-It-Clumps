"""M6 in the patched 04: the repeats' accuracy uses the STRICT hard-label rule (p > 0.5), and doing so still reproduces the saved
reproduction_check.json exactly, because none of the LightGBM probability vectors it scores has an exact 0.5."""
import ast
import json

import numpy as np
import pandas as pd
import pytest

from conftest import PATCHED, ROOT, load_by_path
import safe_npz as S

P04 = PATCHED / "catalogue_rerun_shared_v1" / "04_reproduction_check.py"
CAT = ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1"
REPEATS = CAT / "outputs" / "cat_preds_repeats"
SAVED = json.loads((PATCHED.parent / "outputs" / "04_reproduction_check" / "reproduction_check.json").read_text())
NEURAL_VALIDATION = ROOT / "Runs" / "2026-11-21_cell_D_neural" / "presence_validation.csv"     # validation rows only; frozen week-9 vectors


@pytest.fixture(scope="module")
def p04():
    return load_by_path("patched_04_for_accuracy_test", P04)


def test_accuracy_treats_an_exact_half_as_class_zero(p04):
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    p = np.array([0.5, 0.5, 0.2, 0.5, 0.9])
    assert p04.accuracy(y, p) == pytest.approx(4 / 5)                    # strict: labels [0, 0, 0, 0, 1]
    assert float(np.mean((p >= 0.5) == (y > 0.5))) == pytest.approx(3 / 5)   # the rule of probe_lib.accuracy (what the original used)
    assert p04.accuracy([1.0, 1.0], [0.5, 0.5]) == 0.0 and p04.accuracy([0.0, 0.0], [0.5, 0.5]) == 1.0
    assert p04.accuracy([1.0], [np.nextafter(0.5, 1)]) == 1.0 and p04.accuracy([1.0], [np.nextafter(0.5, 0)]) == 0.0


def test_the_patched_script_no_longer_calls_probe_lib_accuracy_nor_uses_a_greater_equal_threshold():
    tree = ast.parse(P04.read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "PL"]
    assert "accuracy" not in {n.attr for n in calls} and "balanced_accuracy" not in {n.attr for n in calls}
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            for op, a, b in zip(node.ops, operands[:-1], operands[1:]):
                if isinstance(op, (ast.GtE, ast.LtE)) and any(isinstance(x, ast.Constant) and x.value == 0.5 or
                                                              isinstance(x, ast.Name) and x.id in ("thr", "threshold") for x in (a, b)):
                    sites.append(node.lineno)
    assert sites == []


@pytest.mark.parametrize("name", ["own", "shared_B", "shared_A"])
def test_strict_rule_reproduces_the_saved_repeat_accuracies_because_there_are_no_exact_ties(p04, name):
    P, y = p04.load_repeats_numeric(REPEATS / f"{name}__presence__lightgbm_repeats.npz")
    assert int((P == 0.5).sum()) == 0                                    # the reason the two rules agree here
    acc_strict = np.array([p04.accuracy(y, p) for p in P])
    acc_ge = np.array([float(np.mean((p >= 0.5) == (y > 0.5))) for p in P])
    assert np.array_equal(acc_strict, acc_ge)
    saved = SAVED["presence_lightgbm_gpu_repeats"][name]
    assert float(acc_strict.min()) == saved["accuracy_min"] and float(acc_strict.max()) == saved["accuracy_max"]    # exact


def test_strict_rule_reproduces_the_saved_frozen_21_november_accuracy(p04):
    """The frozen 21 November LightGBM vector scored by 04 is the `lightgbm` column of cell_D_neural/presence_validation.csv
    (validation rows): same accuracy and same log loss as the saved json, no exact tie.  (The script itself reads the frozen run's
    own copy; this test deliberately uses the neural run's validation file instead.)"""
    v = pd.read_csv(NEURAL_VALIDATION, float_precision="round_trip")
    y, pf = v["observed"].to_numpy(float), v["lightgbm"].to_numpy(float)
    saved = SAVED["presence_lightgbm_gpu_repeats"]["own"]
    assert int((pf == 0.5).sum()) == 0 and len(v) == saved["n_validation_rows"] == 1815
    assert p04.accuracy(y, pf) == saved["frozen_21_nov_accuracy"]                                    # exact
    pc = np.clip(pf, 1e-15, 1 - 1e-15)
    assert float(-np.mean(y * np.log(pc) + (1 - y) * np.log1p(-pc))) == pytest.approx(saved["frozen_21_nov_log_loss"], abs=1e-12)


def test_the_original_models_block_already_used_the_strict_label_rule():
    """`models` rows compare the frozen csv's saved label with `probability > 0.5` (asserted in the script); unchanged."""
    src = P04.read_text()
    assert "lab_f, lab_r = (pf > 0.5).astype(int), (pr > 0.5).astype(int)" in src
