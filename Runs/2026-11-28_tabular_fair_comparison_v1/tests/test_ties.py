"""Audit M6a: hard labels follow scikit-learn's strict `p > 0.5`; `model.predict` is saved and scored explicitly."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import tfc_common as C
import tfc_metrics as T
import tfc_models as M
import tfc_week9 as W


def exact_half_forest():
    """A real RandomForestClassifier whose two trees disagree on the probe point: predict_proba == [0.5, 0.5] exactly."""
    X = np.array([[0.0], [1.0]])
    t0 = DecisionTreeClassifier(random_state=0).fit(X, [0, 1])        # at x = 0.2 -> class 0
    t1 = DecisionTreeClassifier(random_state=0).fit(X, [1, 0])        # at x = 0.2 -> class 1
    rf = RandomForestClassifier(n_estimators=2, random_state=0).fit(X, [0, 1])
    rf.estimators_ = [t0, t1]
    return rf, np.array([[0.2]])


def test_strict_threshold_at_exact_half():
    p = np.array([0.0, 0.49999999999999994, 0.5, 0.5000000000000001, 1.0])
    assert T.hard_labels(p).tolist() == [0, 0, 0, 1, 1]
    assert T.hard_labels_ge(p).tolist() == [0, 0, 1, 1, 1]          # the buggy rule differs exactly at the tie
    assert T.n_ties(p) == 1


def test_sklearn_forest_predict_agrees_with_strict_rule_at_exact_half():
    rf, x = exact_half_forest()
    p = rf.predict_proba(x)[:, 1]
    assert p.tolist() == [0.5]                                        # exact tie
    assert rf.predict(x).tolist() == [0]                              # sklearn: argmax of a tie is class 0
    assert T.hard_labels(p).tolist() == rf.predict(x).tolist()        # the strict rule reproduces sklearn
    assert T.hard_labels_ge(p).tolist() != rf.predict(x).tolist()     # `>=` would not (the audited bug)


def test_scoring_uses_the_explicit_labels_and_flags_a_disagreeing_rule():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.2, 0.5, 0.5, 0.5, 0.9, 0.5])
    explicit = np.array([0, 0, 0, 0, 1, 0])                           # what sklearn's predict gives
    good = T.score_binary(y, p, explicit)
    assert good["n_exact_ties"] == 4 and good["n_hard_label_disagreements_vs_strict"] == 0
    assert good["accuracy"] == pytest.approx(np.mean(explicit == y))
    buggy = T.score_binary(y, p, T.hard_labels_ge(p))
    assert buggy["n_hard_label_disagreements_vs_strict"] == 4
    assert good["accuracy"] == pytest.approx(5 / 6) and buggy["accuracy"] == pytest.approx(3 / 6)
    default = T.score_binary(y, p)                                    # no explicit labels: strict rule
    assert default["accuracy"] == good["accuracy"] and default["macro_f1"] == good["macro_f1"]


def test_tie_flip_report_counts_the_flips():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.5, 0.5, 0.7, 0.1])
    r = T.tie_flip_report(y, p)
    assert r["n_exact_ties"] == 2 and r["n_flipped_by_ge"] == 2 and r["ties_with_observed_1"] == 1
    # strict labels [0,0,1,0] are right on rows 0, 2, 3; the buggy rule's [1,1,1,0] on rows 1, 2, 3
    assert r["accuracy_strict"] == pytest.approx(0.75) and r["accuracy_ge_buggy"] == pytest.approx(0.75)
    y2 = np.array([0, 0, 1, 0])                                       # ties both observed 0: the buggy rule loses accuracy
    r2 = T.tie_flip_report(y2, p)
    assert r2["accuracy_strict"] == pytest.approx(1.0) and r2["accuracy_ge_buggy"] == pytest.approx(0.5)


def test_fit_random_forest_saves_labels_equal_to_the_strict_rule_and_has_ties():
    rng = np.random.RandomState(7)
    n = 600
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["mass", "temp", "surf_dens", "f70_1kpc"])
    y = (rng.uniform(size=n) < 0.5).astype(int)                        # pure noise -> votes spread around 50 of 100
    groups = pd.Series(np.arange(n).astype(str))
    model, _ = M.fit_random_forest(X.iloc[:400], y[:400], groups.iloc[:400], "original", seed=0, jobs=1)
    p, yhat = M.predict_both(model, X.iloc[400:])
    assert T.n_ties(p) > 0, "the synthetic problem should produce exact 0.50 ties"
    np.testing.assert_array_equal(yhat, T.hard_labels(p))              # model.predict == strict rule, ties included
    assert np.count_nonzero(yhat != T.hard_labels_ge(p)) == T.n_ties(p)


@pytest.mark.parametrize("sample,flips,acc_strict,acc_ge", [("B", 19, 0.768549, 0.766888), ("A", 14, 0.763850, 0.761612)])
def test_reproduces_the_audited_flip_counts_on_saved_validation_predictions(sample, flips, acc_strict, acc_ge):
    path = C.CATRERUN / "outputs" / "cat_preds" / f"shared_{sample}__presence__random_forest.csv"
    d = pd.read_csv(path, float_precision="round_trip")
    r = T.tie_flip_report(d["y"].to_numpy(), d["probability_class_1"].to_numpy())
    assert r["n_flipped_by_ge"] == flips == r["n_exact_ties"]
    assert r["accuracy_strict"] == pytest.approx(acc_strict, abs=5e-7)
    assert r["accuracy_ge_buggy"] == pytest.approx(acc_ge, abs=5e-7)


def test_saved_week9_labels_already_follow_the_strict_rule():
    for task in C.TASKS:
        for family, setting, seed, path in W.sweep_files(task):
            d = W.read_prediction_file(path)
            assert (d["predicted"].to_numpy() == T.hard_labels(d["probability_class_1"].to_numpy())).all(), path.name


def test_no_reported_score_can_use_the_buggy_greater_equal_rule():
    """Static: a `>=` against 0.5 / a threshold name and `hard_labels_ge` exist only where the flips are QUANTIFIED."""
    import ast
    import io
    import tokenize
    from pathlib import Path
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"

    def ge_against_threshold(source):                      # code tokens only: docstrings and comments are ignored
        toks = [t for t in tokenize.generate_tokens(io.StringIO(source).readline)
                if t.type not in (tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE)]
        return [t.start[0] for a, t in zip(toks, toks[1:])
                if a.string == ">=" and (t.string == "0.5" or t.string in {"THRESHOLD", "thr", "threshold"})]

    assert ge_against_threshold("ok = (p >= 0.5)") == [1] and ge_against_threshold("ok = p >= thr") == [1]
    assert ge_against_threshold('"""p >= 0.5"""  # p >= 0.5') == [] and ge_against_threshold("ok = p > 0.5") == []
    for path in sorted(scripts_dir.glob("*.py")):
        text = path.read_text()
        if path.name != "tfc_metrics.py":
            assert ge_against_threshold(text) == [], f"{path.name} uses a >= 0.5 style rule"
            assert "hard_labels_ge" not in text, f"{path.name} references the buggy rule"
    tree = ast.parse((scripts_dir / "tfc_metrics.py").read_text())
    callers = {fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
               for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "hard_labels_ge"}
    assert callers == {"tie_flip_report"}, callers           # score_binary and everything else use the strict rule
