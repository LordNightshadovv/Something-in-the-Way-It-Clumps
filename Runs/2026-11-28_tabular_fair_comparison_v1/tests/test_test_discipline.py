"""Test-data discipline: no code path of this run can read the held-out partition (static and dynamic checks)."""
import ast
import inspect
import re
from pathlib import Path

import pandas as pd
import pytest

import tfc_cohort as K
import tfc_common as C
import tfc_compare as P
import tfc_week9 as W

RUN_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((RUN_DIR / "scripts").glob("*.py")) + sorted((RUN_DIR / "tests_gpu").glob("*.py"))   # pt10 tests too
GUARD = {"tfc_common.py"}          # the one module allowed to name the held-out partition (to refuse it)
# tokens that identify held-out files / directories / unlock flags
PATTERNS = [
    r"allow_test\s*=\s*True", r"allow_test\s*:\s*bool\s*=\s*True",
    r"\b(y|X|ids|diagnostics|cutouts|X_core)_test\b", r"_test_buffer", r"test_buffer_", r"frozen_test", r"cell_D_frozen",
    r"_test\.csv", r"_test\.npz", r"_test_v\d", r"\*_test", r"partition\s*=\s*['\"]test['\"]",
]


def literal_hits(source):
    """Line numbers of string constants equal to the held-out partition name, outside docstrings."""
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and body \
                and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
            docstrings.add(id(body[0].value))
    return [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "test" and id(n) not in docstrings]


def pattern_hits(source):
    out = []
    for pat in PATTERNS:
        for m in re.finditer(pat, source):
            out.append((source.count("\n", 0, m.start()) + 1, pat, m.group(0)))
    return out


def test_the_scanner_itself_catches_violations():
    assert pattern_hits("x = load_split(root, 'a', allow_test=True)")
    assert pattern_hits("pd.read_csv('y_test_buffer_0arcmin.csv')")
    assert pattern_hits("p = RUN / 'cell_D_frozen_test_v1' / 'a.csv'")
    assert pattern_hits("df = f'{name}_test.csv'")
    assert pattern_hits("load(partition='test')")
    assert not pattern_hits("load(partition='validation')  # y_validation_buffer_0arcmin.csv")
    assert literal_hits("p = 'test'\ndef f():\n    return p == 'test'") == [1, 3]
    assert literal_hits('"""the test partition"""\nx = 1') == []


def test_scripts_exist():
    names = {p.name for p in SCRIPTS}
    assert {"tfc_common.py", "tfc_cohort.py", "02_fit_tabular.py", "03_aggregate.py", "01_build_bundle.py"} <= names


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_script_names_a_held_out_file_or_sets_the_unlock_flag(path):
    assert pattern_hits(path.read_text()) == [], path.name


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_the_held_out_partition_literal_appears_only_in_the_guard(path):
    hits = literal_hits(path.read_text())
    if path.name in GUARD:
        assert len(hits) == 1, "the guard should name the held-out partition exactly once"
    else:
        assert hits == [], f"{path.name} uses the literal 'test' on lines {hits}"


def test_allow_test_defaults_to_false_everywhere_and_is_never_passed():
    for fn in (C.check_partition, K.load_catalogue_rows):
        assert inspect.signature(fn).parameters["allow_test"].default is False
    for path in SCRIPTS:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "allow_test":
                pytest.fail(f"{path.name} passes allow_test explicitly")
    assert C.PARTITIONS == ("train", "validation")


def test_loaders_refuse_the_held_out_partition(monkeypatch):
    with pytest.raises(PermissionError):
        C.check_partition("test")
    with pytest.raises(PermissionError):
        C.check_partition("test", allow_test=True)            # even the flag does not open it in this run
    with pytest.raises(ValueError):
        C.check_partition("holdout")
    touched = []
    monkeypatch.setattr(C, "load_frozen", lambda name: touched.append(name))
    with pytest.raises(PermissionError):
        K.load_catalogue_rows("test", "presence")
    assert touched == [], "the guard must fire before the frozen loader is even imported"
    with pytest.raises(PermissionError):
        K.bundle_path("presence", "test")
    with pytest.raises(PermissionError):
        K.shared_frame("B", "presence", "test")


def test_membership_with_a_held_out_partition_is_refused(tmp_path):
    f = tmp_path / "membership.csv"
    pd.DataFrame({"sample": ["B"], "task": ["presence"], "partition": ["test"], "clump_id": ["1"]}).to_csv(f, index=False)
    with pytest.raises(PermissionError):
        K.read_membership(f)


def test_held_out_file_names_are_refused_by_the_readers(tmp_path):
    for name in ("presence_test.csv", "y_test_buffer_0arcmin.csv", "cell_D_frozen_test_v1.csv", "x_test.csv"):
        with pytest.raises(PermissionError):
            W.refuse_held_out_name(tmp_path / name)
        with pytest.raises(PermissionError):
            P.load_external_comparator("x", tmp_path / name, None, ["1"], [0])
    W.refuse_held_out_name(Path("presence_lightgbm_original_42.csv"))
    # sweep reader only returns files that are validation prediction files
    for task in C.TASKS:
        assert W.sweep_files(task) and all("test" not in p.name for *_, p in W.sweep_files(task))


@pytest.mark.parametrize("version", ["v3.2", "v3.1"])
def test_bundle_and_membership_contain_only_train_and_validation(version):
    m = pd.read_csv(C.inputs_dir(version) / "membership.csv")
    assert set(m["partition"]) == {"train", "validation"}
    produced = sorted(p.name for p in C.inputs_dir(version).glob("*.csv"))
    assert produced == sorted(["catalogue_presence_train.csv", "catalogue_presence_validation.csv",
                               "catalogue_binary_class_train.csv", "catalogue_binary_class_validation.csv", "membership.csv"])
    for task in C.TASKS:
        tr, va = K.load_bundle_frame(task, "train", label_version=version), K.load_bundle_frame(task, "validation", label_version=version)
        assert not set(tr.clump_id) & set(va.clump_id) and not set(tr.component) & set(va.component)


def test_the_v3_2_membership_and_the_label_receipts_name_only_train_and_validation():
    m = K.read_membership()                                                    # default: the membership of the active label version
    assert set(m["partition"]) == {"train", "validation"}
