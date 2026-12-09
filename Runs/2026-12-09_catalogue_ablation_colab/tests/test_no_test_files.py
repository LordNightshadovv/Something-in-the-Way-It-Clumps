"""Held-out discipline: no script, module or notebook cell of this run names a held-out partition file, and the input zip holds only
train / validation rows.  The marker is assembled from two pieces so that this file does not trip its own scan."""
import ast
import json
import re
import zipfile

import pandas as pd
import pytest

from conftest import RUN, CODE, HAVE_REPO

MARKER = "te" + "st"
HELD = re.compile(rf"(^|[_\-./])({MARKER}|frozen_{MARKER})([_\-./]|$)", re.IGNORECASE)
SCAN_FILES = sorted(CODE.glob("*.py")) + [RUN / "build_inputs.py", RUN / "run_notebook_local.py"]


def _string_constants(source: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def offending_literals(source: str):
    """String literals that are, or look like a file / directory name carrying, the held-out marker."""
    bad = []
    for s in _string_constants(source):
        if s.strip().lower() == MARKER:
            bad.append(s)
        elif len(s) < 300 and not re.search(r"\s", s) and HELD.search(s):
            bad.append(s)
    return bad


def notebook_code():
    nb = json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_scanner_detects_a_held_out_reference():
    assert offending_literals(f'p = "{MARKER}_buffer_0arcmin.csv"')
    assert offending_literals(f'p = "outputs/{MARKER}_buffer_5arcmin.csv"')
    assert offending_literals(f'part = "{MARKER}"')
    assert offending_literals(f'p = "frozen_{MARKER}_v1/x.csv"')
    assert not offending_literals('p = "train_buffer_0arcmin.csv"; q = "validation_buffer_0arcmin.csv"; r = "tests are fine in prose"')


@pytest.mark.parametrize("path", SCAN_FILES, ids=lambda p: p.name)
def test_no_script_names_a_held_out_file(path):
    assert not offending_literals(path.read_text()), f"{path.name} names a held-out file"


def test_no_notebook_cell_names_a_held_out_file():
    for i, src in enumerate(notebook_code()):
        assert not offending_literals(src), f"notebook code cell {i}"


def test_scripts_only_name_the_two_allowed_partitions():
    src = (RUN / "build_inputs.py").read_text()
    assert 'PARTITIONS = ("train", "validation")' in src
    tree = ast.parse(src)
    for node in ast.walk(tree):                                # no directory listing of data folders
        if isinstance(node, ast.Attribute) and node.attr in ("rglob", "iterdir", "listdir", "walk", "scandir"):
            pytest.fail(f"build_inputs.py lists a directory ({node.attr})")
        if isinstance(node, ast.Attribute) and node.attr == "glob":
            assert 'glob("*.py")' in src                       # only the run's own code folder is globbed


def test_zip_holds_only_train_and_validation_rows(built_zip):
    allowed = re.compile(r"^(receipt\.json|plan\.json|data/(presence|binary_class)_(train|validation)\.csv|"
                         r"data/(presence|binary_class)_train_cv_folds\.csv|"
                         r"reference/round3_reference\.json|reference/round3_full_validation_predictions\.csv|code/[A-Za-z0-9_]+\.py)$")
    with zipfile.ZipFile(built_zip) as z:
        names = z.namelist()
        assert names and all(allowed.match(n) for n in names)
        assert not [n for n in names if HELD.search(n)]
        receipt = json.loads(z.read("receipt.json"))
        assert receipt["partitions_present"] == ["train", "validation"]
        for n in names:
            if n.startswith("data/") and n.endswith("_train_cv_folds.csv"):           # the pinned CV folds list TRAIN clumps of their task and nothing else
                task = n.split("/")[1].replace("_train_cv_folds.csv", "")
                df = pd.read_csv(z.open(n), dtype=str)
                train_ids = set(pd.read_csv(z.open(f"data/{task}_train.csv"), dtype={"clump_id": str}).clump_id)
                val_ids = set(pd.read_csv(z.open(f"data/{task}_validation.csv"), dtype={"clump_id": str}).clump_id)
                assert list(df.columns) == ["clump_id", "cv_fold"] and set(df["clump_id"]) == train_ids and not set(df["clump_id"]) & val_ids
            elif n.startswith("data/"):
                part = n.split("_")[-1].replace(".csv", "")
                df = pd.read_csv(z.open(n), dtype=str)
                assert set(df["partition"]) == {part} and part in ("train", "validation")
    # every reference prediction row is a validation clump of the cohort
    with zipfile.ZipFile(built_zip) as z:
        ref = pd.read_csv(z.open("reference/round3_full_validation_predictions.csv"), dtype={"clump_id": str})
        val = set(pd.read_csv(z.open("data/presence_validation.csv"), dtype={"clump_id": str}).clump_id) | \
            set(pd.read_csv(z.open("data/binary_class_validation.csv"), dtype={"clump_id": str}).clump_id)
        assert set(ref["clump_id"]) <= val


def test_load_inputs_refuses_a_partition_column_with_a_held_out_value(extracted, tmp_path):
    import shutil
    import abl_pipeline as P
    d = tmp_path / "x"
    shutil.copytree(extracted, d)
    f = d / "data" / "presence_validation.csv"
    df = pd.read_csv(f, dtype=str)
    df.loc[0, "partition"] = MARKER
    df.to_csv(f, index=False)
    rec = json.loads((d / "receipt.json").read_text())
    import hashlib
    rec["files"]["data/presence_validation.csv"]["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()   # a forged-consistent receipt
    (d / "receipt.json").write_text(json.dumps(rec))
    with pytest.raises(P.InputError):
        P.load_inputs(d)


def test_zip_member_check_refuses_a_foreign_member(tmp_path, built_zip):
    import abl_pipeline as P
    out = tmp_path / "bad.zip"
    with zipfile.ZipFile(built_zip) as zin, zipfile.ZipFile(out, "w") as zout:
        for n in zin.namelist():
            zout.writestr(n, zin.read(n))
        zout.writestr(f"data/{MARKER}_buffer_0arcmin.csv", "clump_id\n1\n")
    with pytest.raises(P.InputError):
        P.verify_zip_members(out)
