"""Held-out discipline: no script, test helper or notebook cell names or reads a held-out partition file, and the bundle holds train and validation rows only.

The marker is assembled from two pieces so that this file does not trip its own scan.  String literals and path-like tokens are scanned (AST for Python; token regex for
notebook markdown and README), not ordinary prose such as 'unit tests'."""
import ast
import io
import json
import re
import zipfile

import pandas as pd
import pytest

import build_inputs as BI
import nbtools
from conftest import RUN, HERE

MARKER = "te" + "st"
HELD = re.compile(rf"(^|[_\-./])({MARKER}|frozen_{MARKER}|{MARKER}s?_set|held_?out)([_\-./]|$)", re.IGNORECASE)
FILELIKE = re.compile(rf"[\w./\-]*{MARKER}[\w./\-]*\.(csv|npz|npy|json|parquet|pt|zip|txt)\b", re.IGNORECASE)
SCAN = sorted((RUN / "scripts").glob("*.py")) + sorted(HERE.glob("*.py")) + sorted((HERE / "real_torch").glob("*.py"))


def string_constants(source: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def offending(source: str):
    bad = []
    for s in string_constants(source):
        if s.strip().lower() == MARKER:
            bad.append(s)
        elif len(s) < 300 and not re.search(r"\s", s) and (HELD.search(s) or FILELIKE.search(s)):
            bad.append(s)
    return bad


@pytest.mark.parametrize("path", SCAN, ids=lambda p: p.name)
def test_no_python_file_names_a_held_out_partition(path):
    if path.name == "test_no_held_out.py":
        pytest.skip("this file builds the marker; scanned by the self-test below")
    assert offending(path.read_text()) == [], path


def test_the_scanner_catches_what_it_should():
    assert offending(f"x = 'inputs/{MARKER}.csv'")
    assert offending(f"x = '{MARKER}'")
    assert offending(f"x = 'catalogue_binary_class_{MARKER}.csv'")
    assert offending(f"x = 'frozen_{MARKER}_rows'")
    assert offending(f"open('{MARKER}_partition.npz')")
    assert not offending("x = 'train'; y = 'validation'; z = 'a long sentence mentioning unit tests of the pipeline'")


def test_every_path_the_builder_reads_is_a_train_validation_or_reference_file():
    for key, path in BI.SOURCES.items():
        assert not HELD.search(path.name) and not FILELIKE.search(path.name), (key, path)
    # the two class files read per task are train and validation only
    assert {k for k in BI.SOURCES if k.startswith(("binary_train", "binary_validation"))} == {"binary_train", "binary_validation"}


def test_notebook_code_cells_contain_no_held_out_file_literal(real_notebook):
    for src in nbtools.code_cells(real_notebook):
        if src.startswith("#@title"):                       # the base64 payload
            continue
        assert offending(src) == []
        assert "partition == 'te" + "st'" not in src and "partition == \"te" + "st\"" not in src


def held_out_file_tokens(text: str):
    """Whitespace-separated tokens whose BASENAME is a held-out-looking data file, or that go through a directory called exactly like the held-out partition
    (a directory called 'tests/' or a script called 'test_x.py' is fine)."""
    bad = []
    for tok in re.split(r"[\s`'\"()\[\],;]+", text):
        parts = tok.rstrip(".").split("/")
        base = parts[-1]
        in_held_dir = len(parts) > 1 and any(re.fullmatch(rf"({MARKER}|frozen_{MARKER}|held_?out)", d, re.IGNORECASE) for d in parts[:-1])
        if re.fullmatch(rf"[\w.\-]*{MARKER}[\w.\-]*\.(csv|npz|npy|json|parquet|pt|zip|txt)", base, re.IGNORECASE) or in_held_dir:
            bad.append(tok)
    return bad


def test_notebook_markdown_and_readme_name_no_held_out_file(real_notebook):
    texts = nbtools.markdown_cells(real_notebook)
    readme = RUN / "README.md"
    if readme.exists():
        texts.append(readme.read_text())
    for t in texts:
        assert held_out_file_tokens(t) == []
    assert held_out_file_tokens(f"see inputs/{MARKER}_rows.csv and x/{MARKER}/y.csv") == [f"inputs/{MARKER}_rows.csv", f"x/{MARKER}/y.csv"]
    assert held_out_file_tokens("tests/golden/mlp_trajectory.npz and tests.log and tests/test_real_reference_reproduction.py") == []


def test_the_notebook_only_selects_train_and_validation_partitions(real_notebook):
    body = "\n".join(nbtools.code_cells(real_notebook)[1:])
    assert re.findall(r"""partition\s*(?:==|\.eq\()\s*\(?["'](\w+)["']""", body) and set(re.findall(r"""partition\s*(?:==|\.eq\()\s*\(?["'](\w+)["']""", body)) <= {"train", "validation"}
    assert 'set(joined.partition) == {"train", "validation"}' in body


def test_real_bundle_member_names_and_partitions_are_train_validation_only():
    path = RUN / BI.BUNDLE_NAME
    if not path.exists():
        pytest.skip("bundle not built")
    with zipfile.ZipFile(path) as z:
        assert not any(HELD.search(n) for n in z.namelist())
        rows = pd.read_csv(io.BytesIO(z.read("class_rows.csv")))
        prov = json.loads(z.read("provenance.json"))
    assert set(rows.partition) == {"train", "validation"}
    assert not any(HELD.search(k) or FILELIKE.search(k) for k in prov["source_sha256"]), "a source path names a held-out file"
