"""Held-out discipline: no script, module or notebook cell of this run names a held-out partition file, and the input zip holds only
train / validation rows.  The marker is assembled from two pieces so that this file does not trip its own scan."""
import ast
import hashlib
import json
import re
import shutil
import zipfile

import pandas as pd
import pytest

from conftest import RUN, CODE, ROOT, HAVE_REPO

MARKER = "te" + "st"
HELD = re.compile(rf"(^|[_\-./])({MARKER}|frozen_{MARKER})([_\-./]|$)", re.IGNORECASE)
SCAN_FILES = sorted(CODE.glob("*.py")) + [RUN / "build_inputs.py", RUN / "run_notebook_local.py"] + sorted((RUN / "tools").glob("*.py"))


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
    nb = json.loads((RUN / "Catalogue_MeanClass_Ablation.ipynb").read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_scanner_detects_a_held_out_reference():
    assert offending_literals(f'p = "{MARKER}_buffer_0arcmin.csv"')
    assert offending_literals(f'p = "outputs/{MARKER}_buffer_5arcmin.csv"')
    assert offending_literals(f'part = "{MARKER}"')
    assert offending_literals(f'p = "frozen_{MARKER}_v1/x.csv"')
    assert offending_literals(f'p = "Runs/2026-11-30_{MARKER}_scoring_v1/outputs/{MARKER}_run/x.csv"')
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
    for p in sorted(CODE.glob("*.py")):
        text = p.read_text()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Attribute) and node.attr in ("rglob", "iterdir", "listdir", "scandir"):
                # the only listings in the shipped code: `zip_outputs` packing, and `prepare_output_dir` checking, the notebook's own outputs folder (revision 2)
                assert p.name == "abl_pipeline_mc.py" and ast.get_source_segment(text, node.value) == "out_dir", f"{p.name} lists a directory ({node.attr})"
    pipeline = (CODE / "abl_pipeline_mc.py").read_text()
    assert 'PARTITIONS = ("train", "validation")' in pipeline


def test_the_pipeline_reads_only_the_input_directory():
    """`load_inputs` opens named members of the extracted zip only; the pipeline lists one directory only: its own outputs folder, when packing the results
    (`zip_outputs`) and when checking that it starts empty (`prepare_output_dir`, plan revision 2)."""
    text = (CODE / "abl_pipeline_mc.py").read_text()
    listed = [ast.get_source_segment(text, n.value) for n in ast.walk(ast.parse(text))
              if isinstance(n, ast.Attribute) and n.attr in ("glob", "rglob", "iterdir", "listdir", "scandir", "walk") and not
              (isinstance(n.value, ast.Name) and n.value.id in ("os", "ast"))]
    assert listed == ["out_dir", "out_dir"], listed
    assert "os.listdir" not in text and "os.walk" not in text


def test_zip_holds_only_train_and_validation_rows(built_zip):
    allowed = re.compile(r"^(receipt\.json|plan\.json|data/mean_class_(train|validation)\.csv|"
                         r"reference/round2_reference\.json|reference/round2_full_validation_predictions\.csv|code/[A-Za-z0-9_]+\.py)$")
    with zipfile.ZipFile(built_zip) as z:
        names = z.namelist()
        assert names and all(allowed.match(n) for n in names)
        assert not [n for n in names if HELD.search(n)]
        receipt = json.loads(z.read("receipt.json"))
        assert receipt["partitions_present"] == ["train", "validation"]
        for n in names:
            if n.startswith("data/"):
                part = n.split("_")[-1].replace(".csv", "")
                df = pd.read_csv(z.open(n), dtype=str)
                assert set(df["partition"]) == {part} and part in ("train", "validation")
        up = " ".join(receipt["upstream_sources"])
        assert not HELD.search(up.replace(" ", "\n")) and f"{MARKER}_" not in up       # no upstream source of the receipt is a held-out file
        ref = pd.read_csv(z.open("reference/round2_full_validation_predictions.csv"), dtype={"clump_id": str})
        val = set(pd.read_csv(z.open("data/mean_class_validation.csv"), dtype={"clump_id": str}).clump_id)
        assert set(ref["clump_id"]) == val and len(ref) == 436


def test_load_inputs_refuses_a_partition_column_with_a_held_out_value(synth_dir, tmp_path):
    import abl_pipeline_mc as P
    d = tmp_path / "x"
    shutil.copytree(synth_dir, d)
    f = d / "data" / "mean_class_validation.csv"
    df = pd.read_csv(f, dtype=str)
    df.loc[0, "partition"] = MARKER
    df.to_csv(f, index=False)
    rec = json.loads((d / "receipt.json").read_text())
    rec["files"]["data/mean_class_validation.csv"]["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()   # a forged-consistent receipt
    (d / "receipt.json").write_text(json.dumps(rec))
    with pytest.raises(P.InputError):
        P.load_inputs(d)


def test_zip_member_check_refuses_a_foreign_member(tmp_path, synth_zip):
    import abl_pipeline_mc as P
    out = tmp_path / "bad.zip"
    with zipfile.ZipFile(synth_zip) as zin, zipfile.ZipFile(out, "w") as zout:
        for n in zin.namelist():
            zout.writestr(n, zin.read(n))
        zout.writestr(f"data/{MARKER}_buffer_0arcmin.csv", "clump_id\n1\n")
    with pytest.raises(P.InputError):
        P.verify_zip_members(out)


def test_test_conftest_guard_is_installed_and_names_only_the_allowed_fit():
    """The guard that keeps every other fit off real data is part of the tests: it must exist and allow exactly one (feature set, model, seed)."""
    src = (RUN / "tests" / "conftest.py").read_text()
    assert 'fs == "full" and model == "rf_regressor" and seed == 42' in src and "RealDataFitForbidden" in src
    import conftest
    assert conftest.REAL_IDS and conftest.REAL_COMPONENTS or not conftest.HAVE_REPO


def test_no_test_run_source_lists_an_upstream_directory():
    """The tests themselves never list a directory of the repository (the upstream data folders hold held-out files next to the train / validation ones):
    every file they read is named explicitly.  Listing a temporary synthetic directory or this run's own folders is fine."""
    upstream = ("ROOT", "BUNDLE", "PT10", "SPATIAL", "Runs", "R2", "HARNESS")
    for p in sorted((RUN / "tests").glob("test_*.py")):
        src = p.read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Attribute) and node.attr in ("rglob", "iterdir", "listdir", "scandir", "glob"):
                seg = ast.get_source_segment(src, node.value) or ""
                assert not any(u in seg for u in upstream), f"{p.name} lists an upstream directory: {seg}.{node.attr}"
