"""Static and runtime discipline: no test partition is named or opened, the default save paths are the round-2 model dirs, no pickles in npz."""
import ast
import builtins
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import r2s_common as C
from conftest import REPO, RUN, SCRIPTS, needs_repo, load_script
import synth

ALLOWED_CONSTANTS = {"test_partition_opened"}        # the manifest key that records that the partition was NOT opened


def _string_constants(path: Path):
    tree = ast.parse(path.read_text())
    doc_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) and isinstance(b[0].value.value, str):
                doc_ids.add(id(b[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            yield node.value


def test_no_script_names_a_test_partition():
    """No string constant (outside docstrings) of any save-run script contains a lowercase 'test' token such as 'test', 'x_test.csv'."""
    bad = []
    for p in sorted(SCRIPTS.glob("*.py")):
        if p.name == "r2s_common.py":
            continue                                   # holds the guard itself (its regex and messages); tested below
        for s in _string_constants(p):
            if C._TEST_TOKEN.search(s) and s not in ALLOWED_CONSTANTS and "TEST ONLY" not in s:
                bad.append((p.name, s[:80]))
    assert not bad, bad


def test_guard_helpers():
    assert C.assert_partition("train") == "train" and C.assert_partition("validation") == "validation"
    with pytest.raises(ValueError):
        C.assert_partition("test")
    for name in ("catalogue_presence_test.csv", "test.csv", "x-test-y.csv", "TEST_split.csv"):
        with pytest.raises(ValueError):
            C.refuse_test_path(Path("/tmp") / name)
    for name in ("catalogue_presence_train.csv", "latest_validation.csv", "contest.csv", "tests.csv"):
        C.refuse_test_path(Path("/tmp") / name)       # 'latest', 'contest', 'tests' contain the letters but not the token
    import pandas as pd
    members = pd.DataFrame({"sample": ["B"], "task": ["presence"], "partition": ["test"], "clump_id": ["1"]})
    with pytest.raises(ValueError):
        C.check_membership_partitions(members)


@needs_repo
def test_partitions_come_from_the_round2_common_module():
    assert tuple(C.cr_common().PARTITIONS) == ("train", "validation") == C.partitions()


def test_default_save_targets_are_the_round2_model_dirs():
    assert C.DEFAULT_CATALOGUE_DIR.as_posix().endswith("Models/round2_shared_clumps_2026-11-27/catalogue")
    assert C.DEFAULT_PROBE_DIR.as_posix().endswith("Models/round2_shared_clumps_2026-11-27/image_probe_v1")
    src1 = (SCRIPTS / "01_catalogue_save.py").read_text()
    src2 = (SCRIPTS / "02_probe_save.py").read_text()
    assert 'ap.add_argument("--out", default=str(C.DEFAULT_CATALOGUE_DIR)' in src1
    assert 'ap.add_argument("--out", default=str(C.DEFAULT_PROBE_DIR)' in src2


def test_scripts_hold_no_write_target_under_the_original_runs_or_round1_models():
    """No string constant of a script points at Models/round1*, Model Backups, or a Runs/ directory other than this run's own."""
    for p in sorted(SCRIPTS.glob("*.py")):
        for s in _string_constants(p):
            assert "round1_original" not in s and "Model Backups" not in s, (p.name, s)
            if "Runs/" in s and "round2_save" not in s:
                # reads of original inputs are fine; they appear only as ORIGINAL_LOCATIONS / default input paths, never as --out targets
                assert p.name in ("r2s_common.py", "02_probe_save.py", "03_finalize.py", "00_check_env.py", "01_catalogue_save.py"), (p.name, s)


def test_decoy_test_files_are_never_opened(tmp_path, monkeypatch, cat_mod):
    """Full synthetic catalogue run (random forests only; no LightGBM needed) with decoy '*_test*' files next to the inputs: none is opened."""
    inputs = synth.make_catalogue_inputs(tmp_path / "in")
    opened = []
    real_open = builtins.open

    def spy(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)
    monkeypatch.setattr(builtins, "open", spy)
    rc = cat_mod.main(["--inputs", str(inputs), "--out", str(tmp_path / "models"), "--pred-dir", str(tmp_path / "preds"),
                       "--manifest", str(tmp_path / "m.json"), "--families", "random_forest", "--skip-input-pins"])
    monkeypatch.setattr(builtins, "open", real_open)
    assert rc == 0
    assert any("catalogue_presence_train.csv" in o for o in opened)
    assert not [o for o in opened if "_test" in Path(o).name or Path(o).name.startswith("test")], opened


def test_every_npz_writer_refuses_pickles(tmp_path):
    with pytest.raises(TypeError):
        C.save_npz_nopickle(tmp_path / "x.npz", a=np.array(["a", "b"]))
    with pytest.raises(TypeError):
        C.save_npz_nopickle(tmp_path / "x.npz", a=np.array([{"k": 1}], dtype=object))
    C.save_npz_nopickle(tmp_path / "ok.npz", a=np.arange(3.0), b=np.asarray(2))
    with np.load(tmp_path / "ok.npz", allow_pickle=False) as z:
        assert set(z.files) == {"a", "b"}


def test_refuse_overwrite(tmp_path):
    f = tmp_path / "m.joblib"
    f.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        C.refuse_overwrite([f], overwrite=False)
    C.refuse_overwrite([f], overwrite=True)
    C.refuse_overwrite([tmp_path / "new.joblib"], overwrite=False)
