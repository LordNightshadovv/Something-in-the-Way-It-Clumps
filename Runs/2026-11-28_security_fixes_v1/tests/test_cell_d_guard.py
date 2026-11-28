"""S3: cell_D_neural non-overwrite guard, FROZEN.json record, and validation-only extended metrics."""
import builtins
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, load_by_path, sha256

CELL = ROOT / "Runs" / "2026-11-21_cell_D_neural"
ev = load_by_path("cell_d_evaluate_for_test", CELL / "evaluate.py")
ext = load_by_path("cell_d_extended_for_test", CELL / "extended_validation_metrics.py")


def _populate(directory, names):
    directory.mkdir(parents=True, exist_ok=True)
    for n in names:
        (directory / n).write_text("saved result\n")


@pytest.mark.parametrize("name", list(ev.OUTPUT_NAMES))
def test_default_run_refuses_if_any_single_output_exists(tmp_path, name):
    _populate(tmp_path, [name])
    with pytest.raises(SystemExit, match="refusing to run"):
        ev.resolve_output_dir(None, default=tmp_path)
    assert (tmp_path / name).read_text() == "saved result\n"


def test_default_run_allowed_only_when_no_output_exists(tmp_path):
    _populate(tmp_path, ["train.py", "regression_trials.csv", "regression_winner.npz"])
    assert ev.resolve_output_dir(None, default=tmp_path) == tmp_path


def test_dangling_symlink_counts_as_existing(tmp_path):
    os.symlink(tmp_path / "nowhere", tmp_path / "metrics.csv")
    with pytest.raises(SystemExit):
        ev.resolve_output_dir(None, default=tmp_path)


def test_force_new_output_dir_must_be_new_and_different(tmp_path):
    frozen = tmp_path / "frozen"
    _populate(frozen, ev.OUTPUT_NAMES)
    existing = tmp_path / "already"
    existing.mkdir()
    with pytest.raises(SystemExit, match="NEW directory"):
        ev.resolve_output_dir(existing, default=frozen)
    with pytest.raises(SystemExit):
        ev.resolve_output_dir(frozen, default=frozen)
    new = tmp_path / "new" / "out"
    assert ev.resolve_output_dir(new, default=frozen) == new and new.is_dir()
    assert all((frozen / n).read_text() == "saved result\n" for n in ev.OUTPUT_NAMES)


def test_write_new_csv_never_overwrites(tmp_path):
    path = tmp_path / "metrics.csv"
    ev.write_new_csv(pd.DataFrame({"a": [1]}), path)
    with pytest.raises(FileExistsError):
        ev.write_new_csv(pd.DataFrame({"a": [2]}), path)
    assert pd.read_csv(path).a.tolist() == [1]


def test_the_real_results_directory_is_refused_without_touching_any_data():
    present = ev.existing_outputs(CELL)
    assert present == list(ev.OUTPUT_NAMES)                  # metrics.csv and the six {task}_{part}.csv are all there
    with pytest.raises(SystemExit):
        ev.resolve_output_dir(None)                          # default = the real directory


def test_cli_refuses_before_loading_any_data_and_leaves_files_byte_identical(tmp_path):
    root = tmp_path / "Runs"
    neural = root / "2026-11-21_cell_D_neural"
    bench = root / "2026-11-21_week9_maruccia" / "scripts"
    bench.mkdir(parents=True)
    (bench / "data.py").write_text("def load_split(*a, **k):\n    raise RuntimeError('DATA LOADED')\n")
    neural.mkdir()
    shutil.copy(CELL / "evaluate.py", neural / "evaluate.py")
    _populate(neural, ["metrics.csv", "presence_test.csv"])
    before = {p.name: sha256(p) for p in neural.iterdir()}
    run = subprocess.run([sys.executable, "-B", str(neural / "evaluate.py")], capture_output=True, text=True)
    assert run.returncode != 0 and "refusing to run" in run.stderr and "DATA LOADED" not in run.stderr
    assert {p.name: sha256(p) for p in neural.iterdir()} == before
    new = tmp_path / "scored_again"
    run = subprocess.run([sys.executable, "-B", str(neural / "evaluate.py"), "--force-new-output-dir", str(new)], capture_output=True, text=True)
    assert new.is_dir() and list(new.iterdir()) == []            # created; this stub environment has no winner files, so it stops there
    assert {p.name: sha256(p) for p in neural.iterdir()} == before


def test_frozen_json_matches_the_files():
    frozen = json.loads((CELL / "FROZEN.json").read_text())
    pre = frozen["pre_change_sha256"]
    assert len(pre) == 15 and "evaluate.py" in pre
    for name, digest in pre.items():
        if name != "evaluate.py":
            assert sha256(CELL / name) == digest, name
    post = frozen["post_change"]["evaluate.py"]
    assert post["original_sha256"] == pre["evaluate.py"] and post["edited_sha256"] == sha256(CELL / "evaluate.py")
    assert post["edited_sha256"] != post["original_sha256"]
    for name, digest in frozen["added_2026_11_28_sha256"].items():
        assert sha256(CELL / name) == digest, name


def test_extended_metrics_file_is_reproduced_from_validation_files_only(monkeypatch):
    opened = []
    real_read_csv = pd.read_csv

    def guarded_read_csv(path, *a, **k):
        opened.append(str(path))
        assert "_test" not in os.path.basename(str(path)), f"test file opened: {path}"
        return real_read_csv(path, *a, **k)

    monkeypatch.setattr(ext.pd, "read_csv", guarded_read_csv)
    fresh = ext.compute(CELL)
    assert sorted(os.path.basename(p) for p in opened) == ["classification_validation.csv", "presence_validation.csv", "regression_validation.csv"]
    saved = real_read_csv(CELL / "metrics_extended_validation.csv")
    assert set(saved.split) == {"validation"}
    pd.testing.assert_frame_equal(saved.drop(columns=["label_rule"]).reset_index(drop=True),
                                  fresh.drop(columns=["label_rule"]).reset_index(drop=True), check_dtype=False, rtol=1e-12, atol=1e-12)
    # parity with the pre-existing metrics.csv (validation rows)
    old = real_read_csv(CELL / "metrics.csv").query("split == 'validation'")
    m = old.merge(saved, on=["task", "split", "model"], suffixes=("_old", "_new"))
    for col in ("accuracy", "log_loss", "AP", "RMSE", "MAE", "mixed_MAE"):
        a, b = m[col + "_old"], m[col + "_new"]
        assert ((a.isna() & b.isna()) | ((a - b).abs() < 1e-12)).all(), col


def test_threshold_rule_is_strictly_greater_than_half():
    row = ext.classification_row([0, 1, 1, 0], [0.5, 0.5, 0.9, 0.1])          # exact 0.5 is NOT positive (sklearn convention)
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 0, 1, 2)
    assert row["class1_recall"] == 0.5 and abs(row["macro_f1"] - ((0.8 + 2 / 3) / 2)) < 1e-12
