"""D6: path containment uses `Path.resolve().is_relative_to`, never a string prefix (`startswith(str(base))`)."""
import ast
from pathlib import Path

import pytest

import tfc_week9 as W

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x\n")
    return path


def test_the_sibling_directory_that_shares_a_string_prefix_is_not_inside_base(tmp_path):
    base = tmp_path / "sweep"
    sibling = _touch(tmp_path / "sweep-evil" / "presence_lightgbm_original_42.csv")
    assert str(sibling).startswith(str(base))                         # the string-prefix test would call it "inside"
    assert not sibling.resolve().is_relative_to(base.resolve())
    W.refuse_held_out_name(sibling, base)                             # judged by its own (clean) name: accepted, and no crash
    with pytest.raises(PermissionError):
        W.refuse_held_out_name(tmp_path / "sweep-evil" / "y_test_buffer_0arcmin.csv", base)


def test_a_marker_below_base_is_refused_but_one_in_the_base_name_itself_is_not(tmp_path):
    base = tmp_path / "cell_D_frozen_test_v1"                         # the base directory's own name is not what is judged
    W.refuse_held_out_name(_touch(base / "presence_lightgbm_original_42.csv"), base)
    with pytest.raises(PermissionError):
        W.refuse_held_out_name(_touch(base / "frozen_test_v1" / "a.csv"), base)       # a directory below base carries the marker
    with pytest.raises(PermissionError):
        W.refuse_held_out_name(_touch(base / "presence_test.csv"), base)


def test_dot_dot_and_symlinks_cannot_hide_a_held_out_name(tmp_path):
    base = tmp_path / "sweep"
    target = _touch(tmp_path / "elsewhere" / "presence_test.csv")
    base.mkdir()
    link = base / "innocent.csv"
    link.symlink_to(target)
    with pytest.raises(PermissionError):                              # the link's own name is clean, its target is not
        W.refuse_held_out_name(link, base)
    with pytest.raises(PermissionError):
        W.refuse_held_out_name(base / ".." / "elsewhere" / "presence_test.csv", base)
    clean = _touch(tmp_path / "elsewhere" / "presence_lightgbm_original_42.csv")
    inside = base / "ok.csv"
    inside.symlink_to(clean)
    W.refuse_held_out_name(inside, base)


def test_sweep_files_still_lists_the_real_validation_files_and_refuses_marked_ones():
    for task in ("presence", "binary_class"):
        files = W.sweep_files(task)
        assert len(files) > 0
        for family, setting, seed, path in files:
            assert path.exists() and "test" not in path.name


def test_no_script_decides_containment_with_a_string_prefix():
    """No `<expr>.startswith(str(...))` / `startswith(<path>)` containment test in any script (AST scan, docstrings ignored)."""
    offenders = []
    for path in sorted(SCRIPTS.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "startswith"
                    and node.args and isinstance(node.args[0], ast.Call) and getattr(node.args[0].func, "id", "") == "str"):
                offenders.append((path.name, node.lineno))
    assert offenders == []
