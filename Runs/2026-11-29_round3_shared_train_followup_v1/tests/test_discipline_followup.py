"""Test-data discipline of the shared-train follow-up: no script or test of this run can unlock or open a held-out file.

Static scan (pattern of the frozen runs' discipline tests; the forbidden fragments are built by concatenation so that this file does not contain
them), the membership reader's refusals, and the partitions named in the saved cohort file.
"""
import ast
import re
from pathlib import Path

import pandas as pd
import pytest

import st_lib as S

RUN = Path(__file__).resolve().parents[1]
HELD = "te" + "st"
FRAGMENTS = ["allow_" + HELD, "y_" + HELD, "ids_" + HELD, HELD + "_buffer", "X_" + HELD, "cutouts_" + HELD, "labels_" + HELD, "frozen_" + HELD,
             "_" + HELD + ".csv", "_" + HELD + ".npz", "diagnostics_" + HELD]


def _files():
    fs = sorted((RUN / "scripts").glob("*.py")) + sorted((RUN / "tests").glob("*.py"))
    assert len(fs) >= 8
    return fs


def literal_hits(source: str):
    """Line numbers of string constants equal to the held-out partition name outside docstrings."""
    tree = ast.parse(source)
    docs = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant):
            docs.add(id(body[0].value))
    return [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == HELD and id(n) not in docs]


def test_no_script_names_a_held_out_file_or_flag():
    for p in _files():
        t = p.read_text()
        for frag in FRAGMENTS:
            assert frag not in t, (p.name, frag)
        assert re.search(r"partition\s*=\s*[\"']" + HELD + r"[\"']", t) is None, p.name
        assert literal_hits(t) == [] or p.name == "test_discipline_followup.py", (p.name, literal_hits(t))
        # the data sources of this run: the tfc / v2 guards, not a path built from a partition variable of unknown origin
        assert "load_" + "split(" not in t, p.name


def test_the_scanner_catches_violations():
    assert literal_hits(f"p = {HELD!r}\ndef f():\n    return p == {HELD!r}") == [1, 3]
    assert literal_hits(f'"""the {HELD} partition"""\nx = 1') == []


def test_membership_reader_refuses_other_partitions(tmp_path):
    good = pd.DataFrame({"sample": ["B"], "task": ["presence"], "partition": ["train"], "clump_id": ["1"]})
    bad = good.assign(partition=[HELD])
    pg, pb = tmp_path / "g.csv", tmp_path / "b.csv"
    good.to_csv(pg, index=False)
    bad.to_csv(pb, index=False)
    assert len(S.read_membership(pg, check_hash=False)) == 1
    with pytest.raises(S.CohortError):
        S.read_membership(pb, check_hash=False)
    with pytest.raises(S.CohortError):                      # an edited membership file fails its receipt
        S.read_membership(pg, check_hash=True)
    with pytest.raises(S.CohortError):
        S.cohort_ids(good, "B", "presence", HELD)


def test_the_real_membership_has_the_receipt_and_only_train_and_validation():
    m = S.read_membership()
    assert set(m.partition) == {"train", "validation"}
    for (sample, task), (ntr, nva) in S.COHORT_SIZES.items():
        assert len(S.cohort_ids(m, sample, task, "train")) == ntr and len(S.cohort_ids(m, sample, task, "validation")) == nva


def test_saved_cohort_file_names_only_train_and_validation():
    p = RUN / "outputs/cohort/cohort_rows.csv"
    if not p.exists():
        pytest.skip("cohort_rows.csv not copied back yet")
    c = pd.read_csv(p)
    assert set(c.partition) == {"train", "validation"}


def test_no_file_of_the_frozen_runs_is_written_by_these_scripts():
    """The scripts write only below this run (outputs/) or an explicit --out; none hard-codes a path inside the frozen runs as an output."""
    for p in (RUN / "scripts").glob("*.py"):
        t = p.read_text()
        for frozen in ("Runs/2026-11-28_image_probe_v2", "Runs/2026-11-28_tabular_fair_comparison_v1"):
            for m in re.finditer(r"(to_csv|write_text|write_json|savez|open\([^)]*[\"']w)", t):
                line = t[t.rfind("\n", 0, m.start()) + 1:t.find("\n", m.start())]
                assert frozen not in line, (p.name, line)
