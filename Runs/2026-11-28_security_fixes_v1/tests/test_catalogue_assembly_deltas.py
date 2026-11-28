"""S4: explicit expected deltas in the patched catalogue_assembly (the dynamic overwrite is gone)."""
import ast
import json
import types

import pandas as pd
import pytest

from conftest import PATCHED, ROOT, load_by_path
import catalogue_assembly as CA

IMG = ROOT / "Runs" / "2026-11-27_image_cutouts_v2" / "outputs" / "catalogue_inputs"


def test_expected_constants_equal_the_saved_summaries():
    v2 = json.loads((ROOT / "Runs/2026-11-21_model_ready_assembly_v2/outputs/assembly_summary.json").read_text())
    nov = v2["rows_by_partition"]
    assert CA.EXPECTED["november_v2"]["ids"]["train"] == set(nov["train_buffer_0arcmin"]["zero_to_null_clump_ids"])
    assert CA.EXPECTED["november_v2"]["ids"]["validation"] == set(nov["validation_buffer_0arcmin"]["zero_to_null_clump_ids"])
    for sample in "ABC":
        summary = json.loads((IMG / sample / "assembly_summary.json").read_text())
        counts = summary["v3_1_affected_clumps_in_partition"]               # saved count field (test number taken from here)
        for buffer in (0, 1, 5):
            for section in ("train", "validation", "test"):
                assert counts[f"{section}_buffer_{buffer}arcmin"] == CA.EXPECTED[sample]["counts"][section]
        for section in ("train", "validation"):                             # id lists are read for train / validation only
            ids = summary["rows_by_partition"][f"{section}_buffer_0arcmin"]["zero_to_null_clump_ids"]
            assert set(ids) == CA.EXPECTED[sample]["ids"][section]
    assert CA.EXPECTED["A"]["counts"] == {"train": 2, "validation": 5, "test": 5}


def test_unexpected_drop_or_swap_fails_the_assertion():
    exp = CA.EXPECTED["B"]
    CA.check_expected_affected("train_buffer_0arcmin", {"21187", "23031"}, exp)
    CA.check_expected_affected("validation_buffer_0arcmin", {"5095", "7882", "7930", "7934", "8468"}, exp)
    with pytest.raises(CA.UnexpectedAffectedClumps, match="4 v3.1-affected clumps, expected 5"):
        CA.check_expected_affected("validation_buffer_0arcmin", {"5095", "7882", "7930", "7934"}, exp)       # silent drop of one
    with pytest.raises(CA.UnexpectedAffectedClumps):
        CA.check_expected_affected("validation_buffer_0arcmin", {"5095", "7882", "7930", "7934", "5044"}, exp)  # right count, wrong ids
    with pytest.raises(CA.UnexpectedAffectedClumps):
        CA.check_expected_affected("validation_buffer_0arcmin", {"5095", "7882", "7930", "7934", "8468", "5044"}, exp)
    with pytest.raises(CA.UnexpectedAffectedClumps, match="expected 5") as e:
        CA.check_expected_affected("test_buffer_0arcmin", {"a", "b", "c"}, exp)
    assert "a" not in str(e.value).replace("affected", "").replace("expected", "").replace("clumps", "").replace("test_buffer_0arcmin", "")  # ids not listed
    CA.check_expected_affected("test_buffer_0arcmin", set("abcde"), exp)                              # count only; ids not enumerated


class _Stub:
    """Stand-ins for the v1/v2 assembly modules: revise_partition repeats v2's own delta assertion."""

    def __init__(self, affected):
        self.affected = affected
        self.EXPECTED_SPLIT_DELTAS = {"train": 2, "validation": 6, "test": 5}
        self.revised = []

    def require_key(self, *a):
        pass

    def require(self, cond, msg):
        assert cond, msg

    def validate_split_sets(self, *a):
        pass

    def read_label_revision(self):
        return {}, set(self.affected), {}

    def revise_partition(self, stage, stem, labels, affected, counts):
        section = stem.split("_buffer_")[0]
        changed = set(self._ids[stem]) & affected
        assert len(changed) == self.EXPECTED_SPLIT_DELTAS[section], "v2 delta assertion"
        self.revised.append(stem)
        return {"rows": len(self._ids[stem])}


def _run(monkeypatch, tmp_path, partitions_ids, expected):
    all_affected = {"21187", "23031", "5044", "5095", "7882", "7930", "7934", "8468", "t1", "t2", "t3", "t4", "t5"}   # t1-t5: synthetic test-partition ids
    stub = _Stub(all_affected)
    stub._ids = partitions_ids
    monkeypatch.setattr(CA, "_A1", stub)
    monkeypatch.setattr(CA, "_A2", stub)
    monkeypatch.setattr(CA, "write_partition", lambda vi, out, stem, src: {"rows": len(src)})
    vi = types.SimpleNamespace(source_ids=sorted({i for ids in partitions_ids.values() for i in ids}))
    parts = {stem: pd.DataFrame({"clump_id": ids}) for stem, ids in partitions_ids.items()}
    vi.id_to_order = {i: k for k, i in enumerate(vi.source_ids)}
    # partitions must be in parent-table order for the structural check of the original; use the stub's order
    for stem in parts:
        parts[stem] = parts[stem].iloc[sorted(range(len(parts[stem])), key=lambda k: vi.id_to_order[parts[stem].clump_id.iloc[k]])].reset_index(drop=True)
        stub._ids[stem] = parts[stem].clump_id.tolist()
    return stub, CA.assemble_sets(vi, parts, tmp_path, expected=expected)


GOOD = {"train_buffer_0arcmin": ["21187", "23031", "x1"], "validation_buffer_0arcmin": ["5095", "7882", "7930", "7934", "8468", "x2"],
        "test_buffer_0arcmin": ["t1", "t2", "t3", "t4", "t5", "x3"]}


def test_assemble_sets_accepts_the_expected_partitions(monkeypatch, tmp_path):
    stub, out = _run(monkeypatch, tmp_path, {k: list(v) for k, v in GOOD.items()}, CA.EXPECTED["B"])
    assert out["affected_in_partition"] == {"train_buffer_0arcmin": 2, "validation_buffer_0arcmin": 5, "test_buffer_0arcmin": 5}
    assert stub.EXPECTED_SPLIT_DELTAS == {"train": 2, "validation": 6, "test": 5}          # a2's constants restored


def test_assemble_sets_rejects_an_unexpected_drop_before_revision(monkeypatch, tmp_path):
    dropped = {k: list(v) for k, v in GOOD.items()}
    dropped["validation_buffer_0arcmin"].remove("8468")                                      # an extra clump silently disappears
    with pytest.raises(CA.UnexpectedAffectedClumps):
        stub = _run(monkeypatch, tmp_path, dropped, CA.EXPECTED["B"])
    assert "validation_buffer_0arcmin" not in CA._A2.revised                                  # revise_partition never ran for the bad partition
    assert CA._A2.EXPECTED_SPLIT_DELTAS == {"train": 2, "validation": 6, "test": 5}


def test_the_original_dynamic_overwrite_would_have_accepted_that_drop(monkeypatch, tmp_path):
    """Documents the tautology: setting EXPECTED_SPLIT_DELTAS to the observed count makes v2's assertion pass for any drop."""
    stub = _Stub({"5095", "7882"})
    stub._ids = {"validation_buffer_0arcmin": ["5095"]}
    stub.EXPECTED_SPLIT_DELTAS["validation"] = len({"5095"} & stub.affected)                  # what the original did
    stub.revise_partition(None, "validation_buffer_0arcmin", {}, stub.affected, {})
    assert stub.revised == ["validation_buffer_0arcmin"]


def test_assemble_sets_requires_an_explicit_expectation(monkeypatch, tmp_path):
    with pytest.raises(TypeError, match="explicit"):
        CA.assemble_sets(types.SimpleNamespace(), {}, tmp_path)


def test_patched_source_has_no_dynamic_overwrite():
    def delta_assignments(path):
        tree = ast.parse(path.read_text())
        return [ast.dump(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript)
                and getattr(n.targets[0].value, "attr", "") == "EXPECTED_SPLIT_DELTAS"]
    patched = delta_assignments(PATCHED / "image_cutouts_v2" / "catalogue_assembly.py")
    original = delta_assignments(ROOT / "Runs" / "2026-11-27_image_cutouts_v2" / "scripts" / "catalogue_assembly.py")
    assert any("n_aff" in d for d in original)                          # the original assigned the observed count
    assert patched and not any("n_aff" in d or "present" in d for d in patched)
    assert any("expected" in d for d in patched)
