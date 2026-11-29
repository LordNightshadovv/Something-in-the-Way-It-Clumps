"""Tests of the assembly v3 builder (v3.2 presence labels over the assembly v2 partitions).

Synthetic tests exercise every gate of ``verify_v32_cell``, ``overlay_partition`` and ``verify_v32_receipt`` with
fail-closed cases.  The real-output tests read TRAIN and VALIDATION label files only; for the test partition they compare
file hashes (never label content).  Run them after the builder has published ``outputs/``.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_assembly_v3 as B  # noqa: E402

A2 = B.A2()
OUT = B.RUN / "outputs"
GUARD = [f"g{i}" for i in range(1, 14)]


# ----------------------------------------------------------------------------------------------------------------------
# synthetic label tables
# ----------------------------------------------------------------------------------------------------------------------
def v31_table():
    """a: class-conflict null -> 1 (S3 0 -> 1); b: held + class-conflict null -> 1 (S3 null -> 1); c: already 1; d: zero; g*: UKIDSS-only."""
    ids = ["a", "b", "c", "d", *GUARD]
    n = len(ids)
    frame = pd.DataFrame({"clump_id": ids})
    frame[A2.REASON] = ["conflict", "possible_yso_unresolved;conflict", "", "", *[A2.NO_EVIDENCE] * 13]
    for column in A2.V3_COUNTS:
        frame[column] = ["0"] * n
    frame.loc[2, ["N_I", "N_II", "N_YSO", "N_YSO_held_native"]] = ["1", "1", "2", "2"]
    frame["mean_class"] = ["", "", "1.5", ""] + [""] * 13
    frame["binary_class"] = ["", "", "0", ""] + [""] * 13
    frame[A2.PRESENCE] = ["", "", "1", "0"] + [""] * 13
    frame[A2.S3] = ["0", "", "1", "0"] + [""] * 13
    for column in A2.HISTORICAL_ALTS:
        frame[column] = ["0"] * n
    for column in A2.REVISED_COUNTS:
        frame[column] = ["3"] * n
    return frame.set_index("clump_id")


def v32_table(v31=None):
    v31 = v31_table() if v31 is None else v31
    new = v31.copy()
    new.loc[["a", "b"], A2.PRESENCE] = "1"
    new.loc[["a", "b"], A2.S3] = "1"
    new.loc[["a", "b"], A2.REASON] = ""
    for column in B.CC_COUNTS:
        new[column] = "0"
    new.loc[["a", "b", "c"], "N_conflict_class_entities"] = "1"
    new.loc[["a", "b", "c"], "N_conflict_class_eligible_entities"] = "1"
    new.loc[["a", "b"], "N_YSO_presence"] = "1"
    new.loc["c", "N_YSO_presence"] = "3"
    return new


def transitions_table():
    return pd.DataFrame({
        "clump_id": ["a", "b"], "cell": ["A", "A"],
        "has_detected_yso_v3_1": ["", ""], "has_detected_yso_v3_2": ["1", "1"],
        "presence_null_reason_v3_1": ["conflict", "possible_yso_unresolved;conflict"], "presence_null_reason_v3_2": ["", ""],
        "s3_v3_1": ["0", ""], "s3_v3_2": ["1", "1"], "primary_transition": ["null->1", "null->1"], "s3_transition": ["0->1", "null->1"],
    })


def config():
    return {
        "expected_zero_to_null_clump_ids": GUARD,
        "expected_counts": {"A": {"has_1": 3, "has_0": 1, "null": 13}},
        "expected_transitions": {"A": {"primary_null_to_1": 2, "s3_0_to_1": 1, "s3_null_to_1": 1, "changed_clumps": 2}},
    }


def verify(v31=None, v32=None, transitions=None, cfg=None):
    v31 = v31_table() if v31 is None else v31
    v32 = v32_table(v31) if v32 is None else v32
    return B.verify_v32_cell(v31, v32, transitions_table() if transitions is None else transitions, "A", config() if cfg is None else cfg)


def test_v32_cell_accepts_exactly_the_listed_null_to_one_transitions():
    assert verify() == {"a", "b"}


@pytest.mark.parametrize("clump, column, value, message", [
    ("d", A2.PRESENCE, "1", "transition table"),                                  # 0 -> 1 outside the list
    ("c", A2.PRESENCE, "0", "transition table"),                                  # 1 -> 0
    ("a", A2.PRESENCE, "0", "null -> 1"),                                         # null -> 0 on a listed clump
    ("c", "mean_class", "1.6", "mean_class"),
    ("c", "N_YSO", "3", "N_YSO"),
    ("a", A2.REASON, "conflict", "null reason"),                                  # reason not cleared
    ("b", A2.S3, "0", "S3"),                                                      # S3 null -> 0
    ("g1", A2.PRESENCE, "1", "transition table"),                                 # a UKIDSS-only guard clump flips
    ("a", "N_conflict_class_eligible_entities", "0", "count-eligible"),           # no count-eligible class-conflict entity
])
def test_v32_cell_rejects_unexpected_label_changes(clump, column, value, message):
    new = v32_table()
    new.loc[clump, column] = value
    with pytest.raises(ValueError, match=message):
        verify(v32=new)


def test_v32_cell_rejects_schema_universe_transition_and_count_drift():
    with pytest.raises(ValueError, match="schema"):
        verify(v32=v32_table().drop(columns=["N_YSO_presence"]))
    with pytest.raises(ValueError, match="ID universe"):
        verify(v32=v32_table().iloc[1:])
    with pytest.raises(ValueError, match="transition table"):
        verify(transitions=transitions_table().iloc[:1])
    bad = transitions_table()
    bad.loc[0, "s3_transition"] = "null->1"
    with pytest.raises(ValueError, match="disagrees"):
        verify(transitions=bad)
    cfg = config()
    cfg["expected_counts"]["A"]["has_1"] = 4
    with pytest.raises(ValueError, match="has_1"):
        verify(cfg=cfg)
    cfg = config()
    cfg["expected_transitions"]["A"]["s3_0_to_1"] = 2
    with pytest.raises(ValueError, match="S3 transition counts"):
        verify(cfg=cfg)


def test_v32_cell_keeps_the_ukidss_only_guard_clumps_null():
    new = v32_table()
    new.loc["g2", A2.REASON] = "conflict"
    with pytest.raises(ValueError):
        verify(v32=new)
    cfg = config()
    cfg["expected_zero_to_null_clump_ids"] = GUARD[:12]
    with pytest.raises(ValueError, match="guard"):
        verify(cfg=cfg)


# ----------------------------------------------------------------------------------------------------------------------
# synthetic partitions
# ----------------------------------------------------------------------------------------------------------------------
def write_partition(tmp_path, stem, ids, v31):
    """ids / y / diagnostics of assembly v2 shape for ``ids`` (v3.1 state, all four cells)."""
    old = v31.loc[ids]
    pd.DataFrame({"clump_id": ids, "parent_order": range(len(ids))}).to_csv(tmp_path / f"ids_{stem}.csv", index=False)
    y, diagnostics = {"clump_id": ids}, {"clump_id": ids}
    for cell in A2.CELLS:
        for label in A2.LABEL_VALUES:
            y[f"cell_{cell}__{label}"] = old[label].tolist()
        for task, (label, mask) in A2.TASK_COLUMNS.items():
            y[f"cell_{cell}__{mask}"] = ["True" if v else "False" for v in old[label].ne("")]
        for column in (A2.REASON, *A2.V3_COUNTS, *A2.REVISED_COUNTS):
            diagnostics[f"cell_{cell}__{column}"] = old[column].tolist()
    pd.DataFrame(y).to_csv(tmp_path / f"y_{stem}.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(tmp_path / f"diagnostics_{stem}.csv", index=False)


def tables():
    v31, v32 = v31_table(), v32_table()
    return {c: v31 for c in A2.CELLS}, {c: v32 for c in A2.CELLS}, {c: {"a", "b"} for c in A2.CELLS}


def test_overlay_applies_only_the_presence_change_and_appends_the_new_counts(tmp_path):
    labels31, labels32, changed = tables()
    stem = "train_buffer_0arcmin"
    write_partition(tmp_path, stem, ["a", "c", "d", "g1"], labels31["A"])
    before_y = pd.read_csv(tmp_path / f"y_{stem}.csv", dtype=str, keep_default_na=False)
    before_d = pd.read_csv(tmp_path / f"diagnostics_{stem}.csv", dtype=str, keep_default_na=False)
    counts = B.overlay_partition(tmp_path, stem, labels31, labels32, changed)
    y = pd.read_csv(tmp_path / f"y_{stem}.csv", dtype=str, keep_default_na=False)
    d = pd.read_csv(tmp_path / f"diagnostics_{stem}.csv", dtype=str, keep_default_na=False)
    assert counts["changed_ids"]["A"] == ["a"] and counts["cells"]["A"]["presence_null_to_1"] == 1
    assert counts["cells"]["A"]["s3_0_to_1"] == 1 and counts["cells"]["A"]["s3_null_to_1"] == 0
    assert counts["cells"]["A"]["presence_v3_1"] == {"eligible": 2, "one": 1, "zero": 1, "null": 2}
    assert counts["cells"]["A"]["presence_v3_2"] == {"eligible": 3, "one": 2, "zero": 1, "null": 1}
    assert list(y.columns) == list(before_y.columns)
    for cell in A2.CELLS:
        p = f"cell_{cell}__"
        assert y[p + A2.PRESENCE].tolist() == ["1", "1", "0", ""]
        assert y[p + A2.S3].tolist() == ["1", "1", "0", ""]
        assert y[p + "eligible_presence"].tolist() == ["True", "True", "True", "False"]
        for column in ("mean_class", "binary_class", *A2.HISTORICAL_ALTS, "eligible_mean_class_regression", "eligible_binary_class"):
            assert y[p + column].tolist() == before_y[p + column].tolist()
        assert d[p + A2.REASON].tolist() == ["", "", "", A2.NO_EVIDENCE]
        for column in B.CC_COUNTS:
            assert p + column in d and p + column not in before_d
    assert list(d.columns[: len(before_d.columns)]) == list(before_d.columns)
    assert list(d.columns[len(before_d.columns):]) == [f"cell_{c}__{k}" for c in A2.CELLS for k in B.CC_COUNTS]


def test_overlay_refuses_a_second_application_and_a_base_that_is_not_v3_1(tmp_path):
    labels31, labels32, changed = tables()
    stem = "validation_buffer_0arcmin"
    write_partition(tmp_path, stem, ["a", "b", "d"], labels31["A"])
    B.overlay_partition(tmp_path, stem, labels31, labels32, changed)
    with pytest.raises(ValueError):
        B.overlay_partition(tmp_path, stem, labels31, labels32, changed)
    other = tmp_path / "other"
    other.mkdir()
    write_partition(other, stem, ["a", "b", "d"], labels31["A"])
    y = pd.read_csv(other / f"y_{stem}.csv", dtype=str, keep_default_na=False)
    y.loc[3 - 1, "cell_B__has_detected_yso"] = "1"          # clump d: a label the v3.1 table does not have
    y.to_csv(other / f"y_{stem}.csv", index=False)
    with pytest.raises(ValueError, match="before overlay"):
        B.overlay_partition(other, stem, labels31, labels32, changed)


def test_overlay_rejects_a_mean_class_change_even_on_a_transition_clump(tmp_path):
    labels31, labels32, changed = tables()
    stem = "train_buffer_1arcmin"
    write_partition(tmp_path, stem, ["a", "c"], labels31["A"])
    broken = {c: labels32["A"].copy() for c in A2.CELLS}
    broken["D"].loc["a", "mean_class"] = "1.5"
    with pytest.raises(ValueError, match="mean_class"):
        B.overlay_partition(tmp_path, stem, labels31, broken, changed)


def test_test_partition_failures_withhold_the_message(tmp_path):
    labels31, labels32, changed = tables()
    stem = "test_buffer_0arcmin"
    write_partition(tmp_path, stem, ["a", "d"], labels31["A"])
    broken = {c: labels32["A"].copy() for c in A2.CELLS}
    broken["A"].loc["a", "mean_class"] = "1.5"
    with pytest.raises(RuntimeError, match="withheld by design") as caught:
        B.overlay_partition_guarded(tmp_path, stem, labels31, broken, changed)
    assert "1.5" not in str(caught.value) and "mean_class" not in str(caught.value) and "'a'" not in str(caught.value)
    write_partition(tmp_path / "..", "train_buffer_0arcmin", ["a", "d"], labels31["A"])
    with pytest.raises(ValueError, match="mean_class"):
        B.overlay_partition_guarded(tmp_path / "..", "train_buffer_0arcmin", labels31, broken, changed)


def test_writer_roundtrip_detects_a_non_canonical_file(tmp_path):
    labels31, _, _ = tables()
    stage = tmp_path / "stage"
    stage.mkdir()
    stem = "train_buffer_0arcmin"
    write_partition(stage, stem, ["a", "d"], labels31["A"])
    # pandas wrote these through the same writer, so the round trip reproduces the bytes
    assert B.writer_roundtrip_identical(stage, stem)
    path = stage / f"y_{stem}.csv"
    path.write_text(path.read_text().replace("\n", "\r\n"))
    assert not B.writer_roundtrip_identical(stage, stem)


# ----------------------------------------------------------------------------------------------------------------------
# the v3.2 receipt
# ----------------------------------------------------------------------------------------------------------------------
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_frozen_run(root):
    run = root / "Runs/2026-11-28_presence_label_v3_2"
    for sub in ("outputs", "scripts", "tests"):
        (run / sub).mkdir(parents=True)
    (root / "Policies").mkdir()
    (run / "config.json").write_text("{}")
    (run / "scripts/s.py").write_text("print(1)\n")
    (run / "tests/t.py").write_text("pass\n")
    for cell in A2.CELLS:
        (run / f"outputs/cell_{cell}_presence_labels.csv").write_text(f"clump_id\n{cell}\n")
    (run / f"outputs/{B.TRANSITIONS}").write_text("clump_id\n")
    (run / "outputs/verification.json").write_text(json.dumps({"status": "all_match", "cells": {c: {} for c in A2.CELLS}}))
    policy = root / "Policies/yso_classification_policy_v3_2.md"
    policy.write_text("draft")
    rel = lambda p: str(p.relative_to(root))   # noqa: E731
    outputs = [p for p in (run / "outputs").iterdir()]
    provenance = {"run": run.name, "cells": list(A2.CELLS),
                  "input_hashes_sha256": {rel(run / "config.json"): sha(run / "config.json"), rel(policy): sha(policy)},
                  "output_hashes_sha256": {rel(p): sha(p) for p in outputs}}
    (run / "outputs/provenance.json").write_text(json.dumps(provenance))
    draft_hash = sha(policy)
    policy.write_text("signed off")
    files = {rel(p): sha(p) for sub in ("outputs", "scripts", "tests") for p in (run / sub).rglob("*") if p.is_file()}
    files[rel(run / "config.json")] = sha(run / "config.json")
    frozen = {"frozen": "2026-11-29", "reason": "user sign-off", "run": run.name, "files_sha256": files,
              "policy": {"path": rel(policy), "sha256": sha(policy)},
              "pre_freeze_verification_2026_11_29": {"provenance_json_hashes_rechecked": {"superseded_by_this_record": {
                  rel(policy): {"provenance_draft_sha256": draft_hash, "frozen_sha256": sha(policy)}}}}}
    (run / "FROZEN.json").write_text(json.dumps(frozen))
    return run


def test_receipt_accepts_a_frozen_run_with_the_signed_off_policy(tmp_path):
    run = make_frozen_run(tmp_path)
    config, hashes = B.verify_v32_receipt(run, tmp_path)
    assert config == {} and "Policies/yso_classification_policy_v3_2.md" in hashes
    assert hashes["Policies/yso_classification_policy_v3_2.md"] == sha(tmp_path / "Policies/yso_classification_policy_v3_2.md")


@pytest.mark.parametrize("tamper, message", [
    (lambda run, root: (run / "scripts/s.py").write_text("print(2)\n"), "drift"),
    (lambda run, root: (run / "outputs/cell_A_presence_labels.csv").write_text("clump_id\nX\n"), "drift"),
    (lambda run, root: (run / "outputs/extra.csv").write_text("x"), "differ from FROZEN"),
    (lambda run, root: (run / "tests/t.py").unlink(), "differ from FROZEN"),
    (lambda run, root: (root / "Policies/yso_classification_policy_v3_2.md").write_text("edited again"), "drift"),
    (lambda run, root: (run / "FROZEN.json").unlink(), "not frozen"),
    (lambda run, root: (run / "FROZEN.json").write_text(json.dumps({**json.loads((run / "FROZEN.json").read_text()), "reason": "draft"})), "sign-off"),
])
def test_receipt_fails_closed(tmp_path, tamper, message):
    run = make_frozen_run(tmp_path)
    tamper(run, tmp_path)
    with pytest.raises(ValueError, match=message):
        B.verify_v32_receipt(run, tmp_path)


def test_receipt_requires_a_passing_verification_file(tmp_path):
    run = make_frozen_run(tmp_path)
    # keep every hash consistent, change only the status, re-freeze: the verification status is still checked
    (run / "outputs/verification.json").write_text(json.dumps({"status": "mismatch", "cells": {c: {} for c in A2.CELLS}}))
    frozen = json.loads((run / "FROZEN.json").read_text())
    frozen["files_sha256"]["Runs/2026-11-28_presence_label_v3_2/outputs/verification.json"] = sha(run / "outputs/verification.json")
    prov = json.loads((run / "outputs/provenance.json").read_text())
    prov["output_hashes_sha256"]["Runs/2026-11-28_presence_label_v3_2/outputs/verification.json"] = sha(run / "outputs/verification.json")
    (run / "outputs/provenance.json").write_text(json.dumps(prov))
    frozen["files_sha256"]["Runs/2026-11-28_presence_label_v3_2/outputs/provenance.json"] = sha(run / "outputs/provenance.json")
    (run / "FROZEN.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="verification did not pass"):
        B.verify_v32_receipt(run, tmp_path)


# ----------------------------------------------------------------------------------------------------------------------
# the real v3.2 run and the real outputs (train and validation content; test hashes only)
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real():
    labels31, labels32, changed, hashes, cfg = B.read_label_tables()
    summary = json.loads((OUT / "assembly_summary.json").read_text())
    v2 = json.loads((B.V2_OUT / "assembly_summary.json").read_text())
    return {"labels31": labels31, "labels32": labels32, "changed": changed, "config": cfg, "summary": summary, "v2": v2}


def read(path):
    return A2.read_csv(path)


def test_real_v32_run_is_frozen_and_its_label_tables_pass_every_gate(real):
    assert {c: len(v) for c, v in real["changed"].items()} == {"A": 5, "B": 48, "C": 47, "D": 50}
    assert real["summary"]["status"] == "passed"


def test_real_unchanged_files_are_byte_identical_to_v2_and_hashes_match_the_summary(real):
    summary, v2 = real["summary"], real["v2"]
    assert set(summary["output_sha256"]) == set(v2["output_sha256"]) and len(summary["output_sha256"]) == 54
    for name, expected in summary["output_sha256"].items():
        assert sha(OUT / name) == expected
        if name.split("_")[0] in ("X", "ids", "cutouts") or name.startswith("X_core"):
            assert expected == v2["output_sha256"][name], name
    for name, expected in summary["report_files_sha256"].items():
        assert sha(OUT / name) == expected
    assert summary["feature_columns"] == v2["feature_columns"] and summary["parent_rows"] == v2["parent_rows"]
    assert summary["lineage"]["frozen_assembly_manifest_sha256"] == v2["lineage"]["frozen_assembly_manifest_sha256"]


@pytest.mark.parametrize("section", ["train", "validation"])
@pytest.mark.parametrize("buffer", [0, 1, 5])
def test_real_train_validation_changes_are_the_listed_null_to_one_transitions(real, section, buffer):
    stem = f"{section}_buffer_{buffer}arcmin"
    old, new = read(B.V2_OUT / f"y_{stem}.csv"), read(OUT / f"y_{stem}.csv")
    ids = read(OUT / f"ids_{stem}.csv").clump_id
    assert old.clump_id.equals(new.clump_id) and old.clump_id.equals(ids) and list(old.columns) == list(new.columns)
    for cell in A2.CELLS:
        p = f"cell_{cell}__"
        for column in old.columns:
            if column.startswith(p) and column[len(p):] not in (A2.PRESENCE, A2.S3, "eligible_presence"):
                assert old[column].equals(new[column]), column          # mean_class, binary_class, S0, S1, their eligibility
        moved = old[p + A2.PRESENCE].ne(new[p + A2.PRESENCE])
        assert set(old.clump_id[moved]) == set(ids) & real["changed"][cell]
        assert old.loc[moved, p + A2.PRESENCE].eq("").all() and new.loc[moved, p + A2.PRESENCE].eq("1").all()
        s3_moved = old[p + A2.S3].ne(new[p + A2.S3])
        assert (s3_moved == moved).all() and new.loc[s3_moved, p + A2.S3].eq("1").all()
        assert (old[p + "eligible_presence"].ne(new[p + "eligible_presence"]) == moved).all()
        assert new.loc[moved, p + "eligible_presence"].eq("True").all()
        # nothing outside the list
        assert set(old.clump_id[moved]) <= real["changed"][cell]
        # presence agrees with the v3.2 label table for every row
        assert new[p + A2.PRESENCE].tolist() == real["labels32"][cell].loc[new.clump_id, A2.PRESENCE].tolist()
        assert new[p + "mean_class"].astype(str).tolist() == old[p + "mean_class"].astype(str).tolist()


@pytest.mark.parametrize("section", ["train", "validation"])
def test_real_diagnostics_only_lose_null_reasons_on_changed_clumps_and_gain_the_new_counts(real, section):
    stem = f"{section}_buffer_0arcmin"
    old, new = read(B.V2_OUT / f"diagnostics_{stem}.csv"), read(OUT / f"diagnostics_{stem}.csv")
    assert list(new.columns[: len(old.columns)]) == list(old.columns)
    assert list(new.columns[len(old.columns):]) == [f"cell_{c}__{k}" for c in A2.CELLS for k in B.CC_COUNTS]
    for cell in A2.CELLS:
        for column in old.columns:
            if column.startswith(f"cell_{cell}__") and not column.endswith(A2.REASON):
                assert old[column].equals(new[column]), column
        moved = old[f"cell_{cell}__{A2.REASON}"].ne(new[f"cell_{cell}__{A2.REASON}"])
        assert set(old.clump_id[moved]) == set(old.clump_id) & real["changed"][cell]
        assert new.loc[moved, f"cell_{cell}__{A2.REASON}"].eq("").all()
        for column in B.CC_COUNTS:
            assert new[f"cell_{cell}__{column}"].tolist() == real["labels32"][cell].loc[new.clump_id, column].tolist()


def test_real_presence_counts_move_exactly_and_class_tasks_do_not(real):
    table = pd.read_csv(OUT / "presence_eligibility_train_validation.csv")
    assert set(table.partition) == {"train", "validation"}
    assert (table.presence_eligible_gain == table.presence_one_v3_2 - table.presence_one_v3_1).all()
    assert (table.presence_zero_v3_1 == table.presence_zero_v3_2).all()
    assert (table.presence_null_v3_1 - table.presence_null_v3_2 == table.presence_eligible_gain).all()
    changes = pd.read_csv(OUT / "presence_changes_train_validation.csv", dtype={"clump_id": str})
    assert set(changes.partition) == {"train", "validation"} and changes.primary_transition.eq("null->1").all()
    for _, row in table[table.buffer_arcmin == 0].iterrows():
        n = int(((changes.cell == row.cell) & (changes.partition == row.partition)).sum())
        assert row.presence_eligible_gain == n
    v2 = real["v2"]["rows_by_partition"]
    for _, row in table.iterrows():
        stem = f"{row.partition}_buffer_{row.buffer_arcmin}arcmin"
        old = v2[stem]["targets"][f"cell_{row.cell}_presence"]["v2"]
        assert (row.presence_eligible_v3_1, row.presence_one_v3_1, row.presence_zero_v3_1) == (old["eligible"], old["one"], old["zero"])
        for task, key in (("mean_class_regression", "mean_class_eligible_unchanged"), ("binary_class", "binary_class_eligible_unchanged")):
            assert row[key] == v2[stem]["targets"][f"cell_{row.cell}_{task}"]["v2"]["eligible"]


def test_real_changes_do_not_exceed_the_v3_2_totals_and_buffers_are_nested(real):
    changes = pd.read_csv(OUT / "presence_changes_train_validation.csv", dtype={"clump_id": str})
    totals = {"A": 5, "B": 48, "C": 47, "D": 50}
    for cell, total in totals.items():
        assert (changes.cell == cell).sum() <= total
        for section in ("train", "validation"):
            rows = changes[(changes.cell == cell) & (changes.partition == section)]
            buffers = [set(map(int, b.split(";"))) for b in rows.in_buffers]
            assert all(b <= {0, 1, 5} and 0 in b for b in buffers)
            assert all((5 not in b) or (1 in b) for b in buffers)       # nested: 5' within 1' within 0'
        assert not (set(changes.clump_id[(changes.cell == cell) & (changes.partition == "train")])
                    & set(changes.clump_id[(changes.cell == cell) & (changes.partition == "validation")]))


def test_real_summary_is_compatible_with_the_frozen_week9_loader_and_withholds_test_labels(real):
    summary = real["summary"]
    for stem, entry in summary["rows_by_partition"].items():
        assert entry["rows"] == real["v2"]["rows_by_partition"][stem]["rows"]
        if stem.startswith("test_"):
            assert set(entry) == {"rows", "test_label_counts"}
    for key in ("status", "feature_columns", "output_sha256", "lineage"):
        assert key in summary
    text = json.dumps(summary)
    assert "affected_parent_ids" not in text
    # no clump identifier of the held-out partition can be listed: the only clump lists are the train / validation report file
    assert all(name.endswith(".csv") for name in summary["report_files_sha256"])


def test_real_test_files_are_present_and_were_only_hashed(real):
    for stem in (f"test_buffer_{b}arcmin" for b in (0, 1, 5)):
        for prefix in ("y", "diagnostics", "X", "X_core", "ids", "cutouts"):
            assert (OUT / f"{prefix}_{stem}.csv").is_file()
            assert sha(OUT / f"{prefix}_{stem}.csv") == real["summary"]["output_sha256"][f"{prefix}_{stem}.csv"]


def test_builder_source_never_prints_label_content():
    source = (B.RUN / "scripts/build_assembly_v3.py").read_text()
    prints = [line.strip() for line in source.splitlines() if line.strip().startswith("print(")]
    assert len(prints) == 2 and all("summary" in line or "finalized" in line for line in prints)


def test_rebuilding_into_a_fresh_directory_reproduces_every_output_byte(tmp_path):
    fresh = tmp_path / "outputs"
    summary = B.assemble(fresh, scratch=tmp_path / "scratch")
    published = json.loads((OUT / "assembly_summary.json").read_text())
    assert summary == published
    for name in [*published["output_sha256"], *published["report_files_sha256"], "assembly_summary.json"]:
        assert (fresh / name).read_bytes() == (OUT / name).read_bytes(), name


# ----------------------------------------------------------------------------------------------------------------------
# the frozen week-9 loader reads assembly v3 once its two path constants are repointed (train and validation only)
# ----------------------------------------------------------------------------------------------------------------------
WEEK9_DATA_SHA256 = "0d509529f3c623f6c97f54e839cfef20e3fa0bde682766c678d2c95249212da7"


def load_week9(alias):
    import importlib.util
    path = (B.ROOT / "Runs/2026-11-21_week9_maruccia/scripts/data.py").resolve()
    assert sha(path) == WEEK9_DATA_SHA256, "the frozen week-9 loader changed"
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_week9_loader_reads_assembly_v3_after_repointing_two_constants(real):
    old, new = load_week9("week9_loader_on_v2"), load_week9("week9_loader_on_v3")
    new.ASSEMBLY = Path("Runs/2026-11-29_model_ready_assembly_v3/outputs")
    new.MANIFEST_SHA256 = sha(OUT / "assembly_summary.json")
    changes = pd.read_csv(OUT / "presence_changes_train_validation.csv", dtype={"clump_id": str})
    for partition in ("train", "validation"):
        for task in ("classification", "regression"):
            a = old.load_split(B.ROOT, partition, "D", 0, task=task)
            b = new.load_split(B.ROOT, partition, "D", 0, task=task)
            assert a[0].equals(b[0]) and a[1].equals(b[1]) and a[2].equals(b[2]) and a[3].equals(b[3])
        a = old.load_split(B.ROOT, partition, "D", 0, task="presence")
        b = new.load_split(B.ROOT, partition, "D", 0, task="presence")
        added = set(b[2].astype(str)) - set(a[2].astype(str))
        listed = set(changes.clump_id[(changes.cell == "D") & (changes.partition == partition)])
        assert set(a[2].astype(str)) <= set(b[2].astype(str)) and added <= listed
        assert b[4]["presence_eligible_rows"] - a[4]["presence_eligible_rows"] == len(listed)
        common = a[2].astype(str).tolist()
        assert b[1].set_axis(b[2].astype(str)).loc[common].tolist() == a[1].set_axis(a[2].astype(str)).loc[common].tolist()
        assert b[1].set_axis(b[2].astype(str)).loc[sorted(added)].eq(1).all()
