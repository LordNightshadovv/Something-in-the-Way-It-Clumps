import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_assembly_v2 as builder


@pytest.fixture
def cell_tables():
    old = pd.DataFrame({
        "clump_id": ["a", "b", "c", "d", "e"],
        builder.PRESENCE: ["0", "1", "", "0", "0"],
        builder.S3: ["0", "1", "0", "0", "0"],
        builder.REASON: ["", "", "conflict", "", ""],
        **{column: ["0"] * 5 for column in builder.V3_COUNTS},
        "mean_class": ["", "1.6666666666666667", "", "", ""],
        "binary_class": ["", "1", "", "", ""],
        **{column: ["0", "1", "", "0", "0"] for column in builder.HISTORICAL_ALTS},
    })
    old.loc[1, ["N_I", "N_II", "N_YSO", "N_YSO_held_native"]] = ["1", "2", "3", "3"]
    old.loc[2, "N_conflict_entities"] = "1"
    new = old.copy()
    new.loc[[0, 3], [builder.PRESENCE, builder.S3]] = ""
    new.loc[[0, 3], builder.REASON] = builder.NO_EVIDENCE
    for column, values in zip(builder.REVISED_COUNTS, (
        ["0", "3", "1", "0", "1"], ["0", "1", "1", "0", "0"],
        ["1", "2", "0", "0", "0"], ["0", "4", "2", "0", "1"], ["0", "3", "1", "0", "1"],
    )):
        new[column] = values
    return old, new


def test_revised_labels_align_by_id_and_preserve_composition(cell_tables):
    old, new = cell_tables
    revised, affected = builder.verify_revised_cell(old, new.iloc[::-1], "A")
    assert affected == {"a", "d"}
    assert revised.index.tolist() == ["a", "b", "c", "d", "e"]
    assert revised[builder.PRESENCE].tolist() == ["", "1", "", "", "0"]
    assert revised[builder.REASON].tolist() == [builder.NO_EVIDENCE, "", "conflict", builder.NO_EVIDENCE, ""]
    assert revised.mean_class.tolist() == old.mean_class.tolist()
    assert revised.binary_class.tolist() == old.binary_class.tolist()


@pytest.mark.parametrize(
    ("row", "column", "value"),
    [
        (0, builder.PRESENCE, "0"),
        (4, builder.PRESENCE, ""),
        (1, builder.PRESENCE, ""),
        (3, builder.S3, "0"),
        (2, builder.S3, ""),
        (0, builder.REASON, "conflict"),
        (2, builder.REASON, builder.NO_EVIDENCE),
        (1, "mean_class", "1.6666666666666666"),
        (1, "binary_class", ""),
        (1, "N_YSO", "2"),
        (0, builder.HISTORICAL_ALTS[0], ""),
        (0, builder.GW_COUNT, "1"),
        (4, builder.REVISED_COUNTS[0], "0.5"),
    ],
)
def test_unexpected_target_diagnostic_or_count_changes_fail(cell_tables, row, column, value):
    old, new = cell_tables
    new.loc[row, column] = value
    with pytest.raises(ValueError, match=column if column != builder.GW_COUNT else "combined"):
        builder.verify_revised_cell(old, new, "A")


def test_reject_missing_parent_or_unknown_schema(cell_tables):
    old, new = cell_tables
    with pytest.raises(ValueError, match="ID universe drift"):
        builder.verify_revised_cell(old, new.iloc[1:], "A")
    with pytest.raises(ValueError, match="unexpected v3.1 label schema"):
        builder.verify_revised_cell(old, new.assign(unknown_count="0"), "A")


def test_partition_overlay_updates_only_presence_masks_and_authorized_fields(tmp_path, cell_tables):
    old, new = cell_tables
    revised, affected = builder.verify_revised_cell(old, new, "A")
    stem = "train_buffer_0arcmin"
    y_path = tmp_path / f"y_{stem}.csv"
    diag_path = tmp_path / f"diagnostics_{stem}.csv"
    old[["clump_id"]].assign(parent_order=range(len(old))).to_csv(tmp_path / f"ids_{stem}.csv", index=False)
    y = {"clump_id": old.clump_id}
    diagnostics = {"clump_id": old.clump_id}
    frozen_counts = {"rows": len(old), "targets": {}}
    for cell in builder.CELLS:
        for label in builder.LABEL_VALUES:
            y[f"cell_{cell}__{label}"] = old[label]
        for column in (builder.REASON, *builder.V3_COUNTS):
            diagnostics[f"cell_{cell}__{column}"] = old[column]
        for task, (label, mask) in builder.TASK_COLUMNS.items():
            eligible = old[label].ne("")
            y[f"cell_{cell}__{mask}"] = eligible
            frozen_counts["targets"][f"cell_{cell}_{task}"] = {"eligible": int(eligible.sum()), "null": int((~eligible).sum())}

    old_y = pd.DataFrame(y)
    old_y.to_csv(y_path, index=False)
    pd.DataFrame(diagnostics).to_csv(diag_path, index=False)
    summary = builder.revise_partition(tmp_path, stem, dict.fromkeys(builder.CELLS, revised), affected, frozen_counts)
    actual = builder.read_csv(y_path)
    assert actual.columns.tolist() == old_y.columns.tolist()
    assert actual.clump_id.tolist() == old.clump_id.tolist()
    assert actual.cell_A__eligible_presence.tolist() == ["False", "True", "False", "False", "True"]
    assert actual.cell_A__eligible_mean_class_regression.tolist() == ["False", "True", "False", "False", "False"]
    assert actual.cell_A__eligible_binary_class.tolist() == actual.cell_A__eligible_mean_class_regression.tolist()
    assert actual.cell_A__mean_class.tolist() == old.mean_class.tolist()
    assert summary["targets"]["cell_A_presence"]["v2"]["eligible"] == 2
    assert summary["zero_to_null_clump_ids"] == ["a", "d"]
    assert builder.read_csv(diag_path).cell_A__presence_null_reason.tolist() == new[builder.REASON].tolist()
    assert f"cell_A__{builder.GW_COUNT}" in builder.read_csv(diag_path)
    assert f"cell_A__{builder.GW_COUNT}" not in actual

    with pytest.raises(ValueError, match="stale frozen zeros"):
        builder.revise_partition(tmp_path, stem, dict.fromkeys(builder.CELLS, revised), affected, frozen_counts)


def test_refuses_hash_drift(tmp_path):
    path = tmp_path / "frozen_input.csv"
    path.write_text("original")
    original_hash = builder.sha256(path)
    path.write_text("altered")
    with pytest.raises(ValueError, match="Recorded hash drift"):
        builder.verify_hash(path, original_hash)


def test_publish_is_atomic_for_new_stage_and_rejects_different_prior_output(tmp_path):
    stage = tmp_path / "stage"
    out = tmp_path / "out"
    stage.mkdir()
    (stage / "manifest.json").write_text("first")
    builder.publish(stage, out)
    assert not stage.exists() and (out / "manifest.json").read_text() == "first"
    stage.mkdir()
    (stage / "manifest.json").write_text("second")
    with pytest.raises(ValueError, match="Recorded hash drift"):
        builder.publish(stage, out)
    assert (out / "manifest.json").read_text() == "first"
