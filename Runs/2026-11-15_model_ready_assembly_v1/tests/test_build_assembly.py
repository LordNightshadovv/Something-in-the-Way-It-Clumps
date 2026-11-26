import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_assembly as builder_module


@pytest.fixture
def builder():
    return builder_module


def test_id_alignment_reorders_shuffled_rows_by_clump_id(builder):
    row = pd.DataFrame({"parent_order": [0, 1, 2], "clump_id": ["a", "b", "c"]})
    y = pd.DataFrame({"parent_order": [2, 0, 1], "clump_id": ["c", "a", "b"], "has_detected_yso": [0, 1, 0]})
    aligned = builder.align_targets(row, y, "A")
    assert aligned.clump_id.tolist() == ["a", "b", "c"]
    assert aligned.has_detected_yso.tolist() == [1, 0, 0]


@pytest.mark.parametrize("ids", [["a", "a"], ["a", None]])
def test_duplicate_or_null_ids_fail(builder, ids):
    with pytest.raises(ValueError):
        builder.require_key(pd.DataFrame({"clump_id": ids}), "clump_id", "synthetic")


def test_missing_target_id_fails(builder):
    row = pd.DataFrame({"parent_order": [0, 1], "clump_id": ["a", "b"]})
    y = pd.DataFrame({"parent_order": [0], "clump_id": ["a"], "has_detected_yso": [1]})
    with pytest.raises(ValueError, match="universe"):
        builder.align_targets(row, y, "A")


def test_value_comparison_rejects_null_malformed_mismatch(builder):
    with pytest.raises(ValueError, match="malformed numeric string"):
        builder.values_equal(pd.Series(["not-a-number"]), pd.Series([None]), "synthetic")


def test_null_label_masks_are_task_specific_and_not_repaired(builder):
    y = pd.DataFrame({
        "has_detected_yso": [0, 1, None], "mean_class": [None, 1.5, None],
        "binary_class": [None, 0, None], "N_I": [0, 1, 0], "N_II": [0, 1, 0], "N_YSO": [0, 2, 0],
    })
    builder.check_labels(y, "A")
    assert y.has_detected_yso.notna().tolist() == [True, True, False]
    assert y.mean_class.notna().tolist() == [False, True, False]
    assert y.binary_class.notna().tolist() == [False, True, False]


def test_label_relationship_mismatch_and_nonnumeric_are_rejected(builder):
    y = pd.DataFrame({
        "has_detected_yso": [1], "mean_class": [1.5], "binary_class": [0],
        "N_I": [1], "N_II": [1], "N_YSO": [2],
    })
    builder.check_labels(y, "A")
    bad = y.copy(); bad["mean_class"] = ["unknown"]
    with pytest.raises(ValueError, match="nonnumeric"):
        builder.check_labels(bad, "A")


@pytest.mark.parametrize("counts", [(1.5, 0, 1.5), (float("inf"), 0, float("inf"))])
def test_fractional_or_nonfinite_counts_are_rejected(builder, counts):
    y = pd.DataFrame({
        "has_detected_yso": [1], "mean_class": [1], "binary_class": [0],
        "N_I": [counts[0]], "N_II": [counts[1]], "N_YSO": [counts[2]],
    })
    with pytest.raises(ValueError, match="fractional|nonfinite|N_YSO !="):
        builder.check_labels(y, "A")


def test_feature_leakage_and_split_integrity_fail(builder):
    with pytest.raises(ValueError, match="allowlist"):
        builder.validate_feature_schema(builder.FEATURE_COLUMNS + ["has_detected_yso"])
    good = {
        0: {"train": {"a", "b"}, "validation": {"c"}, "test": {"d"}},
        1: {"train": {"a"}, "validation": {"c"}, "test": {"d"}},
        5: {"train": set(), "validation": {"c"}, "test": {"d"}},
    }
    builder.validate_split_sets(good)
    bad = {k: {s: set(ids) for s, ids in v.items()} for k, v in good.items()}
    bad[1]["validation"] = {"a"}
    with pytest.raises(ValueError, match="overlap|vary"):
        builder.validate_split_sets(bad)


def test_class_count_relationship_is_checked(builder):
    y = pd.DataFrame({
        "has_detected_yso": [1], "mean_class": [1.5], "binary_class": [1],
        "N_I": [1], "N_II": [1], "N_YSO": [2],
    })
    with pytest.raises(ValueError, match="binary_class relationship"):
        builder.check_labels(y, "A")
