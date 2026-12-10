"""The embedded bundle: contents, exact row counts, train + validation only, determinism; and the builder's checks (negative tests on synthetic frames)."""
import copy
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import build_inputs as BI
from conftest import RUN, HAVE_REAL

BUNDLE = RUN / BI.BUNDLE_NAME
MARKER = "te" + "st"                                   # the held-out partition name, assembled so that this file is not itself flagged
pytestmark_real = pytest.mark.skipif(not BUNDLE.exists(), reason="real bundle not built")


def read_bundle(path=BUNDLE):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        rows = pd.read_csv(z.open("class_rows.csv"), float_precision="round_trip")
        heads = {t: dict(np.load(io.BytesIO(z.read(f"head_{t}.npz")), allow_pickle=False)) for t in BI.TASKS}
        receipt = json.loads(z.read("receipt.json"))
        provenance = json.loads(z.read("provenance.json"))
    return names, rows, heads, receipt, provenance


@pytestmark_real
def test_bundle_has_exactly_the_expected_members_and_only_train_and_validation_rows():
    names, rows, heads, receipt, provenance = read_bundle()
    assert names == ["class_rows.csv", "head_binary_class.npz", "head_mean_class.npz", "receipt.json", "provenance.json"]
    assert set(rows.partition) == {"train", "validation"}
    assert rows.partition.value_counts().to_dict() == {"train": 2199, "validation": 436}
    assert len(rows) == 2635 and rows.clump_id.is_unique
    assert receipt["synthetic"] is False and provenance["synthetic"] is False
    assert (receipt["n_train"], receipt["n_validation"]) == (2199, 436)
    # no held-out marker in any member name, column name or partition value
    assert not any(MARKER in n.lower() for n in names)
    assert not any(MARKER in c.lower() for c in rows.columns)


@pytestmark_real
def test_bundle_columns_labels_and_reference_columns():
    _, rows, heads, receipt, provenance = read_bundle()
    expected_cols = (["clump_id", "partition", "component", "y_binary_class", "y_mean_class"] + BI.FEATURES +
                     [f"{k}_reference_{t}" for t in BI.TASKS for k in ("image", "catalogue")])
    assert rows.columns.tolist() == expected_cols
    assert set(rows.y_binary_class) == {0, 1} and rows.y_mean_class.between(1, 2).all()
    assert ((rows.y_mean_class > 1.5).astype(int) == rows.y_binary_class).all()
    assert (rows.y_mean_class == 1.5).any(), "the 1.5 boundary class must exist (maps to binary 0)"
    val = rows.partition.eq("validation")
    for t in BI.TASKS:
        for k in ("image", "catalogue"):
            assert rows[f"{k}_reference_{t}"].notna().equals(val)
    assert rows.component.nunique() > 2000
    assert not (set(rows[~val].component) & set(rows[val].component)), "a component straddles train and validation"
    assert BI.DROPPED_BINARY_VALIDATION_ID not in set(rows.clump_id)
    assert len(BI.FEATURES) == 14 and provenance["features"] == BI.FEATURES


@pytestmark_real
def test_bundle_heads_are_the_selected_class_heads():
    _, rows, heads, receipt, provenance = read_bundle()
    for t in BI.TASKS:
        h = heads[t]
        assert set(h) == {"mean", "scale", "coef", "bias", "lam", "grid_index"}
        assert h["coef"].shape == h["mean"].shape == h["scale"].shape == (7680,)
        assert int(h["grid_index"]) == BI.SELECTED_INDEX[t]
    assert np.array_equal(heads["binary_class"]["mean"], heads["mean_class"]["mean"])
    assert np.array_equal(heads["binary_class"]["scale"], heads["mean_class"]["scale"])
    assert abs(float(heads["binary_class"]["lam"]) - 3.16227766) < 1e-8 and abs(float(heads["mean_class"]["lam"]) - 31.6227766) < 1e-7
    # the shipped coefficient rows are rows of the saved model files
    for t, key in (("binary_class", "binary"), ("mean_class", "mean")):
        with np.load(BI.SOURCES[f"head_{key}_npz"], allow_pickle=False) as z:
            i = int(np.flatnonzero(z["grid_index"] == BI.SELECTED_INDEX[t])[0])
            assert np.array_equal(heads[t]["coef"], z["coef"][i]) and float(heads[t]["bias"]) == float(z["intercept"][i])


@pytestmark_real
def test_bundle_is_reproducible_byte_for_byte_and_provenance_hashes_every_source():
    names, rows, heads, receipt, provenance = read_bundle()
    again = BUNDLE.parent / "outputs" / "_rebuild_check.zip"
    try:
        digest = BI.write_bundle(again, rows, heads, receipt, provenance)
        assert digest == hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
    finally:
        again.unlink(missing_ok=True)
    rel = set(provenance["source_sha256"])
    for k, p in BI.SOURCES.items():
        assert str(p.relative_to(BI.ROOT)) in rel, k
    assert all(len(v) == 64 for v in provenance["source_sha256"].values())
    assert provenance["embedding_sha256"] == BI.PRESENCE_EMBEDDING_SHA256
    assert provenance["dropped"]["binary_validation_clump_id"] == 9049


@pytest.mark.skipif(not HAVE_REAL, reason="real sources not present")
def test_assemble_on_the_real_sources_reproduces_the_committed_rows():
    _, rows, *_ = read_bundle()
    fresh = BI.assemble(BI.load_sources())["rows"]
    pd.testing.assert_frame_equal(fresh.reset_index(drop=True), rows, check_dtype=False, rtol=0, atol=0)


# ---- the builder's checks (synthetic frames) ------------------------------------------------------------------------------------
def _fresh(synthetic):
    src = copy.deepcopy(synthetic.src)
    return src, (synthetic.n_train, synthetic.n_val)


def test_assemble_accepts_the_synthetic_frames_and_drops_the_extra_binary_validation_clump(synthetic):
    src, counts = _fresh(synthetic)
    assert BI.DROPPED_BINARY_VALIDATION_ID in set(src["binary_validation"].clump_id)
    out = BI.assemble(src, counts)
    assert BI.DROPPED_BINARY_VALIDATION_ID not in set(out["rows"].clump_id)
    assert out["rows"].partition.value_counts().to_dict() == {"train": counts[0], "validation": counts[1]}


def test_assemble_rejects_wrong_counts(synthetic):
    src, (a, b) = _fresh(synthetic)
    with pytest.raises(AssertionError):
        BI.assemble(src, (a, b + 1))


def test_assemble_rejects_inconsistent_labels_features_and_ids(synthetic):
    def broken(mutate):
        src, counts = _fresh(synthetic)
        mutate(src)
        with pytest.raises(AssertionError):
            BI.assemble(src, counts)

    broken(lambda s: s["binary_train"].__setitem__("y", 1 - s["binary_train"].y))                                  # binary y != (mean y > 1.5)
    broken(lambda s: s["mean_train"].__setitem__("mass", s["mean_train"].mass + 1.0))                              # feature differs between the files
    broken(lambda s: s.__setitem__("mean_validation", s["mean_validation"].iloc[1:]))                              # an id missing
    broken(lambda s: s["mean_train"].__setitem__("component", s["mean_train"].component + 1))                      # component differs
    broken(lambda s: s["binary_lgbm"]["s17"].__setitem__("probability_class_1", s["binary_lgbm"]["s17"].probability_class_1 * 0.5))   # seeds not identical
    broken(lambda s: s.__setitem__("hook_binary", s["hook_binary"].iloc[1:]))                                      # a reference without all validation ids
    broken(lambda s: s["hook_mean"].__setitem__("y", s["hook_mean"].y + 0.01))                                     # reference labels differ from the cohort's
    broken(lambda s: s["binary_validation"].__setitem__("clump_id", s["binary_validation"].clump_id.where(s["binary_validation"].clump_id != 9049, 12345)))   # a different extra id
    broken(lambda s: s["membership"].__setitem__("partition", s["membership"].partition.where(s["membership"].clump_id % 97 != 0, "held")))         # an unexpected partition


def test_assemble_rejects_a_component_shared_by_train_and_validation(synthetic):
    src, counts = _fresh(synthetic)
    shared = int(src["binary_train"].component.iloc[0])
    for k in ("binary_validation", "mean_validation"):
        src[k].loc[src[k].index[2], "component"] = shared
    with pytest.raises(AssertionError):
        BI.assemble(src, counts)


def test_npz_bytes_roundtrip_and_determinism():
    a = {"coef": np.arange(5.0), "bias": np.asarray(0.5)}
    b1, b2 = BI.npz_bytes(a), BI.npz_bytes(dict(reversed(list(a.items()))))
    assert b1 == b2
    z = np.load(io.BytesIO(b1), allow_pickle=False)
    assert np.array_equal(z["coef"], a["coef"]) and float(z["bias"]) == 0.5
