"""The input zip: contents, hashes, values equal the round-2 inputs and the round-3 bundle, positions complete, byte-reproducible, loud failures."""
import copy
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import build_inputs as BI
from conftest import RUN, ROOT, BUNDLE, PT10, HAVE_REPO

pytestmark = pytest.mark.skipif(not HAVE_REPO, reason="upstream runs not present")
PLAN = json.loads((RUN / "plan.json").read_text())


def test_every_member_matches_the_receipt_and_the_cohort_counts(built_zip):
    with zipfile.ZipFile(built_zip) as z:
        receipt = json.loads(z.read("receipt.json"))
        assert set(receipt["files"]) == set(z.namelist()) - {"receipt.json"}
        for n, rec in receipt["files"].items():
            b = z.read(n)
            assert hashlib.sha256(b).hexdigest() == rec["sha256"] and len(b) == rec["bytes"]
    assert {k: v["rows"] for k, v in receipt["cohort"].items()} == {"mean_class/train": 2199, "mean_class/validation": 436}
    assert {k: v["components"] for k, v in receipt["cohort"].items()} == {"mean_class/train": 2158, "mean_class/validation": 428}
    assert all(v["positions_found"] == v["rows"] for v in receipt["cohort"].values())
    assert receipt["cohort"]["mean_class/validation"]["sky_blocks_0p5deg"] == 44
    assert receipt["sample"] == "B" and receipt["task"] == "mean_class" and receipt["partitions_present"] == ["train", "validation"]
    assert receipt["plan_json_sha256"] == BI.sha256_file(RUN / "plan.json")


def test_upstream_hashes_in_the_receipt_are_those_of_the_files(built):
    _, receipt = built
    assert len(receipt["upstream_sources"]) > 15
    for rel, rec in receipt["upstream_sources"].items():
        assert BI.sha256_file(ROOT / rel) == rec["sha256"], rel
    for name, rec in receipt["vendored_code"].items():
        assert BI.sha256_file(RUN / name) == rec["sha256"] == BI.sha256_file(ROOT / rec["upstream"])      # byte-identical copies
    for name in BI.COPIED_FROM_SIBLING:
        assert BI.sha256_file(RUN / "code" / name) == BI.COPIED_FROM_SIBLING[name] == BI.sha256_file(ROOT / BI.SIBLING / name)


def test_round2_input_hashes_equal_round2_provenance(built):
    _, receipt = built
    prov = json.loads((ROOT / BI.PROVENANCE_REL).read_text())
    for name in ("catalogue_mean_class_train.csv", "catalogue_mean_class_validation.csv", "membership.csv"):
        assert receipt["upstream_sources"][f"{BI.PT10_REL}/{name}"]["sha256"] == prov["pt10_files_sha256"][f"inputs/{name}"]


def test_values_equal_the_round2_inputs_on_the_sample_b_rows_and_the_round3_bundle(extracted):
    mem = pd.read_csv(PT10 / "membership.csv", dtype=str)
    for part in BI.PARTITIONS:
        ours = pd.read_csv(extracted / "data" / f"mean_class_{part}.csv", dtype={"clump_id": str, "component": str}, float_precision="round_trip")
        full = pd.read_csv(PT10 / f"catalogue_mean_class_{part}.csv", dtype={"clump_id": str, "component": str}, float_precision="round_trip")
        ids = mem[(mem["sample"] == "B") & (mem.task == "mean_class") & (mem.partition == part)].clump_id
        theirs = full[full.clump_id.isin(set(ids))].reset_index(drop=True)
        assert len(ours) == len(theirs) == len(ids) == PLAN["scope"]["cohort_rows"]["mean_class"][part]
        for c in ["clump_id", "y", "component"] + list(BI.BASE_FEATURES):
            a, b = ours[c].to_numpy(), theirs[c].to_numpy()
            assert np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else (a == b).all(), (part, c)
        assert not [c for c in ours.columns if c.startswith("N_")]          # the evolutionary-statistics counts are not shipped
        assert ((ours.y >= 1) & (ours.y <= 2)).all() and ours.y.notna().all() and set(ours.partition) == {part}
        # the round-3 v3.2 binary-class bundle: the same features, value for value, and label = (mean class > 1.5)
        b3 = pd.read_csv(BUNDLE / f"catalogue_binary_class_{part}.csv", dtype={"clump_id": str, "component": str}, float_precision="round_trip").set_index("clump_id")
        bb = b3.loc[ours.clump_id]
        for c in BI.BASE_FEATURES:
            a, b = ours[c].to_numpy(), bb[c].to_numpy()
            assert np.array_equal(a, b, equal_nan=True), (part, c)
        assert ((ours.y.to_numpy() > 1.5).astype(int) == bb.y.to_numpy().astype(int)).all()
    tr = pd.read_csv(extracted / "data" / "mean_class_train.csv", dtype={"clump_id": str})
    assert abs(tr.y.mean() - PLAN["scope"]["cohort_checks"]["train_mean_y"]) < 1e-12


def test_positions_come_from_the_train_and_validation_spatial_files(extracted):
    cols = ["clump_id", "pmw_glon_deg", "pmw_glat_deg", "shared_entity_component_id"]
    for part in BI.PARTITIONS:
        sp = pd.read_csv(ROOT / BI.SPATIAL_REL / f"{part}_buffer_0arcmin.csv", usecols=cols, dtype={"clump_id": str, "shared_entity_component_id": str}).set_index("clump_id")
        ours = pd.read_csv(extracted / "data" / f"mean_class_{part}.csv", dtype={"clump_id": str, "component": str}, float_precision="round_trip")
        ref = sp.loc[ours.clump_id]
        assert np.array_equal(ours.pmw_glon_deg.to_numpy(), ref.pmw_glon_deg.to_numpy())
        assert np.array_equal(ours.pmw_glat_deg.to_numpy(), ref.pmw_glat_deg.to_numpy())
        assert (ours.component.to_numpy() == ref.shared_entity_component_id.to_numpy()).all()
        assert np.isfinite(ours[["pmw_glon_deg", "pmw_glat_deg"]].to_numpy()).all()
    tr = pd.read_csv(extracted / "data" / "mean_class_train.csv")
    va = pd.read_csv(extracted / "data" / "mean_class_validation.csv")
    assert va.pmw_glon_deg.max() < tr.pmw_glon_deg.min()          # the frozen split: validation lies at longitudes below the train rows


def test_train_and_validation_share_no_clump_or_component(extracted):
    tr = pd.read_csv(extracted / "data" / "mean_class_train.csv", dtype={"clump_id": str, "component": str})
    va = pd.read_csv(extracted / "data" / "mean_class_validation.csv", dtype={"clump_id": str, "component": str})
    assert not set(tr.clump_id) & set(va.clump_id) and not set(tr.component) & set(va.component)
    assert tr.clump_id.is_unique and va.clump_id.is_unique


def test_build_fails_loudly_when_a_clump_has_no_position():
    prov = BI.read_provenance(ROOT)
    frames, _ = BI.read_round2_inputs(ROOT, PLAN, prov)
    positions, _ = BI.read_positions(ROOT)
    victim = frames["validation"].clump_id.iloc[5]
    missing = {k: v[v.clump_id != victim] for k, v in positions.items()}
    with pytest.raises(SystemExit, match="no position"):
        BI.build_tables(PLAN, frames, missing)
    nonfinite = {k: v.copy() for k, v in positions.items()}
    nonfinite["train"]["pmw_glon_deg"] = np.nan
    with pytest.raises(SystemExit, match="non-finite"):
        BI.build_tables(PLAN, frames, nonfinite)
    other = {k: v.copy() for k, v in positions.items()}
    other["validation"]["shared_entity_component_id"] = "x"
    with pytest.raises(SystemExit, match="component"):
        BI.build_tables(PLAN, frames, other)
    wrong = copy.deepcopy(PLAN)
    wrong["scope"]["cohort_checks"]["validation_sky_blocks_0p5deg"] = 45
    with pytest.raises(SystemExit, match="sky blocks"):
        BI.build_tables(wrong, frames, positions)
    wrong = copy.deepcopy(PLAN)
    wrong["scope"]["cohort_checks"]["train_mean_y"] = 1.5
    with pytest.raises(SystemExit, match="train mean"):
        BI.build_tables(wrong, frames, positions)


def test_build_refuses_a_label_outside_one_to_two_and_a_changed_input_file():
    prov = BI.read_provenance(ROOT)
    frames, _ = BI.read_round2_inputs(ROOT, PLAN, prov)
    positions, _ = BI.read_positions(ROOT)
    bad = {k: v.copy() for k, v in frames.items()}
    bad["train"].loc[0, "y"] = 2.5
    with pytest.raises(SystemExit):
        BI.build_tables(PLAN, bad, positions)
    with pytest.raises(SystemExit, match="sha256"):
        BI._need_hash("x", ROOT / BI.PROVENANCE_REL, "0" * 64)
    wrong = copy.deepcopy(PLAN)
    wrong["scope"]["cohort_rows"]["mean_class"]["train"] = 2198
    with pytest.raises(SystemExit, match="membership"):
        BI.read_round2_inputs(ROOT, wrong, prov)


def test_cross_checks_detect_a_changed_feature_or_label():
    prov = BI.read_provenance(ROOT)
    frames, _ = BI.read_round2_inputs(ROOT, PLAN, prov)
    rep, _ = BI.cross_check_with_round3_bundle(ROOT, frames)
    assert all(v["features_equal"] and v["binary_label_equals_y_gt_1p5"] for v in rep.values())
    bad = {k: v.copy() for k, v in frames.items()}
    bad["validation"].loc[3, "mass"] = bad["validation"].loc[3, "mass"] * 1.0001
    with pytest.raises(SystemExit, match="feature mass"):
        BI.cross_check_with_round3_bundle(ROOT, bad)
    bad = {k: v.copy() for k, v in frames.items()}
    bad["validation"].loc[3, "y"] = 1.0 if bad["validation"].loc[3, "y"] > 1.5 else 2.0
    with pytest.raises(SystemExit, match="binary label"):
        BI.cross_check_with_round3_bundle(ROOT, bad)
    man_loader = json.loads((BUNDLE / "bundle_manifest.json").read_text())["loader_metadata"]
    rep2, _ = BI.cross_check_assembly_labels(ROOT, frames, prov, man_loader)
    assert set(rep2) == {"v3.1/train", "v3.1/validation", "v3.2/train", "v3.2/validation"} and all(v["labels_equal"] for v in rep2.values())
    bad = {k: v.copy() for k, v in frames.items()}
    bad["train"].loc[7, "y"] = bad["train"].loc[7, "y"] + 0.01
    with pytest.raises(SystemExit, match="cell_D__mean_class"):
        BI.cross_check_assembly_labels(ROOT, bad, prov, man_loader)


def test_zip_is_byte_reproducible(built_zip, tmp_path):
    out = tmp_path / "again.zip"
    BI.build(ROOT, RUN, out)
    assert BI.sha256_file(out) == BI.sha256_file(built_zip)
    with pytest.raises(SystemExit, match="exists"):
        BI.build(ROOT, RUN, out)


def test_reference_values_and_predictions_in_the_zip(extracted):
    ref = json.loads((extracted / "reference" / "round2_reference.json").read_text())
    assert ref["round2_devices"] == {"lgbm_regressor": "cuda", "rf_regressor": "cpu"}
    assert ref["round2_environment"]["scikit-learn"] == "1.3.0" and ref["round2_environment"]["lightgbm"] == "4.6.0"
    for m in ("lgbm_regressor", "rf_regressor"):
        r = PLAN["reproduction_gate"]["reference"][m]
        assert ref["models"][m]["rmse"] == r["rmse"] and ref["models"][m]["mae"] == r["mae"] and ref["models"][m]["n"] == 436 and ref["models"][m]["seed"] == 42
    assert ref["models"]["lgbm_regressor"]["device"] == "cuda" and ref["models"]["rf_regressor"]["device"] == "cpu"
    assert abs(ref["constant"]["rmse"] - PLAN["scope"]["cohort_checks"]["validation_constant_rmse_round2"]) < 5e-7      # the plan quotes 6 decimals
    preds = pd.read_csv(extracted / "reference" / "round2_full_validation_predictions.csv", dtype={"clump_id": str})
    va = pd.read_csv(extracted / "data" / "mean_class_validation.csv", dtype={"clump_id": str})
    assert list(preds.clump_id) == list(va.clump_id) and set(preds.columns) == {"clump_id", "y", "lgbm_regressor__round2_cuda", "rf_regressor__round2"}
    assert np.array_equal(preds.y.to_numpy(), va.y.to_numpy()) and preds.iloc[:, 2:].min().min() >= 1 and preds.iloc[:, 2:].max().max() <= 2


def test_no_n_columns_and_no_forbidden_features_in_the_zip(extracted):
    from tfc_features import assert_no_forbidden
    for part in BI.PARTITIONS:
        cols = list(pd.read_csv(extracted / "data" / f"mean_class_{part}.csv", nrows=1).columns)
        assert cols == list(BI.DATA_COLUMNS)
        assert_no_forbidden([c for c in cols if c not in ("clump_id", "partition", "y", "component", "pmw_glon_deg", "pmw_glat_deg")], part)
