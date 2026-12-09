"""The input zip: contents, hashes, values equal the round-3 bundle, positions complete, byte-reproducible."""
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import build_inputs as BI
from conftest import RUN, ROOT, BUNDLE, HAVE_REPO

pytestmark = pytest.mark.skipif(not HAVE_REPO, reason="upstream runs not present")


def test_every_member_matches_the_receipt_and_the_cohort_counts(built_zip):
    with zipfile.ZipFile(built_zip) as z:
        receipt = json.loads(z.read("receipt.json"))
        assert set(receipt["files"]) == set(z.namelist()) - {"receipt.json"}
        for n, rec in receipt["files"].items():
            b = z.read(n)
            assert hashlib.sha256(b).hexdigest() == rec["sha256"] and len(b) == rec["bytes"]
    want = {"presence/train": 10302, "presence/validation": 1809, "binary_class/train": 2199, "binary_class/validation": 436}
    assert {k: v["rows"] for k, v in receipt["cohort"].items()} == want
    assert all(v["positions_found"] == v["rows"] for v in receipt["cohort"].values())


def test_upstream_hashes_in_the_receipt_are_those_of_the_files(built):
    _, receipt = built
    assert len(receipt["upstream_sources"]) > 20
    for rel, rec in receipt["upstream_sources"].items():
        assert BI.sha256_file(ROOT / rel) == rec["sha256"], rel
    for name, rec in receipt["vendored_code"].items():
        assert BI.sha256_file(RUN / name) == rec["sha256"] == BI.sha256_file(ROOT / rec["upstream"])      # byte-identical copies


def test_values_equal_the_round3_bundle_exactly(extracted):
    mem = pd.read_csv(BUNDLE / "membership.csv", dtype={"clump_id": str})
    for task in BI.TASKS:
        for part in BI.PARTITIONS:
            ours = pd.read_csv(extracted / "data" / f"{task}_{part}.csv", dtype={"clump_id": str, "component": str}, float_precision="round_trip")
            theirs = pd.read_csv(BUNDLE / f"catalogue_{task}_{part}.csv", dtype={"clump_id": str, "component": str}, float_precision="round_trip")
            ids = mem[(mem["sample"] == "B") & (mem.task == task) & (mem.partition == part)].clump_id
            theirs = theirs[theirs.clump_id.isin(set(ids))].reset_index(drop=True)
            assert len(ours) == len(theirs) == len(ids)
            for c in ["clump_id", "y", "component"] + list(BI.BASE_FEATURES):
                a, b = ours[c].to_numpy(), theirs[c].to_numpy()
                assert np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else (a == b).all(), (task, part, c)
            assert not [c for c in ours.columns if c.startswith("N_")]          # the evolutionary-statistics counts are not shipped


def test_positions_come_from_the_train_and_validation_spatial_files(extracted):
    cols = ["clump_id", "pmw_glon_deg", "pmw_glat_deg"]
    for part in BI.PARTITIONS:
        sp = pd.read_csv(ROOT / BI.SPATIAL_REL / f"{part}_buffer_0arcmin.csv", usecols=cols, dtype={"clump_id": str}).set_index("clump_id")
        for task in BI.TASKS:
            ours = pd.read_csv(extracted / "data" / f"{task}_{part}.csv", dtype={"clump_id": str}, float_precision="round_trip")
            ref = sp.loc[ours.clump_id]
            assert np.array_equal(ours.pmw_glon_deg.to_numpy(), ref.pmw_glon_deg.to_numpy())
            assert np.array_equal(ours.pmw_glat_deg.to_numpy(), ref.pmw_glat_deg.to_numpy())
            assert np.isfinite(ours[["pmw_glon_deg", "pmw_glat_deg"]].to_numpy()).all()
    tr = pd.read_csv(extracted / "data" / "presence_train.csv")
    va = pd.read_csv(extracted / "data" / "presence_validation.csv")
    assert va.pmw_glon_deg.max() < tr.pmw_glon_deg.min()          # the frozen split: validation lies at longitudes below the train rows


def test_build_fails_loudly_when_a_clump_has_no_position(tmp_path):
    plan = json.loads((RUN / "plan.json").read_text())
    man, _ = BI.read_bundle(ROOT)
    positions, _ = BI.read_positions(ROOT, man)
    victim = pd.read_csv(BUNDLE / "catalogue_presence_validation.csv", dtype={"clump_id": str}).clump_id.iloc[5]
    positions = {k: v[v.clump_id != victim] for k, v in positions.items()}
    with pytest.raises(SystemExit, match="no position"):
        BI.build_tables(ROOT, plan, man, positions)
    positions2, _ = BI.read_positions(ROOT, man)
    positions2["train"] = positions2["train"].assign(pmw_glon_deg=np.nan)
    with pytest.raises(SystemExit):
        BI.build_tables(ROOT, plan, man, positions2)


def test_zip_is_byte_reproducible(built_zip, tmp_path):
    out = tmp_path / "again.zip"
    BI.build(ROOT, RUN, out)
    assert BI.sha256_file(out) == BI.sha256_file(built_zip)


def test_reference_values_and_predictions_in_the_zip(extracted):
    ref = json.loads((extracted / "reference" / "round3_reference.json").read_text())
    assert ref["tasks"]["presence"]["linear_l2_missing_ind"]["selected_C"] == 10.0
    assert ref["tasks"]["binary_class"]["linear_l2_missing_ind"]["selected_C"] == 0.1
    assert ref["versions_round3"]["scikit-learn"] == "1.3.0"
    preds = pd.read_csv(extracted / "reference" / "round3_full_validation_predictions.csv", dtype={"clump_id": str})
    for task, n in (("presence", 1809), ("binary_class", 436)):
        assert (preds.task == task).sum() == n
