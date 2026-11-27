"""Splits on the new footprint (real outputs), plus the functions of build_splits.py that they reuse."""
import json

import numpy as np
import pandas as pd
import pytest

import cutouts_v2_lib as C
import build_splits_v2 as SP

SAMPLES, PARTS, BUFFERS = C.SAMPLES, C.PARTS, C.BUFFERS


@pytest.fixture(scope="module")
def master(out_dir):
    return pd.read_csv(out_dir / "splits" / "master_split_v2.csv", dtype={"clump_id": "string"}, float_precision="round_trip")


def ids_of(out_dir, S, part, b):
    return pd.read_csv(out_dir / "splits" / S / f"{part}_buffer_{b}arcmin.csv", dtype={"clump_id": "string"}).clump_id.tolist()


def test_verification_json_passed(out_dir):
    v = json.loads((out_dir / "splits" / "verification.json").read_text())
    assert v["passed"] and all(c["pass"] for c in v["checks"].values())
    assert all(v["components_equal_november"].values())


def test_validation_and_test_ids_identical_across_buffers(out_dir):
    for S in SAMPLES:
        for part in ("validation", "test"):
            assert ids_of(out_dir, S, part, 1) == ids_of(out_dir, S, part, 0) == ids_of(out_dir, S, part, 5)


def test_training_nested_and_samples_nested(out_dir):
    for S in SAMPLES:
        a, b, c = (set(ids_of(out_dir, S, "train", x)) for x in (0, 1, 5))
        assert c <= b <= a
    for b in BUFFERS:
        for part in PARTS:
            assert set(ids_of(out_dir, "A", part, b)) <= set(ids_of(out_dir, "B", part, b)) <= set(ids_of(out_dir, "C", part, b))


def test_buffer_distance_recomputed_with_the_v1_function(master):
    BS = SP.load_bs()
    train = master[master.spatial_section.eq("train")]
    sample = train.sample(400, random_state=3)
    d = [BS.distance_to_train_boundary_arcmin(r) for _, r in sample.iterrows()]
    assert np.allclose(d, sample.distance_to_nearest_section_boundary_arcmin.to_numpy(float), rtol=0, atol=0)


def test_section_and_support_follow_the_v1_rules(master):
    BS = SP.load_bs()
    assert (master.spatial_section == master.pmw_glon_deg.map(BS.assign_section)).all()
    sup = master.apply(BS.support_within_section, axis=1)
    assert (master.support_not_within_assigned_section.to_numpy() == (~sup).to_numpy()).all()
    # exact meridian rule: whole conservative support inside the section
    tr = master[master.spatial_section == "train"]
    ok = (tr.support_glon_min_deg >= 17.0) & (tr.support_glon_max_deg < 47.0)
    assert (ok.to_numpy() == (~tr.support_not_within_assigned_section).to_numpy()).all()


def test_exports_have_no_labels(out_dir):
    for S in SAMPLES:
        cols = pd.read_csv(out_dir / "splits" / S / "test_buffer_0arcmin.csv", nrows=0).columns
        assert not any(c.startswith("cell_") or "label" in c for c in cols)
    assert not any(c.startswith("cell_") for c in pd.read_csv(out_dir / "splits" / "master_split_v2.csv", nrows=0).columns)


def test_sample_counts_equal_the_manifest(out_dir, master):
    man = pd.read_csv(out_dir / "cutout_manifest.csv")
    for S in SAMPLES:
        n0 = sum(len(ids_of(out_dir, S, p, 0)) for p in PARTS)
        base = ((~master.support_not_within_assigned_section) & (~master.shared_identity_crosses_sections)
                & master[SP.COVERAGE_COLUMN[S]].astype(bool))
        assert n0 == int(man[f"incl_{S}"].sum()) == int(base.sum())


def test_included_for_buffer_only_touches_training_rows():
    BS = SP.load_bs()
    assert BS.included_for_buffer("validation", True, 0.1, 5) and BS.included_for_buffer("test", True, 0.1, 5)
    assert not BS.included_for_buffer("train", True, 0.5, 1) and BS.included_for_buffer("train", True, 1.5, 1)
    assert not BS.included_for_buffer("train", False, 99, 0)
