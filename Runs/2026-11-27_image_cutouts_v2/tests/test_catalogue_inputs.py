"""Catalogue inputs in the assembly v2 format; rows shared with v2 are identical (train / validation / features of test)."""
import json

import numpy as np
import pandas as pd
import pytest

import cutouts_v2_lib as C

ROOT = C.ROOT
V2 = ROOT / "Runs/2026-11-21_model_ready_assembly_v2/outputs"
SAMPLES, PARTS, BUFFERS = C.SAMPLES, C.PARTS, C.BUFFERS
PREFIXES = ("X", "X_core", "ids", "cutouts", "y", "diagnostics")


def read_str(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def test_reproduction_of_assembly_v2_is_byte_identical(out_dir):
    r = json.loads((out_dir / "catalogue_inputs" / "reproduction_of_v2.json").read_text())
    assert r["all_identical"] and r["n_files"] == 54 and r["n_identical_to_v2_recorded_sha256"] == 54
    assert r["affected_counts_equal_v2_expected_deltas_2_6_5"]


def test_file_inventory_and_headers_equal_v2(out_dir):
    for S in SAMPLES:
        d = out_dir / "catalogue_inputs" / S
        for b in BUFFERS:
            for part in PARTS:
                stem = f"{part}_buffer_{b}arcmin"
                for p in PREFIXES:
                    f = d / f"{p}_{stem}.csv"
                    assert f.exists()
                    if part != "test":
                        assert list(pd.read_csv(f, nrows=0).columns) == list(pd.read_csv(V2 / f"{p}_{stem}.csv", nrows=0).columns)
        # test y / diagnostics are never opened here (not even for the header): the schema of the new TRAIN files is
        # compared with v2's above, and the writer is the same function for every partition


@pytest.mark.parametrize("S", SAMPLES)
def test_rows_in_v2_are_identical_train_and_validation_all_files(out_dir, S):
    d = out_dir / "catalogue_inputs" / S
    n_common = 0
    for b in BUFFERS:
        for part in ("train", "validation"):
            stem = f"{part}_buffer_{b}arcmin"
            ids_new = read_str(d / f"ids_{stem}.csv").set_index("clump_id")
            ids_old = read_str(V2 / f"ids_{stem}.csv").set_index("clump_id")
            common = ids_new.index.intersection(ids_old.index)
            n_common += len(common)
            for p in ("ids", "X", "X_core", "y", "diagnostics"):
                new, old = read_str(d / f"{p}_{stem}.csv"), read_str(V2 / f"{p}_{stem}.csv")
                if p in ("X", "X_core"):
                    new.index, old.index = ids_new.index, ids_old.index
                else:
                    new, old = new.set_index("clump_id"), old.set_index("clump_id")
                assert new.loc[common].equals(old.loc[common]), (S, stem, p)
    assert n_common > 10000


@pytest.mark.parametrize("S", SAMPLES)
def test_features_of_test_rows_in_v2_are_identical(out_dir, S):
    """X, X_core and ids of the test partition (features, no labels) equal v2 on the shared rows."""
    d = out_dir / "catalogue_inputs" / S
    stem = "test_buffer_0arcmin"
    ids_new = read_str(d / f"ids_{stem}.csv").set_index("clump_id")
    ids_old = read_str(V2 / f"ids_{stem}.csv").set_index("clump_id")
    common = ids_new.index.intersection(ids_old.index)
    assert len(common) > 3000
    for p in ("X", "X_core"):
        new, old = read_str(d / f"{p}_{stem}.csv"), read_str(V2 / f"{p}_{stem}.csv")
        new.index, old.index = ids_new.index, ids_old.index
        assert new.loc[common].equals(old.loc[common])
    assert ids_new.loc[common].equals(ids_old.loc[common])


@pytest.mark.parametrize("S", SAMPLES)
def test_alignment_with_split_exports_and_parent_order(out_dir, S):
    d = out_dir / "catalogue_inputs" / S
    for b in BUFFERS:
        for part in PARTS:
            stem = f"{part}_buffer_{b}arcmin"
            ids = pd.read_csv(d / f"ids_{stem}.csv")
            sp = pd.read_csv(out_dir / "splits" / S / f"{stem}.csv")
            assert ids.clump_id.tolist() == sp.clump_id.tolist()
            assert (np.diff(ids.parent_order.to_numpy()) > 0).all()          # parent-table order
            X = pd.read_csv(d / f"X_{stem}.csv")
            assert len(X) == len(ids)
            cut = pd.read_csv(d / f"cutouts_{stem}.csv")
            assert cut.clump_id.tolist() == ids.clump_id.tolist()
            assert cut.cutout_file.str.fullmatch(r"outputs/cutouts/clump_\d{5}\.fits").all()


def test_test_label_counts_are_not_in_the_summaries(out_dir):
    for S in SAMPLES:
        summ = json.loads((out_dir / "catalogue_inputs" / S / "assembly_summary.json").read_text())
        for stem, v in summ["rows_by_partition"].items():
            if stem.startswith("test_"):
                assert set(v) == {"rows", "test_label_counts"}
