"""The real dry-run export (``outputs/export_dry_run``) against image probe v1's saved export record (train / validation only)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RUN = Path(__file__).resolve().parents[1]
V1 = RUN.parent / "2026-11-27_image_probe_v1/outputs/export_meta"
DRY = RUN / "outputs/export_dry_run"


@pytest.fixture(scope="module")
def manifests():
    return (json.loads((V1 / "export_manifest.json").read_text())["files"],
            json.loads((DRY / "export_manifest.json").read_text()))


@pytest.mark.parametrize("sample", ["B", "A"])
def test_brightness_features_and_labels_are_byte_identical_to_the_v1_export(manifests, sample):
    v1, mine = manifests
    for old, new in ((f"{sample}_brightness.npy", f"b0/{sample}_brightness_v1.npy"),
                     (f"{sample}_brightness_allsub.npy", f"b0/{sample}_brightness_allsub.npy"),
                     (f"{sample}_labels.csv", f"b0/{sample}_labels.csv")):
        assert v1[old]["sha256"] == mine["files_written"][new]["sha256"], (old, new)
    assert f"b0/{sample}_brightness_nosub.npy" in mine["files_written"]


@pytest.mark.parametrize("sample", ["B", "A"])
def test_index_rows_follow_the_v1_export_row_for_row(sample):
    old = pd.read_csv(V1 / f"{sample}_index.csv")
    new = pd.read_csv(DRY / f"b0/{sample}_index.csv")
    for c in ("clump_id", "partition", "array_row"):
        assert np.array_equal(old[c].to_numpy(), new[c].to_numpy()), c
    assert np.allclose(old.pmw_glon_deg, new.pmw_glon_deg, atol=1e-9)


def test_dry_run_counts_clusters_tiles_and_loader_parity(manifests):
    _, man = manifests
    by = {(s["sample"], s["buffer"]): s for s in man["samples"]}
    assert (by[("B", 0)]["n_train"], by[("B", 0)]["n_validation"]) == (11201, 2834)
    assert (by[("A", 0)]["n_train"], by[("A", 0)]["n_validation"]) == (11152, 2802)
    assert by[("B", 1)]["n_train"] == 11185 and by[("B", 5)]["n_train"] == 11131 and by[("B", 1)]["n_validation"] == by[("B", 5)]["n_validation"] == 2834
    assert by[("B", 0)]["n_tiles"] == 18 and by[("B", 0)]["n_filled_pixels"] == 1948 and by[("A", 0)]["n_filled_pixels"] == 0
    assert man["nesting"] == {"A_subset_of_B_buffer_0": True} and man["dry_run"] is True
    for s in man["samples"]:
        assert s["loader_parity_v1"]["validation"]["X_bitwise_equal_to_original_loader"]
        assert s["planned_X_files"]["allsub"]["shape"] == [s["n"], 5, 50, 50]
        assert s["planned_X_files"]["nosub"]["shape"] == [s["n"], 5, 50, 50]
    ix = pd.read_csv(DRY / "b0/B_index.csv")
    assert ix.cluster_id.nunique() == by[("B", 0)]["n_clusters"] and (ix.groupby("cluster_id").size() > 1).sum() > 0
    assert (ix.n_ellipse > 0).all() and np.allclose(ix.log_n_ellipse, np.log(ix.n_ellipse))
    assert ix.tile_bands_agree.mean() == pytest.approx(0.965016, abs=1e-5)


def test_clusters_never_cross_the_train_validation_boundary():
    ix = pd.read_csv(DRY / "b0/B_index.csv")
    assert (ix.groupby("cluster_id").partition.nunique() == 1).all()
