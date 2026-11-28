"""S1: rule_b_all per-band checkpoints without pickle."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import PATCHED, load_by_path, uses_pickle
import safe_cache as SC

TAG = {"parents_sha": "aaaa", "lib_sha": "bbbb", "script_sha": "cccc"}


def _cand():
    return pd.DataFrame({"pid": np.array([0, 0, 3]), "band": 70, "tile": ["HiGAL_l11.000_70um_image.fits", "HiGAL_l08.800_70um_image.fits", "x.fits"],
                         "tile_lon": [11.0, 8.8, 1.0], "parent_lon": [10.1, 10.1, 2.5], "n_valid": [2500, 2400, 5],
                         "n_invalid_ellipse": [0, 1, 0], "n_edge": [0, 3, 0], "n_interior": [0, 97, 2495],
                         "n_edge_in_ellipse": [0, 1, 0], "n_edge4": [0, 3, 0]})


def test_checkpoint_roundtrip_has_no_object_arrays(tmp_path):
    ck = tmp_path / "cand_b70.npz"
    SC.save_band_checkpoint(ck, TAG, _cand(), np.array([0, 5, 2500]))
    with np.load(ck, allow_pickle=False) as z:                         # raises on any pickled member
        assert not any(z[k].dtype.hasobject for k in z.files)
    cand, union = SC.load_band_checkpoint(ck, TAG)
    pd.testing.assert_frame_equal(cand, _cand(), check_dtype=False)
    assert cand.tile.tolist() == _cand().tile.tolist() and union.tolist() == [0, 5, 2500]


def test_tag_is_compared_before_any_data_member_is_read(tmp_path, monkeypatch):
    ck = tmp_path / "cand_b70.npz"
    SC.save_band_checkpoint(ck, TAG, _cand(), np.array([0, 5, 2500]))
    touched = []
    real = np.load

    class Spy:
        def __init__(self, z):
            self.z = z
            self.files = z.files

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.z.close()

        def __getitem__(self, k):
            touched.append(k)
            return self.z[k]

    monkeypatch.setattr(SC.np, "load", lambda *a, **k: Spy(real(*a, **k)))
    assert SC.load_band_checkpoint(ck, {**TAG, "script_sha": "different"}) is None
    assert set(touched) <= {"format", "tag_json"}                      # no data member was read on a tag mismatch
    assert SC.load_band_checkpoint(ck, TAG) is not None


def test_legacy_pkl_is_never_opened(tmp_path):
    marker = tmp_path / "executed"
    import pickle

    class Boom:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    (tmp_path / "cand_b70.pkl").write_bytes(pickle.dumps(Boom()))
    assert SC.load_band_checkpoint(tmp_path / "cand_b70.npz", TAG) is None     # the .npz is absent; the .pkl is ignored
    assert not marker.exists()
    corrupt = tmp_path / "cand_b160.npz"
    corrupt.write_bytes(pickle.dumps(Boom()))                                  # a pickle masquerading as an npz is not unpickled
    assert SC.load_band_checkpoint(corrupt, TAG) is None
    assert not marker.exists()


def test_empty_candidate_table_roundtrips(tmp_path):
    empty = pd.DataFrame(columns=["pid", "band", "tile", "tile_lon", "parent_lon", "n_valid", "n_invalid_ellipse", "n_edge", "n_interior",
                                  "n_edge_in_ellipse", "n_edge4"])
    SC.save_band_checkpoint(tmp_path / "e.npz", TAG, empty, np.zeros(4, int))
    cand, union = SC.load_band_checkpoint(tmp_path / "e.npz", TAG)
    assert len(cand) == 0 and list(cand.columns) == list(empty.columns) and union.tolist() == [0, 0, 0, 0]


def test_patched_rule_b_all_has_no_pickle_and_imports():
    src = (PATCHED / "image_cutout_option_b_v1" / "rule_b_all.py").read_text()
    assert not uses_pickle(src)
    original = (PATCHED.parents[2] / "Runs" / "2026-11-25_image_cutout_option_b_v1" / "scripts" / "rule_b_all.py").read_text()
    assert uses_pickle(original)                                      # the detector does see the original's pickle use
    assert "load_band_checkpoint" in src and "save_band_checkpoint" in src
    mod = load_by_path("patched_rule_b_all_for_test", PATCHED / "image_cutout_option_b_v1" / "rule_b_all.py")
    assert callable(mod.main)
