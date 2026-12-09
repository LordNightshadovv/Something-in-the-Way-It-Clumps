"""Feature sets: the four groups partition the 14 features, the 25 sets are what the plan lists, no forbidden column, det70."""
import numpy as np
import pandas as pd
import pytest

import abl_features as F
from tfc_features import BASE_FEATURES, FORBIDDEN_FEATURES, assert_no_forbidden


def test_groups_partition_the_14_features_exactly():
    flat = [c for g in F.GROUPS.values() for c in g]
    assert len(flat) == 14 and sorted(flat) == sorted(BASE_FEATURES) and len(set(flat)) == 14
    F.assert_groups_partition()
    assert F.GROUPS["G1_sed_bulk"] == ("mass", "temp", "surf_dens")
    assert F.GROUPS["G2_luminosity"] == ("l_bol", "t_bol", "lratio", "l_bol_over_mass")
    assert F.GROUPS["G3_70um"] == ("f70_1kpc", "color_70_250")
    assert F.GROUPS["G4_cold_dust"] == ("f160_1kpc", "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_250_350")


def test_partition_assertion_fires_on_overlap_and_gap(monkeypatch):
    bad = dict(F.GROUPS)
    bad["G1_sed_bulk"] = bad["G1_sed_bulk"] + ("l_bol",)
    monkeypatch.setattr(F, "GROUPS", bad)
    with pytest.raises(AssertionError):
        F.assert_groups_partition()
    gap = dict(F.GROUPS)
    gap["G1_sed_bulk"] = ("mass", "temp")
    monkeypatch.setattr(F, "GROUPS", gap)
    with pytest.raises(AssertionError):
        F.assert_groups_partition()


def test_there_are_25_sets_with_the_planned_composition():
    kinds = [s["kind"] for s in F.FEATURE_SETS.values()]
    assert F.N_FEATURE_SETS == len(F.FEATURE_SETS) == 25
    assert {k: kinds.count(k) for k in set(kinds)} == {"full": 1, "leave_one_group_out": 4, "group_only": 4, "leave_one_feature_out": 14, "control_70um": 2}
    assert F.FEATURE_SET_NAMES[0] == "full"
    assert F.FEATURE_SETS["full"]["columns"] == BASE_FEATURES


def test_each_set_is_what_its_name_says():
    full = set(BASE_FEATURES)
    for g, cols in F.GROUPS.items():
        assert set(F.FEATURE_SETS[f"drop_group_{g}"]["columns"]) == full - set(cols)
        assert set(F.FEATURE_SETS[f"only_group_{g}"]["columns"]) == set(cols)
    for f in BASE_FEATURES:
        assert set(F.FEATURE_SETS[f"drop_feat_{f}"]["columns"]) == full - {f}
        assert len(F.FEATURE_SETS[f"drop_feat_{f}"]["columns"]) == 13
    assert F.FEATURE_SETS["det70_only"]["columns"] == ("det70",)
    assert F.FEATURE_SETS["full_minus_G3_plus_det70"]["columns"] == tuple(c for c in BASE_FEATURES if c not in F.GROUPS["G3_70um"]) + ("det70",)
    for spec in F.FEATURE_SETS.values():           # BASE order is kept
        base_part = [c for c in spec["columns"] if c != "det70"]
        assert base_part == [c for c in BASE_FEATURES if c in base_part]


def test_every_set_passes_the_harness_forbidden_assertion():
    for name in F.FEATURE_SET_NAMES:
        assert_no_forbidden(F.get_columns(name), name)
    for bad in sorted(FORBIDDEN_FEATURES) + ["f24_extra", "f21x"]:
        with pytest.raises(AssertionError):
            assert_no_forbidden(list(BASE_FEATURES) + [bad])


def _raw(n=50, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.lognormal(size=(n, 14)), columns=BASE_FEATURES)
    df.loc[::3, "f70_1kpc"] = np.nan
    df.loc[1, "f70_1kpc"] = np.inf
    return df


def test_build_frame_rejects_forbidden_or_missing_columns():
    raw = _raw()
    F.build_frame(raw, "full")
    with pytest.raises(AssertionError):
        F.build_frame(raw.assign(f24=1.0), "full")
    with pytest.raises(AssertionError):
        F.build_frame(raw.assign(evol_flag=1), "drop_group_G3_70um")
    with pytest.raises(KeyError):
        F.build_frame(raw.drop(columns=["mass"]), "full")
    with pytest.raises(KeyError):
        F.build_frame(raw, "not_a_set")


def test_det70_is_the_detection_flag_of_the_raw_70um_flux():
    raw = _raw()
    fr = F.build_frame(raw, "det70_only")
    assert list(fr.columns) == ["det70"]
    expected = np.isfinite(raw["f70_1kpc"].to_numpy()).astype(float)
    assert np.array_equal(fr["det70"].to_numpy(), expected) and set(np.unique(expected)) == {0.0, 1.0}
    assert fr["det70"].iloc[1] == 0.0                         # +inf counts as missing, as in the frozen model's numeric frame
    fr2 = F.build_frame(raw, "full_minus_G3_plus_det70")
    assert "f70_1kpc" not in fr2.columns and "color_70_250" not in fr2.columns and fr2.columns[-1] == "det70" and fr2.shape[1] == 13


def test_frames_have_the_columns_of_their_set():
    raw = _raw()
    for name in F.FEATURE_SET_NAMES:
        assert tuple(F.build_frame(raw, name).columns) == F.FEATURE_SETS[name]["columns"]


def test_feature_values_are_passed_through_unchanged():
    raw = _raw()
    fr = F.build_frame(raw, "drop_group_G3_70um")
    for c in fr.columns:
        assert np.array_equal(fr[c].to_numpy(), raw[c].to_numpy(), equal_nan=True)


def test_permutation_units_are_four_groups_then_fourteen_features():
    units = F.permutation_units()
    assert [u[0] for u in units] == list(F.GROUP_NAMES) + list(BASE_FEATURES)
    assert [u[1] for u in units] == ["group"] * 4 + ["feature"] * 14


def test_the_plan_lists_exactly_these_sets(plan_template):
    assert set(plan_template["feature_sets"]) == set(F.FEATURE_SET_NAMES) and plan_template["n_feature_sets"] == 25
    for n, s in plan_template["feature_sets"].items():
        assert tuple(s["columns"]) == F.FEATURE_SETS[n]["columns"] and s["kind"] == F.FEATURE_SETS[n]["kind"]


def test_copied_modules_are_byte_identical_to_the_sibling_run():
    """abl_features.py and abl_boot.py are copies of the finished sibling run's modules (the receipt pins their hashes)."""
    import build_inputs as BI
    from conftest import CODE
    for name, pinned in BI.COPIED_FROM_SIBLING.items():
        assert BI.sha256_file(CODE / name) == pinned
