"""Audit M4: the mid-IR band-overlap ablation's feature sets, and the guarantee that f21/f22/f24/evol_flag never enter."""
import re

import pandas as pd
import pytest

import tfc_common as C
import tfc_cohort as K
import tfc_features as F
import tfc_models as M

FORBIDDEN = {"f21", "f22", "f24", "evol_flag", "f21_tot", "f22_tot", "f24_tot"}


def test_forbidden_set_is_exactly_the_audit_list():
    assert set(F.FORBIDDEN_FEATURES) == FORBIDDEN


@pytest.mark.parametrize("name", sorted(F.FEATURE_SETS))
def test_no_feature_set_contains_a_forbidden_column(name):
    cols = F.get_feature_set(name)
    assert not set(cols) & FORBIDDEN
    assert not [c for c in cols if re.match(r"f2[124]", c)]
    assert len(set(cols)) == len(cols) and set(cols) <= set(F.BASE_FEATURES)


def test_set_definitions_match_the_audit():
    full = F.get_feature_set("full")
    assert len(full) == 14 and full == F.BASE_FEATURES
    assert set(F.BASE_FEATURES) - set(F.get_feature_set("no_midir_derived")) == {"t_bol", "l_bol", "lratio", "l_bol_over_mass"}
    assert set(F.get_feature_set("herschel_only")) == {"mass", "temp", "surf_dens", "f70_1kpc", "f160_1kpc", "f250_1kpc",
                                                      "f350_1kpc", "f500_1kpc", "color_70_250", "color_250_350"}
    # the audit's two names are the same ten columns (documented in the README); the extra control is strictly smaller
    assert F.get_feature_set("no_midir_derived") == F.get_feature_set("herschel_only")
    assert set(F.get_feature_set("herschel_photometry_only")) < set(F.get_feature_set("herschel_only"))
    assert F.EXTRA_SETS == ("herschel_photometry_only",) and set(F.AUDIT_SETS) == {"full", "no_midir_derived", "herschel_only"}


@pytest.mark.parametrize("bad", sorted(FORBIDDEN))
def test_assertion_trips_on_every_forbidden_column(bad):
    with pytest.raises(AssertionError):
        F.assert_no_forbidden(["mass", bad])
    frame = pd.DataFrame({c: [1.0, 2.0] for c in F.BASE_FEATURES} | {bad: [1.0, 2.0]})
    with pytest.raises(AssertionError):
        F.select_columns(frame, "full")
    with pytest.raises(AssertionError):
        M.fit_random_forest(frame, [0, 1], pd.Series(["a", "b"]), "original", seed=0)


def test_forbidden_name_cannot_be_smuggled_into_a_set(monkeypatch):
    monkeypatch.setitem(F.FEATURE_SETS, "evil", F.BASE_FEATURES + ("f24",))
    with pytest.raises(AssertionError):
        F.get_feature_set("evil")
    monkeypatch.setitem(F.FEATURE_SETS, "evil2", ("mass", "f22_tot"))
    with pytest.raises(AssertionError):
        F.get_feature_set("evil2")
    with pytest.raises(KeyError):
        F.get_feature_set("no_such_set")


def test_frozen_loader_cannot_emit_a_forbidden_column():
    data = C.load_frozen("data")
    assert tuple(data.BASE_FEATURES) == F.BASE_FEATURES and tuple(data.SELECTED_FEATURES) <= F.BASE_FEATURES
    source = C.frozen_path("data.py").read_text()
    for name in FORBIDDEN:
        assert not re.search(rf"[\"']{name}[\"']", source), f"frozen data.py mentions {name}"


def test_bundle_never_carries_them_and_assembly_x_does():
    for task in C.TASKS:
        for part in C.PARTITIONS:
            frame = K.load_bundle_frame(task, part)
            assert not set(frame.columns) & FORBIDDEN
            assert set(F.BASE_FEATURES) <= set(frame.columns)
    assembly = set(pd.read_csv(C.assembly_dir() / "X_train_buffer_0arcmin.csv", nrows=0).columns)
    assert FORBIDDEN <= assembly            # the raw assembly table DOES contain them; the loader's selection drops them


def test_band_overlap_columns_are_dropped_only_where_expected():
    assert F.midir_dropped("full") == ()
    assert set(F.midir_dropped("no_midir_derived")) == set(F.MIDIR_DERIVED)
    assert set(F.midir_dropped("herschel_photometry_only")) == set(F.MIDIR_DERIVED) | {"mass", "temp", "surf_dens"}
