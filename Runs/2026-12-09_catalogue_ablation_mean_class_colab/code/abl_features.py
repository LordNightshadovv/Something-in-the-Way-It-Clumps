#!/usr/bin/env python3
"""Feature sets of the catalogue feature ablation (run 2026-12-09_catalogue_ablation_colab).

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.

The 14 BASE_FEATURES of the round-3 harness (`tfc_features`, vendored byte-identically) are partitioned into four groups:

    G1_sed_bulk       mass, temp, surf_dens
    G2_luminosity     l_bol, t_bol, lratio, l_bol_over_mass          (touches mid-IR bands through the Elia SED fits)
    G3_70um           f70_1kpc, color_70_250
    G4_cold_dust      f160_1kpc, f250_1kpc, f350_1kpc, f500_1kpc, color_250_350

and the feature sets are

    full                        the 14 BASE_FEATURES                                              (1)
    drop_group_<G>              full minus one group                                              (4)
    only_group_<G>              one group alone                                                   (4)
    drop_feat_<f>               full minus one single feature                                     (14)
    det70_only                  one 0/1 column `det70` = "f70_1kpc is not missing"                (1)
    full_minus_G3_plus_det70    full minus G3, plus the same single 0/1 column `det70`            (1)

= 25 feature sets.  (The task brief says 26; its own enumeration gives 25.  No set was added to reach 26.)

`det70` is built from the raw `f70_1kpc` column of a row (NaN -> 0.0, value -> 1.0).  It is not a harness feature: the harness's
`get_feature_set` / `select_columns` insist on BASE_FEATURES, so this module builds its frames itself, but every column list is
checked with the harness's `assert_no_forbidden` (mid-IR bands f21 / f22 / f24, evol_flag and their `_tot` variants).
Column order is the order of BASE_FEATURES (then `det70`), exactly as the harness orders a feature set.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from tfc_features import BASE_FEATURES, assert_no_forbidden

GROUPS = {
    "G1_sed_bulk": ("mass", "temp", "surf_dens"),
    "G2_luminosity": ("l_bol", "t_bol", "lratio", "l_bol_over_mass"),
    "G3_70um": ("f70_1kpc", "color_70_250"),
    "G4_cold_dust": ("f160_1kpc", "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_250_350"),
}
GROUP_NAMES = tuple(GROUPS)
DET70 = "det70"
DET70_SOURCE = "f70_1kpc"
CONTROL_SETS = ("det70_only", "full_minus_G3_plus_det70")


def assert_groups_partition() -> None:
    """The four groups are disjoint and their union is exactly the 14 BASE_FEATURES."""
    flat = [c for g in GROUPS.values() for c in g]
    if len(flat) != len(set(flat)):
        raise AssertionError(f"a feature belongs to two groups: {sorted(c for c in set(flat) if flat.count(c) > 1)}")
    if set(flat) != set(BASE_FEATURES) or len(flat) != len(BASE_FEATURES):
        raise AssertionError(f"the groups do not partition BASE_FEATURES: missing {sorted(set(BASE_FEATURES) - set(flat))}, "
                             f"extra {sorted(set(flat) - set(BASE_FEATURES))}")


def _ordered(cols) -> tuple:
    keep = set(cols)
    return tuple(c for c in BASE_FEATURES if c in keep)


def _build_sets() -> dict:
    assert_groups_partition()
    sets = {"full": {"kind": "full", "columns": tuple(BASE_FEATURES), "note": "the 14 BASE_FEATURES"}}
    for g in GROUP_NAMES:
        sets[f"drop_group_{g}"] = {"kind": "leave_one_group_out", "columns": _ordered(set(BASE_FEATURES) - set(GROUPS[g])),
                                   "note": f"full minus {g}", "group": g}
    for g in GROUP_NAMES:
        sets[f"only_group_{g}"] = {"kind": "group_only", "columns": _ordered(GROUPS[g]), "note": f"{g} alone", "group": g}
    for f in BASE_FEATURES:
        sets[f"drop_feat_{f}"] = {"kind": "leave_one_feature_out", "columns": _ordered(set(BASE_FEATURES) - {f}),
                                  "note": f"full minus {f}", "feature": f}
    sets["det70_only"] = {"kind": "control_70um", "columns": (DET70,),
                          "note": f"a single 0/1 column: {DET70_SOURCE} is not missing"}
    sets["full_minus_G3_plus_det70"] = {"kind": "control_70um",
                                        "columns": _ordered(set(BASE_FEATURES) - set(GROUPS["G3_70um"])) + (DET70,),
                                        "note": "full with the G3 values replaced by the single 0/1 column det70"}
    for name, spec in sets.items():
        assert_no_forbidden(spec["columns"], f"feature set {name!r}")
        allowed = set(BASE_FEATURES) | {DET70}
        bad = [c for c in spec["columns"] if c not in allowed]
        if bad or len(set(spec["columns"])) != len(spec["columns"]):
            raise AssertionError(f"feature set {name!r} has unknown or duplicate columns {bad}")
    return sets


FEATURE_SETS = _build_sets()
FEATURE_SET_NAMES = tuple(FEATURE_SETS)
N_FEATURE_SETS = len(FEATURE_SETS)


def get_columns(name: str) -> tuple:
    if name not in FEATURE_SETS:
        raise KeyError(f"unknown feature set {name!r}")
    cols = FEATURE_SETS[name]["columns"]
    assert_no_forbidden(cols, f"feature set {name!r}")
    return cols


def build_frame(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    """The model input of feature set `name` from a raw frame that carries the 14 BASE_FEATURES (and nothing forbidden).

    `det70` is 1.0 where the raw `f70_1kpc` is observed and 0.0 where it is missing (or +-inf, which the harness treats as
    missing as well)."""
    cols = get_columns(name)
    assert_no_forbidden(raw.columns, "input frame")
    missing = [c for c in BASE_FEATURES if c not in raw.columns]
    if missing:
        raise KeyError(f"raw frame lacks BASE_FEATURES {missing}")
    out = {}
    for c in cols:
        if c == DET70:
            v = raw[DET70_SOURCE].astype(np.float64).replace([np.inf, -np.inf], np.nan)
            out[c] = v.notna().astype(np.float64)
        else:
            out[c] = raw[c]
    frame = pd.DataFrame(out, index=raw.index)
    assert_no_forbidden(frame.columns, f"model input of {name!r}")
    return frame


def permutation_units() -> list:
    """(unit name, kind, raw columns) of the grouped permutation importance: the four groups, then each single feature."""
    units = [(g, "group", tuple(GROUPS[g])) for g in GROUP_NAMES]
    units += [(f, "feature", (f,)) for f in BASE_FEATURES]
    return units
