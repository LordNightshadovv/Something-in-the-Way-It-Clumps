#!/usr/bin/env python3
"""Feature sets of the mid-IR band-overlap ablation (audit M4; Policies/yso_classification_policy_v3.md section 5).

Why: the YSO labels are built from GLIMPSE / AllWISE (W4 = 22 um) / MIPS (24 um) point sources.  Elia (2021)'s
`t_bol`, `l_bol` and `lratio` integrate 21-24 um fluxes where present, and `l_bol_over_mass` is `l_bol / mass`, so the
frozen 14-feature set carries mid-IR information that the 70-500 um Herschel images do not.  The ablation compares

    full               the frozen 14 BASE_FEATURES
    no_midir_derived   full minus {t_bol, l_bol, lratio, l_bol_over_mass}
    herschel_only      the audit's 70-500 um list: mass, temp, surf_dens, f70..f500_1kpc, color_70_250, color_250_350

NOTE (found while building this run): `no_midir_derived` and `herschel_only` name the SAME ten columns, because the
frozen feature set contains no other columns.  They are kept as two names (same columns, asserted) so that the ablation
reads as in the audit, and a third, strictly narrower set is added as a clearly labelled EXTRA control:

    herschel_photometry_only   (EXTRA, not in the audit) the five 1-kpc fluxes and the two colours only, i.e. without the
                               SED-derived mass / temp / surf_dens

Columns that must NEVER be a predictor: the mid-IR / flag columns of the assembly X files.  They are asserted absent in
every feature set, at selection time and again at fit time.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

BASE_FEATURES = (
    "mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass",
    "f70_1kpc", "f160_1kpc", "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_70_250", "color_250_350",
)

MIDIR_DERIVED = ("t_bol", "l_bol", "lratio", "l_bol_over_mass")

# mid-IR bands / evolutionary flag that overlap the target bands (and their `_tot` variants); never predictors
FORBIDDEN_FEATURES = frozenset({
    "f21", "f22", "f24", "evol_flag",
    "f21_tot", "f22_tot", "f24_tot",
})

FEATURE_SETS = {
    "full": BASE_FEATURES,
    "no_midir_derived": tuple(c for c in BASE_FEATURES if c not in MIDIR_DERIVED),
    "herschel_only": ("mass", "temp", "surf_dens", "f70_1kpc", "f160_1kpc", "f250_1kpc", "f350_1kpc", "f500_1kpc",
                      "color_70_250", "color_250_350"),
    "herschel_photometry_only": ("f70_1kpc", "f160_1kpc", "f250_1kpc", "f350_1kpc", "f500_1kpc",
                                 "color_70_250", "color_250_350"),
}
# the audit's two names for the same columns, plus the extra control
SET_NOTES = {
    "full": "the frozen 14 BASE_FEATURES",
    "no_midir_derived": "full minus t_bol, l_bol, lratio, l_bol_over_mass",
    "herschel_only": "audit list: mass, temp, surf_dens, five 1-kpc fluxes, two colours (same columns as no_midir_derived)",
    "herschel_photometry_only": "EXTRA control, not in the audit: five 1-kpc fluxes and two colours only",
}
AUDIT_SETS = ("full", "no_midir_derived", "herschel_only")
EXTRA_SETS = ("herschel_photometry_only",)

# log1p-transformed (positive, heavy-tailed) columns of the linear/neural preprocessing; the two colours are not.
# Same 12 columns as the catalogue re-run's combination preprocessing (cr_common.SCALE_COLUMNS).
POSITIVE_SCALE_COLUMNS = (
    "mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass",
    "f70_1kpc", "f160_1kpc", "f250_1kpc", "f350_1kpc", "f500_1kpc",
)
COLOR_COLUMNS = ("color_70_250", "color_250_350")

# the columns that are missing in a large share of the presence rows (70 um non-detections), flagged by indicators
MISSINGNESS_FOCUS = ("f70_1kpc", "color_70_250")


def assert_no_forbidden(columns, where: str = "feature set") -> None:
    """Raise if any mid-IR band, evolutionary flag or `_tot` variant is among `columns`."""
    bad = sorted(set(map(str, columns)) & FORBIDDEN_FEATURES)
    if bad:
        raise AssertionError(f"Forbidden mid-IR / flag columns in {where}: {bad}")
    low = sorted(c for c in map(str, columns) if c.startswith(("f21", "f22", "f24")))
    if low:
        raise AssertionError(f"Columns that look like mid-IR bands in {where}: {low}")


def get_feature_set(name: str) -> tuple:
    if name not in FEATURE_SETS:
        raise KeyError(f"Unknown feature set {name!r}; known: {sorted(FEATURE_SETS)}")
    cols = FEATURE_SETS[name]
    assert_no_forbidden(cols, f"feature set {name!r}")
    unknown = [c for c in cols if c not in BASE_FEATURES]
    if unknown:
        raise AssertionError(f"Feature set {name!r} contains columns outside BASE_FEATURES: {unknown}")
    if len(set(cols)) != len(cols):
        raise AssertionError(f"Duplicate columns in feature set {name!r}")
    return cols


def select_columns(frame, name: str):
    """The columns of `frame` in the order of feature set `name`; every feature must be present and none forbidden."""
    cols = get_feature_set(name)
    assert_no_forbidden(frame.columns, "input frame")          # a frame that carries them is a mistake upstream
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise KeyError(f"Missing feature columns {missing}")
    return frame.loc[:, list(cols)]


def midir_dropped(name: str) -> tuple:
    return tuple(c for c in BASE_FEATURES if c not in get_feature_set(name))
