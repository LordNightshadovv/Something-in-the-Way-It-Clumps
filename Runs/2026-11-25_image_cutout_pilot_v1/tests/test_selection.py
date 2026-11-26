"""Pilot-selection tests (spec s.11).  They read outputs/pilot_selection.csv, so run them
after ``scripts/select_pilot.py``.  No test-section label file is ever opened."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cutout_lib as L
import select_pilot as SP

SEL = L.RUN / "outputs/pilot_selection.csv"
pytestmark = pytest.mark.skipif(not SEL.exists(), reason="run select_pilot.py first")


@pytest.fixture(scope="module")
def sel():
    return pd.read_csv(SEL)


def test_group_counts_exactly_match_spec_section_11(sel):
    expected = {"train_rep": 48, "val_rep": 24, "stress_incomplete_v1": 8, "stress_stitched160_v1": 6,
                "stress_largest": 5, "stress_brightest70": 4, "stress_crowded": 5}
    assert sel.group.value_counts().to_dict() == expected
    assert len(sel) == 100 and sel.clump_id.is_unique


def test_no_clump_at_or_beyond_l_47_and_no_test_partition(sel):
    parents = L.load_parents().set_index("clump_id")
    lon = parents.loc[sel.clump_id, "pmw_glon_deg"].to_numpy()
    assert (lon < 47.0).all() and (lon >= 10.0).all()
    assert set(sel.partition) <= {"train", "validation"}
    assert (sel.pmw_glon_deg < 47.0).all()


def test_representative_cells_are_4_per_bin_per_label_group(sel):
    tr = sel[sel.group == "train_rep"]
    va = sel[sel.group == "val_rep"]
    cells = tr.groupby(["lon_bin", "label_group"]).size()
    assert len(cells) == 12 and (cells == 4).all()
    assert set(tr.lon_bin) == {"17-24.5", "24.5-32", "32-39.5", "39.5-47"}
    cells = va.groupby(["lon_bin", "label_group"]).size()
    assert len(cells) == 6 and (cells == 4).all()
    assert set(va.lon_bin) == {"10-13.5", "13.5-17"}
    assert set(tr.label_group) | set(va.label_group) == {"presence0", "binary0", "binary1"}
    assert (tr.partition == "train").all() and (va.partition == "validation").all()
    assert sel[sel.group.isin(["train_rep", "val_rep"])].in_zero_buffer_set.all()
    # bins respect the stated longitude limits
    for r in pd.concat([tr, va]).itertuples():
        lo, hi = (float(x) for x in r.lon_bin.split("-"))
        assert lo <= r.pmw_glon_deg < hi


def test_stress_groups_follow_their_rules(sel):
    v1 = pd.read_csv(L.V1_MANIFEST, usecols=["clump_id", "status", "source_160um"]).set_index("clump_id")
    inc = sel[sel.group == "stress_incomplete_v1"]
    assert (v1.loc[inc.clump_id, "status"] != "complete").all()
    st = sel[sel.group == "stress_stitched160_v1"]
    assert (v1.loc[st.clump_id, "source_160um"].str.count("image=") > 1).all()
    lg = sel[sel.group == "stress_largest"].sort_values("rank_in_group")
    assert lg.v1_side_arcsec.is_monotonic_decreasing and len(lg) == 5
    br = sel[sel.group == "stress_brightest70"].sort_values("rank_in_group")
    assert br.v1_max70.is_monotonic_decreasing
    cr = sel[sel.group == "stress_crowded"].sort_values("rank_in_group")
    assert cr.n_centres_150.is_monotonic_decreasing and cr.n_centres_150.min() >= 4


def test_selection_is_deterministic_and_independent_of_input_row_order(sel):
    parents = L.load_parents()
    labels = SP.load_labels()
    v1 = SP.v1_statistics(parents, L.RUN / "outputs/v1_cutout_stats.csv")
    n150 = SP.crowding(parents, 150.0)
    a = SP.select(parents, labels, v1, n150)
    perm = np.random.default_rng(0).permutation(len(v1))
    v1s = v1.iloc[perm].reset_index(drop=True)
    labs = labels.sample(frac=1.0, random_state=1).reset_index(drop=True)
    n150s = pd.Series(n150, index=v1.index).iloc[perm].to_numpy()
    b = SP.select(parents, labs, v1s, n150s)
    pd.testing.assert_frame_equal(a[["clump_id", "group", "rank_in_group"]].reset_index(drop=True),
                                  b[["clump_id", "group", "rank_in_group"]].reset_index(drop=True))
    pd.testing.assert_frame_equal(a[["clump_id", "group"]].reset_index(drop=True), sel[["clump_id", "group"]])
    assert L.SEED == 20261125


def test_selection_never_reads_test_label_files(monkeypatch):
    opened = []
    real = pd.read_csv

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(pd, "read_csv", spy)
    SP.load_labels()
    assert opened and all("y_test" not in p and "ids_test" not in p for p in opened)
    assert "y_test" not in inspect.getsource(SP)


def test_crowding_counts_centres_in_square_field():
    w = L.grid_wcs(30.0, 0.3)

    def at(dx_w, dy_n):
        l, b = w.wcs_pix2world(24.5 + dx_w / 3.0, 24.5 + dy_n / 3.0, 0)
        return float(l), float(b)

    pts = [(0.0, 0.0), at(30.0, 30.0), at(74.0, -74.0), at(80.0, 0.0)]   # last is outside the square
    p = pd.DataFrame({"clump_id": [1, 2, 3, 4], "pmw_glon_deg": [30.0] + [x[0] for x in pts[1:]],
                      "pmw_glat_deg": [0.3] + [x[1] for x in pts[1:]]})
    p.loc[0, "pmw_glon_deg"], p.loc[0, "pmw_glat_deg"] = 30.0, 0.3
    n = SP.crowding(p, 150.0)
    assert n[0] == 2                    # clumps 2 and 3 are inside, clump 4 (80" west) is not
    assert n[3] == 2                    # clump 4 sees clumps 2 and 3 but not clump 1 (80" away)
