"""Inclusion flags A / B / C and reason strings (freeze record; v1 s5, v1.1 A.1 / A.2)."""
import itertools

import pytest

import cutouts_v2_lib as C

BANDS = C.BANDS


def binfo(n_invalid=0, n_invalid_ellipse=0, n_edge=0):
    return {"n_valid": 2500 - n_invalid, "n_invalid": n_invalid, "n_invalid_ellipse": n_invalid_ellipse, "n_edge": n_edge}


def flags(**per_band):
    return {b: C.band_flags(per_band.get(b, binfo())) for b in BANDS}


def test_complete_clump_is_in_all_three_samples():
    inc = C.inclusion(flags(), True)
    assert (inc["incl_A"], inc["incl_B"], inc["incl_C"], inc["sample"]) == (True, True, True, "A")
    assert inc["reason_A"] == inc["reason_B"] == inc["reason_C"] == "included"
    assert C.status_text(inc) == "included_A"


def test_hole_outside_ellipse_is_B_not_A():
    inc = C.inclusion({b: C.band_flags(binfo(16, 0, 0) if b == 250 else binfo()) for b in BANDS}, True)
    assert (inc["incl_A"], inc["incl_B"], inc["incl_C"], inc["sample"]) == (False, True, True, "B")
    assert inc["reason_A"] == "incomplete:250" and inc["reason_B"] == "included"
    assert C.status_text(inc) == "included_B_not_A"


def test_hole_in_ellipse_is_C_only():
    f = {b: C.band_flags(binfo(20, 4, 0) if b == 250 else binfo()) for b in BANDS}
    inc = C.inclusion(f, True)
    assert (inc["incl_A"], inc["incl_B"], inc["incl_C"], inc["sample"]) == (False, False, True, "C")
    assert inc["reason_B"] == "hole_in_ellipse:250" and inc["reason_C"] == "included"


def test_map_edge_excludes_from_B():
    f = {b: C.band_flags(binfo(30, 0, 12) if b == 70 else binfo()) for b in BANDS}
    inc = C.inclusion(f, True)
    assert not inc["incl_B"] and inc["incl_C"] and inc["reason_B"] == "map_edge:70"


def test_both_hole_in_ellipse_and_edge_give_two_tokens_in_band_order():
    f = {b: C.band_flags(binfo(40, 3, 5) if b == 160 else (binfo(10, 1, 0) if b == 500 else binfo())) for b in BANDS}
    inc = C.inclusion(f, True)
    assert inc["reason_B"] == "hole_in_ellipse:160;map_edge:160;hole_in_ellipse:500"
    assert inc["reason_A"] == "incomplete:160;incomplete:500"


def test_section_support_failure_excludes_from_every_sample():
    inc = C.inclusion(flags(), False)
    assert (inc["incl_A"], inc["incl_B"], inc["incl_C"], inc["sample"]) == (False, False, False, "none")
    assert inc["reason_A"].endswith("section_support_fail") and inc["reason_C"] == "section_support_fail"
    assert C.status_text(inc) == "excluded_section_support"


def test_band_without_any_valid_pixel_cannot_be_filled():
    f = {b: C.band_flags({"n_valid": 0, "n_invalid": 2500, "n_invalid_ellipse": 40, "n_edge": 0} if b == 350 else binfo()) for b in BANDS}
    inc = C.inclusion(f, True)
    assert not inc["C_fillable"] and not inc["incl_C"] and not inc["incl_B"]
    assert inc["reason_B"] == "no_valid_pixels:350" and inc["reason_C"] == "no_valid_pixels"


@pytest.mark.parametrize("ninv,nell,nedge,sp", list(itertools.product([0, 7], [0, 2], [0, 3], [True, False])))
def test_nesting_A_in_B_in_C_for_all_combinations(ninv, nell, nedge, sp):
    if nell > ninv or nedge > ninv:
        return
    f = {b: C.band_flags(binfo(ninv, nell, nedge) if b == 250 else binfo()) for b in BANDS}
    inc = C.inclusion(f, sp)
    assert (not inc["incl_A"] or inc["incl_B"]) and (not inc["incl_B"] or inc["incl_C"])


def test_policy_hash_guard_stops_on_difference(monkeypatch):
    monkeypatch.setitem(C.EXPECTED_POLICY_SHA, "v1", "0" * 64)
    with pytest.raises(C.PolicyHashError):
        C.policy_hashes()


def test_policy_hashes_are_the_frozen_ones():
    h = C.policy_hashes()
    assert h["v1"].startswith("33848d38") and h["v1"].endswith("2554e")
    assert h["v1_1"].startswith("5745fb59") and h["v1_1"].endswith("0efc8d")
    assert len(h["v1_2_freeze"]) == 64
