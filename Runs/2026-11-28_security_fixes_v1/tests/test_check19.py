"""S4: independent edge / interior re-derivation for check #19 and the patched run_checks_v2."""
import json

import numpy as np
import pytest

from conftest import PATCHED, ROOT, load_by_path
import check19_independent as K

IDX = np.indices((6, 6))


def _grid_at_integer_positions(points):
    px = np.array([[p[0] for p in points]], float)
    py = np.array([[p[1] for p in points]], float)
    return px, py


def _source():
    """14 x 14 source map: valid everywhere except (a) a 2 x 2 interior hole and (b) a notch connected to the left array border."""
    valid = np.ones((14, 14), bool)
    valid[6:8, 6:8] = False             # interior hole (x=6..7, y=6..7)
    valid[3, 0:3] = False               # notch from the border: (x=0..2, y=3)
    return valid


def test_exterior_uses_8_connectivity_and_border_contact():
    valid = _source()
    ext = K.source_exterior(valid)
    assert ext[3, 0:3].all() and not ext[6:8, 6:8].any()
    diag = np.ones((8, 8), bool)
    for i in range(5):
        diag[i + 1, i + 1] = False       # a diagonal chain: 8-connected to itself, touches no border until it reaches (5,5)... then stops
    diag[0, 0] = False                   # joins the chain diagonally to the corner (border)
    assert K.source_exterior(diag)[1:6, 1:6].diagonal().all()      # 8-connectivity links the diagonal chain to the border pixel


def test_edge_and_interior_classification_on_integer_positions():
    valid = _source()
    px, py = _grid_at_integer_positions([(1, 3), (6, 6), (7, 7), (10, 10), (-2, 5), (30, 5)])
    r = K.classify_grid(px, py, valid)
    assert r["edge"][0].tolist() == [True, False, False, False, True, True]        # notch pixel, hole, hole, valid, outside, outside
    assert r["interior"][0].tolist() == [False, True, True, False, False, False]
    assert r["good"][0].tolist() == [False, False, False, True, False, False]


def test_corner_weight_threshold_is_1e6_over_4_regression():
    """A grid pixel with an exterior corner of weight 0.137 must be EDGE (an earlier draft used (1e-6 weight)/4 wrongly: 0.25)."""
    valid = np.ones((10, 10), bool)
    valid[0, 0] = False
    r = K.classify_grid(np.array([[0.863]]), np.array([[0.0]]), valid)
    assert r["edge"][0, 0] and not r["interior"][0, 0]
    assert K.CORNER_W_MIN == pytest.approx(2.5e-7)


def test_validity_threshold_is_1_minus_1e6():
    valid = np.ones((10, 10), bool)
    valid[5, 5] = False                                   # interior hole (not connected to the border)
    r = K.classify_grid(np.array([[4.0000005]]), np.array([[5.0]]), valid)     # invalid mass 5e-7 < 1e-6: still a valid grid pixel
    assert r["good"][0, 0] and not r["edge"][0, 0] and not r["interior"][0, 0]
    r = K.classify_grid(np.array([[4.000002]]), np.array([[5.0]]), valid)      # invalid mass 2e-6 > 1e-6: invalid, interior hole
    assert not r["good"][0, 0] and r["interior"][0, 0] and not r["edge"][0, 0]


def test_inclusion_flags_follow_policy_v11():
    full = {"n_valid": 2500, "n_invalid": 0, "n_invalid_ellipse": 0, "n_edge": 0, "n_interior": 0}
    hole_outside_ellipse = {"n_valid": 2490, "n_invalid": 10, "n_invalid_ellipse": 0, "n_edge": 0, "n_interior": 10}
    edge = {"n_valid": 2400, "n_invalid": 100, "n_invalid_ellipse": 0, "n_edge": 100, "n_interior": 0}
    hole_in_ellipse = {"n_valid": 2490, "n_invalid": 10, "n_invalid_ellipse": 3, "n_edge": 0, "n_interior": 10}
    empty = {"n_valid": 0, "n_invalid": 2500, "n_invalid_ellipse": 0, "n_edge": 0, "n_interior": 2500}
    assert K.inclusion_flags([full] * 5, True)["sample"] == "A"
    assert K.inclusion_flags([full] * 4 + [hole_outside_ellipse], True)["sample"] == "B"
    assert K.inclusion_flags([full] * 4 + [edge], True)["sample"] == "C"
    assert K.inclusion_flags([full] * 4 + [hole_in_ellipse], True)["sample"] == "C"
    assert K.inclusion_flags([full] * 4 + [empty], True)["sample"] == "none"
    assert K.inclusion_flags([full] * 5, False)["sample"] == "none"
    assert K.inclusion_flags([full] * 4 + [edge], True)["nested"]


def test_header_cards_that_lie_about_nedge_no_longer_pass():
    """The builder's NEDGE/NINTER cards are 0/n_invalid and INCL_B says True, but the geometry says the pixels are map-edge."""
    valid = _source()
    px, py = _grid_at_integer_positions([(1, 3), (2, 3), (10, 10)])
    r = K.classify_grid(px, py, valid)
    n_edge, n_int = int(r["edge"].sum()), int(r["interior"].sum())
    assert n_edge == 2 and n_int == 0
    ind = {"n_valid": 2498, "n_invalid": 2, "n_invalid_ellipse": 0, "n_edge": n_edge, "n_interior": n_int}
    lying_cards = {**ind, "n_edge": 0, "n_interior": 2}                        # what a corrupted/lying header would carry
    full = {"n_valid": 2500, "n_invalid": 0, "n_invalid_ellipse": 0, "n_edge": 0, "n_interior": 0}
    header = {"INCL_A": False, "INCL_B": True, "INCL_C": True, "SAMPLE": "B"}      # consistent with the lying cards
    flags_cards = K.inclusion_flags([full] * 4 + [lying_cards], True)               # the original check #19 logic: passes
    assert K.compare_with_header(flags_cards, header)[0]
    flags_ind = K.inclusion_flags([full] * 4 + [ind], True)                          # independent derivation: B is False
    ok, msg = K.compare_with_header(flags_ind, header)
    assert not ok and "B False/True" in msg


def test_mask_necessary_bounds():
    m = np.ones((50, 50), bool)
    m[0:3, 0:3] = False                  # touches the border: may be edge
    m[20:22, 20:22] = False              # enclosed: must be interior
    b = K.mask_necessary_bounds(m)
    assert b == {"edge_upper": 9, "interior_lower": 4}
    assert K.mask_necessary_bounds(np.ones((50, 50), bool)) == {"edge_upper": 0, "interior_lower": 0}


def test_patched_run_checks_does_not_use_nedge_for_the_inclusion_decision():
    src = (PATCHED / "image_cutouts_v2" / "run_checks_v2.py").read_text()
    orig = (ROOT / "Runs" / "2026-11-27_image_cutouts_v2" / "scripts" / "run_checks_v2.py").read_text()
    assert 'edge.append(bh["NEDGE"] > 0' in orig and 'edge.append(bh["NEDGE"] > 0' not in src
    assert "K19.classify_grid" in src and "K19.inclusion_flags" in src and "--results-dir" in src
    mod = load_by_path("patched_run_checks_for_test", PATCHED / "image_cutouts_v2" / "run_checks_v2.py")
    assert callable(mod.main) and mod.ORIGINAL_SCRIPTS.name == "scripts"


def test_saved_train_validation_agreement_report_is_consistent():
    rep = json.loads((PATCHED.parent / "outputs" / "check19_trainval_agreement.json").read_text())
    b, c = rep["band_level_agreement"], rep["clump_level_agreement"]
    n = rep["n_clump_bands_with_valid_pixels"]
    assert n > 0 and rep["n_clumps_checked"] > 0
    assert b["independent_vs_header_NEDGE_equal"] == b["independent_vs_header_NINTER_equal"] == n
    assert b["independent_vs_v03_rule_table_n_edge_equal"] == b["independent_vs_v03_rule_table_n_interior_equal"] == n
    assert c["inclusion_flags_independent_equal_header"] == rep["n_clumps_checked"]
    assert "test" not in rep["sections"] and set(rep["sections"]) <= {"train", "validation"}
