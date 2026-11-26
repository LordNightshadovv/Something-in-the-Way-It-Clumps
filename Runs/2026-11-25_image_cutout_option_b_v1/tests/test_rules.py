"""Option-B rules on synthetic masks and maps: ellipse touch, edge vs interior hole, map choice order."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import coverage_all as CA
import option_b_lib as O
import rule_b_all as R
import synth as S

L = O.L
CLUMP = (30.0, 0.3)


# ---------------------------------------------------------------------------------------------
# A.1: invalid pixel centre inside the FWHM ellipse
# ---------------------------------------------------------------------------------------------
def _ellipse_boundary_case():
    # PA = 0: A axis along +x (west). Pixel (row 27, col 26) has offsets (dx, dy) = (4.5", 7.5"):
    # (4.5/7.5)^2 + (7.5/9.375)^2 = 0.36 + 0.64 = 1 -> exactly on the boundary.
    dx, dy = L.pixel_offsets()
    assert dx[27, 26] == 4.5 and dy[27, 26] == 7.5
    return L.ellipse_inside(dx, dy, 15.0, 18.75, 0.0, 1.0)


def test_ellipse_touch_rule_inside_outside_and_boundary():
    ell = _ellipse_boundary_case()
    assert ell[27, 26]                       # boundary pixel centre counts as inside (<= 1)
    assert ell[24, 24] and ell[25, 25]       # clearly inside
    assert not ell[27, 27] and not ell[28, 26] and not ell[0, 0]   # outside
    base = np.ones((50, 50), bool)

    def n_touch(cells):
        g = base.copy()
        for c in cells:
            g[c] = False
        return int(O.invalid_in_ellipse(g, ell))

    assert n_touch([]) == 0
    assert n_touch([(24, 24)]) == 1                       # inside
    assert n_touch([(27, 26)]) == 1                       # exactly on the boundary: touches
    assert n_touch([(27, 27)]) == 0                       # just outside along x
    assert n_touch([(28, 26)]) == 0                       # just outside along y
    assert n_touch([(0, 0), (49, 49), (27, 27)]) == 0     # many invalid pixels, none inside
    assert n_touch([(24, 24), (25, 25), (27, 26), (27, 27)]) == 3
    # batch form agrees with the single-clump form
    g = np.stack([base.ravel(), base.ravel()])
    g[1, 24 * 50 + 24] = False
    np.testing.assert_array_equal(O.invalid_in_ellipse(g, np.stack([ell.ravel()] * 2), axis=1), [0, 1])


def test_ellipse_rule_with_rotation_and_axis_order():
    dx, dy = L.pixel_offsets()
    # elongated along north (PA = 90): invalid pixel 12" north is inside, 12" west is outside
    ell = L.ellipse_inside(dx, dy, 40.0, 12.0, 90.0, 1.0)
    north = (int(round(24.5 + 12.0 / 3.0)), 24)          # row ~ +12" north
    west = (24, int(round(24.5 + 12.0 / 3.0)))
    assert ell[north] and not ell[west]


# ---------------------------------------------------------------------------------------------
# A.2: exterior of the source map, edge vs interior hole (source-pixel level)
# ---------------------------------------------------------------------------------------------
def test_exterior_distinguishes_border_region_from_interior_hole():
    v = np.ones((40, 40), bool)
    v[:, :4] = False                       # unobserved strip touching the left border
    v[20:23, 20:23] = False                # enclosed hole
    ext = O.exterior_invalid(v)
    assert ext[:, :4].all()
    assert not ext[20:23, 20:23].any()
    assert not ext[v].any()                # valid pixels are never exterior


def test_exterior_connectivity_diagonal_touch():
    v = np.ones((40, 40), bool)
    v[0:10, 0] = False                     # border region
    v[10, 1] = False                       # diagonal neighbour of (9, 0)
    assert O.exterior_invalid(v, 8)[10, 1] and not O.exterior_invalid(v, 4)[10, 1]


def test_exterior_channel_to_border_and_degenerate_maps():
    v = np.ones((40, 40), bool)
    v[20, 0:30] = False                    # a one-pixel channel from the border into the map
    v[18:23, 28:33] = False                # blob at the end of the channel
    e = O.exterior_invalid(v)
    assert e[20, 0:30].all() and e[18:23, 28:33].all()
    assert not O.exterior_invalid(np.ones((10, 10), bool)).any()
    assert O.exterior_invalid(np.zeros((10, 10), bool)).all()
    # an invalid island fully surrounded by valid pixels but with a diagonal valid gap is still enclosed
    v = np.ones((12, 12), bool)
    v[5:7, 5:7] = False
    assert not O.exterior_invalid(v).any()


def test_stencil_edge_flags_on_a_synthetic_map():
    v = np.ones((40, 40), bool)
    v[:, :3] = False                       # unobserved strip x = 0..2 (touches border)
    v[20:22, 20:22] = False                # interior hole
    ext = O.exterior_invalid(v)
    v32 = v.astype(np.float32)
    pts = {"hole_core": (20.5, 20.5), "hole_side": (19.5, 20.5), "strip": (1.0, 10.0),
           "valid_next_to_strip": (3.5, 10.0), "strip_boundary": (2.5, 10.0), "outside_left": (-0.5, 10.0),
           "outside_right": (39.4, 10.0), "far_valid": (30.0, 30.0), "last_pixel": (39.0, 10.0)}
    px = np.array([p[0] for p in pts.values()])
    py = np.array([p[1] for p in pts.values()])
    w = O.validity_weights(v32, px, py)
    good = w >= O.WEIGHT_MIN
    edge, interior = O.stencil_edge_flags(px, py, good, ext, v.shape)
    res = {k: ("good" if good[i] else "edge" if edge[i] else "interior") for i, k in enumerate(pts)}
    assert res == {"hole_core": "interior", "hole_side": "interior", "strip": "edge", "valid_next_to_strip": "good",
                   "strip_boundary": "edge", "outside_left": "edge", "outside_right": "edge", "far_valid": "good",
                   "last_pixel": "good"}
    assert not (edge & good).any() and not (interior & good).any() and not (edge & interior).any()


def test_hole_touching_a_tiny_exterior_corner_is_edge_but_hole_next_to_strip_through_valid_gap_is_not():
    v = np.ones((40, 40), bool)
    v[:, :3] = False
    v[10:12, 5:7] = False                  # hole separated from the strip by two valid columns (x = 3, 4)
    ext = O.exterior_invalid(v)
    assert not ext[10:12, 5:7].any()
    v[10:12, 3:5] = False                  # now bridged: one component touching the border
    assert O.exterior_invalid(v)[10:12, 5:7].all()


# ---------------------------------------------------------------------------------------------
# End to end on synthetic maps: builder side
# ---------------------------------------------------------------------------------------------
def _build(index, store, ext, A=20.0, B=20.0, PA=0.0, clump=CLUMP):
    parents = S.parents_table([{"clump_id": 1, "lon": clump[0], "lat": clump[1], "A": A, "B": B, "PA": PA}])
    prod = O.build_clump_product_b(parents.iloc[0].to_dict(), parents, index, store, ext)
    return prod, O.option_b_decision(prod)


def test_hole_outside_ellipse_passes_hole_in_ellipse_fails_and_edge_fails():
    func = S.gaussian(0, 0, 8, 8, 0, 100.0)
    # hole 50" west, ellipse radius 10"
    index, store, ext = S.world_with_sky_holes(CLUMP, {(250, 30.0): [(50.0, 0.0, 8.0)]}, func=func)
    prod, v = _build(index, store, ext)
    bi = prod["binfo"][250]
    assert bi["n_invalid"] > 0 and bi["n_invalid_ellipse"] == 0 and bi["n_edge"] == 0 and bi["n_interior"] == bi["n_invalid"]
    assert v["B_coverage"] and not v["strict_coverage"] and v["incomplete_bands"] == [250]
    # hole on the clump
    index, store, ext = S.world_with_sky_holes(CLUMP, {(250, 30.0): [(3.0, 2.0, 5.0)]}, func=func)
    prod, v = _build(index, store, ext)
    assert prod["binfo"][250]["n_invalid_ellipse"] > 0 and v["hole_in_ellipse_bands"] == [250] and not v["B_coverage"]
    # field reaches beyond the source array (map edge), no hole at all inside the array
    index, store, ext = S.synthetic_world(CLUMP, func=func, centre_pix=(20.0, 250.0))
    prod, v = _build(index, store, ext)
    for b in L.BANDS:
        assert prod["binfo"][b]["n_edge"] > 0 and prod["binfo"][b]["n_invalid"] > 0
    assert v["map_edge_bands"] == list(L.BANDS) and not v["B_coverage"]
    # an unobserved region inside the array that reaches the array border: edge, also when away from the ellipse
    hole = np.zeros((500, 500), bool)
    hole[:, :235] = True                                  # x < 235 unobserved; the clump sits at x = 250
    index, store, ext = S.synthetic_world(CLUMP, func=func, holes={(350, 30.0): hole})
    prod, v = _build(index, store, ext)
    bi = prod["binfo"][350]
    assert bi["n_invalid"] > 0 and bi["n_edge"] == bi["n_invalid"] and bi["n_interior"] == 0
    assert bi["n_invalid_ellipse"] == 0 and v["map_edge_bands"] == [350] and not v["B_coverage"]
    # the same unobserved region closed off from the border is an interior hole and passes
    hole2 = np.zeros((500, 500), bool)
    hole2[200:300, 200:235] = True
    index, store, ext = S.synthetic_world(CLUMP, func=func, holes={(350, 30.0): hole2})
    prod, v = _build(index, store, ext)
    assert prod["binfo"][350]["n_edge"] == 0 and prod["binfo"][350]["n_invalid"] > 0 and v["B_coverage"]


def test_map_choice_B_order_end_to_end_and_difference_from_v1_rule():
    func = S.gaussian(0, 0, 8, 8, 0, 100.0)
    # near map (28.5): small hole ON the clump; far map (32.0): bigger hole 55" west, outside the ellipse
    holes = {(160, 28.5): [(0.0, 0.0, 4.0)], (160, 32.0): [(55.0, 0.0, 15.0)]}
    index, store, ext = S.world_with_sky_holes(CLUMP, holes, tile_lons=(28.5, 32.0), func=func)
    prod, v = _build(index, store, ext)
    r160, i160 = prod["bands"][160], prod["binfo"][160]
    assert r160.tile.longitude == 32.0 and i160["map_rule"] == "B_order" and i160["n_invalid_ellipse"] == 0
    assert i160["differs_from_v1"] is True and i160["v1_rule_tile"].startswith("synth_b160_l28.5")
    assert v["B_coverage"] and 160 in v["incomplete_bands"]
    # bands without any hole use the nearest complete map
    assert prod["bands"][350].tile.longitude == 28.5 and prod["binfo"][350]["map_rule"] == "complete_nearest"


def test_choose_index_b_criteria_in_order():
    c = O.choose_index_b
    # complete map beats incomplete even when farther
    assert c([2400, 2500, 2490], [0, 0, 0], [30.0, 35.0, 31.0], 30.0) == 1
    # two complete maps: nearest, ties to the lower longitude
    assert c([2500, 2500], [0, 0], [28.0, 31.0], 30.0) == 1
    assert c([2500, 2500], [0, 0], [32.0, 28.0], 30.0) == 1
    # no complete map: 1. fewest invalid inside the ellipse (even with fewer valid pixels)
    assert c([2490, 2400], [3, 0], [30.0, 31.0], 30.0) == 1
    # 2. equal ellipse counts: most valid pixels
    assert c([2400, 2450], [2, 2], [30.0, 33.0], 30.0) == 1
    # 3. equal both: nearest longitude
    assert c([2450, 2450], [2, 2], [33.0, 31.0], 30.0) == 1
    # 4. equal distance: lowest longitude
    assert c([2450, 2450], [2, 2], [32.0, 28.0], 30.0) == 1
    # no valid pixel anywhere
    assert c([0, 0], [100, 100], [30.0, 31.0], 30.0) is None
    # a map with no valid pixel never beats one with some, even if the ellipse counts tie
    assert c([0, 10], [50, 50], [30.0, 35.0], 30.0) == 1
    # the v1 rule differs exactly where expected
    assert O.choose_index_v1([2490, 2400], [30.0, 31.0], 30.0) == 0


def test_pick_maps_table_agrees_with_per_clump_choice_on_random_candidates():
    rng = np.random.default_rng(11)
    rows = []
    cases = []
    for pid in range(300):
        lon = 30.0 + rng.uniform(-1, 1)
        m = int(rng.integers(1, 5))
        nv = rng.choice([0, 2500, 2490, 2450, 2400, 2450], size=m).tolist()
        ie = rng.choice([0, 0, 2, 2, 5], size=m).tolist()
        tl = (np.round(rng.choice([28.0, 29.0, 30.0, 31.0, 32.0], size=m), 3)).tolist()
        for k in range(m):
            rows.append({"pid": pid, "band": 250, "tile_lon": tl[k], "parent_lon": lon, "n_valid": nv[k],
                         "n_invalid_ellipse": ie[k] if nv[k] != 2500 else 0, "tile": f"t{k}"})
        cases.append((nv, [ie[k] if nv[k] != 2500 else 0 for k in range(m)], tl, lon))
    tab = pd.DataFrame(rows)
    chB = O.pick_maps(tab, "B").set_index("pid")
    chV = O.pick_maps(tab, "v1").set_index("pid")
    for pid, (nv, ie, tl, lon) in enumerate(cases):
        i = O.choose_index_b(nv, ie, tl, lon)
        j = O.choose_index_v1(nv, tl, lon)
        # candidates may tie on every key (identical rows): compare the keys of the chosen rows
        if i is None:
            assert pid not in chB.index
        else:
            got = chB.loc[pid]
            assert (got.n_valid, got.n_invalid_ellipse, got.tile_lon) == (nv[i], ie[i], tl[i])
        if j is None:
            assert pid not in chV.index
        else:
            got = chV.loc[pid]
            assert (got.n_valid, got.tile_lon) == (nv[j], tl[j])


# ---------------------------------------------------------------------------------------------
# Vectorised, validity-only evaluation agrees with the builder; decision columns
# ---------------------------------------------------------------------------------------------
def test_validity_only_evaluation_matches_builder_and_decision_columns():
    func = S.gaussian(0, 0, 8, 8, 0, 100.0)
    holes = {(250, 30.0): [(50.0, 0.0, 8.0)],                    # interior hole outside the ellipse
             (350, 30.0): [(3.0, 2.0, 5.0)],                     # hole on the clump
             (500, 30.0): [(-30.0, 40.0, 6.0)]}                  # another interior hole
    index, store, ext = S.world_with_sky_holes(CLUMP, holes, func=func)
    parents = S.parents_table([{"clump_id": 1, "lon": CLUMP[0], "lat": CLUMP[1], "A": 20.0, "B": 20.0, "PA": 0.0}])
    prod, verdict = _build(index, store, ext)
    ra, dec = CA.grid_points(parents, index[70][0])
    ell = O.ellipse_masks(parents)
    frames = [pd.DataFrame(index=[0])]
    base = parents[["clump_id", "pmw_glon_deg", "pmw_glat_deg"]].copy()
    base["section"], base["section_support_pass"] = "train", True
    frames = [base]
    for b in L.BANDS:
        cand, un = O.eval_band_candidates(b, index[b], lambda t: store.valid(t), lambda t, c: ext.get(t, c),
                                          parents, ra, dec, ell, with_ext4=True)
        assert len(cand) == 1
        row = cand.iloc[0]
        bi = prod["binfo"][b]
        assert (row.n_valid, row.n_invalid_ellipse, row.n_edge, row.n_interior) == (
            bi["n_valid"], bi["n_invalid_ellipse"], bi["n_edge"], bi["n_interior"])
        frames.append(R.band_columns(parents, b, cand, un, ell.sum(1)))
    df = R.clump_columns(pd.concat(frames, axis=1))
    r = df.iloc[0]
    assert not r.strict_coverage and not r.B_coverage and r.C_pass_fillable
    assert r.hole_in_ellipse_350 and not r.hole_in_ellipse_250 and not r.hole_in_ellipse_500
    assert r.band_class_250 == "interior_holes_only" and r.band_class_350 == "interior_holes_only"
    assert r.band_class_70 == "complete"
    assert r.reason_strict == "incomplete:250;incomplete:350;incomplete:500"
    assert r.reason_B == "hole_in_ellipse:350"
    assert not r.strict_A and not r.B_pass and r.C_pass and r.max_filled_frac == pytest.approx(
        max(bi["n_invalid"] for bi in prod["binfo"].values()) / 2500)
    assert r.n_bands_with_holes == 3 and not r.recovered_B
    # remove the hole on the clump: B passes, strict fails -> recovered
    holes.pop((350, 30.0))
    index, store, ext = S.world_with_sky_holes(CLUMP, holes, func=func)
    frames = [base]
    for b in L.BANDS:
        cand, un = O.eval_band_candidates(b, index[b], lambda t: store.valid(t), lambda t, c: ext.get(t, c),
                                          parents, ra, dec, ell)
        frames.append(R.band_columns(parents, b, cand, un, ell.sum(1)))
    r = R.clump_columns(pd.concat(frames, axis=1)).iloc[0]
    assert r.B_coverage and r.B_pass and not r.strict_A and r.recovered_B and r.reason_B == "included"


def test_section_support_failure_is_a_separate_reason():
    func = S.gaussian(0, 0, 8, 8, 0, 100.0)
    index, store, ext = S.world_with_sky_holes(CLUMP, {}, func=func)
    parents = S.parents_table([{"clump_id": 1, "lon": CLUMP[0], "lat": CLUMP[1], "A": 20.0, "B": 20.0, "PA": 0.0}])
    ra, dec = CA.grid_points(parents, index[70][0])
    ell = O.ellipse_masks(parents)
    base = parents[["clump_id", "pmw_glon_deg", "pmw_glat_deg"]].copy()
    base["section"], base["section_support_pass"] = "train", False
    frames = [base]
    for b in L.BANDS:
        cand, un = O.eval_band_candidates(b, index[b], lambda t: store.valid(t), lambda t, c: ext.get(t, c),
                                          parents, ra, dec, ell)
        frames.append(R.band_columns(parents, b, cand, un, ell.sum(1)))
    r = R.clump_columns(pd.concat(frames, axis=1)).iloc[0]
    assert r.strict_coverage and r.B_coverage and not r.strict_A and not r.B_pass and not r.C_pass
    assert r.reason_strict == "section_support_fail" and r.reason_B == "section_support_fail"
