"""S4: the field-recognition gate (policy section 9): summaries, models, permutation nulls, and the saved real output."""
import json
from pathlib import Path

import numpy as np
import pytest

import v2_gate as G

RUN = Path(__file__).resolve().parents[1]


def _sky(n=1500, seed=0, ambiguous=True):
    """Clumps on a strip of sky; the tile follows the longitude, but inside +-0.35 deg of a boundary it is one of the two neighbours
    at random (the map-choice ambiguity), so position alone cannot be perfect."""
    rng = np.random.default_rng(seed)
    l = rng.uniform(10.0, 21.0, n)
    b = rng.uniform(-1.0, 1.0, n)
    edges = np.arange(10.0, 21.1, 2.2)
    tile = np.clip(np.searchsorted(edges, l) - 1, 0, 4)
    if ambiguous:
        near_hi = (edges[tile + 1] - l) < 0.5
        flip = near_hi & (rng.uniform(size=n) < 0.5)
        tile = np.where(flip, np.minimum(tile + 1, 4), tile)
    return l, b, tile


def test_image_summaries_are_the_declared_per_band_statistics():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1, (4, 5, 50, 50)).astype(np.float32)
    s = G.image_summaries(z)
    assert s.shape == (4, 25) and len(G.image_summary_names()) == 25
    f = z.astype(np.float64).reshape(4, 5, -1)
    assert np.allclose(s[:, 0], f[:, 0].mean(axis=1)) and np.allclose(s[:, 1], f[:, 0].std(axis=1))
    assert np.allclose(s[:, 2], np.percentile(f[:, 0], 10, axis=1)) and np.allclose(s[:, 4], np.percentile(f[:, 0], 90, axis=1))
    assert np.allclose(s[:, 5 + 3], np.percentile(f[:, 1], 50, axis=1))


def test_permutations_keep_the_row_multiset_globally_and_inside_blocks():
    rng = np.random.default_rng(2)
    S = rng.normal(size=(200, 3))
    blocks = np.repeat(np.arange(20), 10)
    g = G.permute_rows(S, rng)
    assert not np.array_equal(g, S) and np.allclose(np.sort(g, axis=0), np.sort(S, axis=0))
    w = G.permute_rows(S, rng, blocks)
    assert not np.array_equal(w, S)
    for k in range(20):
        assert np.allclose(np.sort(w[blocks == k], axis=0), np.sort(S[blocks == k], axis=0))
    assert not np.allclose(np.sort(w[:10], axis=0), np.sort(g[:10], axis=0))


def test_gate_finds_tile_information_that_position_alone_lacks():
    l, b, tile = _sky(seed=3)
    rng = np.random.default_rng(4)
    offsets = rng.normal(0, 2.0, (5, 6))                                  # each tile has its own summary signature
    summ = offsets[tile] + rng.normal(0, 0.8, (len(tile), 6))
    r = G.run_gate(summ, l, b, tile, n_perm=6, seed=1, min_per_tile=20)
    assert r["n_tiles"] == 5
    assert r["models"]["summ_only"]["accuracy"] > r["models"]["chance"]["accuracy"] + 0.3
    e = r["effect_of_summaries_given_position"]["pos_spline"]
    assert e["delta_accuracy"] > 0.02 and e["delta_log_loss"] < -0.03
    for kind in ("global_permutation", "within_block_permutation"):
        nl = r["permutation_nulls_pos_spline"][kind]
        assert nl["observed_delta_log_loss"] < min(nl["null_delta_log_loss"])
        assert nl["p_value_log_loss"] == pytest.approx(1 / 7)               # smallest attainable with 6 permutations
    assert r["l_from_summaries"]["r2"] > 0.0


def test_gate_reports_no_effect_for_summaries_that_are_pure_noise():
    l, b, tile = _sky(seed=5)
    summ = np.random.default_rng(6).normal(size=(len(tile), 6))
    r = G.run_gate(summ, l, b, tile, n_perm=4, seed=2, min_per_tile=20)
    assert abs(r["models"]["summ_only"]["accuracy"] - r["models"]["chance"]["accuracy"]) < 0.06
    assert r["effect_of_summaries_given_position"]["pos_spline"]["delta_log_loss"] > -0.01
    assert r["l_from_summaries"]["r2"] < 0.05


def test_gate_summaries_that_only_encode_position_do_not_beat_the_position_model():
    l, b, tile = _sky(seed=7)
    summ = np.stack([l, l ** 2, np.sin(l)], axis=1) + np.random.default_rng(8).normal(0, 0.05, (len(l), 3))
    r = G.run_gate(summ, l, b, tile, n_perm=4, seed=3, min_per_tile=20)
    assert r["l_from_summaries"]["r2"] > 0.9                                 # they carry position ...
    assert r["effect_of_summaries_given_position"]["pos_spline"]["delta_log_loss"] > -0.02   # ... but nothing beyond it


def test_tiles_with_few_clumps_are_dropped_and_reported():
    l, b, tile = _sky(seed=9)
    tile = tile.copy()
    tile[:5] = 99                                                            # a rare tile with 5 clumps
    r = G.run_gate(np.random.default_rng(1).normal(size=(len(l), 3)), l, b, tile, n_perm=1, min_per_tile=20)
    assert r["tiles_dropped_min_count"] == {"99": 5} and r["n_tiles"] == 5 and r["n_clumps"] == len(l) - 5


def test_saved_real_gate_output_has_both_variants_and_train_validation_only():
    d = json.loads((RUN / "outputs/field_recognition_gate.json").read_text())
    assert d["partitions"] == ["train", "validation"] and d["buffer"] == 0
    assert set(d["samples"]["B"]) == {"v1", "allsub", "nosub"}
    for v, r in d["samples"]["B"].items():
        assert r["n_tiles"] == 18 and r["n_clumps"] == 14035 and r["n_summary_features"] == 45
        assert {"chance", "pos_linear", "pos_spline", "summ_only", "pos_linear+summ", "pos_spline+summ"} <= set(r["models"])
        assert r["models"]["pos_spline"]["accuracy"] > 0.9 and r["models"]["chance"]["accuracy"] < 0.08
        for kind in ("global_permutation", "within_block_permutation"):
            nl = r["permutation_nulls_pos_spline"][kind]
            assert nl["n_perm"] == 20 and len(nl["null_delta_log_loss"]) == 20 and 1 / 21 - 1e-12 <= nl["p_value_log_loss"] <= 1.0
        assert 0.0 <= r["fraction_clumps_all_five_bands_same_tile"] <= 1.0
    # identical position-only models in all variants (the same folds and the same data)
    a, b, c = d["samples"]["B"]["v1"]["models"], d["samples"]["B"]["allsub"]["models"], d["samples"]["B"]["nosub"]["models"]
    assert a["pos_linear"] == b["pos_linear"] == c["pos_linear"]
    assert a["pos_spline"] == b["pos_spline"] == c["pos_spline"]
    assert a["chance"] == b["chance"] == c["chance"]
