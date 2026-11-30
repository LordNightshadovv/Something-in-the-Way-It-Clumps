"""Checks of this run's REAL outputs (2026-11-29; train and validation only): the diagnosis numbers, the refits, the freeze of round 3.

Reads only files of this run, the frozen round-3 outputs (read-only) and nothing held out.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
FROZEN = RUN.parent / "2026-11-28_image_probe_v2"
OUT = RUN / "outputs"
ANOM = "B__b0__v1__gray_imagenet__resnet18__none__field_target"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def test_the_frozen_round3_fits_are_byte_identical_to_their_recorded_hashes():
    lines = (FROZEN / "outputs/fits_sha256.txt").read_text().strip().splitlines()
    assert len(lines) == 1080
    for ln in lines:
        digest, name = ln.split(None, 1)
        assert _sha(FROZEN / "outputs/fits" / name.strip()) == digest, name


def test_the_scan_finds_the_flaw_in_resnet18_and_not_in_convnext():
    s = pd.read_csv(OUT / "diagnostics/scan_standardisation.csv")
    assert len(s) == 288
    assert s[s.net == "convnext_tiny"].zva_absmax.max() < 20                       # dense, signed features: no outlier column
    r = s[(s.net == "resnet18") & (s.featset == "field_target")]
    assert (r.groupby(["sample", "buffer", "variant", "rep", "task"]).zva_absmax.first() > 100).mean() > 0.8      # most ResNet-18 matrices
    a = s[(s["sample"] == "B") & (s.buffer == 0) & (s.variant == "v1") & (s.rep == "gray_imagenet") & (s.net == "resnet18") & (s.featset == "field_target")]
    assert len(a) == 3 and (a.zva_absmax > 9e4).all() and (a.n_sd_lt_1e3 >= 68).all()
    worst_other = r[~((r.variant == "v1") & (r.rep == "gray_imagenet") & (r["sample"] == "B") & (r.buffer == 0))].zva_absmax.max()
    assert worst_other < 5000 and a.zva_absmax.min() > 15 * worst_other                  # the anomalous cell is an order of magnitude beyond all others


def test_the_offending_validation_clumps_are_the_three_named_in_the_readme():
    t = (OUT / "diagnostics/offenders.txt").read_text()
    for clump in ("7831", "6648", "5288"):
        assert clump in t
    c = (OUT / "diagnostics/causal.txt").read_text()
    assert "(7831, 132976.0)" in c and "(6648, 47896.0)" in c and "(5288, 14778.0)" in c
    assert "best 0.6659 @ 1.0e+02" in c and "best 0.5618 @ 1.0e+00" in c                  # without the top-3 row-norm clumps


def test_the_refit_fits_carry_the_frozen_specs_and_are_resnet18_only():
    d = OUT / "fits_clip10"
    js = sorted(p for p in d.glob("*.json") if not p.name.startswith("_"))
    assert len(js) >= 126
    for jf in js:
        assert "__resnet18__" in jf.name and jf.with_suffix(".npz").exists()
        new, old = json.loads(jf.read_text()), json.loads((FROZEN / "outputs/fits" / jf.name).read_text())
        for k in ("spec", "key", "label_version", "primary_variant", "task", "n_train", "n_val", "n_features", "lambda_grid", "max_iter", "tol"):
            assert new[k] == old[k], (jf.name, k)
        assert new["saved_head"] is None                                               # no head of a refit is saved (Models/ is frozen)
        assert not np.allclose([g["val"][new["main_metric"]] for g in new["grid"]], [g["val"][old["main_metric"]] for g in old["grid"]]) or ANOM not in jf.name
    p = json.loads((d / "_patch.json").read_text())
    assert p["clip"] == 10.0 and p["floor_rel"] is None and p["label_version"] == "v3.2"


def test_the_anomalous_configuration_is_fixed():
    a = pd.read_csv(OUT / "before_after/before_after_anomaly.csv", keep_default_na=False)
    assert len(a) == 8
    b = a[a.task == "binary_class"]
    assert (pd.to_numeric(b.metric_before) > 0.66).all() and (pd.to_numeric(b.metric_after) < 0.58).all()
    assert (pd.to_numeric(b.penalty_before) == 100).all() and (pd.to_numeric(b.penalty_after) < 100).all()
    u = a[(a.task == "mean_class") & (a["mode"] == "unclipped")]
    c = a[(a.task == "mean_class") & (a["mode"] == "clipped")]
    assert (pd.to_numeric(u.metric_before) > 0.89).all() and (pd.to_numeric(u.metric_after) < 0.43).all()
    assert (pd.to_numeric(u.metric_after).to_numpy() - pd.to_numeric(c.metric_after).to_numpy() < 0.002).all()     # clipping no longer matters
    p = a[a.task == "presence"]
    assert (pd.to_numeric(p.metric_before) > 0.467).all() and (pd.to_numeric(p.metric_after) < 0.447).all()
    assert not (a.at_edge_after.astype(str) == "True").any()


def test_the_paired_summaries_lose_their_extreme_values_when_the_configuration_is_fixed():
    s = pd.read_csv(OUT / "before_after/paired_summary.csv")
    g = s[(s.comparison == "rep_gray_imagenet_minus_gray")]
    fro, fix = g[g.set == "frozen"].set_index("task"), g[g.set == "fixed"].set_index("task")
    assert fro.loc["mean_class", "max"] > 0.4 and fix.loc["mean_class", "max"] < 0.01
    assert fro.loc["binary_class", "max"] > 0.1 and fix.loc["binary_class", "max"] < 0.01
    c = s[(s.comparison == "ridge_clipped_minus_unclipped") & (s.task == "mean_class")].set_index("set")
    assert c.loc["frozen", "min"] < -0.4 and c.loc["fixed", "min"] > -0.01
    assert abs(c.loc["frozen_without_anomalous_config", "min"] - c.loc["fixed_without_anomalous_config", "min"]) < 0.01     # excluding it: nothing else was extreme


def test_the_merged_aggregation_replaced_exactly_the_refit_fits():
    r = json.loads((OUT / "aggregate_clip10/replaced_fits.json").read_text())
    keys = sorted(p.stem for p in (OUT / "fits_clip10").glob("*.json") if not p.name.startswith("_"))
    assert r["n_replaced"] == len(keys) and sorted(r["keys"]) == keys
    res = pd.read_csv(OUT / "aggregate_clip10/results_validation_v2.csv", keep_default_na=False)
    assert len(res) == 732                                                              # same rows as the frozen aggregation
    cnn = res[res.family == "cnn"]
    assert not ((cnn.at_grid_edge.astype(str) == "True")).any()                          # the four CNN edge selections are gone
