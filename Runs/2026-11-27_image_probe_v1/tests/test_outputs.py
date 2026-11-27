"""Consistency tests of the produced outputs (Mac).  Skipped until outputs/grid_results.csv exists."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import pytest

RUN = Path(__file__).resolve().parents[1]
OUT = RUN / "outputs"
sys.path.insert(0, str(RUN / "scripts"))
import probe_lib as PL   # noqa: E402

need = pytest.mark.skipif(not (OUT / "results_validation.csv").exists(), reason="outputs not produced yet")


@need
def test_all_configurations_present_with_full_grid():
    g = pd.read_csv(OUT / "grid_results.csv")
    keys = g.groupby(["sample", "task", "net", "feature_set", "validity"]).size()
    assert (keys == 13).all()
    # B: 2 nets x 2 feature sets x 2 validity + 2 controls; A: 2 x 2 + 2 controls; 3 tasks
    assert len(keys) == 3 * ((8 + 2) + (4 + 2))
    for s in ("B", "A"):
        sub = g[g["sample"] == s]
        assert set(sub.penalty.round(8)) == set(np.round(PL.PENALTY_GRID, 8))
    assert set(g[(g["sample"] == "A") & (~g.net.isin(["brightness", "brightness_allsub"]))].validity) == {"none"}


@need
def test_selected_is_argmin_of_main_metric_and_ci_contains_point_estimate():
    g = pd.read_csv(OUT / "grid_results.csv")
    r = pd.read_csv(OUT / "results_validation.csv")
    for (s, t, n, fs, v), d in g.groupby(["sample", "task", "net", "feature_set", "validity"]):
        m = "val_" + PL.TASK_MAIN_METRIC[t]
        sel = d[d.selected]
        assert len(sel) == 1 and sel[m].iloc[0] == d[m].min()
    for _, row in r.iterrows():
        m = PL.TASK_MAIN_METRIC[row.task]
        assert row[m + "_lo"] <= row[m] <= row[m + "_hi"], row.config
    s = json.loads((OUT / "aggregate_summary.json").read_text())
    assert s["max_abs_discrepancy_stored_vs_recomputed_grid_metrics"] < 1e-9
    assert s["n_boot"] == 1000


@need
def test_constant_baseline_is_training_rate():
    r = pd.read_csv(OUT / "results_validation.csv")
    for s in ("B", "A"):
        lab = pd.read_csv(OUT / f"export_meta/{s}_labels.csv")
        ix = pd.read_csv(OUT / f"export_meta/{s}_index.csv")
        tr = (ix.partition == "train").to_numpy()
        va = ~tr
        for t in PL.TASKS:
            e = lab[f"eligible_{t}"].to_numpy(bool) & lab[t].notna().to_numpy()
            y = lab[t].to_numpy(float)
            c = r[(r["sample"] == s) & (r.task == t) & (r.config == "constant")].iloc[0]
            p = y[tr & e].mean()
            if PL.TASK_KIND[t] == "clf":
                assert c["log_loss"] == pytest.approx(PL.log_loss(y[va & e], np.full((va & e).sum(), p)))
                assert c["average_precision"] == pytest.approx(y[va & e].mean())
            else:
                assert c["rmse"] == pytest.approx(PL.rmse(y[va & e], np.full((va & e).sum(), p)))


@need
def test_validation_predictions_cover_validation_clumps_only():
    for s in ("B", "A"):
        ix = pd.read_csv(OUT / f"export_meta/{s}_index.csv")
        val_ids = set(ix.loc[ix.partition == "validation", "clump_id"])
        for t in PL.TASKS:
            p = pd.read_csv(OUT / f"val_predictions_{s}_{t}.csv")
            assert set(p.clump_id) <= val_ids and p.clump_id.is_unique
            assert p.drop(columns=["clump_id"]).notna().all().all()
