#!/usr/bin/env python3
"""Which configurations does the standardisation flaw touch, and by how much (Mac, light; reads CSVs only).

Joins, for every CNN configuration of the frozen round-3 run, (a) the scan of the training-set standardisation
(``outputs/diagnostics/scan_standardisation.csv``: near-dead columns and the largest validation |z| of the configuration's feature
matrix and task rows) with (b) the selected validation metric before and after the patched refit (``before_after_results.csv``; the
configurations that were not refit have no 'after').  Writes ``affected_configs.csv`` (all CNN rows) and prints the summary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ORIG = RUN.parent / "2026-11-28_image_probe_v2" / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare-dir", type=Path, required=True, help="directory of compare_before_after.py outputs (before_after_results.csv, before_after_anomaly.csv)")
    ap.add_argument("--scan", type=Path, default=RUN / "outputs/diagnostics/scan_standardisation.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = pd.read_csv(ORIG / "results_validation_v2.csv", keep_default_na=False)
    res = res[res.family == "cnn"].copy()
    res["metric_before"] = np.where(res.task == "mean_class", pd.to_numeric(res.rmse, errors="coerce"), pd.to_numeric(res.log_loss, errors="coerce"))
    res["metric_name"] = np.where(res.task == "mean_class", "rmse", "log_loss")
    res = res[["sample", "buffer", "task", "mode", "variant", "rep", "net", "ln", "featset", "area", "selected_penalty", "at_grid_edge", "metric_name", "metric_before"]]
    scan = pd.read_csv(a.scan, keep_default_na=False)
    keys = ["sample", "buffer", "variant", "rep", "net", "ln", "featset", "task"]
    scan = scan[keys + ["ntr", "nva", "p", "n_sd0", "n_sd_lt_1e3", "n_sd_lt_1e2", "zva_absmax", "n_gt100", "rows_gt100", "rownorm_ratio"]]
    t = res.merge(scan, on=keys, how="left")
    ba = pd.read_csv(a.compare_dir / "before_after_results.csv", keep_default_na=False)
    ba2 = pd.read_csv(a.compare_dir / "before_after_anomaly.csv", keep_default_na=False)
    ba = pd.concat([ba, ba2]).drop_duplicates(subset=["sample", "buffer", "task", "mode", "variant", "rep", "net", "ln", "featset", "area"])
    t = t.merge(ba[["sample", "buffer", "task", "mode", "variant", "rep", "net", "ln", "featset", "area", "metric_after", "penalty_after", "at_edge_after"]],
                on=["sample", "buffer", "task", "mode", "variant", "rep", "net", "ln", "featset", "area"], how="left")
    t["metric_after"] = pd.to_numeric(t["metric_after"], errors="coerce")
    t["delta"] = t.metric_after - t.metric_before
    t.sort_values("zva_absmax", ascending=False).to_csv(a.out, index=False)
    t["flaw_touches"] = t.zva_absmax > 100
    print(t.groupby("net").agg(n=("flaw_touches", "size"), n_zva_gt100=("flaw_touches", "sum"), max_z=("zva_absmax", "max")))
    print(t[t.net == "resnet18"].groupby("task").agg(n=("delta", "size"), n_refit=("delta", lambda s: int(s.notna().sum()))))


if __name__ == "__main__":
    main()
