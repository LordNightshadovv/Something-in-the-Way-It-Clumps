#!/usr/bin/env python3
"""Before / after tables of the issue-A3 standardisation patch (Mac, light; reads CSVs only).

Inputs: the frozen round-3 ``results_validation_v2.csv`` / ``paired_differences_v2.csv`` (read-only) and the same two files of the
aggregation with the refit ResNet-18 fits swapped in (``aggregate_fixed.py``).  Outputs (in ``--out``):
  before_after_results.csv     every configuration whose selected result changed (any metric by more than 1e-9), before and after
  before_after_anomaly.csv     the six configurations of the anomaly (v1 / gray_imagenet / ResNet-18, field + target, sample B, buffer 0)
  paired_summary.csv           per paired-difference family and task: n, min, max, median, n excluding zero (cluster 95%), for frozen / fixed /
                               frozen-without-the-anomalous-configuration / fixed-without ... (CNN rows only);
  paired_summary_resnet18.csv  the same restricted to rows whose first configuration is a ResNet-18 one
  anomaly_pairs_before_after.csv   the paired rows that involve the anomalous configuration, before and after
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ORIG = RUN.parent / "2026-11-28_image_probe_v2" / "outputs"
KEY = ["sample", "buffer", "task", "mode", "variant", "rep", "net", "ln", "featset", "area", "family"]
ANOM = "resnet18 field+target [v1, gray_imagenet"


def load_results(p: Path) -> pd.DataFrame:
    r = pd.read_csv(p, keep_default_na=False)
    r["metric"] = np.where(r.task == "mean_class", pd.to_numeric(r.rmse, errors="coerce"), pd.to_numeric(r.log_loss, errors="coerce"))
    r["metric_name"] = np.where(r.task == "mean_class", "rmse", "log_loss")
    return r


def is_anom_config(s: pd.Series) -> pd.Series:
    return s.astype(str).str.contains(ANOM, regex=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixed", type=Path, required=True, help="directory with the aggregation of the merged fits")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    b, f = load_results(ORIG / "results_validation_v2.csv"), load_results(a.fixed / "results_validation_v2.csv")
    m = b.merge(f, on=KEY + ["label"], suffixes=("_before", "_after"), how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), m["_merge"].value_counts()
    keep = ["sample", "buffer", "task", "mode", "variant", "rep", "net", "ln", "featset", "area", "family", "label"]
    cols = {"selected_penalty": "penalty", "at_grid_edge": "at_edge", "metric": "metric"}
    out = m[keep].copy()
    for c, n in cols.items():
        out[n + "_before"], out[n + "_after"] = m[c + "_before"], m[c + "_after"]
    out["metric_name"] = m["metric_name_before"]
    out["delta"] = pd.to_numeric(out.metric_after) - pd.to_numeric(out.metric_before)
    out["n_clipped_val_before"], out["n_clipped_val_after"] = m["n_clipped_val_before"], m["n_clipped_val_after"]
    changed = out[out.delta.abs() > 1e-9].sort_values(["task", "mode", "delta"])
    changed.to_csv(a.out / "before_after_results.csv", index=False)
    anom = out[(out.net == "resnet18") & (out.variant == "v1") & (out.rep == "gray_imagenet") & (out.featset == "field_target")].sort_values(["task", "mode", "area"])
    anom.to_csv(a.out / "before_after_anomaly.csv", index=False)

    pb = pd.read_csv(ORIG / "paired_differences_v2.csv", keep_default_na=False)
    pf = pd.read_csv(a.fixed / "paired_differences_v2.csv", keep_default_na=False)

    def involves(p):
        return is_anom_config(p.config) | is_anom_config(p.ref_config)

    def summ(p, label, pattern="resnet18|convnext_tiny"):
        rows = []
        p = p[~p.ref_config.astype(str).isin(["constant"]) | (p.comparison == "vs_constant")]
        p = p[p.config.astype(str).str.contains(pattern)]                                  # CNN configurations only (or one network)
        for (cmp, task), g in p.groupby(["comparison", "task"]):
            d = pd.to_numeric(g["diff"])
            rows.append(dict(set=label, comparison=cmp, task=task, n=len(g), min=d.min(), median=d.median(), max=d.max(),
                             n_excl_zero=int((g.excludes_zero_cluster.astype(str) == "True").sum())))
        return pd.DataFrame(rows)

    s = pd.concat([summ(pb, "frozen"), summ(pf, "fixed"), summ(pb[~involves(pb)], "frozen_without_anomalous_config"),
                   summ(pf[~involves(pf)], "fixed_without_anomalous_config")])
    s.to_csv(a.out / "paired_summary.csv", index=False)
    s18 = pd.concat([summ(pb, "frozen", "resnet18"), summ(pf, "fixed", "resnet18"), summ(pb[~involves(pb)], "frozen_without_anomalous_config", "resnet18"),
                     summ(pf[~involves(pf)], "fixed_without_anomalous_config", "resnet18")])
    s18.to_csv(a.out / "paired_summary_resnet18.csv", index=False)
    j = pb[involves(pb)].merge(pf[involves(pf)], on=["sample", "buffer", "task", "mode", "comparison", "config", "ref_config"], suffixes=("_before", "_after"), how="outer")
    j[["sample", "buffer", "task", "mode", "comparison", "config", "ref_config", "diff_before", "diff_after", "lo_cluster_before", "hi_cluster_before",
       "lo_cluster_after", "hi_cluster_after"]].to_csv(a.out / "anomaly_pairs_before_after.csv", index=False)
    print(f"{len(changed)} of {len(out)} selected results changed; anomalous-config rows {len(anom)}; paired rows involving it {len(j)}")


if __name__ == "__main__":
    main()
