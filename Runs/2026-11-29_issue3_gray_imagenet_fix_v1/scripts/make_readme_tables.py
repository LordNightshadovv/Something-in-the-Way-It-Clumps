#!/usr/bin/env python3
"""Markdown tables for the README from the before/after CSVs (Mac, light; reads CSVs only).  Writes ``readme_tables.md``."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def fmt(x, nd=4, sign=False):
    if pd.isna(x):
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True, help="outputs/before_after")
    a = ap.parse_args()
    d = a.dir
    out = []
    an = pd.read_csv(d / "before_after_anomaly.csv", keep_default_na=False)
    out.append("### anomalous configuration, before / after (area none and logN)\n")
    out.append("| task | mode | area | metric | frozen | patched | change | selected penalty frozen -> patched | at edge frozen -> patched |\n|---|---|---|---|---:|---:|---:|---|---|")
    for _, r in an.iterrows():
        out.append(f"| {r.task} | {r['mode'] or '-'} | {r.area} | {r.metric_name} | {fmt(float(r.metric_before))} | {fmt(float(r.metric_after))} | {fmt(float(r.delta), sign=True)} | "
                   f"{float(r.penalty_before):g} -> {float(r.penalty_after):g} | {r.at_edge_before} -> {r.at_edge_after} |")
    ba = pd.read_csv(d / "before_after_results.csv", keep_default_na=False)
    ba = ba[~((ba.net == "resnet18") & (ba.variant == "v1") & (ba.rep == "gray_imagenet") & (ba.featset == "field_target"))]
    out.append("\n### all other ResNet-18 configurations whose selected result changed: change of the metric (patched - frozen)\n")
    out.append("| task / mode | n changed | median | min | max | improved | worse |\n|---|---:|---:|---:|---:|---:|---:|")
    for (t, m), g in ba.groupby(["task", "mode"]):
        dl = pd.to_numeric(g.delta)
        out.append(f"| {t} {m or ''} | {len(g)} | {fmt(dl.median(), sign=True)} | {fmt(dl.min(), sign=True)} | {fmt(dl.max(), sign=True)} | {int((dl < -1e-9).sum())} | {int((dl > 1e-9).sum())} |")
    s = pd.read_csv(d / "paired_summary_resnet18.csv")
    out.append("\n### paired differences of ResNet-18 configurations (minimum / maximum over the rows; `n` rows; intervals excluding zero (cluster 95%) in brackets)\n")
    out.append("| comparison | task | frozen min / max [excl. 0] | patched min / max [excl. 0] | frozen without the anomalous config min / max | patched without it min / max |\n|---|---|---|---|---|---|")
    for cmpn in ["rep_gray_imagenet_minus_gray", "ridge_clipped_minus_unclipped", "norm_allsub_minus_v1", "norm_allsub_minus_nosub", "vs_constant",
                 "vs_brightness_only_ellipse", "vs_brightness_only_field", "area_logN_minus_none", "rep_gray_clip_minus_gray", "rep_rgb2_minus_gray",
                 "rep_rgb2_imagenet_minus_gray"]:
        for task in ("presence", "binary_class", "mean_class"):
            g = s[(s.comparison == cmpn) & (s.task == task)].set_index("set")
            if g.empty:
                continue
            cell = lambda k, ex=True: (f"{fmt(g.loc[k, 'min'], 3, True)} / {fmt(g.loc[k, 'max'], 3, True)}" + (f" [{int(g.loc[k, 'n_excl_zero'])}/{int(g.loc[k, 'n'])}]" if ex else "")) if k in g.index else "-"
            out.append(f"| {cmpn} | {task} | {cell('frozen')} | {cell('fixed')} | {cell('frozen_without_anomalous_config', False)} | {cell('fixed_without_anomalous_config', False)} |")
    ap_ = pd.read_csv(d / "anomaly_pairs_before_after.csv", keep_default_na=False)
    out.append("\n### paired rows of the anomalous configuration (area none): difference [cluster 95% interval], frozen -> patched\n")
    out.append("| comparison | task / mode | frozen | patched |\n|---|---|---|---|")
    x = ap_[ap_.config.str.contains("area=none") & ap_.comparison.isin(["rep_gray_imagenet_minus_gray", "ridge_clipped_minus_unclipped", "norm_allsub_minus_v1", "vs_constant",
                                                                          "vs_brightness_only_ellipse", "vs_brightness_only_field"])]
    for _, r in x.sort_values(["comparison", "task", "mode"]).iterrows():
        f = lambda dd, lo, hi: f"{float(dd):+.4f} [{float(lo):+.4f}, {float(hi):+.4f}]"
        out.append(f"| {r.comparison} | {r.task} {r['mode'] or ''} | {f(r.diff_before, r.lo_cluster_before, r.hi_cluster_before)} | {f(r.diff_after, r.lo_cluster_after, r.hi_cluster_after)} |")
    (d / "readme_tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
