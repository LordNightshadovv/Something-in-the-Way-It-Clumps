#!/usr/bin/env python3
"""Stage 3 (Mac, light): metrics from the saved prediction files, matched seed aggregation, side-by-side tables.

Reads outputs/preds/*.json|csv (validation predictions only), recomputes every metric from the csv with the explicit hard
labels (`predicted`) and the strict `p > 0.5` convention, and writes outputs/results/:
  per_seed_metrics.csv, aggregated_metrics.csv                (every comparator: seed 42 AND the 3-seed mean)
  side_by_side_{sample}_{task}_{aggregation}.csv              (tabular comparators + image probe + controls, same clumps)
  m2_logloss_optimal_vs_frozen.csv, m4_feature_set_ablation.csv, p1_sensitivity.csv, results.md
Log loss is reported twice: `log_loss` (primary, probabilities clipped at 1e-15 like the image probes and the catalogue re-run)
and `log_loss_sklearn_eps` (scikit-learn's default clip, machine epsilon); see `tfc_metrics.py`.
Hook for later image results: `--external "B/presence:image_probe_v2 ResNet-18=PATH.csv:COLUMN"` (repeatable; the csv needs
clump_id and a probability column for EXACTLY the shared validation clumps of the sample/task it names; without the
`SAMPLE/TASK:` prefix the cohort is B/presence).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import tfc_common as C
import tfc_cohort as K
import tfc_compare as P
from tfc_metrics import REPORT_METRICS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds-dir", type=Path, default=C.OUT / "preds")
    ap.add_argument("--out-dir", type=Path, default=C.OUT / "results")
    ap.add_argument("--bundle-dir", type=Path, default=C.INPUTS)
    ap.add_argument("--external", action="append", default=[],
                    help="[SAMPLE/TASK:]LABEL=PATH[:COLUMN]; repeatable (image_probe_v2 hook); default cohort B/presence")
    a = ap.parse_args()

    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    per = P.collect_per_seed(a.preds_dir)
    agg = P.aggregate_matched_seeds(per)
    per.to_csv(C.new_file(out / "per_seed_metrics.csv"), index=False, float_format="%.10g")
    agg.to_csv(C.new_file(out / "aggregated_metrics.csv"), index=False, float_format="%.10g")
    membership = pd.read_csv(a.bundle_dir / "membership.csv", dtype={"clump_id": str})
    external = [P.parse_external_spec(s) for s in a.external]          # (sample, task, label, path, column)
    md = ["# Tabular fair comparison: results (validation only)", ""]

    for sample in sorted(agg["sample"].unique(), key=C.SAMPLES.index):
        for task in sorted(agg["task"].unique(), key=C.TASKS.index):
            va = K.shared_frame(sample, task, "validation", bundle_dir=a.bundle_dir, membership=membership)
            ext = [(lab, path, col) for (s_, t_, lab, path, col) in external if (s_, t_) == (sample, task)]
            img = P.image_metrics_table(sample, task, va.clump_id.tolist(), va.y.to_numpy(), ext)
            own = P.probe_own_predictions_on_shared_clumps(sample, task, va.clump_id.tolist(), va.y.to_numpy())
            own.to_csv(C.new_file(out / f"image_probe_v1_own_training_on_shared_validation_{sample}_{task}.csv"), index=False,
                       float_format="%.10g")
            P.probe_own_validation_headline(sample, task).to_csv(
                C.new_file(out / f"image_probe_v1_recorded_own_validation_{sample}_{task}.csv"), index=False, float_format="%.10g")
            for aggregation in P.AGGREGATIONS:
                sbs = P.side_by_side(agg, img, sample, task, aggregation)
                sbs.to_csv(C.new_file(out / f"side_by_side_{sample}_{task}_{aggregation}.csv"), index=False, float_format="%.10g")
                md += [f"## Sample {sample}, {task}, {aggregation} (full 14-feature set; {len(va)} validation clumps)", ""]
                md += P.table_rows(sbs, "model", REPORT_METRICS) + [""]
            md += [f"Secondary (NOT the comparison): the image probe's saved predictions, fitted on the probe's own training "
                   f"clumps, restricted to the same {len(va)} validation clumps, sample {sample}, {task}", ""]
            md += P.table_rows(own, "label", REPORT_METRICS) + [""]
    for aggregation in P.AGGREGATIONS:
        m2 = P.logloss_optimal_vs_frozen(agg, aggregation)
        if len(m2):
            m2.insert(0, "aggregation", aggregation)
            m2.to_csv(C.new_file(out / f"m2_logloss_optimal_vs_frozen_{aggregation}.csv"), index=False, float_format="%.10g")
    ablation = []
    for (sample, task), _ in agg.groupby(["sample", "task"]):
        for aggregation in P.AGGREGATIONS:
            ablation.append(P.feature_set_ablation(agg, sample, task, aggregation))
    abl = pd.concat(ablation, ignore_index=True)
    # the audit's "herschel_only" has the same columns as "no_midir_derived": add the alias rows for the audit's naming
    alias = abl[abl["feature_set"] == "no_midir_derived"].assign(feature_set="herschel_only (== no_midir_derived)")
    pd.concat([abl, alias], ignore_index=True).to_csv(C.new_file(out / "m4_feature_set_ablation.csv"), index=False, float_format="%.10g")
    if (agg["p1_mode"] != "none").any():
        pd.concat([P.p1_sensitivity(agg, g) for g in P.AGGREGATIONS]).to_csv(C.new_file(out / "p1_sensitivity.csv"), index=False,
                                                                           float_format="%.10g")
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
