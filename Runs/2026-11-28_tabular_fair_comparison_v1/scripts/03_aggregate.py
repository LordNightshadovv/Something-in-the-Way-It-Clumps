#!/usr/bin/env python3
"""Stage 3 (Mac, light): metrics from the saved prediction files, matched seed aggregation, side-by-side tables.

Reads outputs/preds/*.json|csv (validation predictions only), recomputes every metric from the csv with the explicit hard
labels (`predicted`) and the strict `p > 0.5` convention, and writes outputs/results/:
  per_seed_metrics.csv, aggregated_metrics.csv                (every comparator: seed 42 AND the 3-seed mean)
  side_by_side_{sample}_{task}_{aggregation}.csv              (tabular comparators + image probe + controls, same clumps)
  m2_logloss_optimal_vs_frozen.csv, m4_feature_set_ablation.csv, p1_sensitivity.csv, results.md
Log loss is reported twice: `log_loss` (primary, probabilities clipped at 1e-15 like the image probes and the catalogue re-run)
and `log_loss_sklearn_eps` (scikit-learn's default clip, machine epsilon); see `tfc_metrics.py`.
Label version (round 3): `--label-version v3.2` (default) or `v3.1`; the bundle is verified against the receipt and every prediction
sidecar must carry the same version (else the aggregation stops).  Defaults: `outputs/preds_v3_2` -> `outputs/results_v3_2` (v3.1: the
legacy `outputs/preds` -> `outputs/results`).  The round-2 image comparators (catalogue re-run) are v3.1 outputs: under v3.2 they are
scored on the clumps common to both cohorts, and `*_round2_intersection.csv` tables rescore the tabular models and the external
comparators on exactly those clumps (like for like); the header of `results.md` states the version and the counts.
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
import tfc_labels as LV
from tfc_metrics import REPORT_METRICS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label-version", choices=list(LV.LABEL_VERSIONS), default=LV.DEFAULT_LABEL_VERSION)
    ap.add_argument("--preds-dir", type=Path, default=None, help="default: outputs/preds_v3_2 (v3.2) or outputs/preds (v3.1)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: outputs/results_v3_2 (v3.2) or outputs/results (v3.1)")
    ap.add_argument("--bundle-dir", type=Path, default=None, help="default: outputs/inputs_v3_2 (v3.2) or outputs/inputs (v3.1)")
    ap.add_argument("--external", action="append", default=[],
                    help="[SAMPLE/TASK:]LABEL=PATH[:COLUMN]; repeatable (image_probe_v2 hook); default cohort B/presence")
    a = ap.parse_args()
    version = LV.set_active(a.label_version)
    a.preds_dir = a.preds_dir or C.preds_dir(version)
    a.out_dir = a.out_dir or C.results_dir(version)
    a.bundle_dir = a.bundle_dir or C.inputs_dir(version)
    receipt = LV.verify_bundle(a.bundle_dir, version)                     # fail closed

    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    per = P.collect_per_seed(a.preds_dir, version)                       # refuses a sidecar of another label version
    agg = P.aggregate_matched_seeds(per)
    per.to_csv(C.new_file(out / "per_seed_metrics.csv"), index=False, float_format="%.10g")
    agg.to_csv(C.new_file(out / "aggregated_metrics.csv"), index=False, float_format="%.10g")
    membership = pd.read_csv(a.bundle_dir / "membership.csv", dtype={"clump_id": str})
    external = [P.parse_external_spec(s) for s in a.external]          # (sample, task, label, path, column)
    md = ["# Tabular fair comparison: results (validation only)", "",
          f"Label version: **{version}** ({LV.receipt(version)['label']}); assembly summary sha256 `{receipt['assembly_summary_sha256']}`, "
          f"membership sha256 `{receipt['membership_sha256']}`, bundle manifest sha256 `{receipt['bundle_manifest_sha256']}`.", ""]
    C.write_json(C.new_file(out / "run_metadata.json"), {"label_version": version, "label_receipt": receipt,
                                                          "preds_dir": str(a.preds_dir), "n_prediction_files": int(len(per)),
                                                          "external": [list(map(str, e)) for e in external]})

    # the round-2 image comparators (catalogue re-run) cover the v3.1 cohort: find where the cohorts differ
    restrict, shared = {}, {}
    for sample in sorted(agg["sample"].unique(), key=C.SAMPLES.index):
        for task in sorted(agg["task"].unique(), key=C.TASKS.index):
            va = K.shared_frame(sample, task, "validation", bundle_dir=a.bundle_dir, membership=membership, label_version=version)
            shared[(sample, task)] = va
            img0 = P.load_image_comparators(sample, task)
            keep = P.intersect_on_clump_id(va.clump_id.tolist(), va.y.to_numpy(), img0["clump_id"], sample, task, version)
            if len(keep) != len(va):
                restrict[(sample, task)] = [va.clump_id.iloc[i] for i in keep]
    if restrict:
        md += [f"The image comparators of the catalogue re-run (constant, brightness-only, ResNet-18, ConvNeXt-Tiny) are ROUND-2 outputs fitted and "
               f"scored with v3.1 labels. Under {version} the cohort has more clumps: "
               + "; ".join(f"{s_}/{t_} validation {len(shared[(s_, t_)])} instead of {len(ids)}" for (s_, t_), ids in restrict.items())
               + ". Their rows are scored on the clumps common to both cohorts (the added ones are all presence-positive) and their `n` "
               "says so; the tables `*_round2_intersection` rescore the tabular models (and any external comparator) on exactly those clumps.", ""]
        per_r = P.collect_per_seed(a.preds_dir, version, restrict=restrict)
        agg_r = P.aggregate_matched_seeds(per_r)

    for sample in sorted(agg["sample"].unique(), key=C.SAMPLES.index):
        for task in sorted(agg["task"].unique(), key=C.TASKS.index):
            va = shared[(sample, task)]
            ext = [(lab, path, col) for (s_, t_, lab, path, col) in external if (s_, t_) == (sample, task)]
            img = P.image_metrics_table(sample, task, va.clump_id.tolist(), va.y.to_numpy(), ext, version)
            own = P.probe_own_predictions_on_shared_clumps(sample, task, va.clump_id.tolist(), va.y.to_numpy(), label_version=version)
            own.to_csv(C.new_file(out / f"image_probe_v1_own_training_on_shared_validation_{sample}_{task}.csv"), index=False,
                       float_format="%.10g")
            P.probe_own_validation_headline(sample, task).to_csv(
                C.new_file(out / f"image_probe_v1_recorded_own_validation_{sample}_{task}.csv"), index=False, float_format="%.10g")
            for aggregation in P.AGGREGATIONS:
                sbs = P.side_by_side(agg, img, sample, task, aggregation)
                sbs.to_csv(C.new_file(out / f"side_by_side_{sample}_{task}_{aggregation}.csv"), index=False, float_format="%.10g")
                md += [f"## Sample {sample}, {task}, {aggregation} (full 14-feature set; {len(va)} validation clumps; round-2 image rows on "
                       f"{int(img[img.source.str.startswith('catalogue_rerun')].n.iloc[0])})", ""]
                md += P.table_rows(sbs, "model", REPORT_METRICS) + [""]
                if (sample, task) in restrict:
                    ids_r = restrict[(sample, task)]
                    img_r = P.image_metrics_table(sample, task, va.clump_id.tolist(), va.y.to_numpy(), ext, version, subset_ids=ids_r)
                    sbs_r = P.side_by_side(agg_r, img_r, sample, task, aggregation)
                    sbs_r.to_csv(C.new_file(out / f"side_by_side_{sample}_{task}_{aggregation}_round2_intersection.csv"), index=False,
                                 float_format="%.10g")
                    md += [f"## Sample {sample}, {task}, {aggregation}: like for like on the {len(ids_r)} clumps common to the {version} cohort "
                           f"and the round-2 image outputs (tabular models rescored on them)", ""]
                    md += P.table_rows(sbs_r, "model", REPORT_METRICS) + [""]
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
