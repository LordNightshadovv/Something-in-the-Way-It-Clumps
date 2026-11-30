#!/usr/bin/env python3
"""A1 (Mac, CPU only): paired cluster bootstrap on the shared VALIDATION cohort.  VALIDATION ONLY; FOR LATER STATISTICAL REVIEW BY THE USER.

For each sample (B, A) x task (presence, binary class, mean class) the image probes (shared-train refits of this run, and the frozen own-train
probes restricted to the same clumps) are compared with the catalogue models on IDENTICAL validation clumps.  The pairs:
  i    allsub ConvNeXt-Tiny field+target (shared-train refit)  vs  best catalogue model by validation, linear L2 + indicators, constant
  ii   allsub ResNet-18 field+target (shared-train refit)      vs  the same
  iii  the brightness controls (bright_ell, bright_field; v1, nosub, allsub; shared-train refit)  vs  the best catalogue model
  iv   own-train probe vs shared-train refit of the SAME configuration (the effect of the training set; difference = shared-train - own-train)
  v    (extra) allsub CNN field+target vs the allsub brightness control of the same refit; CNN field-only vs the references
Difference = first - second.  Main metric: log loss (presence, binary class) or RMSE on predictions clipped to [1, 2] (mean class); lower is better,
so a NEGATIVE difference favours the first model.  Also average precision and ROC AUC (classification; higher is better; difference first - second).
Resampling: whole clusters of ``shared_entity_component_id`` (the export index's ``cluster_id``; PRIMARY, the cluster bootstrap of
``aggregate_v2.py``), with iid-clump and source-tile resampling for comparison; 2,000 replicates, fixed seeds, the SAME resamples for every model of a
(sample, task) so that differences are paired.  Intervals are percentile intervals (2.5 / 97.5%); the mean of the replicate differences is reported
next to the observed difference.  The intervals do not contain the optimism of choices (penalties, catalogue settings) made on these same validation
clumps, nor the variability of the training sets.
Catalogue predictions: the frozen round-3 per-seed files ``Runs/2026-11-28_tabular_fair_comparison_v1/outputs/preds_v3_2`` (read only), aggregated as
03_aggregate.py's ``mean3`` (mean over the three seeds of the per-seed METRIC; see ``boot_lib``).  The constant is the shared-train rate.
Mean class: the round-3 catalogue run has no mean-class task, so the catalogue comparators are the round-2 re-run's saved shared-train regressors
(``Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/predictions``; v3.1 labels, which do not differ from v3.2 for the class tasks); there is no linear
catalogue regressor.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

import boot_lib as B
import st_lib as S

RUN = S.RUN
PREDS3 = S.TAB_RUN / "outputs/preds_v3_2"
N_BOOT = 2000
SEED_BASE = 20261129
CAT_LABELS = {"lgbm_frozen": "LightGBM, frozen", "lgbm_logloss_optimal": "LightGBM, log-loss-optimal", "rf_frozen": "random forest, frozen",
              "rf_logloss_optimal": "random forest, log-loss-optimal", "linear_l2_plain": "linear L2, no indicators",
              "linear_l2_missing_ind": "linear L2 + missing indicators", "cat_lgbm": "LightGBM regressor (round 2)",
              "cat_rf": "random-forest regressor (round 2)"}
MAIN = {"presence": "log_loss", "binary_class": "log_loss", "mean_class": "rmse"}


def seeds_for(sample: str, task: str) -> dict:
    return {sc: SEED_BASE + 1000 * S.SAMPLES.index(sample) + 10 * S.TASKS.index(task) + 100000 * B.SCHEMES.index(sc) for sc in B.SCHEMES}


def same_labels(a, b, task: str) -> bool:
    """Classification labels are 0 / 1 (exact); mean-class labels may come from files rounded to 10 - 12 significant digits (tolerance 5e-9)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(a.shape == b.shape and (np.array_equal(a, b) if task != "mean_class" else np.max(np.abs(a - b)) < 5e-9))


# ---- cohort ----------------------------------------------------------------------------------------------------------------------------
def load_cohort(sample: str, task: str, membership: pd.DataFrame, cohort_rows: pd.DataFrame):
    """Shared-validation clumps in membership order: ids (str), y, cluster / tile labels (the export index of the image probe)."""
    ids = S.cohort_ids(membership, sample, task, "validation")
    ix = pd.read_csv(S.EXPORT_META / "b0" / f"{sample}_index.csv")
    ix = ix.assign(cid=ix.clump_id.astype(np.int64).astype(str)).set_index("cid")
    if not set(ids) <= set(ix.index) or not (ix.loc[ids, "partition"] == "validation").all():
        raise SystemExit(f"{sample}/{task}: shared-validation clumps are not all validation clumps of the export index")
    cv = cohort_rows[(cohort_rows["sample"] == sample) & (cohort_rows["task"] == task) & (cohort_rows["partition"] == "validation")]
    ymap = dict(zip(cv.clump_id.astype(np.int64).astype(str), cv.y.astype(float)))
    y = np.array([ymap[c] for c in ids])
    return ids, y, {"cluster": ix.loc[ids, "cluster_id"].to_numpy(), "tile": ix.loc[ids, "tile"].to_numpy()}


def check_cluster_labels(sample: str, task: str, ids: list, cluster: np.ndarray) -> dict:
    """The export's ``cluster_id`` against the tabular bundle's ``component`` (the frozen loader's group): same partition of the clumps?"""
    if task == "mean_class":
        return {"checked": False, "reason": "no tabular bundle for mean class"}
    b = pd.read_csv(S.TAB_RUN / f"outputs/inputs_v3_2/catalogue_{task}_validation.csv", usecols=["clump_id", "component"],
                    dtype={"clump_id": str, "component": str}).set_index("clump_id")
    comp = b.loc[ids, "component"].to_numpy()
    pairs = len(set(zip(cluster.tolist(), comp.tolist())))
    return {"checked": True, "n_cluster_id": int(len(set(cluster.tolist()))), "n_component": int(len(set(comp.tolist()))), "n_distinct_pairs": int(pairs),
            "same_partition": bool(pairs == len(set(cluster.tolist())) == len(set(comp.tolist())))}


# ---- predictions --------------------------------------------------------------------------------------------------------------------------
def load_catalogue(sample: str, task: str, ids: list, y: np.ndarray) -> list:
    """Round-3 catalogue comparators (full 14-feature set, no P1 exclusion) of a presence / binary-class cohort, by seed."""
    groups = {}
    for jp in sorted(PREDS3.glob(f"{sample}__{task}__full__p1-none__*.json")):
        meta = json.loads(jp.read_text())
        cp = jp.with_suffix(".csv")
        if not cp.exists():
            continue
        if meta.get("label_version") != S.LABEL_VERSION or meta["feature_set"] != "full" or meta["p1_mode"] != "none":
            raise SystemExit(f"{jp.name}: not a v3.2 / full / p1-none prediction file")
        d = pd.read_csv(cp, dtype={"clump_id": str}, float_precision="round_trip").set_index("clump_id")
        if set(d.index) != set(ids) or d.index.duplicated().any():
            raise SystemExit(f"{cp.name}: clump set differs from the shared-validation cohort")
        d = d.loc[ids]
        if not np.array_equal(d["y"].to_numpy(float), y):
            raise SystemExit(f"{cp.name}: labels differ from the cohort's")
        g = groups.setdefault(meta["comparator"], {"invariant": bool(meta["seed_invariant"]), "by_seed": {}})
        g["by_seed"].setdefault(str(meta["seed"]), []).append(d["probability_class_1"].to_numpy(float))
    models = []
    for comp, g in sorted(groups.items()):
        if not g["invariant"] and set(g["by_seed"]) != {"42", "17", "103"}:
            raise SystemExit(f"{comp}: seeds {sorted(g['by_seed'])} are not the matched seeds 42, 17, 103")
        models.append(B.Model(f"cat:{comp}", CAT_LABELS.get(comp, comp), "catalogue", [g["by_seed"][k] for k in sorted(g["by_seed"])],
                              meta={"seed_invariant": g["invariant"]}))
    return models


def load_catalogue_mean_class(sample: str, ids: list, y: np.ndarray) -> list:
    d = pd.read_csv(S.CAT_RERUN / "outputs/predictions" / f"{sample}__mean_class_shared_validation_predictions.csv", dtype={"clump_id": str},
                    float_precision="round_trip").set_index("clump_id")
    if set(d.index) != set(ids):
        raise SystemExit(f"{sample}/mean_class: the round-2 catalogue predictions do not cover exactly the shared-validation clumps")
    d = d.loc[ids]
    if not same_labels(d["y"].to_numpy(float), y, "mean_class"):
        raise SystemExit(f"{sample}/mean_class: labels of the round-2 predictions differ")
    return [B.Model(f"cat:{k}", CAT_LABELS[k], "catalogue_round2", [[np.clip(d[f'headline_shared_train__{k}'].to_numpy(float), 1.0, 2.0)]])
            for k in ("cat_lgbm", "cat_rf")]


def constant_model(sample: str, task: str, y: np.ndarray, cohort_rows: pd.DataFrame) -> B.Model:
    tr = cohort_rows[(cohort_rows["sample"] == sample) & (cohort_rows["task"] == task) & (cohort_rows["partition"] == "train")]
    p = float(tr.y.mean())
    return B.Model("constant", "constant (shared-train mean)", "constant", [[np.full(len(y), p)]], role="constant", meta={"value": p, "n_train": int(len(tr))})


def load_own_train(sample: str, task: str, ids: list, y: np.ndarray, V) -> list:
    """The frozen round-3 probes (own training set; penalty chosen on their own validation clumps) on the shared-validation clumps."""
    cols = [f"allsub__{n}__{f}" for n in S.NETS for f in S.FEATSETS] + [f"{v}__{c}" for v in S.VARIANTS for c in S.CONTROLS]
    out = []
    if task != "mean_class":
        d = pd.read_csv(S.PROBE_RUN / f"outputs/external_hook/image_probe_v2__{sample}_{task}_validation.csv", dtype={"clump_id": str},
                        float_precision="round_trip").set_index("clump_id")
        if set(d.index) != set(ids) or not np.array_equal(d.loc[ids, "y"].to_numpy(float), y):
            raise SystemExit(f"{sample}/{task}: own-train hook file does not match the cohort")
        for c in cols:
            out.append(B.Model(f"own:{c}", f"own-train {c}", "image_own_train", [[d.loc[ids, c].to_numpy(float)]]))
        return out
    res = pd.read_csv(S.PROBE_RUN / "outputs/results_validation_v2.csv")
    res = res[(res["sample"] == sample) & (res.buffer == 0) & (res.task == "mean_class") & (res["mode"] == "clipped") & (res.area == "none")]
    pr = pd.read_csv(S.PROBE_RUN / f"outputs/val_predictions_v2_{sample}_b0_mean_class.csv")
    pr["cid"] = pr.clump_id.astype(np.int64).astype(str)
    pr = pr.set_index("cid")
    if not set(ids) <= set(pr.index) or not same_labels(pr.loc[ids, "y"].to_numpy(float), y, "mean_class"):
        raise SystemExit(f"{sample}/mean_class: own-train validation predictions do not contain the cohort with equal labels")
    for c in cols:
        v, rest = c.split("__", 1)
        if "bright" in rest:
            r = res[(res.family == "control") & (res.net == rest) & (res.variant == v)]
        else:
            net, fs = rest.split("__")
            r = res[(res.family == "cnn") & (res.net == net) & (res.featset == fs) & (res.variant == v) & (res.rep == "gray") & (res.ln == "none")]
        if len(r) != 1:
            raise SystemExit(f"{sample}/mean_class/{c}: expected one own-train result row, got {len(r)}")
        out.append(B.Model(f"own:{c}", f"own-train {c}", "image_own_train", [[np.clip(pr.loc[ids, r.iloc[0]["label"]].to_numpy(float), 1.0, 2.0)]]))
    return out


def load_shared_train(sample: str, task: str, ids: list, y: np.ndarray, hook_dir: Path) -> list:
    d = pd.read_csv(hook_dir / f"image_probe_v2_shared_train__{sample}_{task}_validation.csv", dtype={"clump_id": str}, float_precision="round_trip")
    d = d.set_index("clump_id")
    if set(d.index) != set(ids) or not np.array_equal(d.loc[ids, "y"].to_numpy(float), y):
        raise SystemExit(f"{sample}/{task}: shared-train hook file does not match the cohort")
    return [B.Model(f"shared:{c}", f"shared-train {c}", "image_shared_train", [[d.loc[ids, c].to_numpy(float)]]) for c in d.columns if c != "y"]


# ---- the comparisons ----------------------------------------------------------------------------------------------------------------------
def pair_list(task: str, models: dict, best: str) -> list:
    """(group, headline, first, second, second_role) tuples."""
    pairs = []
    cat = [n for n in models if n.startswith("cat:")]
    refs = [(best, "best_catalogue")]
    if "cat:linear_l2_missing_ind" in models:
        refs.append(("cat:linear_l2_missing_ind", "linear_l2_missing_ind"))
    refs.append(("constant", "constant"))
    done = {r[0] for r in refs}
    others = [(n, "other_catalogue") for n in cat if n not in done]
    for group, cfg in (("i_convnext_field_target_vs_catalogue", "allsub__convnext_tiny__field_target"),
                       ("ii_resnet18_field_target_vs_catalogue", "allsub__resnet18__field_target")):
        for ref, role in refs:
            pairs.append((group, True, f"shared:{cfg}", ref, role))
        for ref, role in others:
            pairs.append((group, False, f"shared:{cfg}", ref, role))
    for cfg in ("allsub__convnext_tiny__field", "allsub__resnet18__field"):
        for ref, role in refs:
            pairs.append(("i_ii_extra_cnn_field_only_vs_catalogue", False, f"shared:{cfg}", ref, role))
    for v in S.VARIANTS:
        for c in S.CONTROLS:
            pairs.append(("iii_brightness_control_vs_best_catalogue", True, f"shared:{v}__{c}", best, "best_catalogue"))
    cfgs = [f"allsub__{n}__{f}" for n in S.NETS for f in S.FEATSETS] + [f"{v}__{c}" for v in S.VARIANTS for c in S.CONTROLS]
    for cfg in cfgs:
        pairs.append(("iv_shared_train_minus_own_train", True, f"shared:{cfg}", f"own:{cfg}", "own_train_same_config"))
    for n in S.NETS:
        pairs.append(("v_extra_cnn_vs_allsub_brightness_control", False, f"shared:allsub__{n}__field_target", "shared:allsub__bright_ell", "shared_allsub_bright_ell"))
    return pairs


def run_sample_task(sample: str, task: str, membership, cohort_rows, hook_dir: Path, V, n_boot: int) -> dict:
    ids, y, labels = load_cohort(sample, task, membership, cohort_rows)
    models = {}
    cat = load_catalogue(sample, task, ids, y) if task != "mean_class" else load_catalogue_mean_class(sample, ids, y)
    for m in cat + [constant_model(sample, task, y, cohort_rows)] + load_own_train(sample, task, ids, y, V) + load_shared_train(sample, task, ids, y, hook_dir):
        models[m.name] = m
    seeds = seeds_for(sample, task)
    W = B.make_weights(V, len(ids), labels, n_boot, seeds)
    ones = np.ones((1, len(ids)))
    main = MAIN[task]
    point = {n: {k: float(v[0]) for k, v in m.metrics(V, task, y, ones).items()} for n, m in models.items()}
    cats = [n for n in models if n.startswith("cat:")]
    best = min(cats, key=lambda n: point[n][main])
    models[best].role = "best_catalogue"
    boot = {n: {sc: m.metrics(V, task, y, W[sc]) for sc in B.SCHEMES} for n, m in models.items()}
    return {"sample": sample, "task": task, "ids": ids, "y": y, "labels": labels, "models": models, "point": point, "boot": boot, "best": best,
            "seeds": seeds, "n_clusters": int(len(np.unique(labels["cluster"]))), "n_tiles": int(len(np.unique(labels["tile"]))),
            "cluster_check": check_cluster_labels(sample, task, ids, labels["cluster"])}


def rows_for(r: dict, n_boot: int, V) -> tuple:
    sample, task = r["sample"], r["task"]
    metrics = B.CLF_METRICS if task != "mean_class" else B.REG_METRICS
    prs, prow = [], []
    for n, m in r["models"].items():
        for k in metrics:
            row = {"sample": sample, "task": task, "model": n, "label": m.label, "source": m.source, "role": m.role, "metric": k,
                   "n_val": len(r["ids"]), "value": r["point"][n][k]}
            for sc in B.SCHEMES:
                lo, hi = B.interval(V, r["boot"][n][sc][k])
                row[f"lo_{sc}"], row[f"hi_{sc}"] = lo, hi
            prow.append(row)
    for group, headline, first, second, role in pair_list(task, r["models"], r["best"]):
        for k in metrics:
            row = {"sample": sample, "task": task, "group": group, "headline": headline, "first": first, "second": second, "second_role": role,
                   "first_label": r["models"][first].label, "second_label": r["models"][second].label, "metric": k,
                   "is_main_metric": k == MAIN[task], "better": "higher" if B.HIGHER_BETTER[k] else "lower", "n_val": len(r["ids"]),
                   "n_clusters": r["n_clusters"], "n_tiles": r["n_tiles"], "point_first": r["point"][first][k], "point_second": r["point"][second][k],
                   "diff_point": r["point"][first][k] - r["point"][second][k]}
            for sc in B.SCHEMES:
                d = r["boot"][first][sc][k] - r["boot"][second][sc][k]
                lo, hi = B.interval(V, d)
                row[f"diff_boot_mean_{sc}"] = float(np.nanmean(d))
                row[f"lo_{sc}"], row[f"hi_{sc}"] = lo, hi
                row[f"excludes_zero_{sc}"] = bool(lo > 0 or hi < 0)
                row[f"n_valid_{sc}"] = int(np.isfinite(d).sum())
            row.update(n_boot=n_boot, seed_cluster=r["seeds"]["cluster"], seed_iid=r["seeds"]["iid"], seed_tile=r["seeds"]["tile"])
            prs.append(row)
    return pd.DataFrame(prs), pd.DataFrame(prow)


def consistency_checks(results: dict) -> dict:
    """The bootstrap's point metrics against the frozen aggregation's (catalogue mean3, own-train probes) at <= 1e-8."""
    agg = pd.read_csv(S.TAB_RUN / "outputs/results_v3_2/aggregated_metrics.csv")
    agg = agg[(agg.feature_set == "full") & (agg.p1_mode == "none") & (agg.aggregation == "mean3")]
    out = {"catalogue_mean3_max_abs_diff": 0.0, "own_train_max_abs_diff": 0.0, "n_catalogue_compared": 0, "n_own_compared": 0}
    for (sample, task), r in results.items():
        if task == "mean_class":
            continue
        for n, m in r["models"].items():
            if n.startswith("cat:"):
                row = agg[(agg["sample"] == sample) & (agg.task == task) & (agg.comparator == n[4:])]
                assert len(row) == 1, (sample, task, n)
                for k in B.CLF_METRICS:
                    out["catalogue_mean3_max_abs_diff"] = max(out["catalogue_mean3_max_abs_diff"], abs(float(row.iloc[0][k]) - r["point"][n][k]))
                out["n_catalogue_compared"] += 1
        sbs = pd.read_csv(S.TAB_RUN / f"outputs/results_v3_2_with_image_probe_v2/side_by_side_{sample}_{task}_mean3.csv").set_index("model")
        for n in r["models"]:
            if n.startswith("own:"):
                row = sbs.loc["image_probe_v2 " + n[4:].replace("__", " ")]
                for k in B.CLF_METRICS:
                    out["own_train_max_abs_diff"] = max(out["own_train_max_abs_diff"], abs(float(row[k]) - r["point"][n][k]))
                out["n_own_compared"] += 1
    if out["catalogue_mean3_max_abs_diff"] > 1e-8 or out["own_train_max_abs_diff"] > 1e-8:
        raise SystemExit(f"point metrics disagree with the frozen aggregation: {out}")
    return out


def fmt(v, d=4):
    return "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{d}f}"


def interval_text(lo, hi, d=4):
    return f"[{lo:+.{d}f}, {hi:+.{d}f}]"


def write_markdown(pairs: pd.DataFrame, points: pd.DataFrame, path: Path, meta: dict) -> None:
    md = ["# Paired bootstrap on the shared validation cohort (A1)", "",
          "**Validation only; for later statistical review by the user.** No held-out partition was opened. Every number is a validation number, "
          "optimistic because penalties, catalogue settings and model choices were made on these same clumps; the intervals do not include that "
          "optimism nor the variability of the training sets.", "",
          f"Replicates: {meta['n_boot']}; seeds fixed (cluster {meta['seed_example']} for B / presence, the others derived, see the CSV); the same resamples "
          "serve every model of a (sample, task). **Primary interval: cluster bootstrap over `shared_entity_component_id`** (whole clusters resampled). "
          "iid (clump by clump) and tile (whole source tiles) intervals are shown for comparison; the tile interval has few groups and is wide.", "",
          "Difference = first - second. Log loss and RMSE: lower is better, so a NEGATIVE difference favours the first model. AP and ROC AUC: higher is "
          "better, so a POSITIVE difference favours the first model. `excl 0` = the 95% cluster interval excludes 0 (main metric only). "
          "Catalogue models: `mean3` (mean over the seeds 42, 17, 103 of the per-seed metric, as `03_aggregate.py`); `best catalogue` = the lowest "
          "validation main metric among the catalogue models of that cohort.", ""]
    for task in S.TASKS:
        for sample in S.SAMPLES:
            sub = pairs[(pairs["task"] == task) & (pairs["sample"] == sample) & pairs.headline]
            if sub.empty:
                continue
            main = MAIN[task]
            n_val, ncl, nti = int(sub.n_val.iloc[0]), int(sub.n_clusters.iloc[0]), int(sub.n_tiles.iloc[0])
            best = points[(points["sample"] == sample) & (points.task == task) & (points.role == "best_catalogue")].model.iloc[0]
            md += [f"## {task}, sample {sample} ({n_val} validation clumps, {ncl} clusters, {nti} tiles; best catalogue model: `{best}`)", ""]
            extra = ("AP diff [95% cluster]", "ROC AUC diff [95% cluster]") if task != "mean_class" else ("MAE diff [95% cluster]",)
            md += ["| group | first | second | " + main + " first | " + main + " second | diff (obs) | mean boot diff | 95% cluster | excl 0 | 95% iid | 95% tile | "
                   + " | ".join(extra) + " |", "|" + "|".join(["---"] * (11 + len(extra))) + "|"]
            for (g, a, b, role), grp in sub.groupby(["group", "first", "second", "second_role"], sort=False):
                m = grp[grp.metric == main].iloc[0]
                others = []
                for k in (("average_precision", "roc_auc") if task != "mean_class" else ("mae",)):
                    o = grp[grp.metric == k].iloc[0]
                    others.append(f"{fmt(o.diff_point)} {interval_text(o.lo_cluster, o.hi_cluster)}")
                md.append(f"| {g} | {a} | {b} ({role}) | {m.point_first:.4f} | {m.point_second:.4f} | {fmt(m.diff_point)} | {fmt(m.diff_boot_mean_cluster)} | "
                          f"{interval_text(m.lo_cluster, m.hi_cluster)} | {'**yes**' if m.excludes_zero_cluster else 'no'} | "
                          f"{interval_text(m.lo_iid, m.hi_iid)} | {interval_text(m.lo_tile, m.hi_tile)} | " + " | ".join(others) + " |")
            md.append("")
    path.write_text("\n".join(md) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hook", type=Path, default=RUN / "outputs/external_hook_shared_train")
    ap.add_argument("--cohort", type=Path, default=RUN / "outputs/cohort/cohort_rows.csv")
    ap.add_argument("--out", type=Path, default=RUN / "outputs/bootstrap")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    FP, V, HD, LB, M = S.load_probe_modules()
    mem = S.read_membership()
    cohort_rows = pd.read_csv(a.cohort)
    if set(cohort_rows.partition) - set(S.PARTS):
        raise SystemExit("the cohort file names a partition this run may not read")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results, pairs, points, checks = {}, [], [], {}
    for task in S.TASKS:
        for sample in S.SAMPLES:
            r = run_sample_task(sample, task, mem, cohort_rows, a.hook, V, a.n_boot)
            results[(sample, task)] = r
            p, q = rows_for(r, a.n_boot, V)
            pairs.append(p)
            points.append(q)
            checks[f"{sample}/{task}"] = {"n_val": len(r["ids"]), "n_clusters": r["n_clusters"], "n_tiles": r["n_tiles"], "best_catalogue": r["best"],
                                          "cluster_label_check": r["cluster_check"], "seeds": r["seeds"]}
            print(f"{sample}/{task}: {len(r['models'])} models, {len(p)} pair rows, best catalogue {r['best']} ({time.time() - t0:.0f}s)", flush=True)
    pairs, points = pd.concat(pairs, ignore_index=True), pd.concat(points, ignore_index=True)
    cc = consistency_checks(results)
    pairs.to_csv(a.out / "paired_bootstrap_shared_validation.csv", index=False, float_format="%.10g")
    points.to_csv(a.out / "point_metrics_shared_validation.csv", index=False, float_format="%.10g")
    meta = {"n_boot": a.n_boot, "seed_base": SEED_BASE, "seed_example": results[("B", "presence")]["seeds"]["cluster"], "schemes": list(B.SCHEMES),
            "resampling": "whole clusters of shared_entity_component_id (export index cluster_id); iid and tile for comparison; same resamples for every model",
            "interval": "percentile 2.5 / 97.5 of the replicate differences (NaN replicates ignored)",
            "catalogue_aggregation": "mean3 = mean over seeds 42, 17, 103 of the per-seed metric (tfc_compare.aggregate_matched_seeds)",
            "consistency_with_frozen_aggregation": cc, "cohorts": checks, "validation_only": True,
            "note": "validation only; for later statistical review by the user", "seconds": round(time.time() - t0, 1)}
    (a.out / "bootstrap_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    write_markdown(pairs, points, a.out / "paired_bootstrap_tables.md", meta)
    print("wrote", a.out, f"({time.time() - t0:.0f}s); consistency:", cc)


if __name__ == "__main__":
    main()
