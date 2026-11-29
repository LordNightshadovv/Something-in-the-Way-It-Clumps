#!/usr/bin/env python3
"""Comparison harness pieces (audit M2 and M4): per-seed metrics from saved predictions, matched seed aggregation,
image-probe comparators on the identical validation clumps, optional external comparators, and the tables.

Matched seed aggregation: every seeded comparator is fitted with the same seeds (42, 17, 103) and reported twice, as the
seed-42 value (the protocol the frozen trees were reported with) and as the mean over the three seeds (the protocol of the
neural and TabPFN runs).  A comparator that has no seed (constant, brightness-only control, image probes, the linear
models) is flagged `seed_invariant` and contributes the same fit to both aggregations.  A seeded comparator with a
missing seed is an error, never a silent mean over fewer.

Label versions (round 3).  Saved predictions carry the `label_version` they were fitted with; `collect_per_seed` refuses a sidecar of
another version than the one being aggregated (a sidecar without the key is a pre-switch round-2 file: v3.1).  The image
comparators of the catalogue re-run (constant, brightness, the two probes) are ROUND-2 outputs fitted and scored with v3.1 labels:
under v3.2 their presence cohort is smaller (v3.2 adds clumps whose label moves from null to 1), so they are scored on the clumps
common to both cohorts (`intersect_on_clump_id`: the missing ones must be exactly the clumps added since round 2, all with y = 1,
else it raises), and `restrict` rescored tabular tables give the like-for-like comparison on that intersection.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import tfc_common as C
import tfc_labels as L
from tfc_metrics import METRICS, EXTRA_METRICS, REPORT_METRICS, score_binary

KEY = ["sample", "task", "comparator", "family", "setting", "feature_set", "p1_mode", "preprocessing"]
METRIC_COLS = list(METRICS) + list(EXTRA_METRICS)
AGGREGATIONS = ("seed42", "mean3")

IMAGE_COMPARATORS = {            # key -> (label, column suffix in the catalogue re-run's per-clump prediction files)
    "constant": ("constant (shared-train rate)", "constant"),
    "brightness": ("brightness-only control", "brightness"),
    "resnet18": ("ResNet-18 field+target (image probe)", "resnet18"),
    "convnext_tiny": ("ConvNeXt-Tiny field+target (image probe)", "convnext_tiny"),
}


# --- per-seed metrics from the saved prediction files -----------------------------------------------------------------
def pred_stem(meta: dict) -> str:
    rep = f"__r{meta['repeat']}" if meta.get("repeat", 0) else ""
    return (f"{meta['sample']}__{meta['task']}__{meta['feature_set']}__p1-{meta['p1_mode']}__{meta['comparator']}"
            f"__{meta['preprocessing']}__s{meta['seed']}{rep}")


def metrics_from_prediction_file(csv_path, restrict_ids=None) -> dict:
    """Metrics of one saved prediction file, using its EXPLICIT `predicted` column as the hard label.  `restrict_ids`: score only
    those clumps (every one of them must be in the file)."""
    d = pd.read_csv(csv_path, dtype={"clump_id": str}, float_precision="round_trip")
    if restrict_ids is not None:
        keep = d["clump_id"].isin(set(restrict_ids))
        if int(keep.sum()) != len(set(restrict_ids)):
            raise ValueError(f"{Path(csv_path).name}: {len(set(restrict_ids)) - int(keep.sum())} requested clumps are not in the file")
        d = d[keep]
    yhat = d["predicted"].to_numpy() if "predicted" in d.columns else None
    return score_binary(d["y"].to_numpy(), d["probability_class_1"].to_numpy(), yhat)


def collect_per_seed(preds_dir, label_version=None, restrict=None) -> pd.DataFrame:
    """One row per saved fit: its sidecar metadata plus metrics recomputed from the csv.

    `label_version` (default: active): a sidecar fitted with another version raises `LabelReceiptError`.
    `restrict` {(sample, task): clump ids}: those fits are scored on the listed clumps only (rows carry `n_val` of the subset); fits of
    the P1 sensitivity modes, which have their own (smaller) cohort, are never restricted."""
    version = L.resolve(label_version)
    rows = []
    for meta_path in sorted(Path(preds_dir).glob("*.json")):
        csv_path = meta_path.with_suffix(".csv")
        if not csv_path.exists():                     # run-level notes (aliases, CUDA spread) have no prediction file
            continue
        meta = json.loads(meta_path.read_text())
        got = meta.get("label_version", "v3.1")       # a sidecar of the pre-switch harness (2026-11-28) is a v3.1 file
        if got != version:
            raise L.LabelReceiptError(f"{meta_path.name} was fitted with label_version {got}, this aggregation is {version}")
        ids = (restrict or {}).get((meta.get("sample"), meta.get("task"))) if meta.get("p1_mode", "none") == "none" else None   # P1 fits have their own cohort
        s = metrics_from_prediction_file(csv_path, ids)
        rows.append({**{k: meta.get(k) for k in KEY}, "seed": meta.get("seed"), "repeat": meta.get("repeat", 0),
                     "seed_invariant": bool(meta.get("seed_invariant", False)), "n_train": meta.get("n_train"),
                     "n_val": meta.get("n_val") if ids is None else len(ids), "train_base_rate": meta.get("train_base_rate"),
                     "val_base_rate": meta.get("val_base_rate"), "device": meta.get("device"), "label_version": got, **s})
    if not rows:
        raise FileNotFoundError(f"no prediction sidecars in {preds_dir}")
    return pd.DataFrame(rows)


# --- matched seed aggregation ---------------------------------------------------------------------------------------------
def assert_matched_seeds(per_seed: pd.DataFrame, seeds=C.SEEDS) -> None:
    """Every seeded comparator must carry exactly the same seeds; seed-invariant comparators are exempt."""
    seeded = per_seed[~per_seed["seed_invariant"]]
    want = set(seeds)
    for key, g in seeded.groupby(KEY, dropna=False, sort=False):
        have = set(int(s) for s in g["seed"].dropna().unique())
        if have != want:
            raise ValueError(f"unmatched seeds for {dict(zip(KEY, key))}: have {sorted(have)}, need {sorted(want)}")


def aggregate_matched_seeds(per_seed: pd.DataFrame, seeds=C.SEEDS, main_seed: int = C.MAIN_SEED) -> pd.DataFrame:
    """Rows (comparator x aggregation in {seed42, mean3}); `sd_over_seeds` is the sample sd over the seeds (0 if invariant).
    Repeated fits of one seed (CUDA mode) are averaged first; `n_repeats` records how many."""
    assert_matched_seeds(per_seed, seeds)
    out = []
    for key, g in per_seed.groupby(KEY, dropna=False, sort=False):
        meta = dict(zip(KEY, key))
        invariant = bool(g["seed_invariant"].all())
        tr_rate = float(g["train_base_rate"].iloc[0]) if "train_base_rate" in g.columns and pd.notna(g["train_base_rate"].iloc[0]) else float("nan")
        va_rate = float(g["val_base_rate"].iloc[0]) if "val_base_rate" in g.columns and pd.notna(g["val_base_rate"].iloc[0]) else float("nan")
        if invariant:
            m = g[METRIC_COLS].mean(numeric_only=True)
            base = {"n_seeds": 1, "n_repeats": int(len(g)), "seed_invariant": True, "n_train": g["n_train"].iloc[0],
                    "n_val": g["n_val"].iloc[0], "train_base_rate": tr_rate, "val_base_rate": va_rate}
            for agg in AGGREGATIONS:
                out.append({**meta, "aggregation": agg, **base, **m.to_dict(),
                            **{f"sd_{c}": 0.0 for c in METRIC_COLS}})
            continue
        by_seed = g.groupby("seed")[METRIC_COLS].mean()
        reps = int(g.groupby("seed").size().max())
        base = {"n_seeds": int(len(by_seed)), "n_repeats": reps, "seed_invariant": False, "n_train": g["n_train"].iloc[0],
                "n_val": g["n_val"].iloc[0], "train_base_rate": tr_rate, "val_base_rate": va_rate}
        one = by_seed.loc[main_seed]
        mean3 = by_seed.mean()
        sd = by_seed.std(ddof=1)
        out.append({**meta, "aggregation": "seed42", **base, **one.to_dict(), **{f"sd_{c}": float("nan") for c in METRIC_COLS}})
        out.append({**meta, "aggregation": "mean3", **base, **mean3.to_dict(), **{f"sd_{c}": float(sd[c]) for c in METRIC_COLS}})
    return pd.DataFrame(out)


# --- image-probe comparators on the identical validation clumps ------------------------------------------------------------
def image_prediction_path(sample: str, task: str) -> Path:
    return C.CATRERUN / "outputs" / "predictions" / f"{sample}__{task}_shared_validation_predictions.csv"


def round2_clump_ids(sample: str, task: str, partition: str = "validation") -> set:
    """Clump ids of the round-2 (label version v3.1) shared cohort, from the catalogue re-run's membership file (hash-checked)."""
    path = L.membership_path(C.ROOT, "v3.1")
    L.verify_membership_file(path, "v3.1")
    m = pd.read_csv(path, dtype={"clump_id": str})
    return set(m[(m["sample"] == sample) & (m["task"] == task) & (m["partition"] == partition)].clump_id)


def intersect_on_clump_id(shared_ids, shared_y, source_ids, sample: str, task: str, label_version=None):
    """Positions (in `shared_ids`) of the clumps that a round-2 source covers, for comparing round-2 outputs with the cohort of
    `label_version`.  Under v3.1 the source must cover the cohort exactly.  Under v3.2 the clumps the source lacks must be exactly
    those added since round 2 (not in the round-2 membership) and all have y = 1; anything else raises.  Returns an index array."""
    version = L.resolve(label_version)
    shared_ids = list(shared_ids)
    have = set(source_ids)
    missing = [i for i, c in enumerate(shared_ids) if c not in have]
    if version == "v3.1":
        allowed = []
    else:
        r2 = round2_clump_ids(sample, task)
        allowed = [i for i, c in enumerate(shared_ids) if c not in r2]
    if not set(missing) <= set(allowed):
        raise ValueError(f"{sample}/{task}: {len(set(missing) - set(allowed))} clumps of the cohort are missing from the round-2 source and "
                         f"were not added since round 2")
    if len(have - set(shared_ids)):
        raise ValueError(f"{sample}/{task}: the round-2 source has {len(have - set(shared_ids))} clumps outside the cohort")
    y = np.asarray(shared_y, dtype=float)
    if missing and not (y[missing] == 1).all():
        raise ValueError(f"{sample}/{task}: a clump added since round 2 has y != 1")
    return np.asarray([i for i in range(len(shared_ids)) if i not in set(missing)], dtype=int)


def load_image_comparators(sample: str, task: str, path=None) -> pd.DataFrame:
    """Per-clump validation predictions of the constant, brightness-only control and the two probes, each refit on the
    shared-train clumps (catalogue re-run, group `headline_shared_train`).  Columns: clump_id, y, one per comparator."""
    path = Path(path) if path else image_prediction_path(sample, task)
    d = pd.read_csv(path, dtype={"clump_id": str}, float_precision="round_trip")
    cols = {"clump_id": d["clump_id"], "y": d["y"]}
    for key, (_, suffix) in IMAGE_COMPARATORS.items():
        col = f"headline_shared_train__{suffix}"
        if col not in d.columns:
            raise KeyError(f"{path.name} lacks {col}")
        cols[key] = d[col]
    return pd.DataFrame(cols)


_EXT_PREFIX = re.compile(r"^(?P<sample>[AB])/(?P<task>presence|binary_class):(?P<rest>.*)$")


def parse_external_spec(spec: str, default_sample: str = "B", default_task: str = "presence"):
    """`[SAMPLE/TASK:]LABEL=PATH[:COLUMN]` -> (sample, task, label, path, column or None).  Hook for image_probe_v2 (or any
    later comparator): one spec per (sample, task) cohort the file covers."""
    sample, task = default_sample, default_task
    m = _EXT_PREFIX.match(spec)
    if m:
        sample, task, spec = m["sample"], m["task"], m["rest"]
    if "=" not in spec:
        raise ValueError("external comparator spec must look like [SAMPLE/TASK:]LABEL=PATH[:COLUMN]")
    label, rest = spec.split("=", 1)
    column = None
    if ":" in rest and not Path(rest).exists():
        rest, column = rest.rsplit(":", 1)
    return sample, task, label.strip(), Path(rest), column


def load_external_comparator(label: str, path, column, shared_ids, shared_y) -> pd.Series:
    """A per-clump probability vector for exactly the shared validation clumps (order taken from `shared_ids`).

    The csv needs `clump_id` and a probability column (`column`, default `probability_class_1`, else the only non-id,
    non-`y` column).  Anything other than the identical clump set is refused, so a comparator can never be scored on a
    different cohort.  A file name carrying the held-out marker is refused."""
    path = Path(path)
    if C.HELD_OUT_NAME.search(path.name):
        raise PermissionError(f"refusing {path.name}")
    d = pd.read_csv(path, dtype={"clump_id": str}, float_precision="round_trip")
    if column is None:
        column = "probability_class_1" if "probability_class_1" in d.columns else None
    if column is None:
        candidates = [c for c in d.columns if c not in ("clump_id", "y", "observed")]
        if len(candidates) != 1:
            raise ValueError(f"{path.name}: name the probability column explicitly (candidates {candidates})")
        column = candidates[0]
    if d["clump_id"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate clump_id")
    if set(d["clump_id"]) != set(shared_ids):
        raise ValueError(f"{label}: clump set differs from the shared validation cohort "
                         f"({len(set(d['clump_id']) ^ set(shared_ids))} clumps in the symmetric difference)")
    d = d.set_index("clump_id").loc[list(shared_ids)]
    for ycol in ("y", "observed"):
        if ycol in d.columns and not np.array_equal(d[ycol].to_numpy(float), np.asarray(shared_y, float)):
            raise ValueError(f"{label}: labels differ from the shared cohort's")
    return d[column].astype(float).rename(label)


def image_metrics_table(sample: str, task: str, shared_ids, shared_y, external=(), label_version=None, subset_ids=None) -> pd.DataFrame:
    """Metrics of the image comparators (and external ones).

    The catalogue re-run's comparators are round-2 outputs (v3.1 labels): they are scored on the clumps they share with the cohort
    (all of it under v3.1; under v3.2 the cohort minus the clumps added since round 2, `intersect_on_clump_id`) and the row's `n`
    says how many.  External comparators (image_probe_v2 ...) must cover EXACTLY the cohort; `subset_ids` (optional) then scores
    them on that subset only, for the like-for-like table on the round-2 intersection."""
    version = L.resolve(label_version)
    shared_ids, shared_y = list(shared_ids), np.asarray(shared_y)
    img = load_image_comparators(sample, task)
    keep = intersect_on_clump_id(shared_ids, shared_y, img["clump_id"], sample, task, version)
    ids_in = [shared_ids[i] for i in keep]
    img = img.set_index("clump_id").loc[ids_in].reset_index()
    if not np.array_equal(img["y"].to_numpy(float), np.asarray(shared_y, float)[keep]):
        raise ValueError("image comparator labels differ from the shared cohort's")
    note = "" if len(keep) == len(shared_ids) else f"; round-2 clumps only: {len(keep)} of {len(shared_ids)} clumps of the {version} cohort"
    rows = []
    for key, (label, _) in IMAGE_COMPARATORS.items():
        s = score_binary(img["y"].to_numpy(), img[key].to_numpy())
        rows.append({"sample": sample, "task": task, "comparator": key, "label": label, "source": "catalogue_rerun_shared_v1 "
                     f"(round 2, v3.1 labels, refit on shared-train){note}", "seed_invariant": True, **s})
    pos = None if subset_ids is None else [shared_ids.index(c) for c in subset_ids]
    for label, path, column in external:
        p = load_external_comparator(label, path, column, shared_ids, shared_y)
        y_e, p_e = np.asarray(shared_y), p.to_numpy()
        if pos is not None:
            y_e, p_e = y_e[pos], p_e[pos]
        s = score_binary(y_e, p_e)
        rows.append({"sample": sample, "task": task, "comparator": f"external:{label}", "label": label,
                     "source": f"external hook: {Path(path).name}" + ("" if pos is None else f"; subset of {len(pos)} clumps"),
                     "seed_invariant": True, **s})
    return pd.DataFrame(rows)


# --- tables -------------------------------------------------------------------------------------------------------------------
def fmt(v, d=4):
    return "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def table_rows(df: pd.DataFrame, label_col: str, cols=METRICS) -> list:
    out = ["| " + " | ".join([label_col] + list(cols)) + " |", "|" + "|".join(["---"] * (1 + len(cols))) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join([str(r[label_col])] + [fmt(r[c]) for c in cols]) + " |")
    return out


def feature_set_ablation(agg: pd.DataFrame, sample: str, task: str, aggregation: str, p1_mode: str = "none") -> pd.DataFrame:
    """Rows comparator x feature set with differences against the full 14-feature set (negative log-loss diff = better)."""
    d = agg[(agg["sample"] == sample) & (agg["task"] == task) & (agg["aggregation"] == aggregation)
            & (agg["p1_mode"] == p1_mode)].copy()
    full = d[d["feature_set"] == "full"].set_index("comparator")
    for m in ("log_loss", "average_precision", "roc_auc", "brier"):
        d[f"d_{m}_vs_full"] = d.apply(lambda r: r[m] - full.loc[r["comparator"], m] if r["comparator"] in full.index else np.nan, axis=1)
    return d


# --- the three result tables ------------------------------------------------------------------------------------------------------
LABELS = {
    "lgbm_frozen": "LightGBM, frozen (macro_f1@0.5-selected)",
    "rf_frozen": "random forest, frozen (macro_f1@0.5-selected)",
    "lgbm_logloss_optimal": "LightGBM, log_loss-optimal",
    "rf_logloss_optimal": "random forest, log_loss-optimal",
    "linear_l2_plain": "linear L2, no missingness indicators",
    "linear_l2_missing_ind": "linear L2, with missingness indicators",
}
# binary-class rows: `*_logloss_optimal` is an alias of `*_frozen` (same setting), so only the frozen row exists
FAMILY_PAIRS = (("lgbm_frozen", "lgbm_logloss_optimal"), ("rf_frozen", "rf_logloss_optimal"))


def side_by_side(agg: pd.DataFrame, image: pd.DataFrame, sample: str, task: str, aggregation: str,
                 feature_set: str = "full", p1_mode: str = "none") -> pd.DataFrame:
    """Tabular comparators (one feature set) and the image comparators on the identical validation clumps."""
    t = agg[(agg["sample"] == sample) & (agg["task"] == task) & (agg["aggregation"] == aggregation)
            & (agg["feature_set"] == feature_set) & (agg["p1_mode"] == p1_mode)]
    rows = [{"model": LABELS.get(r["comparator"], r["comparator"]), "kind": "tabular", **{m: r[m] for m in METRIC_COLS},
             "n_val": r["n_val"], "seeds": "1 (no seed)" if r["seed_invariant"] else ("42" if aggregation == "seed42" else "42,17,103")}
            for _, r in t.iterrows()]
    for _, r in image.iterrows():
        rows.append({"model": r["label"], "kind": "image / control", **{m: r[m] for m in METRIC_COLS}, "n_val": r["n"],
                     "seeds": "1 (no seed)"})
    return pd.DataFrame(rows)


def logloss_optimal_vs_frozen(agg: pd.DataFrame, aggregation: str, feature_set: str = "full", p1_mode: str = "none") -> pd.DataFrame:
    """Audit M2 in one table: the log_loss-optimal setting minus the frozen one, per family / sample / task."""
    d = agg[(agg["aggregation"] == aggregation) & (agg["feature_set"] == feature_set) & (agg["p1_mode"] == p1_mode)]
    out = []
    for (sample, task), g in d.groupby(["sample", "task"]):
        g = g.set_index("comparator")
        for frozen, opt in FAMILY_PAIRS:
            if frozen in g.index and opt in g.index:
                out.append({"sample": sample, "task": task, "family": g.loc[frozen, "family"], "frozen_setting": g.loc[frozen, "setting"],
                            "logloss_optimal_setting": g.loc[opt, "setting"],
                            **{f"d_{m}": g.loc[opt, m] - g.loc[frozen, m] for m in REPORT_METRICS}})
    return pd.DataFrame(out)


def p1_sensitivity(agg: pd.DataFrame, aggregation: str, feature_set: str = "full") -> pd.DataFrame:
    """Metrics with the P1 exclusions on, with differences against the unmodified cohort (presence only).

    Includes ``val_base_rate``, ``constant_log_loss`` (constant model at ``train_base_rate``, clipped at 1e-15), and
    ``log_loss_skill_vs_constant`` (``constant_log_loss - log_loss``, positive = better than constant) so P1 prevalence
    shifts are not mistaken for skill drops.
    """
    d = agg[(agg["aggregation"] == aggregation) & (agg["feature_set"] == feature_set) & (agg["task"] == "presence")].copy()
    if "train_base_rate" in d.columns and "val_base_rate" in d.columns:
        tr_r = pd.to_numeric(d["train_base_rate"], errors="coerce").to_numpy(dtype=float)
        va_r = pd.to_numeric(d["val_base_rate"], errors="coerce").to_numpy(dtype=float)
        p_t = np.clip(tr_r, 1e-15, 1.0 - 1e-15)
        d["constant_log_loss"] = -(va_r * np.log(p_t) + (1.0 - va_r) * np.log1p(-p_t))
        d["log_loss_skill_vs_constant"] = d["constant_log_loss"] - d["log_loss"]
    else:
        d["val_base_rate"] = np.nan
        d["constant_log_loss"] = np.nan
        d["log_loss_skill_vs_constant"] = np.nan
    base = d[d["p1_mode"] == "none"].set_index(["sample", "comparator"])
    for m in ("log_loss", "average_precision", "roc_auc", "brier", "accuracy", "macro_f1",
              "val_base_rate", "constant_log_loss", "log_loss_skill_vs_constant"):
        dcol = "d_log_loss_skill_vs_none" if m == "log_loss_skill_vs_constant" else f"d_{m}_vs_none"
        d[dcol] = [r[m] - base.loc[(r["sample"], r["comparator"]), m] if (r["sample"], r["comparator"]) in base.index else np.nan
                   for _, r in d.iterrows()]
    return d


# --- the image probe's OWN validation numbers (Runs/2026-11-27_image_probe_v1; trained on the probe's own training set) -----------
PROBE_CONFIG = {   # comparator key -> config name in the probe's csv files, per sample
    "B": {"resnet18": "resnet18 field+target (no validity)", "convnext_tiny": "convnext_tiny field+target (no validity)",
          "brightness": "brightness-only", "constant": "constant"},
    "A": {"resnet18": "resnet18 field+target", "convnext_tiny": "convnext_tiny field+target",
          "brightness": "brightness-only", "constant": "constant"},
}


def probe_own_validation_headline(sample: str, task: str, path=None) -> pd.DataFrame:
    """The probe's recorded validation scores on ITS validation set (different, larger cohort; reference only)."""
    path = Path(path) if path else C.PROBE_RUN / "outputs" / "results_validation.csv"
    d = pd.read_csv(path, float_precision="round_trip")
    rows = []
    for key, config in PROBE_CONFIG[sample].items():
        r = d[(d["sample"] == sample) & (d["task"] == task) & (d["config"] == config)]
        if len(r) != 1:
            raise ValueError(f"expected one probe row for {sample}/{task}/{config}, got {len(r)}")
        r = r.iloc[0]
        rows.append({"sample": sample, "task": task, "comparator": key, "label": IMAGE_COMPARATORS[key][0],
                     "n_val_probe_own": int(r["n_val"]), "n_train_probe_own": int(r["n_train"]),
                     **{m: float(r[m]) for m in ("log_loss", "accuracy", "average_precision", "brier") if m in r.index}})
    return pd.DataFrame(rows)


def probe_own_predictions_on_shared_clumps(sample: str, task: str, shared_ids, shared_y, path=None, label_version=None) -> pd.DataFrame:
    """The probe's saved validation predictions (fitted on the probe's OWN training clumps, v3.1 labels) restricted to the shared
    validation clumps, scored with this run's metrics (secondary: not a shared-train refit).  Under v3.2 the clumps added since
    round 2 are absent from the probe's file and are left out (`intersect_on_clump_id`); the rows' `n` says how many remain."""
    path = Path(path) if path else C.PROBE_RUN / "outputs" / f"val_predictions_{sample}_{task}.csv"
    d = pd.read_csv(path, dtype={"clump_id": str}, float_precision="round_trip").set_index("clump_id")
    shared_ids, shared_y = list(shared_ids), np.asarray(shared_y)
    have = set(d.index)
    missing = [c for c in shared_ids if c not in have]
    if missing:
        keep = intersect_on_clump_id(shared_ids, shared_y, [c for c in shared_ids if c in have], sample, task, label_version)
        shared_ids, shared_y = [shared_ids[i] for i in keep], shared_y[keep]
    d = d.loc[list(shared_ids)]
    if np.max(np.abs(d["y"].to_numpy(float) - np.asarray(shared_y, float))) > 5e-10:     # the probe's csv is rounded to 10 decimals
        raise ValueError("labels of the probe's predictions differ from the shared cohort's")
    rows = []
    for key, config in PROBE_CONFIG[sample].items():
        s = score_binary(np.asarray(shared_y), d[config].to_numpy(float))
        label = "constant (probe's own training rate)" if key == "constant" else IMAGE_COMPARATORS[key][0]
        rows.append({"sample": sample, "task": task, "comparator": key, "label": label,
                     "source": "image_probe_v1 saved predictions (probe's own training set), shared validation clumps", **s})
    return pd.DataFrame(rows)
