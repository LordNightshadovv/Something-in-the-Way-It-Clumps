#!/usr/bin/env python3
"""Step 5 (Mac, CPU only): metrics, seed aggregation, cohorts and the paired cluster bootstrap of the one-shot round-2 / round-3 scoring run.

Reads (all names, cohorts, metrics, comparisons, bootstrap scheme / seed / n_boot from the PLAN, whose SHA-256 is recorded in every output):
  <preds-dir>/preds_image_r3/<key>.csv         round-3 image heads  (keys: ts_common.expand_image_round3)       columns clump_id, y, pred
  <preds-dir>/preds_image_r2/<key>.csv         round-2 image heads  (ts_common.expand_image_round2)
  <preds-dir>/preds_catalogue_r3/<stem>.csv    round-3 catalogue models, one file per seed (expand_catalogue_round3)
  <preds-dir>/preds_catalogue_r2/<stem>.csv    round-2 catalogue models (expand_catalogue_round2)
(``--preds-dir`` may be given several times; the directories are merged.)  ``--dryrun-from-stored`` (validation only) first builds exactly this
layout from the STORED frozen validation predictions, so that the machinery can be exercised and checked before the sibling scripts' files exist.

Per model (plan ``metrics``): presence / binary_class: log loss (clip ``log_loss_clip``), average precision, ROC AUC, Brier; mean_class:
RMSE and MAE of predictions clipped to [1, 2].  Computed with the frozen code (``v2_lib.weighted_metrics_safe``, the follow-up's weighted AUC).
Seed aggregation = ``03_aggregate.py`` (mean over the seeds of the per-seed METRIC; a bootstrap replicate averages the per-seed metrics of the
same resample); ``binary_class`` ``lgbm_logloss_optimal`` / ``rf_logloss_optimal`` are the frozen files (alias, as the plan says).
Constants: the shared-train base rate (presence, binary_class) / mean (mean_class), from the TRAIN labels of the shared cohort
(``--train-cohort-rows``; default the follow-up's ``cohort_rows.csv``, train rows only).
Cohorts: ``shared`` = clump_ids common to the image head files and the catalogue files of (sample, task) (the rule of ``tfc_cohort`` /
``shared_membership``: loader rows intersected with image rows that have a non-null label); ``--membership`` (optional) is checked against it.
``own`` = every model on the full cohort of its own file (models with identical id sets are grouped; pairs inside a group).
Bootstrap: PAIRED, whole clusters of ``shared_entity_component_id`` (``cluster_id`` of the export index, ``--index-dir``; catalogue-only
clumps use a ``component`` column of the prediction file if present, else the group is bootstrapped iid only), plan seeds (below), plan ``n_boot``,
percentile intervals, plus the schemes of ``also_report`` (iid).  The SAME resamples serve every model of a cohort, so differences are paired.
Seeds: one per scheme, from the plan's ``bootstrap.scheme_seeds`` (cluster, iid), the same for every (sample, task, cohort); a tile scheme, if ever used, takes the
plan's ``bootstrap.seed`` + 2.  A plan without ``scheme_seeds`` is refused (``scheme_seeds_from_plan``); the seeds are recorded in ``bootstrap_summary.json``
(``scheme_seeds``) and in the ``seed_<scheme>`` columns of ``paired_differences.csv``.
Primary comparisons C1-C3 come from the plan (ids, tasks, cohort kind are checked against the plan's text); every other pair of models of a
cohort is reported as ``secondary``.  Difference = first - second; lower is better for log loss / RMSE / MAE / Brier.
Outputs: metrics_by_model.csv, paired_differences.csv, tables.md, bootstrap_summary.json (each with the plan SHA-256, git HEAD, partition, input hashes).

Validation-only options (refused in test mode): ``--dryrun-from-stored``, ``--seed-override followup``, ``--reproduce-followup``, ``--n-boot``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

import ts_common as TS

FOLLOWUP_SCRIPTS = TS.FOLLOWUP / "scripts"
sys.path.insert(0, str(FOLLOWUP_SCRIPTS))
import boot_lib as B            # noqa: E402  (follow-up: weighted AUC, model container, intervals)
import st_lib as ST             # noqa: E402

FP, V, HD, LB, M = ST.load_probe_modules()          # frozen image-probe modules (v2_lib, v2_metrics, ...)
CLF_METRICS = ("log_loss", "average_precision", "roc_auc", "brier")
REG_METRICS = ("rmse", "mae")
HIGHER_BETTER = {"log_loss": False, "average_precision": True, "roc_auc": True, "brier": False, "rmse": False, "mae": False}
TASK_KIND = {"presence": "clf", "binary_class": "clf", "mean_class": "reg"}
MAIN_NAME = {"log_loss": "log_loss", "rmse_clipped_1_2": "rmse"}
PLAN_TO_METRIC = {"log_loss": "log_loss", "average_precision": "average_precision", "roc_auc": "roc_auc", "brier": "brier",
                  "rmse_clipped_1_2": "rmse", "mae_clipped_1_2": "mae"}
IMG3_NAME_CNN = "img3:{variant}__{rep}__{net}__{featset}"
IMG3_NAME_CTRL = "img3:ctrl_{net}__{variant}"
R2_IMG_NAMES = {"convnext_tiny__field_target": "convnext_tiny field+target", "convnext_tiny__field": "convnext_tiny field",
                "resnet18__field_target": "resnet18 field+target", "resnet18__field": "resnet18 field",
                "brightness__brightness": "brightness-only", "brightness_allsub__brightness": "brightness-only (variant: background removed in all bands)"}
CAT_LABELS = {"lgbm_frozen": "LightGBM, frozen", "lgbm_logloss_optimal": "LightGBM, log-loss-optimal", "rf_frozen": "random forest, frozen",
              "rf_logloss_optimal": "random forest, log-loss-optimal", "linear_l2_missing_ind": "linear L2 + missing indicators",
              "lightgbm": "LightGBM (round 2)", "random_forest": "random forest (round 2)"}


# =====================================================================================================================================
# loading
# =====================================================================================================================================
def cid(x) -> np.ndarray:
    """clump ids as plain integer strings (the image files carry ints, the catalogue files strings)."""
    s = pd.Series(x)
    try:
        return s.astype(np.float64).astype(np.int64).astype(str).to_numpy()
    except (ValueError, TypeError):
        return s.astype(str).to_numpy()


def read_pred(path: Path, task: str, col: Optional[str] = None) -> pd.DataFrame:
    d = pd.read_csv(path, float_precision="round_trip")
    pc = col or ("pred" if "pred" in d.columns else "probability_class_1")
    out = pd.DataFrame({"clump_id": cid(d["clump_id"]), "y": d["y"].to_numpy(float), "pred": d[pc].to_numpy(float)})
    if "component" in d.columns:
        out["component"] = d["component"].astype(str).to_numpy()
    if TASK_KIND[task] == "reg":
        out["pred"] = np.clip(out["pred"].to_numpy(float), 1.0, 2.0)
    if out.clump_id.duplicated().any() or not np.isfinite(out.pred).all():
        raise SystemExit(f"{path}: duplicated clump ids or non-finite predictions")
    return out


class Entry:
    """One model on its own cohort: ids, y, seed groups of prediction vectors (aligned to ids)."""

    def __init__(self, name, label, source, rnd, sample, task, ids, y, seed_groups, files, role="", meta=None, component=None):
        self.name, self.label, self.source, self.round, self.sample, self.task = name, label, source, rnd, sample, task
        self.ids, self.y, self.seed_groups, self.files, self.role, self.meta = np.asarray(ids), np.asarray(y, float), seed_groups, files, role, meta or {}
        self.component = component

    def restrict(self, ids: np.ndarray) -> "Entry":
        pos = pd.Series(np.arange(len(self.ids)), index=self.ids).loc[ids].to_numpy()
        e = Entry(self.name, self.label, self.source, self.round, self.sample, self.task, self.ids[pos], self.y[pos],
                  [[p[pos] for p in g] for g in self.seed_groups], self.files, self.role, self.meta,
                  None if self.component is None else self.component[pos])
        return e


def find_file(dirs: Sequence[Path], sub: str, name: str) -> Optional[Path]:
    for d in dirs:
        p = Path(d) / sub / f"{name}.csv"
        if p.exists():
            return p
    return None


def load_models(plan: dict, dirs: Sequence[Path], rounds: Sequence[int] = (3, 2)) -> List[Entry]:
    out: List[Entry] = []
    if 3 in rounds:
        for e in TS.expand_image_round3(plan):
            p = find_file(dirs, "preds_image_r3", e["key"])
            if p is None:
                raise SystemExit(f"missing round-3 image predictions: {e['key']}")
            spec = TS.spec_from_key(e["key"])
            name = (IMG3_NAME_CNN.format(variant=spec.variant, rep=spec.rep, net=spec.net, featset=spec.featset) if spec.family == "cnn"
                    else IMG3_NAME_CTRL.format(net=spec.net, variant=spec.variant))
            d = read_pred(p, e["task"])
            out.append(Entry(name, name[5:], "image_r3_" + e["group"], 3, e["sample"], e["task"], d.clump_id.to_numpy(), d.y.to_numpy(), [[d.pred.to_numpy()]], [p],
                             meta={"key": e["key"]}))
        groups: Dict[tuple, list] = {}
        for e in TS.expand_catalogue_round3(plan):
            groups.setdefault((e["sample"], e["task"], e["comparator"]), []).append(e)
        for (S, task, comp), es in groups.items():
            ds, files = [], []
            for e in es:
                p = find_file(dirs, "preds_catalogue_r3", e["stem"])
                if p is None:
                    raise SystemExit(f"missing round-3 catalogue predictions: {e['stem']}")
                ds.append(read_pred(p, task))
                files.append(p)
            for d in ds[1:]:
                if not np.array_equal(d.clump_id.to_numpy(), ds[0].clump_id.to_numpy()) or not np.array_equal(d.y.to_numpy(), ds[0].y.to_numpy()):
                    raise SystemExit(f"{S}/{task}/{comp}: the seeds' files differ in clump ids or labels")
            out.append(Entry(f"cat3:{comp}", CAT_LABELS[comp], "catalogue_r3", 3, S, task, ds[0].clump_id.to_numpy(), ds[0].y.to_numpy(),
                             [[d.pred.to_numpy()] for d in ds], files, meta={"seeds": [e["seed"] for e in es], "alias_of": es[0]["alias_of"]},
                             component=ds[0]["component"].to_numpy() if "component" in ds[0] else None))
    if 2 in rounds:
        for e in TS.expand_image_round2(plan):
            p = find_file(dirs, "preds_image_r2", e["key"])
            if p is None:
                raise SystemExit(f"missing round-2 image predictions: {e['key']}")
            tail = e["key"].split("__", 1)[1].rsplit("__none__", 1)[0]
            d = read_pred(p, e["task"])
            out.append(Entry(f"img2:{tail}", tail, "image_r2", 2, e["sample"], e["task"], d.clump_id.to_numpy(), d.y.to_numpy(), [[d.pred.to_numpy()]], [p],
                             meta={"key": e["key"]}))
        for e in TS.expand_catalogue_round2(plan):
            p = find_file(dirs, "preds_catalogue_r2", e["stem"])
            if p is None:
                raise SystemExit(f"missing round-2 catalogue predictions: {e['stem']}")
            d = read_pred(p, e["task"])
            S = e["cohort"].split("_")[1] if e["cohort"].startswith("shared_") else "-"
            out.append(Entry(f"cat2:{e['family']}", CAT_LABELS[e["family"]], "catalogue_r2_" + e["cohort"], 2, S, e["task"], d.clump_id.to_numpy(), d.y.to_numpy(),
                             [[d.pred.to_numpy()]], [p], meta={"cohort": e["cohort"], "seed": e["seed"]},
                             component=d["component"].to_numpy() if "component" in d else None))
    return out


# =====================================================================================================================================
# stored layout (validation dry run)
# =====================================================================================================================================
def build_stored_layout(plan: dict, out: Path) -> dict:
    """Write the prediction layout from STORED frozen validation outputs (no model is applied): round-3 image heads = the validation prediction of the
    penalty the aggregation selects (``fits/<key>.npz``); catalogue = ``preds_v3_2`` / ``cat_preds_refit``; round-2 image = the v1 validation predictions."""
    t0 = time.time()
    exp = ST.EXPORT_META / "b0"
    ix, lab = {}, {}
    for S in plan["samples"]:
        ix[S] = pd.read_csv(exp / f"{S}_index.csv")
        lab[S] = pd.read_csv(exp / f"{S}_labels.csv")
    for sub in ("preds_image_r3", "preds_image_r2", "preds_catalogue_r3", "preds_catalogue_r2"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    fits = TS.IMG_V2 / "outputs/fits"
    for e in TS.expand_image_round3(plan):
        S, task = e["sample"], e["task"]
        fit, npz = ST.read_fit(fits, e["key"])
        pred, best = ST.selected_prediction(V, fit, npz)
        elig = lab[S][f"eligible_{task}"].to_numpy(bool) & lab[S][task].notna().to_numpy()
        va = np.flatnonzero((ix[S].partition == "validation").to_numpy() & elig)
        assert len(va) == len(pred), (e["key"], len(va), len(pred))
        pd.DataFrame({"clump_id": ix[S].clump_id.to_numpy()[va], "y": lab[S][task].to_numpy(float)[va], "pred": pred, "grid_index": best}).to_csv(
            out / "preds_image_r3" / f"{e['key']}.csv", index=False, float_format="%.17g")
        n += 1
    for e in TS.expand_catalogue_round3(plan):
        d = pd.read_csv(TS.TFC / "outputs/preds_v3_2" / f"{e['stem']}.csv", float_precision="round_trip")
        pd.DataFrame({"clump_id": d.clump_id, "y": d.y, "pred": d.probability_class_1}).to_csv(out / "preds_catalogue_r3" / f"{e['stem']}.csv", index=False,
                                                                                                float_format="%.17g")
        n += 1
    v1 = TS.IMG_V1 / "outputs"
    for e in TS.expand_image_round2(plan):
        S, task = e["sample"], e["task"]
        tail = e["key"].split("__", 1)[1].rsplit("__none__", 1)[0]
        d = pd.read_csv(v1 / f"val_predictions_{S}_{task}.csv", float_precision="round_trip")
        col = R2_IMG_NAMES[tail] if R2_IMG_NAMES[tail] in d.columns else R2_IMG_NAMES[tail] + " (no validity)"       # sample B: the no-validity variant is the headline
        pd.DataFrame({"clump_id": d.clump_id, "y": d.y, "pred": d[col]}).to_csv(out / "preds_image_r2" / f"{e['key']}.csv", index=False,
                                                                                               float_format="%.17g")
        n += 1
    for e in TS.expand_catalogue_round2(plan):
        d = pd.read_csv(TS.R2SAVE / "outputs/cat_preds_refit" / f"{e['stem']}.csv", float_precision="round_trip")
        col = "predicted" if e["task"] == "mean_class" else "probability_class_1"
        pd.DataFrame({"clump_id": d.clump_id, "y": d.y, "pred": d[col]}).to_csv(out / "preds_catalogue_r2" / f"{e['stem']}.csv", index=False, float_format="%.17g")
        n += 1
    return {"files_written": n, "seconds": round(time.time() - t0, 1), "source": "stored frozen validation predictions"}


# =====================================================================================================================================
# metrics / bootstrap engine
# =====================================================================================================================================
def metrics_w(task: str, y: np.ndarray, p: np.ndarray, W: np.ndarray) -> Dict[str, np.ndarray]:
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    m = B.metrics_for_weights(V, task, y, p, W)
    if TASK_KIND[task] == "clf":
        m["brier"] = (W @ ((np.asarray(p, float) - np.asarray(y, float)) ** 2)) / W.sum(axis=1)
    return m


def model_metrics(task: str, seed_groups: list, y: np.ndarray, W: np.ndarray) -> Dict[str, np.ndarray]:
    """Mean over seeds of the per-seed metric (a seed with several repeats: mean of the repeats first), as ``03_aggregate.py`` / ``boot_lib.Model``."""
    per_seed = []
    for reps in seed_groups:
        ms = [metrics_w(task, y, p, W) for p in reps]
        per_seed.append({k: np.mean([m[k] for m in ms], axis=0) for k in ms[0]})
    return {k: np.mean([m[k] for m in per_seed], axis=0) for k in per_seed[0]}


def make_weights(n: int, labels: Dict[str, Optional[np.ndarray]], n_boot: int, seeds: Dict[str, int], schemes: Sequence[str]) -> Dict[str, np.ndarray]:
    return {sc: V.bootstrap_weights("iid" if sc == "iid" else "cluster" if sc == "cluster" else "tile", n, n_boot, seeds[sc], labels.get(sc)) for sc in schemes}


def scheme_seeds_from_plan(bs: dict, schemes: Sequence[str]) -> Dict[str, int]:
    """Per-scheme bootstrap seeds of the plan (``bootstrap.scheme_seeds``): cluster and iid as written there; tile (not among the plan's schemes) = ``seed`` + 2.
    Fail closed: a plan without ``scheme_seeds``, or a scheme of the run without a seed, stops the run (no fallback to the single ``seed``)."""
    ss = bs.get("scheme_seeds")
    if not isinstance(ss, dict) or not ss:
        raise SystemExit("the plan has no bootstrap.scheme_seeds: refusing to choose seeds (fail closed)")
    out = {}
    for sc in schemes:
        if sc == "tile":
            out[sc] = int(bs["seed"]) + 2
        elif sc in ss:
            out[sc] = int(ss[sc])
        else:
            raise SystemExit(f"the plan's bootstrap.scheme_seeds has no seed for the scheme {sc!r} (fail closed)")
    out.setdefault("tile", int(bs["seed"]) + 2)             # seed of the tile scheme (reported; the plan does not use it)
    return out


def evaluate_group(task: str, y: np.ndarray, models: Dict[str, list], labels: Dict[str, Optional[np.ndarray]], n_boot: int, seeds: Dict[str, int],
                   schemes: Sequence[str]) -> dict:
    """models: name -> seed_groups.  Returns point values and replicate arrays (same resamples for every model)."""
    schemes = [s for s in schemes if s == "iid" or labels.get(s) is not None]
    W = make_weights(len(y), labels, n_boot, seeds, schemes)
    ones = np.ones((1, len(y)))
    point = {n: {k: float(v[0]) for k, v in model_metrics(task, g, y, ones).items()} for n, g in models.items()}
    boot = {n: {sc: model_metrics(task, g, y, W[sc]) for sc in schemes} for n, g in models.items()}
    return {"point": point, "boot": boot, "schemes": schemes}


def pair_rows(res: dict, task: str, pairs: Sequence[tuple], meta: dict, n_boot: int, seeds: Dict[str, int]) -> List[dict]:
    """pairs: (comparison, tier, first, second).  Difference first - second."""
    rows = []
    metrics = CLF_METRICS if TASK_KIND[task] == "clf" else REG_METRICS
    main = "log_loss" if TASK_KIND[task] == "clf" else "rmse"
    for comp, tier, a, b in pairs:
        for k in metrics:
            row = {**meta, "comparison": comp, "tier": tier, "first": a, "second": b, "metric": k, "is_main_metric": k == main,
                   "better": "higher" if HIGHER_BETTER[k] else "lower", "point_first": res["point"][a][k], "point_second": res["point"][b][k],
                   "diff_point": res["point"][a][k] - res["point"][b][k]}
            for sc in ("cluster", "iid", "tile"):
                if sc in res["schemes"]:
                    d = res["boot"][a][sc][k] - res["boot"][b][sc][k]
                    lo, hi = V.interval(d, 0.95)
                    row.update({f"diff_boot_mean_{sc}": float(np.nanmean(d)), f"lo_{sc}": lo, f"hi_{sc}": hi, f"excludes_zero_{sc}": bool(lo > 0 or hi < 0),
                                f"n_valid_{sc}": int(np.isfinite(d).sum()), f"seed_{sc}": seeds[sc]})
                else:
                    row.update({f"diff_boot_mean_{sc}": np.nan, f"lo_{sc}": np.nan, f"hi_{sc}": np.nan, f"excludes_zero_{sc}": None, f"n_valid_{sc}": 0,
                                f"seed_{sc}": None})
            row["n_boot"] = n_boot
            rows.append(row)
    return rows


def model_rows(res: dict, task: str, entries: Dict[str, Entry], meta: dict, n_boot: int) -> List[dict]:
    rows = []
    metrics = CLF_METRICS if TASK_KIND[task] == "clf" else REG_METRICS
    for n, e in entries.items():
        for k in metrics:
            row = {**meta, "model": n, "label": e.label, "source": e.source, "role": e.role, "metric": k, "n_seeds": len(e.seed_groups), "value": res["point"][n][k]}
            for sc in ("cluster", "iid"):
                if sc in res["schemes"]:
                    lo, hi = V.interval(res["boot"][n][sc][k], 0.95)
                else:
                    lo = hi = np.nan
                row[f"lo_{sc}"], row[f"hi_{sc}"] = lo, hi
            rows.append(row)
    return rows


# =====================================================================================================================================
# comparisons of the plan
# =====================================================================================================================================
CNN_FT = "img3:allsub__gray__convnext_tiny__field_target"
PRIMARY_IMPL = {   # id -> (required plan tokens, tasks, cohort kind, [(first, second)])
    "C1": (("convnext_tiny", "field_target", "lgbm_logloss_optimal", "shared"), "shared", [(CNN_FT, "cat3:lgbm_logloss_optimal")]),
    "C2": (("convnext_tiny", "field_target", "bright_ell", "image"), "own", [(CNN_FT, "img3:ctrl_bright_ell__allsub")]),
    "C3": (("v1", "nosub", "bright_ell", "lgbm_logloss_optimal", "convnext_tiny", "shared"), "shared",
           [("img3:ctrl_bright_ell__v1", "cat3:lgbm_logloss_optimal"), ("img3:ctrl_bright_ell__nosub", "cat3:lgbm_logloss_optimal"),
            ("img3:ctrl_bright_ell__v1", CNN_FT), ("img3:ctrl_bright_ell__nosub", CNN_FT)]),
}


def primary_pairs(plan: dict, task: str, kind: str, names: Sequence[str]) -> List[tuple]:
    """(comparison, tier, first, second) of the plan's primary comparisons that apply to this task and cohort kind; every plan entry must be known."""
    out = []
    for c in plan["primary_comparisons"]:
        if c["id"] not in PRIMARY_IMPL:
            raise SystemExit(f"plan comparison {c['id']} is not implemented by this script")
        tokens, ckind, pairs = PRIMARY_IMPL[c["id"]]
        text = " ".join(str(c.get(k, "")) for k in ("first", "second", "cohort"))
        missing = [t for t in tokens if t not in text]
        if missing or c["round"] != 3:
            raise SystemExit(f"plan comparison {c['id']} no longer matches the implementation (missing tokens {missing})")
        if task in c["tasks"] and ckind == kind:
            out += [(c["id"], "primary", a, b) for a, b in pairs if a in names and b in names]
    return out


def all_pairs(names: Sequence[str], primary: Sequence[tuple]) -> List[tuple]:
    seen = {(a, b) for _, _, a, b in primary} | {(b, a) for _, _, a, b in primary}
    out = list(primary)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (a, b) not in seen:
                out.append(("secondary", "secondary", a, b))
    return out


def order_names(names: Sequence[str]) -> List[str]:
    rank = lambda n: (0 if n.startswith("img3:") and "ctrl_" not in n else 1 if n.startswith("img3:") else 2 if n.startswith("img2:") else 3 if n.startswith("cat3:")
                      else 4 if n.startswith("cat2:") else 5)
    return sorted(names, key=lambda n: (rank(n), n))


# =====================================================================================================================================
# cohorts
# =====================================================================================================================================
def cluster_lookup(index_dir: Path, samples: Sequence[str]) -> Dict[str, pd.Series]:
    out = {}
    for S in samples:
        ix = pd.read_csv(Path(index_dir) / "b0" / f"{S}_index.csv", usecols=["clump_id", "cluster_id", "tile"])
        out[S] = pd.Series(ix.cluster_id.to_numpy(), index=cid(ix.clump_id)), pd.Series(ix.tile.to_numpy(), index=cid(ix.clump_id))
    return out


def labels_for(ids: np.ndarray, S: str, lookups, component: Optional[np.ndarray], want_tile: bool = False) -> Dict[str, Optional[np.ndarray]]:
    cl = None
    if S in lookups:
        s = lookups[S][0]
        if np.isin(ids, s.index.to_numpy()).all():
            cl = s.loc[ids].to_numpy()
    if cl is None and component is not None:
        cl = np.asarray(component)
    lab = {"cluster": cl, "iid": None}
    if want_tile:
        lab["tile"] = lookups[S][1].loc[ids].to_numpy() if S in lookups and np.isin(ids, lookups[S][1].index.to_numpy()).all() else None
    return lab


def constants(plan, cohort_rows: pd.DataFrame) -> Dict[tuple, float]:
    out = {}
    tr = cohort_rows[cohort_rows["partition"] == "train"]
    for (S, task), g in tr.groupby(["sample", "task"]):
        out[(S, task)] = float(g.y.mean())
    return out


def run_cohort(ctx_plan, entries: Dict[str, Entry], task, S, kind, tag, lookups, n_boot, seed_fn, schemes, rnd) -> dict:
    names = order_names(list(entries))
    y = entries[names[0]].y
    ids = entries[names[0]].ids
    for n in names:
        if not np.array_equal(entries[n].ids, ids):
            raise SystemExit(f"{tag}: model {n} is not on the cohort's clumps")
        if not np.array_equal(entries[n].y, y):
            if TASK_KIND[task] == "clf" or np.max(np.abs(entries[n].y - y)) > 5e-9:
                raise SystemExit(f"{tag}: labels of {n} differ from the cohort's")
    comp = next((entries[n].component for n in names if entries[n].component is not None), None)
    labels = labels_for(ids, S, lookups, comp)
    seeds = seed_fn(S, task)
    res = evaluate_group(task, y, {n: entries[n].seed_groups for n in names}, labels, n_boot, seeds, schemes)
    prim = primary_pairs(ctx_plan, task, kind, names) if rnd == 3 else []
    meta = {"round": rnd, "cohort": tag, "cohort_kind": kind, "sample": S, "task": task, "n": int(len(y)),
            "n_clusters": int(len(np.unique(labels["cluster"]))) if labels["cluster"] is not None else None}
    return {"names": names, "res": res, "meta": meta, "pairs": all_pairs(names, prim), "seeds": seeds, "ids": ids, "y": y}


def make_constant(name_cohort_entries: Dict[str, Entry], const: float, task: str, S: str, rnd: int) -> Entry:
    e0 = next(iter(name_cohort_entries.values()))
    return Entry("constant", "constant (shared-train rate / mean)", "constant", rnd, S, task, e0.ids, e0.y, [[np.full(len(e0.y), const)]], [], role="constant",
                 meta={"value": const})


def build_cohorts(plan, entries: List[Entry], consts, lookups, n_boot, seed_fn, schemes, membership: Optional[pd.DataFrame], partition: str) -> dict:
    metrows, pairrows, log = [], [], {"cohorts": {}, "shared_rule_check": {}}
    by = {}
    for e in entries:
        by.setdefault((e.round, e.sample, e.task), []).append(e)
    for rnd in (3, 2):
        for S in list(plan["samples"]) + ["-"]:
            for task in ("presence", "binary_class", "mean_class"):
                es = by.get((rnd, S, task), [])
                if not es:
                    continue
                img = [e for e in es if e.name.startswith(("img3:", "img2:"))]
                cat = [e for e in es if e.name.startswith(("cat3:", "cat2:"))]
                shared = None
                # --- shared cohort
                if cat and img:
                    cat_ids = set(cat[0].ids)
                    for e in cat[1:]:
                        cat_ids &= set(e.ids)
                    img_ids = set.intersection(*[set(e.ids) for e in img])
                    shared = np.array(sorted(cat_ids & img_ids, key=lambda c: int(c) if str(c).isdigit() else c))
                    # keep the order of the first image head
                    ids0 = img[0].ids
                    shared = ids0[np.isin(ids0, shared)]
                    bad = [e.name for e in es if not np.isin(shared, e.ids).all()]
                    if bad:
                        raise SystemExit(f"r{rnd}/{S}/{task}: models {bad} do not cover the shared cohort")
                    ents = {e.name: e.restrict(shared) for e in es}
                    key = f"r{rnd}/{S}/{task}"
                    if membership is not None and rnd == 3:
                        mm = membership[(membership["sample"] == S) & (membership["task"] == task) & (membership["partition"] == partition)]
                        log["shared_rule_check"][key] = {"n_rule": int(len(shared)), "n_membership": int(len(mm)),
                                                         "equal": bool(set(cid(mm.clump_id)) == set(shared))}
                    if (rnd, task) != (3, "mean_class"):
                        c0 = consts.get((S, task))
                        if rnd == 3 and c0 is not None:
                            ents["constant"] = make_constant(ents, c0, task, S, rnd)
                        r = run_cohort(plan, ents, task, S, "shared", f"shared_{S}" if rnd == 2 else "shared", lookups, n_boot, seed_fn, schemes, rnd)
                        metrows += model_rows(r["res"], task, ents, r["meta"], n_boot)
                        pairrows += pair_rows(r["res"], task, r["pairs"], r["meta"], n_boot, r["seeds"])
                        log["cohorts"][f"{key}/shared"] = {"n": int(len(shared)), "n_clusters": r["meta"]["n_clusters"], "seeds": r["seeds"]}
                # --- own cohorts: group by id set
                groups: Dict[str, list] = {}
                for e in es:
                    groups.setdefault(hashlib.md5("|".join(map(str, e.ids)).encode()).hexdigest(), []).append(e)
                for gi, (h, ge) in enumerate(groups.items()):
                    is_img = ge[0].name.startswith(("img3:", "img2:"))
                    if shared is not None and not is_img and set(ge[0].ids) == set(shared):       # catalogue file already on the shared cohort
                        continue
                    ents = {e.name: e for e in ge}
                    if rnd == 3 and is_img and consts.get((S, task)) is not None and task in ("presence", "binary_class", "mean_class"):
                        ents["constant"] = make_constant(ents, consts[(S, task)], task, S, rnd)
                    tag = "own_image" if is_img else f"own_{ge[0].source.replace('catalogue_', 'cat_')}"
                    r = run_cohort(plan, ents, task, S, "own", tag, lookups, n_boot, seed_fn, schemes, rnd)
                    metrows += model_rows(r["res"], task, ents, r["meta"], n_boot)
                    pairrows += pair_rows(r["res"], task, r["pairs"], r["meta"], n_boot, r["seeds"])
                    log["cohorts"][f"r{rnd}/{S}/{task}/{tag}"] = {"n": r["meta"]["n"], "n_clusters": r["meta"]["n_clusters"], "seeds": r["seeds"]}
    return {"models": pd.DataFrame(metrows), "pairs": pd.DataFrame(pairrows), "log": log}


# =====================================================================================================================================
# dry-run checks against the frozen validation numbers
# =====================================================================================================================================
def check_frozen(models: pd.DataFrame) -> dict:
    """Round 3: shared-cohort catalogue rows vs ``aggregated_metrics.csv`` (mean3); image rows (own cohort) vs ``results_validation_v2.csv``.
    Round 2 (informational): catalogue / image rows vs the round-2 outputs."""
    out = {"round3_catalogue_mean3": {"n": 0, "max_abs_diff": 0.0}, "round3_image": {"n": 0, "max_abs_diff": 0.0}, "round3_image_roc_auc_vs_sklearn": None,
           "round2_image_vs_v1_results": {"n": 0, "max_abs_diff": 0.0}}
    agg = pd.read_csv(TS.TFC / "outputs/results_v3_2/aggregated_metrics.csv")
    agg = agg[(agg.feature_set == "full") & (agg.p1_mode == "none") & (agg.aggregation == "mean3")]
    worst = []
    for _, r in models[(models["round"] == 3) & (models.cohort == "shared") & models.model.str.startswith("cat3:")].iterrows():
        comp = r.model[5:]
        if r.task == "binary_class" and comp.endswith("logloss_optimal"):
            comp = comp.replace("logloss_optimal", "frozen")
        row = agg[(agg["sample"] == r["sample"]) & (agg.task == r.task) & (agg.comparator == comp)]
        if len(row) != 1:
            continue
        d = abs(float(row.iloc[0][r.metric]) - r.value)
        out["round3_catalogue_mean3"]["n"] += 1
        out["round3_catalogue_mean3"]["max_abs_diff"] = max(out["round3_catalogue_mean3"]["max_abs_diff"], d)
        worst.append((d, r.model, r["sample"], r.task, r.metric))
    res = pd.read_csv(TS.IMG_V2 / "outputs/results_validation_v2.csv")
    res = res[(res.buffer == 0) & (res.area == "none") & (res.family != "constant")]
    for _, r in models[(models["round"] == 3) & (models.cohort == "own_image") & models.model.str.startswith("img3:")].iterrows():
        if r.metric == "roc_auc":
            continue
        tail = r.model[5:]
        if tail.startswith("ctrl_"):
            net, variant = tail[5:].split("__")
            sel = res[(res.family == "control") & (res.net == net) & (res.variant == variant)]
        else:
            variant, rep, net, featset = tail.split("__")
            sel = res[(res.family == "cnn") & (res.net == net) & (res.variant == variant) & (res.featset == featset) & (res.rep == rep) & (res.ln == "none")]
        sel = sel[(sel["sample"] == r["sample"]) & (sel.task == r.task)]
        if r.task == "mean_class":
            sel = sel[sel["mode"] == "clipped"]
        else:
            sel = sel[sel["mode"].isna()] if sel["mode"].notna().sum() < len(sel) else sel
        if len(sel) != 1 or r.metric not in sel.columns or pd.isna(sel.iloc[0][r.metric]):
            continue
        d = abs(float(sel.iloc[0][r.metric]) - r.value)
        out["round3_image"]["n"] += 1
        out["round3_image"]["max_abs_diff"] = max(out["round3_image"]["max_abs_diff"], d)
        worst.append((d, r.model, r["sample"], r.task, r.metric))
    out["worst_5"] = [list(map(str, w)) for w in sorted(worst, reverse=True)[:5]]
    v1 = pd.read_csv(TS.IMG_V1 / "outputs/results_validation.csv")
    out["round2_image_mean_class_clipped_vs_v1_unclipped"] = {"n": 0, "max_abs_diff": 0.0,
                                                              "note": "v1 stored RMSE / MAE are UNCLIPPED; the plan scores predictions clipped to [1, 2]; the unclipped recomputation below equals v1"}
    out["round2_image_mean_class_unclipped_recomputed_vs_v1"] = {"n": 0, "max_abs_diff": 0.0}
    for _, r in models[(models["round"] == 2) & models.model.str.startswith("img2:") & (models.cohort == "own_image")].iterrows():
        label = R2_IMG_NAMES.get(r.model[5:])
        row = v1[(v1["sample"] == r["sample"]) & (v1.task == r.task) & (v1.config == label)]
        if len(row) == 0:
            row = v1[(v1["sample"] == r["sample"]) & (v1.task == r.task) & (v1.config == label + " (no validity)")]
        if len(row) == 1 and r.metric in row.columns and pd.notna(row.iloc[0][r.metric]):
            d = abs(float(row.iloc[0][r.metric]) - r.value)
            key = "round2_image_vs_v1_results" if r.task != "mean_class" else "round2_image_mean_class_clipped_vs_v1_unclipped"
            out[key]["n"] += 1
            out[key]["max_abs_diff"] = max(out[key]["max_abs_diff"], d)
            if r.task == "mean_class":
                pv = pd.read_csv(TS.IMG_V1 / "outputs" / f"val_predictions_{r['sample']}_mean_class.csv")
                col = row.iloc[0]["config"]
                col = col if col in pv.columns else label
                e = pv[col].to_numpy(float) - pv["y"].to_numpy(float)
                u = float(np.sqrt(np.mean(e * e))) if r.metric == "rmse" else float(np.mean(np.abs(e)))
                out["round2_image_mean_class_unclipped_recomputed_vs_v1"]["n"] += 1
                out["round2_image_mean_class_unclipped_recomputed_vs_v1"]["max_abs_diff"] = max(out["round2_image_mean_class_unclipped_recomputed_vs_v1"]["max_abs_diff"],
                                                                                              abs(u - float(row.iloc[0][r.metric])))
    rr = pd.read_csv(TS.CATRERUN / "outputs/results_metrics.csv")
    rr = rr[rr.group == "headline_shared_train"]
    out["round2_catalogue_vs_rerun_headline"] = {"rf": {"n": 0, "max_abs_diff": 0.0}, "lgbm": {"n": 0, "max_abs_diff": 0.0},
                                                 "note": "informational: the rerun's shared-train catalogue fits vs the save-run refits (CUDA LightGBM is not bit-reproducible; n_val of the cohorts may differ by v3.1 intersection)"}
    for _, r in models[(models["round"] == 2) & models.model.str.startswith("cat2:") & models.cohort.str.startswith("shared_")].iterrows():
        meth = "cat_lgbm" if r.model.endswith("lightgbm") else "cat_rf"
        mname = {"rmse": "rmse", "mae": "mae"}.get(r.metric, r.metric)
        row = rr[(rr["sample"] == r["sample"]) & (rr.task == r.task) & (rr.method == meth) & (rr.metric == mname)]
        if len(row) == 1:
            k = "lgbm" if meth == "cat_lgbm" else "rf"
            out["round2_catalogue_vs_rerun_headline"][k]["n"] += 1
            out["round2_catalogue_vs_rerun_headline"][k]["max_abs_diff"] = max(out["round2_catalogue_vs_rerun_headline"][k]["max_abs_diff"],
                                                                              abs(float(row.iloc[0]["value"]) - r.value))
    return out


# =====================================================================================================================================
# follow-up reproduction (validation only)
# =====================================================================================================================================
def reproduce_followup(n_boot: int, out_dir: Path) -> dict:
    """Run THIS script's engine on the follow-up's cohorts / models / pairs with the follow-up's seeds and compare every number of its
    ``paired_bootstrap_shared_validation.csv`` (all three schemes) and ``point_metrics_shared_validation.csv``."""
    spec = importlib.util.spec_from_file_location("followup_04", FOLLOWUP_SCRIPTS / "04_bootstrap_paired.py")
    FU = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(FU)
    mem = ST.read_membership()
    cohort_rows = pd.read_csv(TS.FOLLOWUP / "outputs/cohort/cohort_rows.csv")
    ref_pairs = pd.read_csv(TS.FOLLOWUP / "outputs/bootstrap/paired_bootstrap_shared_validation.csv")
    ref_pts = pd.read_csv(TS.FOLLOWUP / "outputs/bootstrap/point_metrics_shared_validation.csv")
    cmp_cols = ["diff_point", "point_first", "point_second"] + [f"{p}_{sc}" for sc in ("cluster", "iid", "tile") for p in ("lo", "hi", "diff_boot_mean")]
    worst = {"pairs": 0.0, "points": 0.0, "n_pair_values": 0, "n_point_values": 0}
    per_cell = {}
    for task in ST.TASKS:
        for sample in ST.SAMPLES:
            ids, y, labels = FU.load_cohort(sample, task, mem, cohort_rows)
            models = {}
            cat = FU.load_catalogue(sample, task, ids, y) if task != "mean_class" else FU.load_catalogue_mean_class(sample, ids, y)
            for m in cat + [FU.constant_model(sample, task, y, cohort_rows)] + FU.load_own_train(sample, task, ids, y, V) + \
                    FU.load_shared_train(sample, task, ids, y, TS.FOLLOWUP / "outputs/external_hook_shared_train"):
                models[m.name] = m
            seeds = FU.seeds_for(sample, task)
            res = evaluate_group(task, y, {n: m.seed_groups for n, m in models.items()}, labels, n_boot, seeds, ("cluster", "iid", "tile"))
            main = FU.MAIN[task]
            best = min([n for n in models if n.startswith("cat:")], key=lambda n: res["point"][n][main])
            pl = FU.pair_list(task, models, best)
            rows = pd.DataFrame(pair_rows(res, task, [("x", "x", a, b) for _, _, a, b, _ in pl], {"sample": sample, "task": task}, n_boot, seeds))
            ref = ref_pairs[(ref_pairs["sample"] == sample) & (ref_pairs.task == task)]
            m = rows.merge(ref, left_on=["sample", "task", "first", "second", "metric"], right_on=["sample", "task", "first", "second", "metric"],
                           suffixes=("", "_ref"))
            m = m[m.metric.isin(["log_loss", "average_precision", "roc_auc", "rmse", "mae"])]
            dmax = 0.0
            for c in cmp_cols:
                dmax = max(dmax, float(np.nanmax(np.abs(m[c].to_numpy(float) - m[c + "_ref"].to_numpy(float)))))
                worst["n_pair_values"] += int(m[c].notna().sum())
            ptd = 0.0
            for n_, d in res["point"].items():
                for k, v in d.items():
                    if k == "brier":
                        continue
                    r_ = ref_pts[(ref_pts["sample"] == sample) & (ref_pts.task == task) & (ref_pts.model == n_) & (ref_pts.metric == k)]
                    if len(r_) == 1:
                        ptd = max(ptd, abs(float(r_.iloc[0]["value"]) - v))
                        worst["n_point_values"] += 1
            worst["pairs"], worst["points"] = max(worst["pairs"], dmax), max(worst["points"], ptd)
            per_cell[f"{sample}/{task}"] = {"n": int(len(ids)), "n_pair_rows_compared": int(len(m)), "n_pair_rows_in_reference": int(len(ref[ref.metric.isin(['log_loss', 'average_precision', 'roc_auc', 'rmse', 'mae'])])),
                                            "max_abs_diff_pairs": dmax, "max_abs_diff_points": ptd}
            print(f"  reproduce {sample}/{task}: {len(m)} pair rows, max|diff| pairs {dmax:.3e}, points {ptd:.3e}", flush=True)
    return {"max_abs_diff_pairs_all_columns": worst["pairs"], "max_abs_diff_point_metrics": worst["points"], "n_pair_values_compared": worst["n_pair_values"],
            "n_point_values_compared": worst["n_point_values"], "n_boot": n_boot, "seeds": "the follow-up's own (SEED_BASE 20261129 + offsets)", "per_cell": per_cell,
            "reference_files": ["outputs/bootstrap/paired_bootstrap_shared_validation.csv", "outputs/bootstrap/point_metrics_shared_validation.csv"],
            "tolerance_note": "the reference CSVs are written with %.10g"}


# =====================================================================================================================================
# tables
# =====================================================================================================================================
def fmt(v, d=4):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{d}f}"


def write_tables(models: pd.DataFrame, pairs: pd.DataFrame, path: Path, meta: dict, val_ref: Optional[pd.DataFrame]) -> None:
    md = [f"# Round 2 / round 3 scoring: metrics and paired bootstrap ({meta['partition']}{' - DRY RUN, validation numbers' if meta['partition'] == 'validation' else ''})", "",
          f"Plan `{meta['plan']}` sha256 `{meta['plan_sha256']}`; git HEAD `{meta['git_head']}`; bootstrap: {meta['bootstrap']}.", "",
          "Difference = first - second; log loss, RMSE, MAE, Brier: lower is better (negative favours the first model); AP and ROC AUC: higher is better. "
          "Primary interval: paired cluster bootstrap over `shared_entity_component_id`; iid shown for comparison.", ""]
    main = {"clf": "log_loss", "reg": "rmse"}
    prim = pairs[(pairs.tier == "primary") & pairs.is_main_metric]
    for cid_ in ("C1", "C2", "C3"):
        sub = prim[prim.comparison == cid_]
        if sub.empty:
            continue
        md += [f"## {cid_}", "", "| sample | task | cohort | n | first | second | first | second | diff | 95% cluster | excl 0 | 95% iid |", "|" + "|".join(["---"] * 12) + "|"]
        for _, r in sub.sort_values(["task", "sample", "first", "second"]).iterrows():
            md.append(f"| {r['sample']} | {r.task} | {r.cohort} | {r.n} | {r['first']} | {r['second']} | {r.point_first:.4f} | {r.point_second:.4f} | {fmt(r.diff_point)} | "
                      f"[{fmt(r.lo_cluster)}, {fmt(r.hi_cluster)}] | {'**yes**' if r.excludes_zero_cluster else 'no'} | [{fmt(r.lo_iid)}, {fmt(r.hi_iid)}] |")
        md.append("")
    c3 = prim[prim.comparison == "C3"]
    md += ["## C3 side by side: validation versus test (log loss, presence)", "",
           "| sample | first | second | validation diff | validation 95% cluster | test diff | test 95% cluster |", "|---|---|---|---|---|---|---|"]
    for _, r in c3.sort_values(["sample", "first", "second"]).iterrows():
        v = r
        t_ = None
        if meta["partition"] != "validation":
            t_ = r
            v = None
            if val_ref is not None:
                m = val_ref[(val_ref["sample"] == r["sample"]) & (val_ref.task == r.task) & (val_ref["first"] == r["first"]) & (val_ref["second"] == r["second"])
                            & (val_ref.metric == r.metric) & (val_ref.comparison == "C3")]
                v = m.iloc[0] if len(m) else None
        vd = f"{fmt(v.diff_point)} | [{fmt(v.lo_cluster)}, {fmt(v.hi_cluster)}]" if v is not None else "n/a | n/a"
        td = f"{fmt(t_.diff_point)} | [{fmt(t_.lo_cluster)}, {fmt(t_.hi_cluster)}]" if t_ is not None else "n/a | n/a"
        md.append(f"| {r['sample']} | {r['first']} | {r['second']} | {vd} | {td} |")
    md.append("")
    md += ["## Main metric per model", ""]
    for (rnd, task), g in models.groupby(["round", "task"]):
        mname = main[TASK_KIND[task]]
        g = g[g.metric == mname]
        md += [f"### round {rnd}, {task} ({mname})", "", "| sample | cohort | n models | best model | best value |", "|---|---|---|---|---|"]
        for (S, coh), h in g.groupby(["sample", "cohort"]):
            b = h.loc[h.value.idxmin()]
            md.append(f"| {S} | {coh} | {len(h)} | {b.model} | {b.value:.4f} |")
        md.append("")
    md += ["Every model's every metric with intervals: `metrics_by_model.csv`; every pair (primary and secondary): `paired_differences.csv`.", ""]
    path.write_text("\n".join(md))


# =====================================================================================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    TS.add_common_args(ap)
    ap.add_argument("--preds-dir", type=Path, action="append", default=[], help="directory with preds_image_r3/, preds_image_r2/, preds_catalogue_r3/, preds_catalogue_r2/")
    ap.add_argument("--index-dir", type=Path, default=None, help="export directory holding b0/{S}_index.csv (cluster_id); default (validation): the frozen export meta")
    ap.add_argument("--membership", type=Path, default=None, help="optional membership csv (sample, task, partition, clump_id) checked against the shared-cohort rule")
    ap.add_argument("--train-cohort-rows", type=Path, default=TS.FOLLOWUP / "outputs/cohort/cohort_rows.csv")
    ap.add_argument("--validation-results", type=Path, default=None, help="paired_differences.csv of the validation dry run (side-by-side table of C3)")
    ap.add_argument("--rounds", nargs="+", type=int, default=[3, 2])
    ap.add_argument("--dryrun-from-stored", action="store_true", help="validation only: build the prediction layout from the stored frozen validation predictions")
    ap.add_argument("--seed-override", choices=["followup"], default=None, help="validation only")
    ap.add_argument("--reproduce-followup", action="store_true", help="validation only: reproduce the follow-up's bootstrap numbers with this engine")
    ap.add_argument("--n-boot", type=int, default=None, help="validation only")
    ap.add_argument("--check-frozen", action="store_true", help="validation only: compare the metrics with the frozen aggregated validation metrics")
    a = ap.parse_args()
    if a.partition != "validation" and (a.dryrun_from_stored or a.seed_override or a.reproduce_followup or a.n_boot is not None or a.check_frozen):
        raise TS.TestRefused("test mode refused: --dryrun-from-stored, --seed-override, --reproduce-followup, --n-boot and --check-frozen are validation-only")
    ctx = TS.start(a, "05_metrics_bootstrap")
    plan = ctx.plan
    bs = plan["bootstrap"]
    n_boot = a.n_boot or int(bs["n_boot"])
    schemes = ["cluster"] + list(bs.get("also_report", []))
    summary = {"plan_bootstrap": bs, "n_boot": n_boot, "schemes": schemes, "interval": bs["interval"]}
    t0 = time.time()
    if a.reproduce_followup:
        summary["followup_reproduction"] = reproduce_followup(n_boot, ctx.out)
        ctx.write_json("followup_reproduction.json", summary["followup_reproduction"])
        if not a.dryrun_from_stored and not a.preds_dir:
            ctx.write_json("bootstrap_summary.json", summary)
            return
    plan_seeds = None
    if a.seed_override != "followup":
        plan_seeds = scheme_seeds_from_plan(bs, schemes)          # fail closed (before any prediction file is read) when the plan has no scheme_seeds
        summary["scheme_seeds"] = {**plan_seeds, "tile_rule": "plan bootstrap.seed + 2 (tile is not among the plan's schemes)"}
    dirs = list(a.preds_dir)
    if a.dryrun_from_stored:
        stored = ctx.out / "stored_preds"
        summary["stored_layout"] = build_stored_layout(plan, stored)
        dirs.append(stored)
    if not dirs:
        raise SystemExit("no --preds-dir")
    index_dir = a.index_dir or (ST.EXPORT_META if not ctx.is_test else None)
    if index_dir is None:
        raise SystemExit("--index-dir is required in test mode (export directory with b0/{S}_index.csv)")
    lookups = cluster_lookup(index_dir, plan["samples"])
    entries = load_models(plan, dirs, a.rounds)
    for e in entries:
        for f in e.files:
            ctx.inputs[str(Path(f).relative_to(Path(f).parents[1]))] = TS.sha256_file(f)
    for S in plan["samples"]:
        ctx.hash_input(f"index_{S}", Path(index_dir) / "b0" / f"{S}_index.csv")
    ctx.hash_input("train_cohort_rows", a.train_cohort_rows)
    if a.validation_results:
        ctx.hash_input("validation_results", a.validation_results)
    cohort_rows = pd.read_csv(a.train_cohort_rows)
    consts = constants(plan, cohort_rows)
    summary["constants"] = {f"{k[0]}/{k[1]}": v for k, v in consts.items()}
    membership = pd.read_csv(a.membership, dtype={"clump_id": str}) if a.membership else (ST.read_membership() if a.dryrun_from_stored else None)
    seed_fn = (lambda S, task: FU_seeds(S, task, schemes)) if plan_seeds is None else (lambda S, task: dict(plan_seeds))
    out = build_cohorts(plan, entries, consts, lookups, n_boot, seed_fn, schemes, membership, ctx.partition)
    models, pairs = out["models"], out["pairs"]
    summary.update(out["log"])
    summary["seeds_rule"] = ("plan bootstrap.scheme_seeds, one seed per scheme, the same for every (sample, task, cohort); schemes drawn independently"
                             if not a.seed_override else "follow-up's seeds (validation override)")
    for df in (models, pairs):                       # provenance columns (plan SHA-256, partition, git HEAD) on every row
        df.insert(0, "git_head", ctx.git_head)
        df.insert(0, "partition", ctx.partition)
        df.insert(0, "plan_sha256", ctx.plan_sha)
    models.to_csv(ctx.out / "metrics_by_model.csv", index=False, float_format="%.10g")
    pairs.to_csv(ctx.out / "paired_differences.csv", index=False, float_format="%.10g")
    if a.check_frozen:
        summary["frozen_validation_check"] = check_frozen(models)
        from sklearn.metrics import roc_auc_score
        dmax, nn = 0.0, 0
        for e in entries:
            if e.name.startswith("img3:") and TASK_KIND[e.task] == "clf":
                row = models[(models["round"] == 3) & (models.cohort == "own_image") & (models.model == e.name) & (models["sample"] == e.sample)
                             & (models.task == e.task) & (models.metric == "roc_auc")]
                dmax = max(dmax, abs(float(row.iloc[0].value) - roc_auc_score(e.y, e.seed_groups[0][0])))
                nn += 1
        summary["frozen_validation_check"]["round3_image_roc_auc_vs_sklearn"] = {"n": nn, "max_abs_diff": dmax}
    val_ref = pd.read_csv(a.validation_results) if a.validation_results else None
    seeds_txt = "follow-up seeds" if plan_seeds is None else "seeds " + ", ".join(f"{k} {plan_seeds[k]}" for k in schemes)
    tmeta = {"partition": ctx.partition, "plan": TS.PLAN_REL, "plan_sha256": ctx.plan_sha, "git_head": ctx.git_head,
             "bootstrap": f"{n_boot} replicates, {seeds_txt}, {bs['interval']}, schemes {schemes}"}
    write_tables(models, pairs, ctx.out / "tables.md", tmeta, val_ref)
    summary["n_model_rows"], summary["n_pair_rows"], summary["seconds"] = int(len(models)), int(len(pairs)), round(time.time() - t0, 1)
    ctx.write_json("bootstrap_summary.json", summary)
    for nm in ("metrics_by_model.csv", "paired_differences.csv", "tables.md"):          # metadata sidecar for the csv / md outputs
        pass
    (ctx.out / "outputs_meta.json").write_text(json.dumps(ctx.meta({"files": {n: TS.sha256_file(ctx.out / n) for n in ("metrics_by_model.csv", "paired_differences.csv", "tables.md")}}),
                                                          indent=1, default=str) + "\n")
    print(f"wrote {ctx.out}: {len(models)} model rows, {len(pairs)} pair rows, {summary['seconds']}s")


def FU_seeds(S: str, task: str, schemes: Sequence[str]) -> Dict[str, int]:
    return {sc: ST_BASE + 1000 * ST.SAMPLES.index(S) + 10 * ST.TASKS.index(task) + 100000 * B.SCHEMES.index(sc) for sc in B.SCHEMES}


ST_BASE = 20261129            # the follow-up's SEED_BASE (04_bootstrap_paired.py); used only by --seed-override followup (validation)

if __name__ == "__main__":
    main()
