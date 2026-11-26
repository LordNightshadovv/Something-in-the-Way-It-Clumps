"""Paired bootstrap of the test-set metric differences, TabPFN v2 minus each benchmark model.

Analysis of existing per-row predictions only: nothing is refitted or re-predicted.

Inputs (read-only)
  outputs/predictions_{classification,presence,regression}_test.csv   TabPFN seeds 42/17/103 + constant
  Runs/2026-11-21_cell_D_neural/{task}_test.csv                      linear, neural_{42,17,103}, random_forest, lightgbm
  Runs/2026-11-21_handwritten_nn/outputs/predictions_{presence,regression}_test.csv   final_pred
  Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/{task}_{random_forest,lightgbm}_test.csv   (consistency check only)
  Runs/2026-11-21_week9_maruccia/scripts/data.py::load_split(..., "test", "D", 0, allow_test=True)   component IDs
  outputs/comparison_wide.csv                                        reference values for the reproduction check

Method
  * Rows are aligned strictly on clump_id; identical ID sets and identical y values are asserted.
  * Full-sample point estimates are re-derived (sklearn path via common.metrics_for, and the weighted fast
    path used for the bootstrap) and must match comparison_wide.csv test rows to 1e-9, or the script stops.
  * B = 10,000 replicates, numpy default_rng(20261126) (a fresh generator per task and level). Every model
    is scored on the same resample in a replicate (paired).
      cluster (primary): components (shared_entity_component_id) are drawn with replacement; a row's weight
                         is the number of times its component was drawn.
      clump   (secondary): rows are drawn with replacement.
  * Resamples are applied as integer weights. The weighted metrics are checked against explicit
    index-resampling with sklearn (first 20 replicates of every task and level; max abs difference stored in
    outputs/bootstrap/checks.json; the script stops above 1e-10).
  * Multi-seed models (TabPFN, neural): the replicate value is the mean over the three seeds of the
    per-seed metric (as in the headline numbers).
  * Difference = TabPFN minus comparator, always. For log loss / RMSE / MAE (lower is better) a negative
    difference favours TabPFN; for AP / ROC AUC / accuracy (higher is better) a positive one does.
  * Percentile 95% intervals (2.5th and 97.5th percentile). Replicates where a metric is undefined
    (single class: ROC AUC, AP) are skipped for that metric and counted.

    /Users/vold/opt/anaconda3/bin/python Runs/2026-11-26_tabpfn_v2/scripts/bootstrap_test.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ROOT = common.DEFAULT_ROOT
OUT = common.RUN_DIR / "outputs"
BOOT = OUT / "bootstrap"
NEURAL = ROOT / "Runs/2026-11-21_cell_D_neural"
MARUCCIA = ROOT / "Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1"
HAND = ROOT / "Runs/2026-11-21_handwritten_nn/outputs"

B = 10_000
SEED = 20261126
BATCH = 500
N_EQUIV = 20  # replicates per (task, level) re-scored with explicit index resampling
SEEDS = [str(s) for s in common.SEEDS]
LEVELS = ("cluster", "clump")
COMPARATORS = ["constant", "linear", "random_forest", "lightgbm", "neural", "handwritten_final"]
BINARY_METRICS = ["log_loss", "average_precision", "roc_auc", "accuracy"]
REGRESSION_METRICS = ["rmse", "mae"]
LOWER_BETTER = {"log_loss", "rmse", "mae"}
REPRO_TOL = 1e-9
EQUIV_TOL = 1e-10


def metrics_of(task: str) -> list:
    return REGRESSION_METRICS if task == "regression" else BINARY_METRICS


def read_ids(path, **kw):
    return pd.read_csv(path, dtype={"clump_id": "string"}, **kw)


# --------------------------------------------------------------------------- weighted metric engine

class Scorer:
    """Metrics of one prediction vector under integer row weights (bootstrap multiplicities).

    Weighted ROC AUC / AP with tie groups are equivalent to scoring the duplicated rows; the equivalence is
    asserted against sklearn on explicit resamples in `run_level`.
    """

    def __init__(self, task: str, y, pred):
        self.task = task
        self.y = np.asarray(y, dtype=np.float64)
        pred = np.asarray(pred, dtype=np.float64)
        self.pred = pred
        if task == "regression":
            err = np.clip(pred, *common.CLIP) - self.y
            self.rows = {"rmse": err ** 2, "mae": np.abs(err)}
            return
        eps = np.finfo(np.float64).eps  # sklearn 1.3 log_loss(eps="auto") for float64
        pc = np.clip(pred, eps, 1.0 - eps)
        self.rows = {
            "log_loss": -(self.y * np.log(pc) + (1.0 - self.y) * np.log1p(-pc)),
            "accuracy": ((pred > 0.5).astype(np.float64) == self.y).astype(np.float64),
        }
        self.order = np.argsort(-pred, kind="stable")
        s = pred[self.order]
        self.ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]  # last index of every tie group
        self.ys = self.y[self.order]

    def batch(self, W: np.ndarray) -> dict:
        """W: (b, n) non-negative integer weights as float64. Returns metric -> (b,) array."""
        total = W.sum(axis=1)
        out = {}
        for key, row in self.rows.items():
            mean = (W @ row) / total
            out[key] = np.sqrt(mean) if key == "rmse" else mean
        if self.task != "regression":
            out.update(self._rank_metrics(W))
        return out

    def _rank_metrics(self, W: np.ndarray) -> dict:
        Ws = W[:, self.order]
        tp = np.cumsum(Ws * self.ys, axis=1)[:, self.ends]
        fp = np.cumsum(Ws * (1.0 - self.ys), axis=1)[:, self.ends]
        P, N = tp[:, -1], fp[:, -1]
        ok = (P > 0) & (N > 0)  # both classes present, else ROC AUC and AP are undefined
        Ps, Ns = np.where(ok, P, 1.0), np.where(ok, N, 1.0)
        tpr = np.concatenate([np.zeros((len(W), 1)), tp / Ps[:, None]], axis=1)
        fpr = np.concatenate([np.zeros((len(W), 1)), fp / Ns[:, None]], axis=1)
        auc = np.sum(np.diff(fpr, axis=1) * (tpr[:, 1:] + tpr[:, :-1]) / 2.0, axis=1)
        denom = tp + fp
        prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
        ap = np.sum(np.diff(tpr, axis=1) * prec, axis=1)  # sklearn: sum (R_k - R_{k-1}) P_k
        return {"roc_auc": np.where(ok, auc, np.nan), "average_precision": np.where(ok, ap, np.nan)}


def sklearn_point(task: str, y, preds: list) -> dict:
    """Seed-mean of the per-seed sklearn metrics (the way the headline numbers were formed)."""
    per_seed = [common.metrics_for(task, y, p) for p in preds]
    return {m: float(np.mean([r[m] for r in per_seed])) for m in metrics_of(task)}


def fast_point(task: str, scorers: list) -> dict:
    ones = np.ones((1, len(scorers[0].y)))
    per_seed = [s.batch(ones) for s in scorers]
    return {m: float(np.mean([r[m][0] for r in per_seed])) for m in metrics_of(task)}


# --------------------------------------------------------------------------- data

def align(base: pd.DataFrame, other: pd.DataFrame, label: str, y_col: str) -> pd.DataFrame:
    """Align `other` to `base` on clump_id (base order), asserting identical ID sets and identical y."""
    if not base.clump_id.is_unique or not other.clump_id.is_unique:
        raise AssertionError(f"{label}: duplicate clump_id")
    if set(base.clump_id) != set(other.clump_id):
        raise AssertionError(f"{label}: clump_id sets differ "
                             f"({len(set(base.clump_id) ^ set(other.clump_id))} ids in the symmetric difference)")
    merged = base[["clump_id", "y"]].merge(other, on="clump_id", how="left", validate="1:1")
    if len(merged) != len(base) or merged.drop(columns=["clump_id"]).isna().any().any():
        raise AssertionError(f"{label}: merge produced gaps")
    if not np.array_equal(merged["y"].to_numpy(dtype=float), merged[y_col].to_numpy(dtype=float)):
        raise AssertionError(f"{label}: y values differ from the TabPFN file")
    return merged


def load_task(task: str, loader) -> dict:
    base = read_ids(OUT / f"predictions_{task}_test.csv")
    y = base["y"].to_numpy(dtype=float)
    info = {"consistency": {}}

    # ---- component IDs from the project loader (ID set and y must match the TabPFN rows exactly)
    _X, y_l, ids_l, groups, meta = loader.load_split(
        ROOT, "test", common.CELL, common.BUFFER, allow_test=True,
        feature_set=common.FEATURE_SET, complete_physical=common.COMPLETE_PHYSICAL, task=task)
    frame = pd.DataFrame({"clump_id": ids_l.astype(str).to_numpy(), "y_loader": y_l.to_numpy(dtype=float),
                          "component": groups.astype(str).to_numpy()})
    if (frame.component == "<NA>").any() or (frame.component == "").any():
        raise AssertionError(f"{task}: missing component IDs")
    m = align(base, frame, f"{task} loader", "y_loader")
    codes, uniques = pd.factorize(m["component"])
    sizes = np.bincount(codes)
    info["n_rows"], info["n_components"] = int(len(y)), int(len(uniques))
    info["meta_components"] = int(meta["components"]) if "components" in meta else None
    info["component_size_counts"] = {int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))}
    info["largest_component_rows"] = int(sizes.max())

    # ---- predictions
    models: dict = {}
    pcol = "pred" if task == "regression" else "prob"
    models["tabpfn_v2"] = [base[f"{pcol}_seed{s}"].to_numpy(dtype=float) for s in SEEDS]
    if task == "regression":
        for s in SEEDS:  # pred_seed is the clipped raw prediction
            raw = base[f"raw_seed{s}"].to_numpy(dtype=float)
            assert np.array_equal(np.clip(raw, *common.CLIP), base[f"pred_seed{s}"].to_numpy(dtype=float))
    models["constant"] = [base["constant"].to_numpy(dtype=float)]
    neural = align(base, read_ids(NEURAL / f"{task}_test.csv"), f"{task} neural-run file", "observed")
    for col in ("linear", "random_forest", "lightgbm"):
        models[col] = [neural[col].to_numpy(dtype=float)]
    models["neural"] = [neural[f"neural_{s}"].to_numpy(dtype=float) for s in SEEDS]
    if task != "classification":
        hand = align(base, read_ids(HAND / f"predictions_{task}_test.csv").rename(columns={"y": "y_h"}),
                     f"{task} handwritten", "y_h")
        models["handwritten_final"] = [hand["final_pred"].to_numpy(dtype=float)]
    # second source for the two Week 9 estimators (informational)
    for est in ("random_forest", "lightgbm"):
        other = align(base, read_ids(MARUCCIA / f"{task}_{est}_test.csv"), f"{task} {est} Week 9 file", "observed")
        col = "raw_prediction" if task == "regression" else "probability_class_1"
        info["consistency"][f"{est}_week9_vs_neural_run_max_abs_diff"] = float(
            np.abs(other[col].to_numpy(dtype=float) - models[est][0]).max())
    info["ids_aligned_to_tabpfn_file"] = True
    return {"task": task, "ids": base.clump_id.to_numpy(dtype=str), "y": y, "models": models,
            "codes": codes, "K": len(uniques), "info": info}


# --------------------------------------------------------------------------- bootstrap

def draw_weights(rng, level: str, n: int, codes: np.ndarray, K: int, size: int) -> np.ndarray:
    """(size, n) float64 row multiplicities for `size` replicates."""
    units = n if level == "clump" else K
    draws = rng.integers(0, units, size=(size, units))
    flat = (draws + (np.arange(size) * units)[:, None]).ravel()
    counts = np.bincount(flat, minlength=size * units).reshape(size, units)
    return (counts if level == "clump" else counts[:, codes]).astype(np.float64)


def run_level(data: dict, scorers: dict, level: str):
    task, y, n, codes, K = data["task"], data["y"], len(data["y"]), data["codes"], data["K"]
    metrics = metrics_of(task)
    rng = np.random.default_rng(SEED)
    boot = {(m, k): np.empty(B) for m in scorers for k in metrics}
    equiv, done = 0.0, 0
    while done < B:
        size = min(BATCH, B - done)
        W = draw_weights(rng, level, n, codes, K, size)
        for model, seed_scorers in scorers.items():
            acc = {k: np.zeros(size) for k in metrics}
            for sc in seed_scorers:
                res = sc.batch(W)
                for k in metrics:
                    acc[k] += res[k]
                if done == 0:  # explicit index-resampling check with sklearn
                    for b in range(N_EQUIV):
                        idx = np.repeat(np.arange(n), W[b].astype(int))
                        ref = common.metrics_for(task, y[idx], sc.pred[idx])
                        for k in metrics:
                            equiv = max(equiv, abs(ref[k] - res[k][b]))
            for k in metrics:
                boot[(model, k)][done:done + size] = acc[k] / len(seed_scorers)
        done += size
    return boot, equiv


def interval(x):
    return np.percentile(x, [2.5, 97.5])


def main() -> None:
    t0 = time.time()
    BOOT.mkdir(parents=True, exist_ok=True)
    loader = common.load_loader(ROOT)
    wide = pd.read_csv(OUT / "comparison_wide.csv")
    wide = wide[wide.split == "test"].set_index(["task", "model"])

    data = {task: load_task(task, loader) for task in common.TASKS}
    info = {task: d["info"] for task, d in data.items()}
    same = bool(np.array_equal(data["classification"]["ids"], data["regression"]["ids"])
                and np.array_equal(data["classification"]["codes"], data["regression"]["codes"]))
    print("classification and regression rows and components identical:", same)

    # ---- reproduction of the stored full-sample test numbers (stop if not reproduced)
    scorers = {t: {m: [Scorer(t, d["y"], p) for p in preds] for m, preds in d["models"].items()}
               for t, d in data.items()}
    repro = []
    for task, d in data.items():
        for model, preds in d["models"].items():
            sk = sklearn_point(task, d["y"], preds)
            fast = fast_point(task, scorers[task][model])
            for metric in metrics_of(task):
                ref = float(wide.loc[(task, model), metric])
                repro.append({"task": task, "model": model, "metric": metric, "comparison_wide": ref,
                              "sklearn_seed_mean": sk[metric], "weighted_fast_path": fast[metric],
                              "abs_diff_sklearn": abs(sk[metric] - ref), "abs_diff_fast": abs(fast[metric] - ref)})
    repro = pd.DataFrame(repro)
    repro.to_csv(BOOT / "repro_check.csv", index=False, float_format="%.17g")
    worst = float(max(repro.abs_diff_sklearn.max(), repro.abs_diff_fast.max()))
    print(f"reproduction check vs comparison_wide.csv test rows: {len(repro)} values, max abs diff {worst:.3e}")
    if not worst <= REPRO_TOL:
        print(repro.sort_values("abs_diff_fast", ascending=False).head(10).to_string())
        raise SystemExit(f"STOP: point estimates do not reproduce comparison_wide.csv (max {worst:.3e} > {REPRO_TOL})")

    # ---- bootstrap
    diff_rows, ci_rows, undefined, equivalence = [], [], {}, {}
    for task, d in data.items():
        metrics = metrics_of(task)
        comparators = [c for c in COMPARATORS if c in scorers[task]]
        point = {}
        for model in scorers[task]:
            fp = fast_point(task, scorers[task][model])
            point.update({(model, k): fp[k] for k in metrics})
        for level in LEVELS:
            boot, equiv = run_level(d, scorers[task], level)
            equivalence[f"{task}/{level}"] = float(equiv)
            if equiv > EQUIV_TOL:
                raise SystemExit(f"STOP: weighted fast path differs from sklearn resampling by {equiv:.3e}")
            for metric in metrics:
                undefined[f"{task}/{level}/{metric}"] = int((~np.isfinite(boot[("tabpfn_v2", metric)])).sum())
                lower = metric in LOWER_BETTER
                ranked = sorted(comparators, key=lambda c: point[(c, metric)] if lower else -point[(c, metric)])
                tb = boot[("tabpfn_v2", metric)]
                tlo, thi = interval(tb[np.isfinite(tb)])
                for model in ["tabpfn_v2"] + comparators:
                    arr = boot[(model, metric)]
                    ok = np.isfinite(arr)
                    lo, hi = interval(arr[ok])
                    ci_rows.append({"task": task, "level": level, "metric": metric, "model": model,
                                    "point": point[(model, metric)], "ci_lo": lo, "ci_hi": hi,
                                    "boot_sd": float(arr[ok].std(ddof=1)), "n_valid": int(ok.sum()), "n_boot": B})
                for rank, comp in enumerate(ranked, start=1):
                    diff = tb - boot[(comp, metric)]
                    ok = np.isfinite(diff)
                    dv = diff[ok]
                    lo, hi = interval(dv)
                    better = (dv < 0) if lower else (dv > 0)
                    worse = (dv > 0) if lower else (dv < 0)
                    clo, chi = interval(boot[(comp, metric)][ok])
                    diff_rows.append({
                        "task": task, "level": level, "metric": metric,
                        "direction": "lower_is_better" if lower else "higher_is_better",
                        "comparator": comp, "comparator_rank": rank, "is_primary": rank == 1,
                        "tabpfn_point": point[("tabpfn_v2", metric)], "comparator_point": point[(comp, metric)],
                        "diff_point": point[("tabpfn_v2", metric)] - point[(comp, metric)],
                        "ci_lo": lo, "ci_hi": hi, "boot_mean_diff": float(dv.mean()),
                        "boot_sd_diff": float(dv.std(ddof=1)),
                        "frac_tabpfn_better": float(better.mean()), "frac_tie": float((dv == 0).mean()),
                        "frac_tabpfn_worse": float(worse.mean()),
                        "tabpfn_ci_lo": tlo, "tabpfn_ci_hi": thi, "comparator_ci_lo": clo, "comparator_ci_hi": chi,
                        "n_boot": B, "n_valid": int(ok.sum()), "n_undefined": int((~ok).sum()),
                        "n_rows": info[task]["n_rows"], "n_components": info[task]["n_components"],
                    })
            print(f"{task:15s} {level:8s} done  (explicit-resample check max abs diff {equiv:.2e})  "
                  f"{time.time() - t0:.0f}s elapsed", flush=True)

    diffs, cis = pd.DataFrame(diff_rows), pd.DataFrame(ci_rows)
    diffs.to_csv(BOOT / "differences.csv", index=False, float_format="%.12g")
    cis.to_csv(BOOT / "metric_ci.csv", index=False, float_format="%.12g")
    checks = {
        "B": B, "seed": SEED, "batch": BATCH, "rng": "numpy.random.default_rng(20261126), fresh per task and level",
        "classification_and_regression_same_rows_and_components": same,
        "reproduction_check": {"n_values": int(len(repro)), "max_abs_diff": worst, "tolerance": REPRO_TOL},
        "weighted_vs_sklearn_explicit_resample_max_abs_diff": equivalence,
        "undefined_replicates_by_task_level_metric": undefined,
        "tasks": info,
    }
    (BOOT / "checks.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    write_summary(diffs, cis, checks)
    print(f"wrote {BOOT}  ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- summary

NAMES = {"tabpfn_v2": "TabPFN v2", "constant": "constant", "linear": "linear", "random_forest": "random forest",
         "lightgbm": "LightGBM", "neural": "gradient NN (3 seeds)", "handwritten_final": "hand-written (final)"}
MNAMES = {"log_loss": "log loss", "average_precision": "AP", "roc_auc": "ROC AUC", "accuracy": "acc@0.5",
          "rmse": "RMSE", "mae": "MAE"}
HEAD = ("| metric | comparator | TabPFN | comp. value | diff (TabPFN - comp.) | 95% CI cluster | 95% CI clump | "
        "P(TabPFN better) cluster | P(TabPFN better) clump |\n|---|---|---|---|---|---|---|---|---|")


def f4(x):
    return f"{x:+.4f}"


def fmt_row(a, b):
    """Cells for one cluster-level row `a` and its clump-level partner `b`."""
    return (f"{a.tabpfn_point:.4f} | {a.comparator_point:.4f} | {f4(a.diff_point)} | "
            f"[{f4(a.ci_lo)}, {f4(a.ci_hi)}] | [{f4(b.ci_lo)}, {f4(b.ci_hi)}] | "
            f"{a.frac_tabpfn_better:.3f} | {b.frac_tabpfn_better:.3f}")


def write_summary(diffs: pd.DataFrame, cis: pd.DataFrame, checks: dict) -> None:
    L = []
    w = L.append
    comp = checks["tasks"]
    w("# Paired bootstrap of TabPFN v2 vs the benchmark models (test set)\n")
    w("Code and analysis written 2026-11-26 by a Claude Code subagent (model per its system prompt; launched with "
      "model=sonnet, effort=xhigh; session ID unknown). This is analysis output, not a review. Generated by "
      "`scripts/bootstrap_test.py`; full results in `differences.csv`, `metric_ci.csv`, `checks.json`, "
      "`repro_check.csv`.\n")
    w("## Setup\n")
    w(f"- B = {B:,} resamples, seed {SEED} (numpy `default_rng`, a fresh generator per task and level). Every model "
      "is scored on the same resample in a replicate (paired). Percentile 95% intervals (2.5th and 97.5th percentiles).")
    w("- **Cluster bootstrap (primary):** test components (`shared_entity_component_id`) are drawn with replacement. "
      "**Clump bootstrap (secondary):** single rows are drawn with replacement. Only test rows are resampled.")
    w("- Multi-seed models (TabPFN, neural): each replicate uses the mean over the three seeds of the per-seed metric.")
    w("- **Sign convention:** diff = TabPFN minus comparator, always. Log loss, RMSE and MAE are lower-is-better, so a "
      "negative diff favours TabPFN; AP, ROC AUC and acc@0.5 are higher-is-better, so a positive diff favours TabPFN. "
      "`P(TabPFN better)` is the fraction of replicates in which TabPFN is strictly better (ties count as not better; "
      "tie fractions are in the CSV).")
    w("- **Primary comparator** = the best non-TabPFN model on the full test set for that task and metric, among "
      "constant, linear, random forest, LightGBM, gradient NN and (presence, regression only) hand-written final. "
      "It is chosen on the same test rows that are bootstrapped. The earlier hand-written v0 model is not included.")
    w("\n## Rows and components in the test sets\n")
    w("| task | test rows | components | components with 1 / 2 / 3+ rows | largest component (rows) |\n|---|---|---|---|---|")
    for t in ("classification", "regression", "presence"):
        c = comp[t]
        sz = {int(k): v for k, v in c["component_size_counts"].items()}
        big = sum(v for k, v in sz.items() if k >= 3)
        w(f"| {t} | {c['n_rows']} | {c['n_components']} | {sz.get(1, 0)} / {sz.get(2, 0)} / {big} | {c['largest_component_rows']} |")
    und = {k: v for k, v in checks["undefined_replicates_by_task_level_metric"].items() if v}
    w(f"\nReplicates with an undefined metric (single class in the resample), out of {B:,} per task and level: "
      f"{'none, for any task, level or metric' if not und else und}.\n")
    r = checks["reproduction_check"]
    w(f"Reproduction check: all {r['n_values']} full-sample test values used here (every model and metric) agree with "
      f"`outputs/comparison_wide.csv` to a max absolute difference of {r['max_abs_diff']:.2e} (tolerance {r['tolerance']:.0e}). "
      f"The weighted metric code also matches sklearn on explicit resamples (max abs difference "
      f"{max(checks['weighted_vs_sklearn_explicit_resample_max_abs_diff'].values()):.1e}).\n")

    for task in ("classification", "presence", "regression"):
        d = diffs[diffs.task == task]
        metrics = metrics_of(task)
        w(f"## {task.capitalize()} ({comp[task]['n_rows']} rows, {comp[task]['n_components']} components)\n")
        w("### Best and second-best comparator for each metric\n")
        w(HEAD)
        for m in metrics:
            for rank in (1, 2):
                a = d[(d.level == "cluster") & (d.metric == m) & (d.comparator_rank == rank)].iloc[0]
                b = d[(d.level == "clump") & (d.metric == m) & (d.comparator == a.comparator)].iloc[0]
                tag = NAMES[a.comparator] + (" (primary)" if rank == 1 else "")
                w(f"| {MNAMES[m]} | {tag} | {fmt_row(a, b)} |")
        lead = metrics[0]
        w(f"\n### All comparators, {MNAMES[lead]} (best to worst on test)\n")
        w(HEAD)
        for _, a in d[(d.level == "cluster") & (d.metric == lead)].sort_values("comparator_rank").iterrows():
            b = d[(d.level == "clump") & (d.metric == lead) & (d.comparator == a.comparator)].iloc[0]
            w(f"| {MNAMES[lead]} | {NAMES[a.comparator]} | {fmt_row(a, b)} |")
        w("\n### TabPFN v2's own metrics (95% interval)\n")
        w("| metric | point | 95% CI cluster | 95% CI clump |\n|---|---|---|---|")
        for m in metrics:
            a = cis[(cis.task == task) & (cis.level == "cluster") & (cis.metric == m) & (cis.model == "tabpfn_v2")].iloc[0]
            b = cis[(cis.task == task) & (cis.level == "clump") & (cis.metric == m) & (cis.model == "tabpfn_v2")].iloc[0]
            w(f"| {MNAMES[m]} | {a.point:.4f} | [{a.ci_lo:.4f}, {a.ci_hi:.4f}] | [{b.ci_lo:.4f}, {b.ci_hi:.4f}] |")
        w("")

    n_cmp = int(diffs[diffs.level == "cluster"].shape[0])
    key = ["task", "metric", "comparator"]
    cl = diffs[diffs.level == "cluster"].set_index(key)
    cp = diffs[diffs.level == "clump"].set_index(key)
    ratio = ((cl.ci_hi - cl.ci_lo) / (cp.ci_hi - cp.ci_lo))
    w("## Reading these intervals, and what they do not cover\n")
    w(f"- **Cluster against clump intervals.** Across all {n_cmp} difference intervals, the cluster interval width "
      f"divided by the clump interval width has min {ratio.min():.3f}, median {ratio.median():.3f}, max {ratio.max():.3f}.")
    w(f"- **Multiple comparisons.** {n_cmp} TabPFN-minus-comparator intervals are reported per level "
      "(task x metric x comparator), and the best comparator for each metric was picked on the same test set. "
      "The intervals are uncorrected 95% intervals with no multiplicity adjustment, and they are strongly dependent "
      "because metrics and models share the same rows. They describe the size and spread of each difference; they "
      "are not a family-wise statement and not a test of any hypothesis.")
    w("- **What is resampled.** Only the test rows (by component or by row). Not resampled: the training set and "
      "the validation-based choices of every model; TabPFN and neural seed-to-seed variation beyond the three-seed "
      "mean (the three seeds are treated as fixed, not redrawn); and the choice of spatial split (one frozen split, "
      "Cell D, buffer 0). The intervals cover test-sampling variability only.")
    w("- **Dependence.** Components group clumps that share YSO entities. They do not model spatial "
      "autocorrelation between neighbouring clumps, so the cluster intervals do not account for that.")
    w("- **Percentile intervals** from 10,000 replicates are approximate; accuracy at 0.5 is a discrete metric, so "
      "its replicate differences take discrete values.")
    (BOOT / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
