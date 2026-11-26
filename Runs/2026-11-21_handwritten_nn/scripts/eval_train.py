"""Evaluate a hand-written network on the TRAINING rows only.

    python scripts/eval_train.py --task presence --weights weights/presence_v0.json [--out PATH]

Only the train partition is loaded (common.load_train).  Prints compact text tables
and optionally writes the same content as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


# ------------------------------------------------------------------- utilities


def g(x, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{x:.{nd}g}"


def text_table(headers, rows) -> str:
    cells = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h)
              for i, h in enumerate(headers)]
    line = lambda r: "  ".join(c.rjust(w) for c, w in zip(r, widths))
    return "\n".join([line(headers), "  ".join("-" * w for w in widths), *map(line, cells)])


def quantile_bins(values: np.ndarray, k: int):
    """Equal-count bins by quantile edges; ties collapse bins.  Returns (bin_ids, n_bins)."""
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, k + 1)))
    if len(edges) < 2:
        return np.zeros(len(values), dtype=int), 1
    ids = np.searchsorted(edges[1:-1], values, side="left")  # bins are (lo, hi]
    return ids, len(edges) - 1


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if math.isnan(v) else v
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _mean_or_nan(a: np.ndarray) -> float:
    return float(a.mean()) if len(a) else float("nan")


# -------------------------------------------------------------------- presence


def evaluate_presence(y, p, z, h, weights, features):
    n = len(y)
    base = float(y.mean())
    const = np.full(n, base)
    res = {
        "n": n,
        "base_rate": base,
        "mean_pred": float(p.mean()),
        "model": {
            "log_loss": common.log_loss(y, p),
            "ap": common.average_precision(y, p),
            "acc@0.5": common.accuracy(y, p),
        },
        "constant_base_rate": {
            "log_loss": common.log_loss(y, const),
            "ap": common.average_precision(y, const),
            "acc@0.5": common.accuracy(y, const),
        },
    }
    ids, nb = quantile_bins(p, 10)
    res["calibration"] = [
        {"bin": b + 1, "n": int((ids == b).sum()), "p_min": float(p[ids == b].min()),
         "p_max": float(p[ids == b].max()), "mean_p": float(p[ids == b].mean()),
         "obs_rate": float(y[ids == b].mean())}
        for b in range(nb) if (ids == b).any()
    ]
    res["features"] = {}
    for j, name in enumerate(features):
        ids, nb = quantile_bins(z[:, j], 5)
        rows = []
        for b in range(nb):
            m = ids == b
            if m.any():
                rows.append({"quintile": b + 1, "z_lo": float(z[m, j].min()),
                             "z_hi": float(z[m, j].max()), "n": int(m.sum()),
                             "obs_rate": float(y[m].mean()), "mean_p": float(p[m].mean())})
        res["features"][name] = rows
    res["units"] = []
    for u, name in enumerate(weights["unit_names"]):
        hu = h[:, u]
        res["units"].append({
            "unit": u, "name": name, "w2": float(weights["w2"][u]),
            "frac_active": float((hu > 0).mean()), "mean_h": float(hu.mean()),
            "mean_h_y1": _mean_or_nan(hu[y == 1]), "mean_h_y0": _mean_or_nan(hu[y == 0]),
            "p99_h": float(np.percentile(hu, 99)),
            "contribution_w2_mean_h": float(weights["w2"][u] * hu.mean()),
        })
    return res


def render_presence(res) -> str:
    out = [f"n={res['n']}  base rate={g(res['base_rate'])}  mean predicted p={g(res['mean_pred'])}", ""]
    out.append(text_table(
        ["predictor", "log loss", "AP", "acc@0.5"],
        [["model", g(res["model"]["log_loss"]), g(res["model"]["ap"]), g(res["model"]["acc@0.5"])],
         ["constant base rate", g(res["constant_base_rate"]["log_loss"]),
          g(res["constant_base_rate"]["ap"]), g(res["constant_base_rate"]["acc@0.5"])]]))
    out += ["", "Calibration by decile of predicted p",
            text_table(["decile", "count", "p range", "mean p", "obs rate"],
                       [[r["bin"], r["n"], f"{g(r['p_min'], 3)}..{g(r['p_max'], 3)}",
                         g(r["mean_p"]), g(r["obs_rate"])] for r in res["calibration"]])]
    out += ["", "Per-feature quintiles of z (observed rate vs mean predicted p)"]
    for name, rows in res["features"].items():
        out += ["", f"[{name}]",
                text_table(["q", "z range", "count", "obs rate", "mean p"],
                           [[r["quintile"], f"{g(r['z_lo'], 3)}..{g(r['z_hi'], 3)}", r["n"],
                             g(r["obs_rate"]), g(r["mean_p"])] for r in rows])]
    out += ["", "Hidden units",
            text_table(["unit", "name", "w2", "frac active", "mean h", "mean h|y=1",
                        "mean h|y=0", "p99 h", "w2*mean(h)"],
                       [[u["unit"], u["name"], g(u["w2"]), g(u["frac_active"]), g(u["mean_h"]),
                         g(u["mean_h_y1"]), g(u["mean_h_y0"]), g(u["p99_h"]),
                         g(u["contribution_w2_mean_h"])] for u in res["units"]])]
    return "\n".join(out)


# ------------------------------------------------------------------ regression


def evaluate_regression(y, pred, z, h, weights, features):
    n = len(y)
    resid = y - pred
    mean_c, median_c = float(y.mean()), float(np.median(y))
    qs = (0, 5, 25, 50, 75, 95, 100)
    res = {
        "n": n,
        "target": {"mean": mean_c, "std": float(y.std(ddof=0)),
                   "quantiles": {f"p{q}": float(v) for q, v in zip(qs, np.percentile(y, qs))}},
        "pred": {"mean": float(pred.mean()), "std": float(pred.std(ddof=0))},
        "model": {"rmse": common.rmse(y, pred), "mae": common.mae(y, pred)},
        "constant_train_mean": {"value": mean_c,
                                "rmse": common.rmse(y, np.full(n, mean_c)),
                                "mae": common.mae(y, np.full(n, mean_c))},
        "constant_train_median": {"value": median_c,
                                  "rmse": common.rmse(y, np.full(n, median_c)),
                                  "mae": common.mae(y, np.full(n, median_c))},
    }
    ids, nb = quantile_bins(pred, 10)
    res["calibration"] = [
        {"bin": b + 1, "n": int((ids == b).sum()), "pred_min": float(pred[ids == b].min()),
         "pred_max": float(pred[ids == b].max()), "mean_pred": float(pred[ids == b].mean()),
         "mean_target": float(y[ids == b].mean())}
        for b in range(nb) if (ids == b).any()
    ]
    res["features"] = {}
    for j, name in enumerate(features):
        ids, nb = quantile_bins(z[:, j], 5)
        rows = []
        for b in range(nb):
            m = ids == b
            if m.any():
                rows.append({"quintile": b + 1, "z_lo": float(z[m, j].min()),
                             "z_hi": float(z[m, j].max()), "n": int(m.sum()),
                             "mean_target": float(y[m].mean()), "mean_pred": float(pred[m].mean()),
                             "mean_residual": float(resid[m].mean())})
        res["features"][name] = rows
    res["units"] = []
    for u, name in enumerate(weights["unit_names"]):
        hu = h[:, u]
        res["units"].append({
            "unit": u, "name": name, "w2": float(weights["w2"][u]),
            "frac_active": float((hu > 0).mean()), "mean_h": float(hu.mean()),
            "corr_h_target": safe_corr(hu, y), "corr_h_residual": safe_corr(hu, resid),
            "p99_h": float(np.percentile(hu, 99)),
        })
    return res


def render_regression(res) -> str:
    t = res["target"]
    out = [f"n={res['n']}",
           f"target (train): mean={g(t['mean'])} std={g(t['std'])}  quantiles "
           + " ".join(f"{k}={g(v)}" for k, v in t["quantiles"].items()),
           f"prediction:     mean={g(res['pred']['mean'])} std={g(res['pred']['std'])}", ""]
    out.append(text_table(
        ["predictor", "RMSE", "MAE"],
        [["model", g(res["model"]["rmse"]), g(res["model"]["mae"])],
         [f"const train mean ({g(res['constant_train_mean']['value'])})",
          g(res["constant_train_mean"]["rmse"]), g(res["constant_train_mean"]["mae"])],
         [f"const train median ({g(res['constant_train_median']['value'])})",
          g(res["constant_train_median"]["rmse"]), g(res["constant_train_median"]["mae"])]]))
    out += ["", "Calibration by decile of prediction",
            text_table(["decile", "count", "pred range", "mean pred", "mean target"],
                       [[r["bin"], r["n"], f"{g(r['pred_min'], 4)}..{g(r['pred_max'], 4)}",
                         g(r["mean_pred"]), g(r["mean_target"])] for r in res["calibration"]])]
    out += ["", "Per-feature quintiles of z"]
    for name, rows in res["features"].items():
        out += ["", f"[{name}]",
                text_table(["q", "z range", "count", "mean target", "mean pred", "mean resid"],
                           [[r["quintile"], f"{g(r['z_lo'], 3)}..{g(r['z_hi'], 3)}", r["n"],
                             g(r["mean_target"]), g(r["mean_pred"]), g(r["mean_residual"])]
                            for r in rows])]
    out += ["", "Hidden units",
            text_table(["unit", "name", "w2", "frac active", "mean h", "corr(h,target)",
                        "corr(h,resid)", "p99 h"],
                       [[u["unit"], u["name"], g(u["w2"]), g(u["frac_active"]), g(u["mean_h"]),
                         g(u["corr_h_target"]), g(u["corr_h_residual"]), g(u["p99_h"])]
                        for u in res["units"]])]
    return "\n".join(out)


# ------------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--task", required=True, choices=common.TASKS)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    weights = common.load_weights(common.resolve_weights(args.weights), task=args.task)
    X, y_s, ids, stats = common.load_train(args.task)
    z = common.preprocess(X, stats)
    y = y_s.to_numpy(dtype=np.float64)
    h, s, pred = common.forward(z, weights)
    features = list(X.columns)

    if args.task == "presence":
        res = evaluate_presence(y, pred, z, h, weights, features)
        body = render_presence(res)
    else:
        res = evaluate_regression(y, pred, z, h, weights, features)
        body = render_regression(res)

    header = (f"TRAIN evaluation  task={args.task}  version={weights['version']}  "
              f"weights={weights['path']}\nsha256={weights['sha256']}  "
              f"params={weights['n_params']}  output={weights['output']}\n"
              + "=" * 78)
    print(header)
    print(body)

    if args.out:
        payload = {"task": args.task, "split": "train",
                   "weights": {"path": weights["path"], "version": weights["version"],
                               "sha256": weights["sha256"]},
                   "results": res}
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(sanitize(payload), indent=2) + "\n")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
