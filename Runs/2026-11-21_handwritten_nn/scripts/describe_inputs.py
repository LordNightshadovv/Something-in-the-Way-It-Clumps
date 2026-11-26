"""Describe the TRAINING INPUTS only (no targets) for both tasks.

Writes outputs/input_distributions_{task}.md and .json and prints the markdown.
The target is never read here (``load_train_inputs`` drops it immediately).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import skew

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

RAW_PCTS = (0, 1, 5, 25, 50, 75, 95, 99, 100)  # 0 = min, 100 = max
RAW_LABELS = ("min", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "max")
Z_PCTS = (1, 5, 25, 50, 75, 95, 99)
Z_LABELS = tuple(f"p{p}" for p in Z_PCTS)
Z_POINTS = (-1, 0, 1, 2)


def g(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if not np.isfinite(x):
        return str(x)
    return f"{x:.4g}"


def corr_str(v: float) -> str:
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else s


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def describe_task(task: str) -> dict:
    X, ids, stats = common.load_train_inputs(task)
    zf = common.preprocess_frame(X, stats)
    n = len(X)
    features = {}
    for c in X.columns:
        obs = X[c].dropna().to_numpy(dtype=np.float64)
        pcts = np.percentile(obs, RAW_PCTS)
        center, scale, median = (float(stats[k][c]) for k in ("center", "scale", "median"))
        z = zf[c].to_numpy()
        zp = np.percentile(z, Z_PCTS)
        entry = {
            "n_missing": int(X[c].isna().sum()),
            "n_nonmissing": int(len(obs)),
            "raw_percentiles": {l: float(v) for l, v in zip(RAW_LABELS, pcts)},
            "mean": float(obs.mean()),
            "std_ddof0": float(obs.std(ddof=0)),
            "skewness": float(skew(obs)),
            "fill_median": median,
            "center": center,
            "scale": scale,
            "raw_at_z": {f"{k:+d}": center + k * scale for k in Z_POINTS},
            "z_percentiles": {l: float(v) for l, v in zip(Z_LABELS, zp)},
            "frac_z_gt_1": float(np.mean(z > 1)),
            "frac_z_gt_3": float(np.mean(z > 3)),
        }
        if obs.min() > 0:
            lg = np.log10(obs)
            entry["log10_percentiles"] = {
                l: float(v) for l, v in zip(RAW_LABELS, np.percentile(lg, RAW_PCTS))
            }
            entry["log10_skewness"] = float(skew(lg))
            entry["log10_std_ddof0"] = float(lg.std(ddof=0))
        else:
            entry["log10_percentiles"] = None
            entry["n_nonpositive"] = int((obs <= 0).sum())
        features[c] = entry
    corr = zf.corr().round(2)
    return {
        "task": task,
        "cell": common.CELL,
        "buffer_arcmin": common.BUFFER,
        "partition": "train",
        "n_rows": int(n),
        "feature_order": list(X.columns),
        "features": features,
        "z_correlation": {r: {c: float(corr.loc[r, c]) for c in corr.columns} for r in corr.index},
    }


def render_markdown(d: dict) -> str:
    task, n, order, F = d["task"], d["n_rows"], d["feature_order"], d["features"]
    out = [
        f"# Training input distributions: {task} (Cell {d['cell']}, buffer {d['buffer_arcmin']}, base features)",
        "",
        f"Rows: {n}. Inputs only; no targets. Raw statistics use non-missing values. "
        "z = (x.fillna(median) - center) / scale from TRAINING X; z-percentiles and the "
        "z > 1 / z > 3 fractions are over all rows (missing values enter the net at the "
        "fill median).",
        "",
        "## Moments and fill values",
        "",
        md_table(
            ["feature", "missing", "mean", "std", "skew", "fill median", "center", "scale"],
            [
                [c, F[c]["n_missing"], g(F[c]["mean"]), g(F[c]["std_ddof0"]), g(F[c]["skewness"]),
                 g(F[c]["fill_median"]), g(F[c]["center"]), g(F[c]["scale"])]
                for c in order
            ],
        ),
        "",
        "## Raw percentiles",
        "",
        md_table(
            ["feature", *RAW_LABELS],
            [[c, *[g(F[c]["raw_percentiles"][l]) for l in RAW_LABELS]] for c in order],
        ),
        "",
        "## Raw value at z = -1, 0, +1, +2 (center + z * scale)",
        "",
        md_table(
            ["feature", *[f"z={k:+d}" for k in Z_POINTS]],
            [[c, *[g(F[c]["raw_at_z"][f"{k:+d}"]) for k in Z_POINTS]] for c in order],
        ),
        "",
        "## Standardized z percentiles and tail fractions",
        "",
        md_table(
            ["feature", *Z_LABELS, "frac z>1", "frac z>3"],
            [
                [c, *[g(F[c]["z_percentiles"][l]) for l in Z_LABELS],
                 g(F[c]["frac_z_gt_1"]), g(F[c]["frac_z_gt_3"])]
                for c in order
            ],
        ),
        "",
        "## log10(raw) percentiles (strictly positive features only)",
        "",
    ]
    rows, skipped = [], []
    for c in order:
        if F[c]["log10_percentiles"] is None:
            skipped.append(f"{c} ({F[c]['n_nonpositive']} non-positive values)")
            continue
        rows.append(
            [c, *[g(F[c]["log10_percentiles"][l]) for l in RAW_LABELS],
             g(F[c]["log10_skewness"])]
        )
    out.append(md_table(["feature", *RAW_LABELS, "skew(log10)"], rows))
    out += ["", "Skipped (not strictly positive): " + (", ".join(skipped) if skipped else "none"), ""]
    out += [
        "## Pearson correlation of standardized z features (2 dp)",
        "",
        md_table(
            ["feature", *[str(i + 1) for i in range(len(order))]],
            [
                [f"{i + 1} {r}", *[corr_str(d["z_correlation"][r][c]) for c in order]]
                for i, r in enumerate(order)
            ],
        ),
        "",
    ]
    return "\n".join(out)


def main() -> None:
    common.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    chunks = []
    for task in common.TASKS:
        d = describe_task(task)
        md = render_markdown(d)
        (common.OUTPUTS_DIR / f"input_distributions_{task}.md").write_text(md)
        (common.OUTPUTS_DIR / f"input_distributions_{task}.json").write_text(
            json.dumps(d, indent=2) + "\n"
        )
        chunks.append(md)
    print("\n\n".join(chunks))


if __name__ == "__main__":
    main()
