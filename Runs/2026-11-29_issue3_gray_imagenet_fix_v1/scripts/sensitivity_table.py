#!/usr/bin/env python3
"""Sensitivity of the class-task refits to the choice of the patch (Mac, light; reads fit json files only).

For every ResNet-18 binary-class / mean-class configuration, the best validation metric over the penalty grid (the aggregation's
selection rule: smallest metric, ties to the stronger penalty) of: the frozen round-3 fit, and each patched refit directory given
(``clip10`` primary, ``clip5``, ``floor0.1``).  Mean class: the clipped RMSE (primary mode) and the unclipped RMSE.
Writes ``sensitivity_class_tasks.csv`` and prints, per setting, the anomalous configuration and the distribution of the change
against the frozen fit over all configurations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ORIG = RUN.parent / "2026-11-28_image_probe_v2" / "outputs" / "fits"
ANOM = "B__b0__v1__gray_imagenet__resnet18__none__field_target"


def best(vals, lams):
    vals = np.asarray(vals, dtype=float)
    m = vals.min()
    i = int(np.flatnonzero(vals == m)[-1])               # ties: the stronger penalty (last in the ascending grid)
    return float(m), float(lams[i])


def read(jf: Path):
    j = json.loads(jf.read_text())
    lams = j["lambda_grid"]
    task = j["task"]
    if task == "binary_class":
        return {"binary_class": best([g["val"]["log_loss"] for g in j["grid"]], lams)}
    return {"mean_class_clipped": best([g["val"]["rmse"] for g in j["grid"]], lams),
            "mean_class_unclipped": best([g["val_unclipped"]["rmse"] for g in j["grid"]], lams)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dirs", nargs="+", required=True, help="name=directory pairs, e.g. clip10=outputs/fits_clip10")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dirs = dict(x.split("=", 1) for x in a.dirs)
    rows = []
    first = Path(next(iter(dirs.values())))
    for jf in sorted(first.glob("*.json")):
        if jf.name.startswith("_") or not any(t in jf.name for t in ("binary_class", "mean_class")):
            continue
        base = read(ORIG / jf.name)
        for metric, (v0, l0) in base.items():
            row = {"key": jf.stem, "metric": metric, "frozen": v0, "frozen_penalty": l0}
            for name, d in dirs.items():
                f = Path(d) / jf.name
                if f.exists():
                    v, l = read(f)[metric]
                    row[name], row[name + "_penalty"], row[name + "_delta"] = v, l, v - v0
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    an = df[df.key.str.startswith(ANOM)]
    print("anomalous configuration (area none):")
    print(an[an.key.str.contains("__none__")].set_index("metric").drop(columns=["key"]).round(4).to_string())
    for name in dirs:
        d = df[name + "_delta"].dropna()
        d_wo = df[~df.key.str.startswith(ANOM)][name + "_delta"].dropna()
        print(f"{name}: n={len(d)} median delta {d.median():+.4f}; without the anomalous configuration: median {d_wo.median():+.4f}, "
              f"min {d_wo.min():+.4f}, max {d_wo.max():+.4f}, share improved {np.mean(d_wo < -1e-9):.2f}")


if __name__ == "__main__":
    main()
