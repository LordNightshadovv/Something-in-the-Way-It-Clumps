#!/usr/bin/env python3
"""Compact like-for-like tables (Mac, light): catalogue models, own-train probes and shared-train refits on the SAME validation clumps.

Built from ``outputs/bootstrap/point_metrics_shared_validation.csv`` (which reproduces the frozen aggregation's numbers to 5e-11; checked in
``04_bootstrap_paired.py``) and the fits' training sizes.  Per (task, sample): constant, the catalogue models, then for each allsub CNN and each
brightness control the own-train probe and the shared-train refit side by side.  Single-model 95% intervals are cluster-bootstrap percentile
intervals (``shared_entity_component_id``).  VALIDATION ONLY; every number is optimistic (penalties and catalogue settings were chosen on
these clumps).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd

import st_lib as S

RUN = S.RUN
OUT = RUN / "outputs"
MAIN = {"presence": "log_loss", "binary_class": "log_loss", "mean_class": "rmse"}
OTHER = {"presence": ("average_precision", "roc_auc"), "binary_class": ("average_precision", "roc_auc"), "mean_class": ("mae",)}
SHORT = {"average_precision": "AP", "roc_auc": "ROC AUC", "log_loss": "log loss", "rmse": "RMSE (clipped [1, 2])", "mae": "MAE"}


def label_of(model: str, label: str) -> str:
    if model.startswith("shared:") or model.startswith("own:"):
        return label
    return label


def train_sizes() -> dict:
    """n_train of each model family per (sample, task): shared-train (catalogue, constant, refits) and the probe's own training set."""
    out = {}
    for sm in S.SAMPLES:
        for task in S.TASKS:
            sh = S.COHORT_SIZES[(sm, task)][0]
            own = json.loads((S.PROBE_RUN / "outputs/fits" / f"{sm}__b0__allsub__gray__resnet18__none__field__none__{task}.json").read_text())["n_train"]
            out[(sm, task)] = {"shared": sh, "own": own}
    return out


def main() -> None:
    pts = pd.read_csv(OUT / "bootstrap/point_metrics_shared_validation.csv")
    sizes = train_sizes()
    md = ["# Like-for-like tables: catalogue vs own-train vs shared-train image probes (validation only)", "",
          "**Validation only; every number is optimistic** (penalties, catalogue settings and model choices were made on these same validation clumps). "
          "All rows of a table are scored on the identical shared-validation clumps. `own-train` = the frozen round-3 probe, fitted on the image "
          "probe's own (larger) training set, penalty chosen on its own validation clumps; `shared-train` = the refit of this run on exactly the "
          "shared-train cohort the catalogue models use (penalty chosen on the shared-validation clumps). Intervals: 95% cluster bootstrap of the single "
          "model (percentile, 2,000 resamples). Catalogue models: mean over the seeds 42, 17, 103 of the per-seed metric (`mean3`); mean class: the "
          "round-2 re-run's saved shared-train regressors (the round-3 catalogue run has no mean-class task).", ""]
    rows = []
    for task in S.TASKS:
        for sm in S.SAMPLES:
            d = pts[(pts["sample"] == sm) & (pts.task == task)]
            main, others = MAIN[task], OTHER[task]
            n_val = int(d.n_val.iloc[0])
            info = d.drop_duplicates("model")[["model", "label", "source", "role"]].assign(role=lambda x: x.role.fillna("")).set_index("model")
            vals = d.pivot(index="model", columns="metric", values="value")
            lo = d.pivot(index="model", columns="metric", values="lo_cluster")
            hi = d.pivot(index="model", columns="metric", values="hi_cluster")
            wide = info.join(vals).reset_index()
            order = []
            order += [m for m in wide.model if m == "constant"]
            cats = wide[wide.model.str.startswith("cat:")].sort_values(main).model.tolist()
            order += cats
            for cfg in [f"allsub__{n}__{f}" for n in S.NETS for f in S.FEATSETS] + [f"{v}__{c}" for c in S.CONTROLS for v in S.VARIANTS]:
                order += [f"own:{cfg}", f"shared:{cfg}"]
            md += [f"## {task}, sample {sm} ({n_val} validation clumps)", "",
                   f"| model | training set (n) | {SHORT[main]} [95% cluster] | " + " | ".join(SHORT[k] for k in others) + " |", "|---|---|---|" + "|".join(["---"] * len(others)) + "|"]
            for m in order:
                r = wide[wide.model == m].iloc[0]
                src = r["source"]
                tr = {"catalogue": f"shared-train ({sizes[(sm, task)]['shared']})", "catalogue_round2": f"shared-train ({sizes[(sm, task)]['shared']}), round 2",
                      "constant": f"shared-train ({sizes[(sm, task)]['shared']})", "image_own_train": f"own-train ({sizes[(sm, task)]['own']})",
                      "image_shared_train": f"shared-train ({sizes[(sm, task)]['shared']})"}[src]
                name = r["label"] if not m.startswith(("own:", "shared:")) else m.split(":", 1)[1].replace("__", " ") + (" [own]" if m.startswith("own:") else " [shared]")
                name = name + (" (best catalogue)" if r["role"] == "best_catalogue" else "")
                md.append(f"| {name} | {tr} | {r[main]:.4f} [{lo.loc[m, main]:.4f}, {hi.loc[m, main]:.4f}] | " + " | ".join(f"{r[k]:.4f}" for k in others) + " |")
                rows.append({"task": task, "sample": sm, "model": m, "label": r["label"], "source": src, "role": r["role"], "n_train": int(sizes[(sm, task)]["own" if src == "image_own_train" else "shared"]),
                             "n_val": n_val, **{k: r[k] for k in (main,) + others}, f"{main}_lo_cluster": lo.loc[m, main], f"{main}_hi_cluster": hi.loc[m, main]})
            md.append("")
    (OUT / "like_for_like_tables.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).to_csv(OUT / "like_for_like_tables.csv", index=False, float_format="%.10g")
    print("wrote", OUT / "like_for_like_tables.md", len(rows), "rows")


if __name__ == "__main__":
    main()
