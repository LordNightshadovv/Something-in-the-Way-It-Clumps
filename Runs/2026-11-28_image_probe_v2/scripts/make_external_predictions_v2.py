#!/usr/bin/env python3
"""Per-clump VALIDATION predictions of the image probe v2 in the format of the tabular pipeline's ``--external`` hook (Mac, light).

Written on 2026-11-29 by the Claude Sonnet subagent that ran the round-3 training (README, "Round 3 training run").  Reads only the
aggregation's validation outputs (``results_validation_v2.csv``, ``val_predictions_v2_{S}_b0_{task}.csv``) and the shared-cohort membership
of the tabular fair comparison (train / validation rows only; any other partition name stops the script).  No held-out data.

The hook (``Runs/2026-11-28_tabular_fair_comparison_v1/scripts/tfc_compare.py``: ``parse_external_spec``, ``load_external_comparator``)
wants, per (sample, task) in {A, B} x {presence, binary_class}, a csv with ``clump_id`` (string) and one probability column for EXACTLY the
shared validation clumps of that cohort (B presence: 1,809), optionally ``y`` (must equal the cohort's labels).  Anything else is refused by
the hook.  The probabilities are the validation predictions of each configuration at the penalty the aggregation selected on the image
probe's own validation clumps (all presence-eligible validation clumps of the sample, e.g. 2,759 for B); the file restricts them to the
shared cohort, nothing is re-selected or refitted.  NOTE: the probe's training set is its own (larger) set, not the tabular shared-train
set: the comparison is therefore the one the tabular README labels "the probe's own predictions restricted to the same clumps".

Columns: ``{variant}__{net}__{featset}`` for the CNN probes (``gray`` representation, ConvNeXt LayerNorm ``none``, no area column, buffer 0) and
``{variant}__{control}`` for the brightness-only controls (``bright_ell`` = ellipse + field, ``bright_field`` = field only), variants v1 / allsub /
nosub (allsub is the primary variant).  Writes ``<out>/image_probe_v2__{S}_{task}_validation.csv`` and ``<out>/external_hook_manifest.json``
(SHA-256 of every input and output, coverage, and the exact ``--external`` arguments).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
REPO = RUN.parents[1]
DEFAULT_MEMBERSHIP = REPO / "Runs/2026-11-28_tabular_fair_comparison_v1/outputs/inputs_v3_2/membership.csv"
DEFAULT_BUNDLE_DIR = REPO / "Runs/2026-11-28_tabular_fair_comparison_v1/outputs/inputs_v3_2"
HOOK_TASKS = ("presence", "binary_class")
SAMPLES = ("B", "A")
PARTS = ("train", "validation")
VARIANTS = ("allsub", "v1", "nosub")                     # the primary variant first


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def column_name(r) -> str:
    if r.family == "control":
        return f"{r.variant}__{r.net}"
    return f"{r.variant}__{r.net}__{r.featset}"


def select_rows(res: pd.DataFrame, sample: str, task: str) -> pd.DataFrame:
    d = res[(res["sample"] == sample) & (res.buffer == 0) & (res.task == task)]
    cnn = (d.family == "cnn") & (d.rep == "gray") & (d.ln == "none") & (d.area == "none")
    ctl = (d.family == "control") & d.net.isin(["bright_ell", "bright_field"]) & (d.area == "none")
    d = d[(cnn | ctl) & d.variant.isin(VARIANTS)]
    d = d.assign(outcol=[column_name(r) for r in d.itertuples()])
    order = {v: i for i, v in enumerate(VARIANTS)}
    d = d.assign(ord_=d.variant.map(order)).sort_values(["ord_", "family", "net", "featset"], kind="stable")
    assert d.outcol.is_unique, d.outcol.tolist()
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=RUN / "outputs", help="holds results_validation_v2.csv and val_predictions_v2_*.csv")
    ap.add_argument("--membership", type=Path, default=DEFAULT_MEMBERSHIP)
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR, help="tabular bundle (catalogue_{task}_validation.csv): label cross-check")
    ap.add_argument("--out", type=Path, default=RUN / "outputs/external_hook")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(a.results_dir / "results_validation_v2.csv")
    mem = pd.read_csv(a.membership, dtype={"clump_id": str})
    bad = sorted(set(mem["partition"]) - set(PARTS))
    if bad:
        raise SystemExit(f"membership names partitions this run may not read: {bad}")
    manifest = {"membership": {"path": str(a.membership.relative_to(REPO)) if a.membership.is_relative_to(REPO) else str(a.membership), "sha256": sha256_file(a.membership)},
                "results_validation_v2_sha256": sha256_file(a.results_dir / "results_validation_v2.csv"),
                "note": "validation clumps only; probabilities at the penalty selected on the image probe's own validation clumps; no refit, no reselection",
                "files": {}, "external_args": []}
    for S in SAMPLES:
        for task in HOOK_TASKS:
            shared = mem[(mem["sample"] == S) & (mem.task == task) & (mem.partition == "validation")].clump_id.astype(str).tolist()
            pf = a.results_dir / f"val_predictions_v2_{S}_b0_{task}.csv"
            pr = pd.read_csv(pf)
            pr["clump_id"] = pr.clump_id.astype(np.int64).astype(str)
            assert pr.clump_id.is_unique
            n_image_val = int(len(pr))
            missing = sorted(set(shared) - set(pr.clump_id))
            if missing:
                raise SystemExit(f"{S}/{task}: {len(missing)} shared validation clumps have no image-probe prediction (first: {missing[:5]})")
            sel = select_rows(res, S, task)
            pr = pr.set_index("clump_id").loc[shared]
            out = pd.DataFrame({"clump_id": shared, "y": pr["y"].to_numpy()})
            for r in sel.itertuples():
                out[r.outcol] = pr[r.label].to_numpy()                    # classification: mode "", column = label
            # labels must equal the tabular bundle's (independent file, validation partition)
            b = pd.read_csv(a.bundle_dir / f"catalogue_{task}_validation.csv", usecols=["clump_id", "y"], dtype={"clump_id": str}).set_index("clump_id")
            assert set(shared) <= set(b.index), f"{S}/{task}: shared clumps absent from the tabular bundle"
            same_y = bool(np.array_equal(b.loc[shared, "y"].to_numpy(float), out["y"].to_numpy(float)))
            assert same_y, f"{S}/{task}: labels differ from the tabular bundle"
            assert np.isfinite(out.drop(columns=["clump_id"]).to_numpy(float)).all()
            p = a.out / f"image_probe_v2__{S}_{task}_validation.csv"
            out.to_csv(p, index=False, float_format="%.17g")
            manifest["files"][p.name] = {"sample": S, "task": task, "n_clumps": len(out), "n_image_validation_clumps": n_image_val,
                                         "n_positive": int(out["y"].sum()), "labels_equal_tabular_bundle": same_y, "columns": [c for c in out.columns if c not in ("clump_id", "y")],
                                         "sha256": sha256_file(p), "source_predictions_sha256": sha256_file(pf)}
            for c in manifest["files"][p.name]["columns"]:
                manifest["external_args"].append(f'{S}/{task}:image_probe_v2 {c.replace("__", " ")}={p}:{c}')
    (a.out / "external_hook_manifest.json").write_text(json.dumps(manifest, indent=2))
    for k, v in manifest["files"].items():
        print(k, v["n_clumps"], "clumps;", v["n_positive"], "positive;", len(v["columns"]), "columns")


if __name__ == "__main__":
    main()
