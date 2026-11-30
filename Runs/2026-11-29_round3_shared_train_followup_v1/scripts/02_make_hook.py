#!/usr/bin/env python3
"""A2, Mac, light: per-clump VALIDATION predictions of the shared-train refits in the tabular ``--external`` hook format.

Reads the fits copied back from pt10 (``outputs/fits/<key>.json|npz``, written by ``01_refit_shared_train.py``) and the cohort receipt
(``outputs/cohort/cohort_rows.csv``).  For every configuration the prediction of the penalty ``fit_probe_v2`` selects on the shared-validation
clumps (smallest main metric over the full grid, ties to the stronger penalty; mean class clipped to [1, 2]) is written, per (sample, task), to
``outputs/external_hook_shared_train/image_probe_v2_shared_train__{S}_{task}_validation.csv`` with ``clump_id`` (string), ``y`` and one column
per configuration (``{variant}__{net}__{featset}`` for the CNN probes, ``{variant}__{control}`` for the brightness controls), for exactly the
shared-validation clumps (B presence 1,809 ...).  The hook of ``03_aggregate.py`` takes presence and binary class; the mean-class files are
written in the same format for the bootstrap.  Labels are cross-checked against the tabular bundle (presence, binary class) and against the
catalogue re-run's saved mean-class predictions (mean class).  The selection uses the same shared-validation clumps the scores are computed on
(the catalogue models' choices were made on them as well): the numbers are validation numbers and optimistic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

import st_lib as S

RUN = S.RUN
BUNDLE = S.TAB_RUN / "outputs/inputs_v3_2"


def load_labels_reference(sample: str, task: str, ids: list) -> np.ndarray:
    """Independent labels of the shared-validation clumps: the tabular bundle (presence, binary class) or the catalogue re-run's saved
    predictions (mean class; the class labels do not change between v3.1 and v3.2)."""
    if task in ("presence", "binary_class"):
        b = pd.read_csv(BUNDLE / f"catalogue_{task}_validation.csv", usecols=["clump_id", "y"], dtype={"clump_id": str}).set_index("clump_id")
    else:
        b = pd.read_csv(S.CAT_RERUN / "outputs/predictions" / f"{sample}__{task}_shared_validation_predictions.csv", usecols=["clump_id", "y"],
                        dtype={"clump_id": str}).set_index("clump_id")
    missing = [c for c in ids if c not in b.index]
    if missing:
        raise SystemExit(f"{sample}/{task}: {len(missing)} shared-validation clumps are absent from the reference label file")
    return b.loc[ids, "y"].to_numpy(float)


def build_frames(fits_dir: Path, cohort: pd.DataFrame, membership: pd.DataFrame, V, check_labels: bool = True):
    """{(sample, task): DataFrame(clump_id, y, columns...)} for the shared-validation cohort, plus the per-configuration result rows."""
    frames, rows = {}, []
    specs = S.build_specs(V)
    for sm in S.SAMPLES:
        for task in S.TASKS:
            ids_member = S.cohort_ids(membership, sm, task, "validation")
            cv = cohort[(cohort["sample"] == sm) & (cohort["task"] == task) & (cohort["partition"] == "validation")]
            if set(cv.clump_id.astype(np.int64).astype(str)) != set(ids_member) or len(cv) != len(ids_member):
                raise SystemExit(f"{sm}/{task}: the refit's validation rows are not the shared-validation cohort")
            order = {c: i for i, c in enumerate(cv.clump_id.astype(np.int64).astype(str))}        # clump id -> position in the fit's rows
            pos = np.array([order[c] for c in ids_member])
            y = cv.y.to_numpy(float)[pos]
            if check_labels:
                ref = load_labels_reference(sm, task, ids_member)
                # classification labels are 0 / 1 (exact); the mean-class reference file is rounded to 12 significant digits
                same = np.array_equal(ref, y) if task != "mean_class" else bool(np.max(np.abs(ref - y)) < 5e-9)
                if not same:
                    raise SystemExit(f"{sm}/{task}: labels of the refit differ from the reference labels")
            df = pd.DataFrame({"clump_id": ids_member, "y": y})
            for sp in [s for s in specs if s.sample == sm and s.task == task]:
                fit, npz = S.read_fit(fits_dir, sp.key())
                if fit["label_version"] != S.LABEL_VERSION or fit["n_val"] != len(ids_member):
                    raise SystemExit(f"{sp.key()}: label version or validation size differ")
                if fit["n_train"] != S.COHORT_SIZES[(sm, task)][0]:
                    raise SystemExit(f"{sp.key()}: n_train {fit['n_train']} is not the shared-train size {S.COHORT_SIZES[(sm, task)][0]}")
                pred, best = S.selected_prediction(V, fit, npz)
                df[S.column_name(sp)] = pred[pos]
                g = fit["grid"][best]
                main = V.TASK_MAIN_METRIC[task]
                rows.append({"sample": sm, "task": task, "family": sp.family, "variant": sp.variant, "net": sp.net, "featset": sp.featset,
                             "key": sp.key(), "n_train": fit["n_train"], "n_val": fit["n_val"], "n_features": fit["n_features"],
                             "selected_penalty": float(fit["lambda_grid"][best]), "penalty_index": best, "main_metric": main,
                             **V.edge_info(best, np.asarray(fit["lambda_grid"])), **{f"val_{k}": v for k, v in g["val"].items()},
                             "selected_converged": bool(g["converged"]), "n_nonconverged_in_grid": int(sum(not q["converged"] for q in fit["grid"])),
                             "fit_seconds_total": fit["seconds_total"], "label_version": fit["label_version"]})
            frames[(sm, task)] = df
    return frames, pd.DataFrame(rows)


def sha256_file(p) -> str:
    return S.sha256_file(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fits", type=Path, default=RUN / "outputs/fits")
    ap.add_argument("--cohort", type=Path, default=RUN / "outputs/cohort/cohort_rows.csv")
    ap.add_argument("--out", type=Path, default=RUN / "outputs/external_hook_shared_train")
    ap.add_argument("--results", type=Path, default=RUN / "outputs/refit_results_shared_train.csv")
    a = ap.parse_args()
    FP, V, HD, LB, M = S.load_probe_modules()
    mem = S.read_membership()
    cohort = pd.read_csv(a.cohort)
    if set(cohort.partition) - set(S.PARTS):
        raise SystemExit("the cohort file names a partition this run may not read")
    frames, res = build_frames(a.fits, cohort, mem, V)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {"membership_sha256": S.MEMBERSHIP_SHA256, "cohort_rows_sha256": sha256_file(a.cohort),
                "note": "VALIDATION clumps only; predictions of the penalty selected on the shared-validation clumps; fitted on the shared-train cohort",
                "files": {}, "external_args": []}
    for (sm, task), df in frames.items():
        p = a.out / f"image_probe_v2_shared_train__{sm}_{task}_validation.csv"
        df.to_csv(p, index=False, float_format="%.17g")
        cols = [c for c in df.columns if c not in ("clump_id", "y")]
        manifest["files"][p.name] = {"sample": sm, "task": task, "n_clumps": int(len(df)), "n_positive": int((df.y > 0.5).sum()) if task != "mean_class" else None,
                                     "columns": cols, "sha256": sha256_file(p), "hook_supported": task != "mean_class"}
        if task != "mean_class":
            for c in cols:
                manifest["external_args"].append(f'{sm}/{task}:image_probe_v2 shared-train {c.replace("__", " ")}={p}:{c}')
        print(p.name, len(df), "clumps;", len(cols), "columns")
    (a.out / "external_hook_shared_train_manifest.json").write_text(json.dumps(manifest, indent=2))
    res.to_csv(a.results, index=False, float_format="%.10g")
    print("wrote", a.results, len(res), "rows")


if __name__ == "__main__":
    main()
