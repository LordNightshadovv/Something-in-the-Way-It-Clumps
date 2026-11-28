#!/usr/bin/env python3
"""PATCHED COPY (remediation S1, 2026-11-28) of Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02b_presence_gpu_repeats.py.

Differences from the original (the original is SHA-256 recorded in that run's outputs/provenance.json and is NOT edited):
  * ``clump_id`` is saved as fixed-width unicode (``<U32``, asserted <= 32 characters) via ``safe_npz.save_repeats_npz``
    instead of ``clump_id=va.clump_id.to_numpy()`` (``dtype=object``, which ``np.savez`` stores as a pickle).
  * The work directory may be given with ``--work-dir`` / ``CATRERUN_WORK`` (default: the parent of this script's
    directory, exactly as in the original), so the patched copy can live outside the run.
  * The module-level code was wrapped in ``main()`` (import has no side effects).  Fitting code, seeds, settings: unchanged.

Original docstring:
Stage 2b (pt10; week-9 runtime): run-to-run spread of the frozen presence LightGBM (CUDA build, 800 rounds, 25 leaves).

Stage 2 found that two fits of the identical configuration on identical data differ (max |difference| of the predicted
probability about 0.09) on the GPU build, whereas the 100-round classification and regression models agree to about 1e-9.
This script refits the frozen presence LightGBM N times on the original catalogue training set (reproduction check) and on
the shared-train sets of samples B and A, and stores every repeat's validation predictions, so that the 21 November
validation prediction and the comparison's presence LightGBM can be placed in the spread.  Same code path as stage 2
(frozen `fit_model`, seed 42, jobs 4, device cuda).  Validation only.  Not a new configuration: nothing is tuned or selected.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

from safe_npz import save_repeats_npz               # noqa: E402

N_REPEATS = 20
FEATURES = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass", "f70_1kpc", "f160_1kpc",
            "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_70_250", "color_250_350"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("CATRERUN_WORK", HERE.parent)),
                    help="directory holding frozen/, inputs/ and outputs/ (pt10: ~/astro-catrerun-20261127)")
    args = ap.parse_args(argv)
    WORK = args.work_dir.resolve()
    sys.path.insert(0, str(WORK / "frozen"))
    from model import fit_model                      # frozen, unchanged   # noqa: E402

    IN = WORK / "inputs"
    OUT = WORK / "outputs" / "cat_preds_repeats"
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((IN / "frozen_configs.json").read_text())["configs"]["presence_lightgbm"]
    assert cfg["device"] == "cuda" and cfg["seed"] == 42 and cfg["overrides"] == {}
    members = pd.read_csv(IN / "membership.csv", dtype={"clump_id": str})

    def load(part):
        return pd.read_csv(IN / f"catalogue_presence_{part}.csv", dtype={"clump_id": str, "component": str},
                           float_precision="round_trip")

    tr_all, va_all = load("train"), load("validation")
    variants = [("own", tr_all, va_all)]
    for s in ("B", "A"):
        m_tr = set(members[(members["sample"] == s) & (members.task == "presence") & (members.partition == "train")].clump_id)
        m_va = set(members[(members["sample"] == s) & (members.task == "presence") & (members.partition == "validation")].clump_id)
        variants.append((f"shared_{s}", tr_all[tr_all.clump_id.isin(m_tr)].reset_index(drop=True),
                         va_all[va_all.clump_id.isin(m_va)].reset_index(drop=True)))
    for name, tr, va in variants:
        preds = []
        t0 = time.time()
        for r in range(N_REPEATS):
            model, _ = fit_model(tr[FEATURES], tr.y.to_numpy().astype(np.int8), tr.component, seed=cfg["seed"], jobs=cfg["jobs"],
                                 device=cfg["device"], estimator="lightgbm", selection="all", feature_set="base",
                                 task="classification", overrides=cfg["overrides"])
            preds.append(model.predict_proba(va[FEATURES])[:, 1])
        # S1: fixed-width unicode ids (asserted <= 32 characters), no object array, so the file loads with allow_pickle=False
        save_repeats_npz(OUT / f"{name}__presence__lightgbm_repeats.npz", va.clump_id.to_numpy(), va.y.to_numpy(), np.array(preds))
        print(time.strftime("%H:%M:%S"), name, "n_train", len(tr), "n_val", len(va), N_REPEATS, "repeats", f"{time.time() - t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
