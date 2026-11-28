#!/usr/bin/env python3
"""Stage 1 (Mac, light): the input bundle `outputs/inputs/` for the fits (also what is copied to pt10).

Rows: the frozen week-9 loader (cell D, buffer 0, base features, complete_physical), train and validation only, for the
presence and binary-class tasks; presence rows also carry the Evo-Stats counts needed by the optional P1 sensitivity mode.
Membership of the shared B / A cohorts: verbatim copy of the catalogue re-run's `membership.csv`.
Cross-check: the rows equal, value for value, the catalogue re-run's own pt10 bundle (same loader, same shared rows).
Run:  python -B scripts/01_build_bundle.py
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import tfc_common as C
import tfc_cohort as K
from tfc_features import BASE_FEATURES

OUT_IN = C.INPUTS


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    OUT_IN.mkdir(parents=True, exist_ok=True)
    C.load_frozen("data")
    C.load_frozen("model")                                   # hash checks
    manifest = {"frozen_sha256": C.FROZEN_SHA256, "files": {}, "loader_metadata": {}, "cross_check": {}}

    # membership (verbatim copy; train / validation only)
    src = C.CATRERUN / "outputs" / "shared_sets" / "membership.csv"
    dst = C.new_file(OUT_IN / "membership.csv")
    shutil.copyfile(src, dst)
    assert C.sha256_file(src) == C.sha256_file(dst)
    membership = K.read_membership(dst)
    manifest["files"]["membership.csv"] = {"sha256": C.sha256_file(dst), "source": str(src.relative_to(C.ROOT)),
                                           "rows": int(len(membership))}
    log("membership rows", len(membership))

    frames = {}
    for task in C.TASKS:
        for part in C.PARTITIONS:
            frame, meta = K.load_catalogue_rows(part, task)
            frames[(task, part)] = frame
            manifest["loader_metadata"][f"{task}/{part}"] = dict(meta)         # funnel counts, missingness, input hashes
            log(task, part, len(frame))

    # P1 columns for the presence rows (train and validation clump ids only)
    ids_all = set(pd.concat([frames[("presence", p)].clump_id for p in C.PARTITIONS]))
    stats = K.read_evo_stats(ids_all)
    manifest["files"]["evo_stats_source"] = {
        "path": str((C.EVO_OUT / "cell_D_primary_clump_stats.csv").relative_to(C.ROOT)),
        "sha256": C.sha256_file(C.EVO_OUT / "cell_D_primary_clump_stats.csv"),
        "rows_kept_after_chunk_filter": int(len(stats))}
    for part in C.PARTITIONS:
        f = frames[("presence", part)]
        merged = f.merge(stats, on="clump_id", how="left", validate="one_to_one")
        if merged[["N_classified", "N_eligible_non_excess"]].isna().any().any():
            raise ValueError(f"evo-stats rows missing for {int(merged.N_classified.isna().sum())} presence clumps ({part})")
        assert merged.clump_id.tolist() == f.clump_id.tolist()
        frames[("presence", part)] = merged
        for c in ("N_all_entities", "N_count_eligible", "N_classified", "N_eligible_non_excess"):
            merged[c] = merged[c].astype(np.int64)

    # write, then cross-check against the catalogue re-run's own bundle
    for (task, part), frame in frames.items():
        path = C.new_file(K.bundle_path(task, part, OUT_IN))
        frame.to_csv(path, index=False, float_format="%.17g")
        manifest["files"][path.name] = {"sha256": C.sha256_file(path), "rows": int(len(frame)),
                                        "columns": list(frame.columns)}
        old = pd.read_csv(C.CATRERUN / "outputs" / "pt10_inputs" / f"catalogue_{task}_{part}.csv",
                          dtype={"clump_id": str, "component": str}, float_precision="round_trip")
        new = K.load_bundle_frame(task, part, OUT_IN)
        cols = ["clump_id", "y", *BASE_FEATURES, "component"]
        same_ids = old.clump_id.tolist() == new.clump_id.tolist()
        equal = same_ids and all(
            np.array_equal(old[c].to_numpy(), new[c].to_numpy()) if c in ("clump_id", "component")
            else np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=0, equal_nan=True)
            for c in cols)
        manifest["cross_check"][f"{task}/{part}"] = {"rows_equal_to_catalogue_rerun_bundle": bool(equal),
                                                      "rows": int(len(new))}
        assert equal, f"bundle rows differ from the catalogue re-run's: {task}/{part}"
        log("wrote", path.name, len(frame), "equal to re-run bundle:", equal)

    # shared cohort sizes
    sizes = {}
    for s in C.SAMPLES:
        for task in C.TASKS:
            for part in C.PARTITIONS:
                sizes[f"{s}/{task}/{part}"] = int(len(K.shared_frame(s, task, part, bundle_dir=OUT_IN)))
    manifest["shared_cohort_rows"] = sizes
    C.write_json(OUT_IN / "bundle_manifest.json", manifest)
    log("shared cohort rows:", sizes)


if __name__ == "__main__":
    main()
