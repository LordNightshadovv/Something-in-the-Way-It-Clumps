#!/usr/bin/env python3
"""Stage 1 (Mac, light): the input bundle `outputs/inputs/` for the fits (also what is copied to pt10).

Rows: the frozen week-9 loader (cell D, buffer 0, base features, complete_physical), train and validation only, for the
presence and binary-class tasks; presence rows also carry the Evo-Stats counts needed by the optional P1 sensitivity mode.
The loader is pointed at the assembly of the label version (`tfc_labels`: v3.2 = assembly v3, default; v3.1 = assembly v2) and what
it returned is checked against the receipt; the bundle goes to `outputs/inputs_v3_2/` (v3.2) or the legacy `outputs/inputs/` (v3.1)
and its manifest records the label version, the loader's input hashes and the membership hash.
Membership of the shared B / A cohorts: verbatim copy of the membership file of the label version (v3.2:
`shared_membership_v3_2.csv` of the v3.2 catalogue-input run; v3.1: the catalogue re-run's `membership.csv`); bundle and membership
change together (`shared_frame` needs every member in the bundle).
Cross-check against the catalogue re-run's own pt10 bundle (round 2, v3.1 labels): v3.1 mode: rows equal value for value; v3.2
mode: binary class equal; presence: the round-2 rows are an ORDERED SUBSET of the new rows, every added row has y = 1 (the
class-conflict clumps that policy v3.2 moves from null to present), and every shared old row is value-for-value equal.
Run:  python -B scripts/01_build_bundle.py [--label-version v3.1] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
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
import tfc_labels as LV
from tfc_features import BASE_FEATURES


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ordered_subset_with_ones(old: pd.DataFrame, new: pd.DataFrame, cols) -> dict:
    """`old` rows are a subsequence of `new` rows (same clump order), equal value for value in `cols`, and every row of `new`
    that is not in `old` has y == 1.  Returns the counts; raises AssertionError otherwise."""
    pos = {c: i for i, c in enumerate(new.clump_id)}
    assert len(pos) == len(new), "duplicate clump ids in the new bundle"
    idx = [pos.get(c, -1) for c in old.clump_id]
    assert min(idx) >= 0, "a round-2 row is missing from the new bundle"
    assert idx == sorted(idx), "the round-2 rows are not in the same order in the new bundle"
    sub = new.iloc[idx].reset_index(drop=True)
    for c in cols:
        a, b = old[c].to_numpy(), sub[c].to_numpy()
        same = np.array_equal(a, b) if c in ("clump_id", "component") else np.allclose(a.astype(float), b.astype(float), rtol=0, atol=0, equal_nan=True)
        assert same, f"column {c} differs between the round-2 rows and the new bundle"
    added = new.drop(index=idx)
    assert (added["y"] == 1).all(), "an added row has y != 1"
    return {"old_rows": int(len(old)), "new_rows": int(len(new)), "added_rows": int(len(added)),
            "added_clump_ids": added.clump_id.tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label-version", choices=list(LV.LABEL_VERSIONS), default=LV.DEFAULT_LABEL_VERSION)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: outputs/inputs_v3_2 (v3.2) or outputs/inputs (v3.1)")
    a = ap.parse_args()
    version = LV.set_active(a.label_version)
    OUT_IN = a.out_dir or C.inputs_dir(version)
    OUT_IN.mkdir(parents=True, exist_ok=True)
    C.load_frozen("data", version)                           # hash check + points the loader at the assembly of `version`
    C.load_frozen("model")                                   # hash check
    log(f"label_version {version}: loader reads {LV.receipt(version)['assembly_rel']}")
    manifest = {"label_version": version, "label_receipt": LV.describe(version), "frozen_sha256": C.FROZEN_SHA256,
                "files": {}, "loader_metadata": {}, "cross_check": {}}

    # membership (verbatim copy; train / validation only)
    src = LV.membership_path(C.ROOT, version)
    LV.verify_membership_file(src, version)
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
            frame, meta = K.load_catalogue_rows(part, task, label_version=version)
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
        new = K.load_bundle_frame(task, part, OUT_IN, version, verify=False)
        cols = ["clump_id", "y", *BASE_FEATURES, "component"]
        if version == "v3.1" or task != "presence":       # same labels as round 2: exact equality
            same_ids = old.clump_id.tolist() == new.clump_id.tolist()
            equal = same_ids and all(
                np.array_equal(old[c].to_numpy(), new[c].to_numpy()) if c in ("clump_id", "component")
                else np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=0, equal_nan=True)
                for c in cols)
            manifest["cross_check"][f"{task}/{part}"] = {"rule": "rows equal to the catalogue re-run's bundle",
                                                          "rows_equal_to_catalogue_rerun_bundle": bool(equal), "rows": int(len(new))}
            assert equal, f"bundle rows differ from the catalogue re-run's: {task}/{part}"
            log("wrote", path.name, len(frame), "equal to re-run bundle:", equal)
        else:                                              # v3.2 presence: round-2 rows are an ordered subset, added rows are all y = 1
            r = ordered_subset_with_ones(old, new, cols)
            manifest["cross_check"][f"{task}/{part}"] = {"rule": "round-2 rows are an ordered subset; added rows have y = 1",
                                                          "round2_rows_are_ordered_subset_and_added_rows_have_y1": True, **r}
            log("wrote", path.name, len(frame), f"round-2 rows {r['old_rows']} are an ordered subset; {r['added_rows']} added, all y=1")

    # shared cohort sizes
    sizes = {}
    for s in C.SAMPLES:
        for task in C.TASKS:
            for part in C.PARTITIONS:
                sizes[f"{s}/{task}/{part}"] = int(len(K.shared_frame(s, task, part, bundle_dir=OUT_IN, label_version=version, verify=False)))
    manifest["shared_cohort_rows"] = sizes
    C.write_json(OUT_IN / "bundle_manifest.json", manifest)
    log("shared cohort rows:", sizes)
    # the finished bundle must pass the fail-closed check (pins that are still missing in tfc_labels.RECEIPTS are listed, not required here)
    receipt = LV.verify_bundle(OUT_IN, version, require_pins=False)
    unpinned = [n for n, h in LV.receipt(version)["bundle_sha256"].items() if h is None]
    log("bundle verified against the receipt of", version, "- bundle manifest sha256", receipt["bundle_manifest_sha256"],
        "- files without a pinned hash in tfc_labels:", unpinned or "none")
    for n, h in receipt["bundle_files"].items():
        log(f"  {n} {h}")


if __name__ == "__main__":
    main()
