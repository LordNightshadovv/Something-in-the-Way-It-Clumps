#!/usr/bin/env python3
"""Effect of the v3.2 presence labels on the shared catalogue / image cohorts (report; nothing downstream is edited).

The "shared clump" cohorts of ``Runs/2026-11-27_catalogue_rerun_shared_v1`` (read by ``tfc_cohort.py`` of the tabular fair
comparison from ``outputs/shared_sets/membership.csv``) are, per sample (B, A), task and partition (train, validation), the
INTERSECTION of

* catalogue side: the rows of the frozen week-9 loader (``data.load_split``: cell D, buffer 0, base features, complete
  physical features, sky region, task label not null), reading assembly v2, and
* image side: the sample's ``catalogue_inputs`` rows whose task label is not null.

This script re-derives that intersection with exactly that rule from (a) assembly v2 plus the v3.1 image catalogue inputs
(and requires it to reproduce the published ``membership.csv`` row for row), and (b) assembly v3 plus the v3.2 image catalogue
inputs.  For (b) the frozen loader is used unchanged; its two path constants (``ASSEMBLY``, ``MANIFEST_SHA256``) are set on the
imported module.  Only the TRAIN and VALIDATION partitions are named, read or counted.

Outputs (new files in ``outputs/``)
  shared_cohort_impact_train_validation.csv   per sample / task / partition: v3.1 and v3.2 sizes, rows added, positives
  shared_cohort_transition_funnel_train_validation.csv   the cell-D transition clumps, step by step, per sample (buffer 0)
  shared_membership_v3_2.csv                  the membership file as it would be under v3.2 (same columns and row order)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import build_catalogue_inputs_v3_2 as BC

ROOT, RUN = BC.ROOT, BC.RUN
OUT = RUN / "outputs"
CATRERUN = ROOT / "Runs/2026-11-27_catalogue_rerun_shared_v1"
WEEK9_DATA = ROOT / "Runs/2026-11-21_week9_maruccia/scripts/data.py"
WEEK9_DATA_SHA256 = "0d509529f3c623f6c97f54e839cfef20e3fa0bde682766c678d2c95249212da7"
V2_ASSEMBLY = Path("Runs/2026-11-21_model_ready_assembly_v2/outputs")
V3_ASSEMBLY = Path("Runs/2026-11-29_model_ready_assembly_v3/outputs")
SHARED_SAMPLES = ("B", "A")
TASK_TO_CAT = {"presence": "presence", "binary_class": "classification", "mean_class": "regression"}
PARTITIONS = ("train", "validation")        # the held-out partition is never named in this script
LABEL_COLS = {
    "presence": ("cell_D__has_detected_yso", "cell_D__eligible_presence"),
    "binary_class": ("cell_D__binary_class", "cell_D__eligible_binary_class"),
    "mean_class": ("cell_D__mean_class", "cell_D__eligible_mean_class_regression"),
}
CELL = "D"
BUFFER = 0


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_week9(alias: str, assembly: Path = None, manifest_sha256: str = None):
    """The frozen week-9 loader, unchanged (hash-checked); ``assembly`` / ``manifest_sha256`` repoint its two constants."""
    require(_sha(WEEK9_DATA) == WEEK9_DATA_SHA256, "the frozen week-9 loader changed")
    spec = importlib.util.spec_from_file_location(alias, WEEK9_DATA)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if assembly is not None:
        module.ASSEMBLY = assembly
        module.MANIFEST_SHA256 = manifest_sha256
    return module


def catalogue_rows(module, partition: str, task: str, complete_physical: bool = True) -> tuple:
    require(partition in PARTITIONS, "only train and validation may be read")
    X, y, ids, groups, meta = module.load_split(ROOT, partition, CELL, BUFFER, feature_set="base",
                                                complete_physical=complete_physical, task=TASK_TO_CAT[task])
    return ids.astype(str).tolist(), y.to_numpy(float), meta


def image_rows(sample_dir: Path, sample: str, partition: str, task: str) -> tuple:
    """(ids with a non-null label, labels, all ids) of the sample's catalogue inputs; the files are hash-checked first."""
    require(partition in PARTITIONS, "only train and validation may be read")
    summary = json.loads((sample_dir / "assembly_summary.json").read_text())["output_sha256"]
    ids_name, y_name = f"ids_{partition}_buffer_0arcmin.csv", f"y_{partition}_buffer_0arcmin.csv"
    for name in (ids_name, y_name):
        require(_sha(sample_dir / name) == summary[name], f"{sample_dir / name}: hash differs from the sample summary")
    ids = pd.read_csv(sample_dir / ids_name, dtype={"clump_id": str})
    label_col, mask_col = LABEL_COLS[task]
    y = pd.read_csv(sample_dir / y_name, usecols=["clump_id", label_col, mask_col], dtype={"clump_id": str})
    require(ids.clump_id.equals(y.clump_id), f"{sample_dir.name} {partition}: ids and y misaligned")
    eligible = y[mask_col].astype(bool).to_numpy() & y[label_col].notna().to_numpy()
    require((y[mask_col].astype(bool).to_numpy() == y[label_col].notna().to_numpy()).all(), "eligibility flag differs from the label mask")
    return y.clump_id[eligible].tolist(), y[label_col].to_numpy(float)[eligible], ids.clump_id.tolist()


def derive_membership(catalogue_module, image_dir_of, ) -> tuple:
    """{(sample, task, partition): ordered shared ids}, plus the pieces needed for reporting."""
    members, pieces = {}, {}
    for sample in SHARED_SAMPLES:
        for task in TASK_TO_CAT:
            for partition in PARTITIONS:
                cat_ids, cat_y, meta = catalogue_rows(catalogue_module, partition, task)
                img_ids, img_y, _ = image_rows(image_dir_of(sample), sample, partition, task)
                keep = set(img_ids)
                shared = [c for c in cat_ids if c in keep]
                cat_label = dict(zip(cat_ids, cat_y))
                img_label = dict(zip(img_ids, img_y))
                require(all(cat_label[c] == img_label[c] for c in shared), f"{sample} {task} {partition}: loader and image labels disagree")
                members[(sample, task, partition)] = shared
                pieces[(sample, task, partition)] = {"cat_rows": len(cat_ids), "img_rows": len(img_ids), "label": cat_label,
                                                     "meta": {k: meta[k] for k in meta if k != "input_sha256"}}
    return members, pieces


def membership_frame(members: dict) -> pd.DataFrame:
    rows = [(s, t, p, c) for s in SHARED_SAMPLES for t in TASK_TO_CAT for p in PARTITIONS for c in members[(s, t, p)]]
    return pd.DataFrame(rows, columns=["sample", "task", "partition", "clump_id"])


def run(output: Path = OUT) -> dict:
    a3 = BC.A3()
    a2 = a3.A2()
    asm3 = BC.verify_assembly_v3_outputs()
    for sample in BC.SAMPLES:
        BC.verify_base_sample(sample)
    build = json.loads((output / "build_summary.json").read_text())
    for sample in BC.SAMPLES:
        a2.verify_hash(output / "catalogue_inputs" / sample / "assembly_summary.json", build["samples"][sample]["assembly_summary_sha256"])
    old_loader = load_week9("week9_loader_v2")
    new_loader = load_week9("week9_loader_v3", V3_ASSEMBLY, BC.A3_SUMMARY_SHA256)

    # (a) the rule reproduces the published membership
    members_old, pieces_old = derive_membership(old_loader, lambda s: BC.IMG_OUT / "catalogue_inputs" / s)
    published = pd.read_csv(CATRERUN / "outputs/shared_sets/membership.csv", dtype=str)
    derived_old = membership_frame(members_old)
    require(list(published.columns) == list(derived_old.columns) and published.equals(derived_old),
            "the shared-cohort rule applied to assembly v2 and the v3.1 image inputs does not reproduce the published membership.csv")
    # (b) the same rule on assembly v3 and the v3.2 image inputs
    members_new, pieces_new = derive_membership(new_loader, lambda s: output / "catalogue_inputs" / s)
    rows, funnel = [], []
    for sample in SHARED_SAMPLES:
        for task in TASK_TO_CAT:
            for partition in PARTITIONS:
                key = (sample, task, partition)
                old, new = members_old[key], members_new[key]
                require(set(old) <= set(new), f"{key}: a clump left the shared cohort")
                require([c for c in new if c in set(old)] == old, f"{key}: the order of the old members changed")
                added = [c for c in new if c not in set(old)]
                if task != "presence":
                    require(new == old, f"{key}: a class-task cohort changed")
                    require(pieces_new[key]["cat_rows"] == pieces_old[key]["cat_rows"] and pieces_new[key]["img_rows"] == pieces_old[key]["img_rows"],
                            f"{key}: a class-task eligibility count changed")
                else:
                    require(all(pieces_new[key]["label"][c] == 1.0 for c in added), f"{key}: an added clump is not a presence positive")
                labels_old = np.array([pieces_old[key]["label"][c] for c in old])
                labels_new = np.array([pieces_new[key]["label"][c] for c in new])
                rows.append({
                    "sample": sample, "task": task, "partition": partition,
                    "catalogue_loader_rows_v3_1": pieces_old[key]["cat_rows"], "catalogue_loader_rows_v3_2": pieces_new[key]["cat_rows"],
                    "image_label_rows_v3_1": pieces_old[key]["img_rows"], "image_label_rows_v3_2": pieces_new[key]["img_rows"],
                    "shared_v3_1": len(old), "shared_v3_2": len(new), "shared_added": len(added), "shared_removed": 0,
                    "shared_positives_v3_1": int((labels_old == 1).sum()) if task != "mean_class" else "",
                    "shared_positives_v3_2": int((labels_new == 1).sum()) if task != "mean_class" else "",
                    "shared_positive_rate_v3_1": float((labels_old == 1).mean()) if task != "mean_class" else "",
                    "shared_positive_rate_v3_2": float((labels_new == 1).mean()) if task != "mean_class" else "",
                })
    # funnel of the cell-D transition clumps of the train / validation sections
    transitions = a3.read_label_tables()[2][CELL]
    master = BC.read_master_non_test(["spatial_section"])
    for sample in SHARED_SAMPLES:
        for partition in PARTITIONS:
            in_partition = sorted(c for c in transitions if c in master.index and master.at[c, "spatial_section"] == partition)
            image_ids = set(image_rows(output / "catalogue_inputs" / sample, sample, partition, "presence")[0])
            assembly_ids = set(a2.read_csv(BC.ASM3_OUT / f"ids_{partition}_buffer_0arcmin.csv").clump_id)
            sky_ids = set(catalogue_rows(new_loader, partition, "presence", complete_physical=False)[0])
            keep_ids = set(catalogue_rows(new_loader, partition, "presence", complete_physical=True)[0])
            added = set(members_new[(sample, "presence", partition)]) - set(members_old[(sample, "presence", partition)])
            sets = [set(in_partition), set(in_partition) & image_ids, set(in_partition) & assembly_ids,
                    set(in_partition) & sky_ids, set(in_partition) & keep_ids]
            require(added == set(in_partition) & image_ids & keep_ids, f"{sample} {partition}: added members differ from the funnel")
            funnel.append({
                "sample": sample, "partition": partition, "buffer_arcmin": BUFFER, "cell": CELL,
                "transition_clumps_in_partition_by_centre_rule": len(sets[0]),
                "in_image_sample": len(sets[1]),
                "in_assembly_v3_partition": len(sets[2]),
                "in_sky_region_and_presence_eligible": len(sets[3]),
                "with_complete_physical_features": len(sets[4]),
                "enter_shared_presence_cohort": len(added),
                "not_entering_because_not_in_image_sample": len(sets[0] - sets[1]),
                "not_entering_because_not_in_assembly_partition": len(sets[0] - sets[2]),
                "not_entering_because_outside_sky_region": len((sets[0] & sets[2]) - sets[3]),
                "not_entering_because_a_physical_feature_is_missing": len((sets[0] & sets[3]) - sets[4]),
            })
    impact, funnel_table, membership_new = pd.DataFrame(rows), pd.DataFrame(funnel), membership_frame(members_new)
    for name, frame in (("shared_cohort_impact_train_validation.csv", impact),
                        ("shared_cohort_transition_funnel_train_validation.csv", funnel_table),
                        ("shared_membership_v3_2.csv", membership_new)):
        path = output / name
        require(not path.exists(), f"{path} exists; outputs are never overwritten")
        frame.to_csv(path, index=False)
    return {"membership_reproduced_rows": len(published), "files_sha256": {n: _sha(output / n) for n in (
        "shared_cohort_impact_train_validation.csv", "shared_cohort_transition_funnel_train_validation.csv", "shared_membership_v3_2.csv")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
