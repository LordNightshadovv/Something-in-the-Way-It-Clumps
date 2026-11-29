#!/usr/bin/env python3
"""Image-sample catalogue inputs (samples A, B, C) with the signed-off v3.2 presence labels.

What this does
--------------
``Runs/2026-11-27_image_cutouts_v2/outputs/catalogue_inputs/{A,B,C}`` holds, per sample, the 54 assembly-format CSVs
(``X``, ``X_core``, ``ids``, ``cutouts``, ``y``, ``diagnostics`` at buffers 0 / 1 / 5 arcmin for train / validation / test)
with the v3.1 presence labels.  This script produces the same 54 files per sample with the v3.2 presence labels overlaid.

How the code is reused (imported, not forked)
---------------------------------------------
The image run built these files with ``catalogue_assembly.assemble_sets``, which called the assembly v2 functions
``read_label_revision`` and ``revise_partition``.  The v3.2 equivalents were written once, in
``Runs/2026-11-29_model_ready_assembly_v3/scripts/build_assembly_v3.py`` (loaded here by path after its SHA-256 is checked
against the pinned value and against that run's own summary): ``read_label_tables`` (verifies the v3.2 FROZEN.json / receipts
and the v3.1 -> v3.2 label tables), ``overlay_partition_guarded`` (applies the change to one partition's ``y`` and
``diagnostics``) and ``writer_roundtrip_identical``.  The ID lists are not rebuilt: the published image catalogue inputs
(hash-verified against their own ``assembly_summary.json``) are the base, so every row, feature and cutout pointer is
carried over byte for byte.

Fail-closed gates (nothing is published unless all pass)
---------------------------------------------------------
1. The base files of each sample match the hashes in the image run's ``assembly_summary.json``; the split exports match too.
2. The assembly v3 outputs (the cross-check target) match their summary; the v3.2 receipts and label tables pass.
3. Per sample, partition and buffer: ``y`` / ``diagnostics`` equal the v3.1 labels before the overlay and the v3.2 labels
   after it; the diff against the base touches only presence, S3, the presence eligibility flag and the presence null
   reason, only on clumps in the v3.2 transition table, only null -> 1 (S3: 0 -> 1 / null -> 1).  ``mean_class``,
   ``binary_class``, the S0 / S1 labels and their eligibility flags are identical for every row.
4. ``X``, ``X_core``, ``ids`` and ``cutouts`` are byte-identical to the base (hash equality), so the rows are the same rows.
5. TRAIN / VALIDATION rows shared with assembly v3 are identical in every ``y``, ``diagnostics`` and ``X`` value.
6. Every changed clump of a partition gains presence eligibility (null -> 1), and the counts match the assembly's per-clump list.

Test partition: ``y_test_*`` and ``diagnostics_test_*`` are written by the same code path and are never displayed,
read back for any analysis or summarised (rows and file hashes only); a failed test-partition check re-raises with the message
withheld.  The membership reports below use only the train / validation partitions (test rows of the split master file are
dropped while reading).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parents[1]
IMG_RUN = ROOT / "Runs/2026-11-27_image_cutouts_v2"
IMG_OUT = IMG_RUN / "outputs"
ASM3_RUN = ROOT / "Runs/2026-11-29_model_ready_assembly_v3"
ASM3_OUT = ASM3_RUN / "outputs"
A3_BUILDER_SHA256 = "57b9d9439c66d93e9b24166109cd5a033e1ab9a7c852b3e9bd746ccfe8b57648"
A3_SUMMARY_SHA256 = "b6cb1d743e80301b766770a11f5e2558fe463103ef9a6b492710748bae4099df"
SAMPLES = ("A", "B", "C")
BUFFERS = (0, 1, 5)
SECTIONS = ("train", "validation", "test")
NON_TEST = ("train", "validation")
PREFIXES = ("X", "X_core", "ids", "cutouts", "y", "diagnostics")
UNCHANGED_PREFIXES = ("X", "X_core", "ids", "cutouts")


def stems():
    return [f"{section}_buffer_{b}arcmin" for b in BUFFERS for section in SECTIONS]


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


_A3 = None


def A3():
    """Assembly v3's builder module (which itself wraps the pinned assembly v2 builder), loaded by path after hash checks."""
    global _A3
    if _A3 is None:
        path = ASM3_RUN / "scripts/build_assembly_v3.py"
        got = _sha(path)
        require(got == A3_BUILDER_SHA256, f"{path} is not the pinned assembly v3 builder (sha256 {got})")
        recorded = json.loads((ASM3_OUT / "assembly_summary.json").read_text())["builder_and_test_sha256"]
        require(recorded.get(str(path.relative_to(ROOT))) == got, "assembly v3 summary records a different builder hash")
        spec = importlib.util.spec_from_file_location("assembly_v3_build_assembly_v3", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _A3 = module
    return _A3


def verify_assembly_v3_outputs() -> dict:
    a3 = A3()
    a2 = a3.A2()
    a2.verify_hash(ASM3_OUT / "assembly_summary.json", A3_SUMMARY_SHA256)
    summary = json.loads((ASM3_OUT / "assembly_summary.json").read_text())
    require(summary["status"] == "passed", "assembly v3 did not pass")
    for name, expected in {**summary["output_sha256"], **summary["report_files_sha256"]}.items():
        a2.verify_hash(ASM3_OUT / name, expected)
    return summary


def verify_base_sample(sample: str) -> dict:
    a2 = A3().A2()
    base = IMG_OUT / "catalogue_inputs" / sample
    summary = json.loads((base / "assembly_summary.json").read_text())
    expected = {f"{p}_{stem}.csv" for stem in stems() for p in PREFIXES}
    require(set(summary["output_sha256"]) == expected, f"sample {sample}: base inventory differs from the 54 expected files")
    on_disk = {p.name for p in base.iterdir() if p.name != ".DS_Store"}
    require(on_disk == expected | {"assembly_summary.json"}, f"sample {sample}: base folder has unexpected files")
    for name, sha in summary["output_sha256"].items():
        a2.verify_hash(base / name, sha)
    for name, sha in summary["split_exports_sha256"].items():
        a2.verify_hash(IMG_OUT / "splits" / sample / name, sha)
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# build one sample
# ----------------------------------------------------------------------------------------------------------------------
def build_sample(sample: str, stage: Path, labels31: dict, labels32: dict, changed_by_cell: dict, base_summary: dict) -> dict:
    a3 = A3()
    a2 = a3.A2()
    base = IMG_OUT / "catalogue_inputs" / sample
    stage.mkdir(parents=True)
    for name in base_summary["output_sha256"]:
        shutil.copyfile(base / name, stage / name)
    roundtrip = {stem: a3.writer_roundtrip_identical(stage, stem) for stem in stems()}
    require(all(roundtrip.values()), f"sample {sample}: the CSV writer does not reproduce the base y / diagnostics bytes")
    counts = {stem: a3.overlay_partition_guarded(stage, stem, labels31, labels32, changed_by_cell) for stem in stems()}
    hashes = {name: _sha(stage / name) for name in sorted(base_summary["output_sha256"])}
    for stem in stems():
        for prefix in UNCHANGED_PREFIXES:
            name = f"{prefix}_{stem}.csv"
            require(hashes[name] == base_summary["output_sha256"][name], f"sample {sample}: unchanged file drift: {name}")
    # the partition row sets are the base row sets
    for stem in stems():
        ids = a2.read_csv(stage / f"ids_{stem}.csv").clump_id
        require(len(ids) == counts[stem]["rows"], f"sample {sample} {stem}: row count drift" if not stem.startswith("test_")
                else "test partition row count check failed (details withheld)")
    # buffers: validation / test identical across buffers, training nested
    for cell in a2.CELLS:
        for section in ("validation", "test"):
            ref = counts[f"{section}_buffer_0arcmin"]["changed_ids"][cell]
            require(all(counts[f"{section}_buffer_{b}arcmin"]["changed_ids"][cell] == ref for b in BUFFERS),
                    f"sample {sample}: changed clumps differ between buffers" if section == "validation" else "buffer consistency check failed")
        train = [set(counts[f"train_buffer_{b}arcmin"]["changed_ids"][cell]) for b in BUFFERS]
        require(train[2] <= train[1] <= train[0], f"sample {sample} cell {cell}: changed training clumps are not nested")
    return {"counts": counts, "hashes": hashes, "roundtrip": roundtrip}


def cross_check_with_assembly_v3(sample: str, stage: Path) -> dict:
    """TRAIN / VALIDATION only: rows present in both the sample and assembly v3 are identical in every y, diagnostics and X value."""
    a2 = A3().A2()
    result = {}
    for stem in stems():
        section = stem.split("_buffer_")[0]
        if section not in NON_TEST:
            continue
        ids_s = a2.read_csv(stage / f"ids_{stem}.csv").clump_id
        ids_a = a2.read_csv(ASM3_OUT / f"ids_{stem}.csv").clump_id
        common = ids_s[ids_s.isin(set(ids_a))].tolist()
        compared = {}
        for prefix in ("y", "diagnostics"):
            s = a2.keyed(a2.read_csv(stage / f"{prefix}_{stem}.csv"), stem)
            a = a2.keyed(a2.read_csv(ASM3_OUT / f"{prefix}_{stem}.csv"), stem)
            require(list(s.columns) == list(a.columns), f"{sample} {stem}: {prefix} columns differ from assembly v3")
            require(s.loc[common].equals(a.loc[common]), f"{sample} {stem}: shared {prefix} rows differ from assembly v3")
            compared[prefix] = len(common)
        for prefix in ("X", "X_core"):
            s = a2.read_csv(stage / f"{prefix}_{stem}.csv")
            a = a2.read_csv(ASM3_OUT / f"{prefix}_{stem}.csv")
            s.index = ids_s.tolist()
            a.index = ids_a.tolist()
            require(s.loc[common].equals(a.loc[common]), f"{sample} {stem}: shared {prefix} rows differ from assembly v3")
            compared[prefix] = len(common)
        result[stem] = {"rows_in_sample": len(ids_s), "rows_in_assembly_v3": len(ids_a), "rows_compared": len(common),
                        "identical_in": sorted(compared)}
    return result


# ----------------------------------------------------------------------------------------------------------------------
# reports (train / validation only)
# ----------------------------------------------------------------------------------------------------------------------
def read_master_non_test(columns) -> pd.DataFrame:
    """``master_split_v2.csv`` (geometry and inclusion flags, no labels), keeping only train / validation parents; test rows are
    dropped chunk by chunk and never accumulated."""
    keep = []
    use = list(dict.fromkeys(["clump_id", "spatial_section", *columns]))
    for chunk in pd.read_csv(IMG_OUT / "splits/master_split_v2.csv", usecols=use, dtype=str, keep_default_na=False, chunksize=4000):
        keep.append(chunk[chunk.spatial_section.isin(NON_TEST)])
    return pd.concat(keep, ignore_index=True).set_index("clump_id")


def membership_reports(stage_root: Path, results: dict, changed_by_cell: dict) -> tuple:
    a2 = A3().A2()
    columns = [f"exclusion_reason_{s}_buffer_{b}arcmin" for s in SAMPLES for b in BUFFERS] + [f"reason_{s}" for s in SAMPLES]
    master = read_master_non_test(columns)
    rows, reasons = [], []
    for cell in a2.CELLS:
        transitions = changed_by_cell[cell]
        for sample in SAMPLES:
            for buffer in BUFFERS:
                for section in NON_TEST:
                    stem = f"{section}_buffer_{buffer}arcmin"
                    in_partition = sorted(c for c in transitions if c in master.index and master.at[c, "spatial_section"] == section)
                    ids = set(a2.read_csv(stage_root / sample / f"ids_{stem}.csv").clump_id)
                    in_sample = [c for c in in_partition if c in ids]
                    not_in = [c for c in in_partition if c not in ids]
                    require(ids & transitions == set(in_sample), f"{sample} {stem}: a sample clump with a transition lies outside its partition")
                    c = results[sample]["counts"][stem]["cells"][cell]
                    require(c["presence_null_to_1"] == len(in_sample), f"{sample} {stem} cell {cell}: gained eligibility differs from the clumps in the sample")
                    rows.append({
                        "cell": cell, "sample": sample, "buffer_arcmin": buffer, "partition": section,
                        "transition_clumps_in_partition_by_centre_rule": len(in_partition),
                        "in_image_sample": len(in_sample), "not_in_image_sample": len(not_in),
                        "gain_presence_eligibility": c["presence_null_to_1"],
                        "s3_0_to_1": c["s3_0_to_1"], "s3_null_to_1": c["s3_null_to_1"],
                        "presence_eligible_v3_1": c["presence_v3_1"]["eligible"], "presence_eligible_v3_2": c["presence_v3_2"]["eligible"],
                        "presence_one_v3_1": c["presence_v3_1"]["one"], "presence_one_v3_2": c["presence_v3_2"]["one"],
                        "presence_zero": c["presence_v3_2"]["zero"],
                        "presence_null_v3_1": c["presence_v3_1"]["null"], "presence_null_v3_2": c["presence_v3_2"]["null"],
                        "partition_rows": c["presence_v3_1"]["eligible"] + c["presence_v3_1"]["null"],
                    })
                    tally = {}
                    for clump in not_in:
                        reason = master.at[clump, f"exclusion_reason_{sample}_buffer_{buffer}arcmin"]
                        if reason.startswith("image_coverage_rule"):
                            reason = f"{reason} ({master.at[clump, f'reason_{sample}']})"
                        tally[reason] = tally.get(reason, 0) + 1
                    for reason, n in sorted(tally.items()):
                        reasons.append({"cell": cell, "sample": sample, "buffer_arcmin": buffer, "partition": section, "reason": reason, "n": n})
    return pd.DataFrame(rows), pd.DataFrame(reasons, columns=["cell", "sample", "buffer_arcmin", "partition", "reason", "n"])


# ----------------------------------------------------------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------------------------------------------------------
def assemble(output: Path = RUN / "outputs") -> dict:
    a3 = A3()
    a2 = a3.A2()
    output = output.resolve()
    require(not output.is_relative_to(ROOT / "Runs") or output.is_relative_to(RUN), f"Output must be outside historical runs: {output}")
    require(output != RUN, f"Output cannot replace the run directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    asm3 = verify_assembly_v3_outputs()
    labels31, labels32, changed_by_cell, receipt_hashes, config = a3.read_label_tables()
    base_summaries = {s: verify_base_sample(s) for s in SAMPLES}
    with tempfile.TemporaryDirectory(prefix=".catalogue_inputs_v3_2_", dir=output.parent) as temporary:
        work = Path(temporary)
        stage = work / "outputs"
        stage_inputs = stage / "catalogue_inputs"
        stage_inputs.mkdir(parents=True)
        results, cross = {}, {}
        for sample in SAMPLES:
            results[sample] = build_sample(sample, stage_inputs / sample, labels31, labels32, changed_by_cell, base_summaries[sample])
            cross[sample] = cross_check_with_assembly_v3(sample, stage_inputs / sample)
        by_sample, not_in_sample = membership_reports(stage_inputs, results, changed_by_cell)
        by_sample.to_csv(stage / "transition_clumps_in_image_samples_train_validation.csv", index=False)
        not_in_sample.to_csv(stage / "transition_clumps_not_in_image_samples_train_validation.csv", index=False)

        builder_hashes = {str(p.relative_to(ROOT)): _sha(p) for p in (
            Path(__file__).resolve(), *sorted((RUN / "tests").glob("*.py")), *sorted(p for p in (RUN / "scripts").glob("*.py") if p.resolve() != Path(__file__).resolve()),
            ASM3_RUN / "scripts/build_assembly_v3.py", a3.V2_RUN / "scripts/build_assembly_v2.py")}
        for sample in SAMPLES:
            counts = results[sample]["counts"]
            rows_by_partition = {}
            for stem in stems():
                section = stem.split("_buffer_")[0]
                if section == "test":
                    rows_by_partition[stem] = {"rows": counts[stem]["rows"], "test_label_counts": "withheld by design (rows only)"}
                else:
                    rows_by_partition[stem] = {"rows": counts[stem]["rows"], "presence_changes": {
                        cell: {k: counts[stem]["cells"][cell][k] for k in ("presence_null_to_1", "s3_0_to_1", "s3_null_to_1")} for cell in a2.CELLS},
                        "targets": {f"cell_{cell}_presence": {"v3_1": counts[stem]["cells"][cell]["presence_v3_1"],
                                                               "v3_2": counts[stem]["cells"][cell]["presence_v3_2"]} for cell in a2.CELLS}
                        | {f"cell_{cell}_{task}": {"eligible": counts[stem]["cells"][cell][key], "unchanged_from_base": True}
                           for cell in a2.CELLS for task, key in (("mean_class_regression", "mean_class_eligible"), ("binary_class", "binary_class_eligible"))}}
            summary = {
                "sample": sample, "n_files": len(results[sample]["hashes"]),
                "formats": "assembly v3 (assembly v2 file set, v3.2 presence labels): y and diagnostics changed, X / X_core / ids / cutouts byte-identical to the v3.1 image catalogue inputs",
                "base_catalogue_inputs": {
                    "path": f"Runs/2026-11-27_image_cutouts_v2/outputs/catalogue_inputs/{sample}",
                    "assembly_summary_sha256": _sha(IMG_OUT / "catalogue_inputs" / sample / "assembly_summary.json"),
                    "output_sha256": base_summaries[sample]["output_sha256"],
                },
                "split_exports_sha256": base_summaries[sample]["split_exports_sha256"],
                "rows_by_partition": rows_by_partition,
                "added_diagnostics_columns_per_cell": list(a3.CC_COUNTS),
                "revised_label_input_sha256": receipt_hashes["v3_2"],
                "v3_1_label_input_sha256": receipt_hashes["v3_1"],
                "presence_policy": "Policies/yso_classification_policy_v3_2.md (signed off 2026-11-29)",
                "assembly_v3_summary_sha256": A3_SUMMARY_SHA256,
                "builder_sha256": builder_hashes,
                "output_sha256": results[sample]["hashes"],
                "checks": {
                    "writer_reproduces_base_y_and_diagnostics_bytes": all(results[sample]["roundtrip"].values()),
                    "unchanged_files_byte_identical_to_base": True,
                    "changes_only_on_v3_2_transition_clumps_and_only_null_to_1": True,
                    "mean_class_binary_class_s0_s1_and_their_eligibility_identical_to_base_all_rows": True,
                    "train_validation_rows_shared_with_assembly_v3_identical": cross[sample],
                },
                "test_label_policy": "y_test_* and diagnostics_test_* were written by the same code path; never printed, read back into an "
                                     "analysis or summarised (rows and file hashes only)",
            }
            (stage_inputs / sample / "assembly_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        build_summary = {
            "status": "passed",
            "samples": {s: {"assembly_summary_sha256": _sha(stage_inputs / s / "assembly_summary.json"), "n_files": 55} for s in SAMPLES},
            "assembly_v3_summary_sha256": A3_SUMMARY_SHA256,
            "report_files_sha256": {n: _sha(stage / n) for n in ("transition_clumps_in_image_samples_train_validation.csv",
                                                                  "transition_clumps_not_in_image_samples_train_validation.csv")},
            "builder_sha256": builder_hashes,
        }
        (stage / "build_summary.json").write_text(json.dumps(build_summary, indent=2) + "\n")
        a2.publish(stage, output)
    return build_summary


def finalize(output: Path, tests_log: Path) -> None:
    """Attach the test log and write ``provenance.json`` over every output file."""
    a2 = A3().A2()
    output = output.resolve()
    build = json.loads((output / "build_summary.json").read_text())
    for sample in SAMPLES:
        folder = output / "catalogue_inputs" / sample
        a2.verify_hash(folder / "assembly_summary.json", build["samples"][sample]["assembly_summary_sha256"])
        for name, sha in json.loads((folder / "assembly_summary.json").read_text())["output_sha256"].items():
            a2.verify_hash(folder / name, sha)
    for name, sha in build["report_files_sha256"].items():
        a2.verify_hash(output / name, sha)
    target = output / "tests.log"
    require(not target.exists(), "tests.log already exists in the outputs; outputs are never overwritten")
    shutil.copyfile(tests_log, target)
    files = {str(p.relative_to(output)): _sha(p) for p in sorted(output.rglob("*")) if p.is_file() and p.name not in ("provenance.json", ".DS_Store")}
    provenance = {"run": RUN.name, "date": "2026-11-29", "python": sys.version, "platform": platform.platform(),
                  "pandas": pd.__version__, "numpy": np.__version__, "code_hashes_sha256": build["builder_sha256"],
                  "output_hashes_sha256_relative_to_outputs": files}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=RUN / "outputs")
    parser.add_argument("--finalize", type=Path, metavar="TESTS_LOG", help="attach a captured pytest log and write provenance.json")
    args = parser.parse_args()
    if args.finalize:
        finalize(args.output_dir, args.finalize)
        print(json.dumps({"status": "finalized"}))
        return
    summary = assemble(args.output_dir)
    print(json.dumps({"status": summary["status"], "samples": list(summary["samples"])}, indent=2))


if __name__ == "__main__":
    main()
