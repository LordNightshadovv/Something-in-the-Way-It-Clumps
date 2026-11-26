#!/usr/bin/env python3
"""Assemble revised v3.1 presence targets over the frozen v1 model-ready partitions."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parents[1]
V1 = ROOT / "Runs/2026-11-15_model_ready_assembly_v1"
V1_SUMMARY_HASH = "2fcf192c12a4401b86ca647710f134fcc2163762cd7ea76e2b1eb8446fd6ae4e"
OLD_LABELS = ROOT / "Runs/2026-11-10_presence_label_v3/outputs"
NEW_LABELS = ROOT / "Runs/2026-11-21_presence_label_v3_1/outputs"
BUFFERS = (0, 1, 5)
SECTIONS = ("train", "validation", "test")
CELLS = "ABCD"
STEMS = tuple(f"{section}_buffer_{buffer}arcmin" for buffer in BUFFERS for section in SECTIONS)
OUTPUT_PREFIXES = ("X", "X_core", "ids", "cutouts", "y", "diagnostics")
EXPECTED_SPLIT_DELTAS = {"train": 2, "validation": 6, "test": 5}
PRESENCE = "has_detected_yso"
S3 = "has_detected_yso_s3_no_conflict_exclusion"
REASON = "presence_null_reason"
NO_EVIDENCE = "insufficient_evidence_no_glimpse_wise"
GW_COUNT = "N_glimpse_allwise_associated_detections"
V3_COUNTS = (
    "N_possible_yso_unresolved", "N_conflict_entities", "N_ukidss_only_entities",
    "N_bright_orphan_ukidss_ks12", "N_I", "N_II", "N_YSO", "N_YSO_held_native",
)
HISTORICAL_ALTS = ("has_detected_yso_s0_strict_ukidss", "has_detected_yso_s1_ks12")
REVISED_COUNTS = (
    "N_glimpse_i_associated_detections", "N_allwise_associated_detections",
    "N_ukidss_associated_detections", GW_COUNT, "N_glimpse_allwise_linked_entities",
)
LABEL_VALUES = (PRESENCE, "mean_class", "binary_class", *HISTORICAL_ALTS, S3)
FROZEN_SCHEMA = {"clump_id", REASON, *V3_COUNTS, *LABEL_VALUES}
TASK_COLUMNS = {
    "presence": (PRESENCE, "eligible_presence"),
    "mean_class_regression": ("mean_class", "eligible_mean_class_regression"),
    "binary_class": ("binary_class", "eligible_binary_class"),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_hash(path: Path, expected: str) -> None:
    require(path.is_file(), f"Recorded file missing: {path}")
    require(sha256(path) == expected, f"Recorded hash drift: {path}")


def read_csv(path: Path) -> pd.DataFrame:
    # Preserve text tokens, including mean-class precision and empty target values.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def keyed(frame: pd.DataFrame, where: str) -> pd.DataFrame:
    require("clump_id" in frame, f"{where}: missing clump_id")
    require(frame.clump_id.ne("").all() and frame.clump_id.notna().all(), f"{where}: missing ID")
    require(frame.clump_id.is_unique, f"{where}: duplicate ID")
    return frame.set_index("clump_id")


def require_equal(actual: pd.Series, expected: pd.Series, where: str, *, numeric: bool = False) -> None:
    require(actual.index.equals(expected.index), f"{where}: ID order differs")
    different = actual.ne(expected)
    for clump_id, value, prior in zip(actual.index[different], actual[different], expected[different]):
        if numeric and value and prior:
            try:
                parsed = Decimal(value)
                if parsed.is_finite() and parsed == Decimal(prior):
                    continue
            except InvalidOperation:
                pass
        raise ValueError(f"{where}: value for clump {clump_id} is {value!r}; expected {prior!r}")


def verify_revised_cell(frozen: pd.DataFrame, revised: pd.DataFrame, cell: str) -> tuple[pd.DataFrame, set[str]]:
    where = f"Cell {cell}"
    require(set(frozen.columns) == FROZEN_SCHEMA, f"{where}: unexpected frozen v3 label schema")
    require(set(revised.columns) == FROZEN_SCHEMA.union(REVISED_COUNTS), f"{where}: unexpected v3.1 label schema")
    old = keyed(frozen, f"{where} frozen v3")
    new = keyed(revised, f"{where} revised v3.1")
    require(set(old.index) == set(new.index), f"{where}: parent ID universe drift")
    new = new.loc[old.index]

    for column in ("mean_class", "binary_class", *HISTORICAL_ALTS, *V3_COUNTS):
        require_equal(new[column], old[column], f"{where} frozen→revised {column}", numeric=True)

    for column in REVISED_COUNTS:
        require(new[column].str.fullmatch(r"[0-9]+").all(), f"{where}: invalid count {column}")
    counts = new[list(REVISED_COUNTS)].astype("int64")
    require(
        counts[GW_COUNT].eq(counts[REVISED_COUNTS[0]] + counts[REVISED_COUNTS[1]]).all(),
        f"{where}: combined GLIMPSE/AllWISE count disagrees with survey counts",
    )
    no_detections = counts[GW_COUNT].eq(0)
    zeros = {"0", "0.0"}
    changed = no_detections & old[PRESENCE].isin(zeros)
    require(no_detections.equals(changed), f"{where}: a no-detection clump lacks the expected frozen primary zero")
    s3_changed = no_detections & old[S3].isin(zeros)
    require(s3_changed.equals(changed), f"{where}: S3 and primary affected ID sets differ")
    require_equal(new[PRESENCE], old[PRESENCE].mask(changed, ""), f"{where} expected revised {PRESENCE}", numeric=True)
    require_equal(new[S3], old[S3].mask(s3_changed, ""), f"{where} expected revised {S3}", numeric=True)
    require_equal(new[REASON], old[REASON].mask(changed, NO_EVIDENCE), f"{where} expected revised {REASON}")
    return new, set(new.index[changed])


def verify_revision_receipt() -> tuple[dict, dict[str, str]]:
    receipt_path = NEW_LABELS / "provenance.json"
    receipt = json.loads(receipt_path.read_text())
    require(receipt["run"] == NEW_LABELS.parent.name and receipt["cells"] == list(CELLS),
            "Revised label receipt does not cover the required run and cells")
    config_path = NEW_LABELS.parent / "config.json"
    verification_path = NEW_LABELS / "verification.json"
    required_inputs = (
        config_path, ROOT / "Policies/yso_classification_policy_v3_1.md", OLD_LABELS / "provenance.json",
        NEW_LABELS.parent / "scripts/presence_label.py", NEW_LABELS.parent / "tests/test_presence_label.py",
        *(OLD_LABELS / f"cell_{cell}_presence_labels.csv" for cell in CELLS),
    )
    required_outputs = (verification_path, *(NEW_LABELS / f"cell_{cell}_presence_labels.csv" for cell in CELLS))
    hashes = {str(receipt_path.relative_to(ROOT)): sha256(receipt_path)}
    for field, paths in (("input_hashes_sha256", required_inputs), ("output_hashes_sha256", required_outputs)):
        recorded = receipt[field]
        require(all(str(path.relative_to(ROOT)) in recorded for path in paths),
                f"Revised label receipt is missing required paths in {field}")
        for name, expected in recorded.items():
            verify_hash(ROOT / name, expected)
            hashes[name] = expected
    verification = json.loads(verification_path.read_text())
    require(verification["status"] == "all_match" and set(verification["cells"]) == set(CELLS),
            "Revised label verification did not pass for all cells")
    return json.loads(config_path.read_text()), hashes


def read_label_revision() -> tuple[dict[str, pd.DataFrame], set[str], dict[str, str]]:
    config, hashes = verify_revision_receipt()
    labels = {}
    affected = {}
    expected_ids = set(config["expected_zero_to_null_clump_ids"])
    require(len(expected_ids) == sum(EXPECTED_SPLIT_DELTAS.values()), "Expected revision scope disagrees with the partition deltas")
    for cell in CELLS:
        filename = f"cell_{cell}_presence_labels.csv"
        labels[cell], affected[cell] = verify_revised_cell(read_csv(OLD_LABELS / filename), read_csv(NEW_LABELS / filename), cell)
        require(affected[cell] == expected_ids, f"Cell {cell}: revised ID set disagrees with the independently enumerated IDs")
        expected_counts = config["expected_counts"][cell]
        for label, key in (("1", "has_1"), ("0", "has_0"), ("", "null")):
            observed = labels[cell][PRESENCE].isin([label, label + ".0"] if label else [""]).sum()
            require(observed == expected_counts[key], f"Cell {cell}: revised {key} count differs from config")
    return labels, affected["A"], hashes


def rebuild_frozen_assembly(stage: Path) -> dict:
    summary_path = V1 / "outputs/assembly_summary.json"
    verify_hash(summary_path, V1_SUMMARY_HASH)
    summary = json.loads(summary_path.read_text())
    for key in ("verified_input_sha256", "fingerprinted_context_sha256", "builder_and_test_sha256"):
        for name, expected in summary[key].items():
            verify_hash(ROOT / name, expected)
    expected_files = {f"{prefix}_{stem}.csv" for stem in STEMS for prefix in OUTPUT_PREFIXES}
    require(set(summary["output_sha256"]) == expected_files, "Frozen assembly CSV inventory differs")
    for name, expected in summary["output_sha256"].items():
        verify_hash(V1 / "outputs" / name, expected)
    subprocess.run(
        [sys.executable, str(V1 / "scripts/build_assembly.py"), "--output-dir", str(stage)],
        check=True, stdout=subprocess.DEVNULL,
    )
    verify_hash(stage / "assembly_summary.json", V1_SUMMARY_HASH)
    for name, expected in summary["output_sha256"].items():
        verify_hash(stage / name, expected)
    return summary


def revise_partition(stage: Path, stem: str, labels: dict[str, pd.DataFrame], affected: set[str], frozen_counts: dict) -> dict:
    ids = keyed(read_csv(stage / f"ids_{stem}.csv"), stem).index
    y_path = stage / f"y_{stem}.csv"
    diagnostics_path = stage / f"diagnostics_{stem}.csv"
    y = keyed(read_csv(y_path), stem)
    diagnostics = keyed(read_csv(diagnostics_path), stem)
    require(ids.equals(y.index) and ids.equals(diagnostics.index), f"{stem}: partition sidecars are misaligned")
    require(len(ids) == frozen_counts["rows"], f"{stem}: row count drift")
    changed = ids.intersection(affected)
    section = stem.split("_buffer_", maxsplit=1)[0]
    require(len(changed) == EXPECTED_SPLIT_DELTAS[section], f"{stem}: unexpected affected ID count")
    counts = {"rows": len(ids), "zero_to_null_clump_ids": changed.tolist(), "targets": {}}
    added_diagnostics = {}
    for cell in CELLS:
        prefix = f"cell_{cell}__"
        revised = labels[cell].loc[ids]
        for label, sensitivity in ((PRESENCE, "presence"), (S3, "s3")):
            column = prefix + label
            require(y.loc[changed, column].isin(["0", "0.0"]).all(), f"{stem} {column}: stale frozen zeros")
            y.loc[changed, column] = ""
            require_equal(y[column], revised[label], f"{stem} {column}", numeric=True)
            counts["targets"][f"cell_{cell}_{sensitivity}_transitions"] = {"zero_to_null": len(changed)}
        y.loc[changed, prefix + "eligible_presence"] = "False"
        diagnostics.loc[changed, prefix + REASON] = revised.loc[changed, REASON]
        require_equal(diagnostics[prefix + REASON], revised[REASON], f"{stem} cell {cell} null reasons")
        for column in REVISED_COUNTS:
            added_diagnostics[prefix + column] = revised[column]
        for task, (label, mask) in TASK_COLUMNS.items():
            target = y[prefix + label]
            eligible = target.ne("")
            require_equal(y[prefix + mask], eligible.map({True: "True", False: "False"}), f"{stem} {prefix}{mask}")
            key = f"cell_{cell}_{task}"
            old = frozen_counts["targets"][key]
            new = {"eligible": int(eligible.sum()), "null": int((~eligible).sum())}
            expected_delta = len(changed) if task == "presence" else 0
            require(new["eligible"] == old["eligible"] - expected_delta, f"{stem} {key}: eligibility drift")
            if task == "presence":
                new["one"] = int(target.isin(["1", "1.0"]).sum())
                new["zero"] = int(target.isin(["0", "0.0"]).sum())
                require(new["one"] + new["zero"] == new["eligible"], f"{stem} {key}: non-binary presence target")
            counts["targets"][key] = {"v1": old, "v2": new}
        for label in ("mean_class", "binary_class", *HISTORICAL_ALTS):
            require_equal(y[prefix + label], revised[label], f"{stem} {prefix}{label}", numeric=True)
        for column in V3_COUNTS:
            require_equal(diagnostics[prefix + column], revised[column], f"{stem} {prefix}{column}", numeric=True)

    y.to_csv(y_path)
    pd.concat([diagnostics, pd.DataFrame(added_diagnostics, index=ids)], axis=1).to_csv(diagnostics_path)
    return counts


def publish(stage: Path, output: Path) -> None:
    if output.exists():
        require(output.is_dir(), f"Output path is not a directory: {output}")
        current = {p.name for p in output.iterdir()}
        if current:
            expected = {p.name for p in stage.iterdir()}
            require(current == expected, f"Existing output has a different inventory: {output}; use a fresh output directory")
            for path in stage.iterdir():
                verify_hash(output / path.name, sha256(path))
            return
    stage.replace(output)


def assemble(output: Path = RUN / "outputs") -> dict:
    output = output.resolve()
    require(not output.is_relative_to(ROOT / "Runs") or output.is_relative_to(RUN),
            f"Output must be outside historical runs: {output}")
    require(output != RUN, f"Output cannot replace the run directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".assembly_v2_", dir=output.parent) as temporary:
        stage = Path(temporary) / "outputs"
        frozen = rebuild_frozen_assembly(stage)
        labels, affected, revised_hashes = read_label_revision()
        counts = {stem: revise_partition(stage, stem, labels, affected, frozen["rows_by_partition"][stem]) for stem in STEMS}
        for buffer in BUFFERS:
            split_ids = [set(counts[f"{section}_buffer_{buffer}arcmin"]["zero_to_null_clump_ids"]) for section in SECTIONS]
            require(set.union(*split_ids) == affected, f"Buffer {buffer}: not every revised clump is in the exports")
            for section in SECTIONS:
                require(counts[f"{section}_buffer_{buffer}arcmin"]["zero_to_null_clump_ids"] ==
                        counts[f"{section}_buffer_0arcmin"]["zero_to_null_clump_ids"],
                        f"Buffer {buffer}: affected {section} IDs differ from buffer 0")

        output_hashes = {name: sha256(stage / name) for name in sorted(frozen["output_sha256"])}
        for stem in STEMS:
            for prefix in ("X", "X_core", "ids", "cutouts"):
                name = f"{prefix}_{stem}.csv"
                require(output_hashes[name] == frozen["output_sha256"][name], f"Unchanged CSV drift: {name}")
        summary = {
            "status": "passed",
            "parent_rows": frozen["parent_rows"],
            "feature_count": frozen["feature_count"],
            "feature_columns": frozen["feature_columns"],
            "core_feature_columns": frozen["core_feature_columns"],
            "lineage": {
                "frozen_assembly": str(V1.relative_to(ROOT)),
                "frozen_assembly_manifest_sha256": V1_SUMMARY_HASH,
                "revised_labels": str(NEW_LABELS.parent.relative_to(ROOT)),
                "revised_label_input_sha256": revised_hashes,
                "historical_alternatives": list(HISTORICAL_ALTS),
                "revised_alternative": S3,
                "revised_presence_null_reason": NO_EVIDENCE,
            },
            "affected_parent_ids": [clump_id for clump_id in labels["A"].index if clump_id in affected],
            "rows_by_partition": counts,
            "builder_and_test_sha256": {
                str(path.relative_to(ROOT)): sha256(path)
                for path in (Path(__file__), *sorted((RUN / "tests").glob("*.py")))
            },
            "output_sha256": output_hashes,
        }
        (stage / "assembly_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        publish(stage, output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUN / "outputs")
    args = parser.parse_args()
    summary = assemble(args.output_dir)
    print(json.dumps({"status": summary["status"], "csv_count": len(summary["output_sha256"]),
                      "revised_clump_ids": summary["affected_parent_ids"]}, indent=2))


if __name__ == "__main__":
    main()
