#!/usr/bin/env python3
"""Model-ready assembly v3: the signed-off v3.2 presence labels laid over the assembly v2 partitions.

What this does
--------------
Assembly v2 (``Runs/2026-11-21_model_ready_assembly_v2``) carries the v3.1 presence labels over the frozen v1 partitions.
v3.2 (``Runs/2026-11-28_presence_label_v3_2``, signed off and frozen on 2026-11-29) changes the presence rule for clumps
whose only evidence is a count-eligible ``classification_conflict_class`` entity: presence null -> 1.  This script
reproduces v2's 54 CSVs (same names, same rows, same features) and overlays exactly that change.

How v2's code is reused (imported, not forked)
----------------------------------------------
``build_assembly_v2.py`` is loaded by path (its SHA-256 is pinned below and read back from v2's own summary) and used for
``read_label_revision`` (verifies the v3.1 receipts and returns the v3.1 label tables), ``assemble`` (rebuilds assembly v2
from the frozen v1 assembly into a scratch directory so that the published v2 is shown to reproduce), and its helpers
(``read_csv``, ``keyed``, ``require``, ``require_equal``, ``verify_hash``, ``sha256``, ``publish`` and the column
constants).  The new code here is the v3.2 equivalent of ``verify_revision_receipt`` / ``verify_revised_cell`` /
``revise_partition``: ``verify_v32_receipt`` (checks ``FROZEN.json`` and ``provenance.json`` of the v3.2 run),
``verify_v32_cell`` (v3.1 -> v3.2 label tables, only the transition clumps, only null -> 1) and ``overlay_partition``.

Fail-closed gates (nothing is published unless every one passes)
-----------------------------------------------------------------
1. v2 published outputs match v2's summary hashes, and a fresh rebuild of v2 reproduces them byte for byte.
2. v3.2 run: ``FROZEN.json`` hashes (every file of outputs/, scripts/, tests/, config.json and the policy), provenance
   hashes and ``verification.json`` status.
3. v3.1 -> v3.2 label tables: every column except presence, its null reason and S3 is identical as text; only the clumps in
   ``v3_1_to_v3_2_transitions_by_clump.csv`` change, and only null -> 1 (S3: 0 -> 1 or null -> 1); the 13 UKIDSS-only
   clumps stay null; counts equal the v3.2 config.
4. Per partition, cell and buffer: the staged v2 files equal the v3.1 labels before the overlay and the v3.2 labels after;
   the diff against the v2 files touches only presence, S3, the presence eligibility flag and the presence null reason, only
   on transition clumps; ``mean_class``, ``binary_class``, the historical S0 / S1 labels and their eligibility flags are
   identical for every row.
5. The 36 ``X``, ``X_core``, ``ids`` and ``cutouts`` files are byte-identical to v2.
6. Presence counts move exactly by the number of changed clumps (eligible and ones up, nulls down, zeros unchanged), buffers
   are nested, and the changed clumps per cell, summed over partitions and the clumps in no partition, equal the v3.2 total.

Test partition: ``y_test_*`` and ``diagnostics_test_*`` are written by the same code path.  They are never printed or
summarised; the summary keeps row counts and file hashes only, and a failed test-partition check re-raises with its
message withheld.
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
V2_RUN = ROOT / "Runs/2026-11-21_model_ready_assembly_v2"
V2_OUT = V2_RUN / "outputs"
V2_BUILDER_SHA256 = "2cec3b9c01a00ce25ff595e37c2ca826ac2d16b78e6ba9cf3a388e05c164f835"
V2_SUMMARY_SHA256 = "93ab5cc9952fdafa8d4d4f95c4742b303f4da57126a0f0c1615628b63ad618de"   # also pinned by the week-9 loader
V32_RUN = ROOT / "Runs/2026-11-28_presence_label_v3_2"
V32_OUT = V32_RUN / "outputs"
TRANSITIONS = "v3_1_to_v3_2_transitions_by_clump.csv"
CC_COUNTS = (
    "N_conflict_class_entities", "N_conflict_class_eligible_entities", "N_conflict_other_entities", "N_YSO_presence",
)
V31_NULL_REASONS = ("conflict", "possible_yso_unresolved;conflict")
PRESENCE_ELIGIBLE = "eligible_presence"
ELIGIBILITY_UNCHANGED = ("eligible_mean_class_regression", "eligible_binary_class")


# ----------------------------------------------------------------------------------------------------------------------
# v2 builder, imported by path
# ----------------------------------------------------------------------------------------------------------------------
def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_A2 = None


def A2():
    """``build_assembly_v2.py``, loaded by path after its hash is checked against the pinned and recorded values."""
    global _A2
    if _A2 is None:
        path = V2_RUN / "scripts/build_assembly_v2.py"
        got = _sha(path)
        if got != V2_BUILDER_SHA256:
            raise ValueError(f"{path} is not the pinned assembly v2 builder (sha256 {got})")
        recorded = json.loads((V2_OUT / "assembly_summary.json").read_text())["builder_and_test_sha256"]
        if recorded.get(str(path.relative_to(ROOT))) != got:
            raise ValueError("assembly v2 summary records a different builder hash")
        spec = importlib.util.spec_from_file_location("assembly_v2_build_assembly_v2", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _A2 = module
    return _A2


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


# ----------------------------------------------------------------------------------------------------------------------
# gate 1: assembly v2 as published, and as rebuilt
# ----------------------------------------------------------------------------------------------------------------------
def verify_v2_published() -> dict:
    a2 = A2()
    summary_path = V2_OUT / "assembly_summary.json"
    a2.verify_hash(summary_path, V2_SUMMARY_SHA256)
    summary = json.loads(summary_path.read_text())
    expected_files = {f"{prefix}_{stem}.csv" for stem in a2.STEMS for prefix in a2.OUTPUT_PREFIXES}
    require(set(summary["output_sha256"]) == expected_files, "assembly v2 CSV inventory differs from the 54 expected files")
    on_disk = {p.name for p in V2_OUT.iterdir() if p.name != ".DS_Store"}
    require(on_disk == expected_files | {"assembly_summary.json"}, "assembly v2 output folder has unexpected files")
    for name, expected in summary["output_sha256"].items():
        a2.verify_hash(V2_OUT / name, expected)
    return summary


def rebuild_v2_matches_published(scratch: Path, summary: dict) -> dict:
    """Rebuild assembly v2 from the frozen v1 assembly with v2's own ``assemble`` and require byte equality."""
    a2 = A2()
    target = scratch / "v2_rebuild"
    if target.exists():
        shutil.rmtree(target)
    rebuilt = a2.assemble(target)
    require(rebuilt == summary, "rebuilt assembly v2 summary differs from the published one")
    require((target / "assembly_summary.json").read_bytes() == (V2_OUT / "assembly_summary.json").read_bytes(),
            "rebuilt assembly v2 summary bytes differ from the published file")
    for name, expected in summary["output_sha256"].items():
        require(_sha(target / name) == expected, f"rebuilt assembly v2 differs from the published file {name}")
    shutil.rmtree(target)
    return {"files_compared": len(summary["output_sha256"]) + 1, "all_identical": True}


# ----------------------------------------------------------------------------------------------------------------------
# gate 2: the v3.2 run is frozen and its receipts hold
# ----------------------------------------------------------------------------------------------------------------------
def _run_files(run: Path, root: Path) -> set:
    names = set()
    for sub in ("outputs", "scripts", "tests"):
        names |= {str(p.relative_to(root)) for p in (run / sub).rglob("*") if p.is_file() and p.name != ".DS_Store"}
    names.add(str((run / "config.json").relative_to(root)))
    return names


def verify_v32_receipt(run: Path = V32_RUN, root: Path = ROOT) -> tuple:
    """The v3.2 equivalent of v2's ``verify_revision_receipt``.  Returns (config, {relative path: sha256})."""
    a2 = A2()
    frozen_path = run / "FROZEN.json"
    require(frozen_path.is_file(), "the v3.2 run has no FROZEN.json (not frozen / not signed off)")
    frozen = json.loads(frozen_path.read_text())
    require(frozen.get("frozen") == "2026-11-29" and frozen.get("reason") == "user sign-off" and frozen.get("run") == run.name,
            "FROZEN.json does not record the 2026-11-29 user sign-off of this run")
    listed = frozen["files_sha256"]
    require(set(listed) == _run_files(run, root), "the files of the v3.2 run differ from FROZEN.json (added, removed or renamed)")
    hashes = {str(frozen_path.relative_to(root)): _sha(frozen_path)}
    for name, expected in listed.items():
        a2.verify_hash(root / name, expected)
        hashes[name] = expected
    policy = frozen["policy"]
    a2.verify_hash(root / policy["path"], policy["sha256"])
    hashes[policy["path"]] = policy["sha256"]

    provenance_path = run / "outputs/provenance.json"
    provenance = json.loads(provenance_path.read_text())
    require(provenance["run"] == run.name and provenance["cells"] == list(a2.CELLS), "v3.2 receipt does not cover the required run and cells")
    superseded = frozen["pre_freeze_verification_2026_11_29"]["provenance_json_hashes_rechecked"]["superseded_by_this_record"]
    for field in ("input_hashes_sha256", "output_hashes_sha256"):
        for name, recorded in provenance[field].items():
            if name in superseded:                # edited on sign-off; FROZEN.json holds the post-sign-off hash
                require(recorded == superseded[name]["provenance_draft_sha256"], f"{name}: superseded entry disagrees with the receipt")
                a2.verify_hash(root / name, superseded[name]["frozen_sha256"])
                hashes[name] = superseded[name]["frozen_sha256"]
            else:
                a2.verify_hash(root / name, recorded)
                hashes[name] = recorded
    required = [str((run / "config.json").relative_to(root)), policy["path"], str((run / "outputs/verification.json").relative_to(root)),
                str((run / f"outputs/{TRANSITIONS}").relative_to(root)),
                *(str((run / f"outputs/cell_{cell}_presence_labels.csv").relative_to(root)) for cell in a2.CELLS)]
    require(all(name in hashes for name in required), "v3.2 receipt is missing a required path")
    verification = json.loads((run / "outputs/verification.json").read_text())
    require(verification["status"] == "all_match" and set(verification["cells"]) == set(a2.CELLS),
            "v3.2 verification did not pass for all cells")
    return json.loads((run / "config.json").read_text()), hashes


# ----------------------------------------------------------------------------------------------------------------------
# gate 3: v3.1 -> v3.2 label tables
# ----------------------------------------------------------------------------------------------------------------------
def verify_v32_cell(v31: pd.DataFrame, v32: pd.DataFrame, transitions: pd.DataFrame, cell: str, config: dict) -> set:
    """The v3.2 equivalent of v2's ``verify_revised_cell``.  ``v31`` and ``v32`` are keyed by clump_id (text), ``transitions``
    holds the rows of this cell of the v3.2 transition table.  Returns the set of clumps that change."""
    a2 = A2()
    where = f"Cell {cell}"
    presence, reason, s3 = a2.PRESENCE, a2.REASON, a2.S3
    changeable = (presence, reason, s3)
    require(list(v32.columns) == [*v31.columns, *CC_COUNTS], f"{where}: unexpected v3.2 label schema")
    require(set(v32.index) == set(v31.index) and len(v32) == len(v31), f"{where}: parent ID universe drift")
    v32 = v32.loc[v31.index]
    for column in v31.columns:
        if column not in changeable:
            a2.require_equal(v32[column], v31[column], f"{where} v3.1->v3.2 {column}")   # exact text: mean/binary class, counts, S0, S1
    for column in (presence, s3):
        require(v32[column].isin(["0", "1", ""]).all() and v31[column].isin(["0", "1", ""]).all(), f"{where}: unexpected {column} values")
    differs = v32[presence].ne(v31[presence]) | v32[s3].ne(v31[s3]) | v32[reason].ne(v31[reason])
    changed = set(v31.index[differs])
    table = a2.keyed(transitions, f"{where} transitions")
    require(changed == set(table.index), f"{where}: the clumps that change differ from the v3.2 transition table")
    for clump in sorted(changed):
        was, now = v31.loc[clump], v32.loc[clump]
        require(was[presence] == "" and now[presence] == "1", f"{where} clump {clump}: presence change is not null -> 1")
        require(was[reason] in V31_NULL_REASONS and now[reason] == "", f"{where} clump {clump}: null reason change is not conflict -> none")
        require(was[s3] in ("", "0") and now[s3] == "1", f"{where} clump {clump}: S3 change is not 0 -> 1 or null -> 1")
        require(was["N_YSO"] == "0" and was["N_I"] == "0" and was["N_II"] == "0", f"{where} clump {clump}: changed clump has class counts")
        require(int(now["N_conflict_class_eligible_entities"]) >= 1 and int(now["N_YSO_presence"]) >= 1,
                f"{where} clump {clump}: changed clump has no count-eligible class-conflict entity")
        row = table.loc[clump]
        recorded = (row["has_detected_yso_v3_1"], row["has_detected_yso_v3_2"], row["presence_null_reason_v3_1"],
                    row["presence_null_reason_v3_2"], row["s3_v3_1"], row["s3_v3_2"], row["primary_transition"], row["s3_transition"])
        observed = (was[presence], now[presence], was[reason], now[reason], was[s3], now[s3], "null->1",
                    {"": "null->1", "0": "0->1"}[was[s3]])
        require(recorded == observed, f"{where} clump {clump}: transition table disagrees with the label tables")
    guard = list(config["expected_zero_to_null_clump_ids"])
    require(len(guard) == 13 and set(guard) <= set(v32.index), f"{where}: UKIDSS-only guard clumps missing")
    require(v32.loc[guard, presence].eq("").all() and v32.loc[guard, s3].eq("").all()
            and v32.loc[guard, reason].eq(a2.NO_EVIDENCE).all(), f"{where}: a UKIDSS-only guard clump is no longer null")
    require(not (set(guard) & changed), f"{where}: a UKIDSS-only guard clump changed")
    expected = config["expected_counts"][cell]
    observed_counts = {"has_1": int(v32[presence].eq("1").sum()), "has_0": int(v32[presence].eq("0").sum()), "null": int(v32[presence].eq("").sum())}
    for key, value in observed_counts.items():
        require(value == expected[key], f"{where}: v3.2 {key} count {value} differs from the config")
    moved = config["expected_transitions"][cell]
    require(len(changed) == moved["changed_clumps"] == moved["primary_null_to_1"], f"{where}: changed clump count differs from the config")
    require(int((v32[s3].ne(v31[s3]) & v31[s3].eq("0")).sum()) == moved["s3_0_to_1"]
            and int((v32[s3].ne(v31[s3]) & v31[s3].eq("")).sum()) == moved["s3_null_to_1"], f"{where}: S3 transition counts differ from the config")
    return changed


def read_label_tables() -> tuple:
    """(labels_v31, labels_v32, changed_by_cell, receipt hashes, config).  Everything is verified before it is returned."""
    a2 = A2()
    config, v32_hashes = verify_v32_receipt()
    labels_v31, _, v31_hashes = a2.read_label_revision()       # v2's own reader: verifies the v3.1 receipts and tables
    transitions = a2.read_csv(V32_OUT / TRANSITIONS)
    labels_v32, changed = {}, {}
    for cell in a2.CELLS:
        raw = a2.read_csv(V32_OUT / f"cell_{cell}_presence_labels.csv")
        labels_v32[cell] = a2.keyed(raw, f"Cell {cell} v3.2")
        changed[cell] = verify_v32_cell(labels_v31[cell], labels_v32[cell], transitions[transitions["cell"] == cell], cell, config)
    require(len(transitions) == sum(len(v) for v in changed.values()), "transition table has rows outside cells A-D")
    return labels_v31, labels_v32, changed, {"v3_2": v32_hashes, "v3_1": v31_hashes}, config


# ----------------------------------------------------------------------------------------------------------------------
# gate 4: the overlay of one partition (also used by the image catalogue inputs)
# ----------------------------------------------------------------------------------------------------------------------
def _flag(series: pd.Series) -> pd.Series:
    return series.ne("").map({True: "True", False: "False"})


def _diff_columns(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    require(list(before.index) == list(after.index), "row order changed")
    return {column: list(before.index[before[column].ne(after[column])]) for column in before.columns
            if before[column].ne(after[column]).any()}


def overlay_partition(stage: Path, stem: str, labels_v31: dict, labels_v32: dict, changed_by_cell: dict) -> dict:
    """The v3.2 equivalent of v2's ``revise_partition``.  Reads ``ids``, ``y`` and ``diagnostics`` of the partition from
    ``stage`` (v3.1 state: assembly v2 files), applies the v3.2 presence labels and writes ``y`` and ``diagnostics`` back.
    Returns the counts (the caller redacts the test partition)."""
    a2 = A2()
    presence, s3, reason = a2.PRESENCE, a2.S3, a2.REASON
    ids = a2.keyed(a2.read_csv(stage / f"ids_{stem}.csv"), stem).index
    y_path, diagnostics_path = stage / f"y_{stem}.csv", stage / f"diagnostics_{stem}.csv"
    y = a2.keyed(a2.read_csv(y_path), stem)
    diagnostics = a2.keyed(a2.read_csv(diagnostics_path), stem)
    require(ids.equals(y.index) and ids.equals(diagnostics.index), f"{stem}: partition sidecars are misaligned")
    y_before, diagnostics_before = y.copy(), diagnostics.copy()
    counts = {"rows": len(ids), "cells": {}, "changed_ids": {}}
    added = {}
    for cell in a2.CELLS:
        prefix = f"cell_{cell}__"
        old, new = labels_v31[cell].loc[ids], labels_v32[cell].loc[ids]
        changed = ids[ids.isin(changed_by_cell[cell])]
        # the files are in the v3.1 state before the overlay (so a second overlay, or another base, fails here)
        for label in (presence, s3, "mean_class", "binary_class", *a2.HISTORICAL_ALTS):
            a2.require_equal(y[prefix + label], old[label], f"{stem} {prefix}{label} before overlay", numeric=True)
        for task, (label, mask) in a2.TASK_COLUMNS.items():
            a2.require_equal(y[prefix + mask], _flag(y[prefix + label]), f"{stem} {prefix}{mask} before overlay")
        a2.require_equal(diagnostics[prefix + reason], old[reason], f"{stem} {prefix}{reason} before overlay")
        for column in (*a2.V3_COUNTS, *a2.REVISED_COUNTS):
            a2.require_equal(diagnostics[prefix + column], old[column], f"{stem} {prefix}{column} before overlay", numeric=True)
        require(y.loc[changed, prefix + presence].eq("").all(), f"{stem} {prefix}{presence}: a changed clump is not null in the v3.1 files")
        before = {"one": int(y[prefix + presence].eq("1").sum()), "zero": int(y[prefix + presence].eq("0").sum()),
                  "null": int(y[prefix + presence].eq("").sum())}
        # overlay
        y.loc[changed, prefix + presence] = new.loc[changed, presence].to_numpy()
        y.loc[changed, prefix + s3] = new.loc[changed, s3].to_numpy()
        y.loc[changed, prefix + PRESENCE_ELIGIBLE] = "True"
        diagnostics.loc[changed, prefix + reason] = new.loc[changed, reason].to_numpy()
        for column in CC_COUNTS:
            added[prefix + column] = new[column]
        # after the overlay the files equal the v3.2 labels, and nothing else moved
        for label in (presence, s3, "mean_class", "binary_class", *a2.HISTORICAL_ALTS):
            a2.require_equal(y[prefix + label], new[label], f"{stem} {prefix}{label} after overlay", numeric=True)
        for task, (label, mask) in a2.TASK_COLUMNS.items():
            a2.require_equal(y[prefix + mask], _flag(y[prefix + label]), f"{stem} {prefix}{mask} after overlay")
        a2.require_equal(diagnostics[prefix + reason], new[reason], f"{stem} {prefix}{reason} after overlay")
        for column in (*a2.V3_COUNTS, *a2.REVISED_COUNTS):
            a2.require_equal(diagnostics[prefix + column], new[column], f"{stem} {prefix}{column} after overlay", numeric=True)
        after = {"one": int(y[prefix + presence].eq("1").sum()), "zero": int(y[prefix + presence].eq("0").sum()),
                 "null": int(y[prefix + presence].eq("").sum())}
        n = len(changed)
        require(after["one"] == before["one"] + n and after["zero"] == before["zero"] and after["null"] == before["null"] - n,
                f"{stem} {prefix}: presence counts did not move by exactly the changed clumps")
        s3_0_to_1 = int((y_before.loc[changed, prefix + s3] == "0").sum())
        s3_null_to_1 = int((y_before.loc[changed, prefix + s3] == "").sum())
        counts["cells"][cell] = {
            "presence_null_to_1": n, "s3_0_to_1": s3_0_to_1, "s3_null_to_1": s3_null_to_1,
            "presence_v3_1": {"eligible": before["one"] + before["zero"], **before},
            "presence_v3_2": {"eligible": after["one"] + after["zero"], **after},
            "mean_class_eligible": int(y[prefix + "eligible_mean_class_regression"].eq("True").sum()),
            "binary_class_eligible": int(y[prefix + "eligible_binary_class"].eq("True").sum()),
        }
        counts["changed_ids"][cell] = changed.tolist()
    # explicit diff against the files as they were: only presence, S3 and presence eligibility, only on transition clumps
    differences = _diff_columns(y_before, y)
    for column, rows in differences.items():
        cell = column.split("__", 1)[0].replace("cell_", "")
        require(column.split("__", 1)[1] in (presence, s3, PRESENCE_ELIGIBLE) and set(rows) <= set(changed_by_cell[cell]),
                f"{stem}: unexpected change in y column {column}")
    for column in y.columns:
        if column.split("__", 1)[1] not in (presence, s3, PRESENCE_ELIGIBLE):
            require(y[column].equals(y_before[column]), f"{stem}: {column} changed")
    diagnostics_changed = _diff_columns(diagnostics_before, diagnostics)
    require(all(column.endswith("__" + reason) for column in diagnostics_changed), f"{stem}: unexpected change in a diagnostics column")
    require(list(y.columns) == list(y_before.columns), f"{stem}: y columns changed")
    y.to_csv(y_path)
    pd.concat([diagnostics, pd.DataFrame(added, index=ids)], axis=1).to_csv(diagnostics_path)
    return counts


def overlay_partition_guarded(stage, stem, labels_v31, labels_v32, changed_by_cell) -> dict:
    try:
        return overlay_partition(stage, stem, labels_v31, labels_v32, changed_by_cell)
    except Exception:
        if stem.startswith("test_"):
            raise RuntimeError(f"test-partition overlay check failed for {stem} (message withheld by design)") from None
        raise


def writer_roundtrip_identical(stage: Path, stem: str) -> bool:
    """True when reading and rewriting the partition's ``y`` and ``diagnostics`` with this module's writer reproduces the
    bytes of the files (so an unchanged row cannot change through the writer).  Compares bytes only."""
    a2 = A2()
    with tempfile.TemporaryDirectory(prefix=".roundtrip_", dir=stage.parent) as temporary:
        for prefix in ("y", "diagnostics"):
            source = stage / f"{prefix}_{stem}.csv"
            target = Path(temporary) / source.name
            a2.keyed(a2.read_csv(source), stem).to_csv(target)
            if source.read_bytes() != target.read_bytes():
                return False
    return True


# ----------------------------------------------------------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------------------------------------------------------
def _buffer(stem: str) -> int:
    return int(stem.split("_buffer_")[1].replace("arcmin", ""))


def _section(stem: str) -> str:
    return stem.split("_buffer_")[0]


def assemble(output: Path = RUN / "outputs", scratch: Path = None, skip_v2_rebuild: bool = False) -> dict:
    a2 = A2()
    output = output.resolve()
    require(not output.is_relative_to(ROOT / "Runs") or output.is_relative_to(RUN), f"Output must be outside historical runs: {output}")
    require(output != RUN, f"Output cannot replace the run directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    v2_summary = verify_v2_published()
    labels_v31, labels_v32, changed_by_cell, receipt_hashes, config = read_label_tables()
    with tempfile.TemporaryDirectory(prefix=".assembly_v3_", dir=output.parent) as temporary:
        work = Path(temporary)
        rebuild = {"skipped": True}
        if not skip_v2_rebuild:
            # v2's ``assemble`` refuses an output inside Runs/, so the rebuild is staged outside the repository
            if scratch is not None:
                scratch.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="assembly_v3_v2_rebuild_", dir=scratch) as outside:
                rebuild = rebuild_v2_matches_published(Path(outside), v2_summary)
        stage = work / "outputs"
        stage.mkdir()
        for name in v2_summary["output_sha256"]:
            shutil.copyfile(V2_OUT / name, stage / name)
        roundtrip = {stem: writer_roundtrip_identical(stage, stem) for stem in a2.STEMS}
        require(all(roundtrip.values()), "the CSV writer does not reproduce the published y / diagnostics bytes")

        counts = {stem: overlay_partition_guarded(stage, stem, labels_v31, labels_v32, changed_by_cell) for stem in a2.STEMS}
        # buffers: validation and test partitions are the same rows at every buffer, training is nested
        for cell in a2.CELLS:
            for section in ("validation", "test"):
                ids0 = counts[f"{section}_buffer_0arcmin"]["changed_ids"][cell]
                require(all(counts[f"{section}_buffer_{b}arcmin"]["changed_ids"][cell] == ids0 for b in a2.BUFFERS),
                        "changed clumps differ between buffers" if section == "validation" else "buffer consistency check failed")
            train = [set(counts[f"train_buffer_{b}arcmin"]["changed_ids"][cell]) for b in a2.BUFFERS]
            require(train[2] <= train[1] <= train[0], f"Cell {cell}: changed training clumps are not nested across buffers")
        # the changed clumps per cell, over partitions and clumps in no partition, equal the v3.2 total (details withheld)
        in_partition = {cell: set() for cell in a2.CELLS}
        assigned = set()
        for section in a2.SECTIONS:
            ids = a2.read_csv(stage / f"ids_{section}_buffer_0arcmin.csv").clump_id
            assigned |= set(ids)
            for cell in a2.CELLS:
                in_partition[cell] |= set(counts[f"{section}_buffer_0arcmin"]["changed_ids"][cell])
        for cell in a2.CELLS:
            outside = changed_by_cell[cell] - assigned
            require(in_partition[cell] | outside == changed_by_cell[cell] and not (in_partition[cell] & outside),
                    f"Cell {cell}: partition changes plus unassigned clumps differ from the v3.2 total (details withheld: they involve the test partition)")

        output_hashes = {name: _sha(stage / name) for name in sorted(v2_summary["output_sha256"])}
        for stem in a2.STEMS:
            for prefix in ("X", "X_core", "ids", "cutouts"):
                name = f"{prefix}_{stem}.csv"
                require(output_hashes[name] == v2_summary["output_sha256"][name], f"Unchanged CSV drift: {name}")

        # reporting tables: train and validation only
        change_rows, eligibility_rows, rows_by_partition = [], [], {}
        for stem in a2.STEMS:
            section, buffer = _section(stem), _buffer(stem)
            if section == "test":
                rows_by_partition[stem] = {"rows": counts[stem]["rows"], "test_label_counts": "withheld by design (rows only)"}
                continue
            entry = {"rows": counts[stem]["rows"], "presence_changes": {}, "targets": {}}
            for cell in a2.CELLS:
                c = counts[stem]["cells"][cell]
                entry["presence_changes"][cell] = {k: c[k] for k in ("presence_null_to_1", "s3_0_to_1", "s3_null_to_1")}
                entry["targets"][f"cell_{cell}_presence"] = {"v3_1": c["presence_v3_1"], "v3_2": c["presence_v3_2"]}
                entry["targets"][f"cell_{cell}_mean_class_regression"] = {"eligible": c["mean_class_eligible"], "unchanged_from_v2": True}
                entry["targets"][f"cell_{cell}_binary_class"] = {"eligible": c["binary_class_eligible"], "unchanged_from_v2": True}
                eligibility_rows.append({
                    "cell": cell, "partition": section, "buffer_arcmin": buffer, "rows": c["presence_v3_1"]["eligible"] + c["presence_v3_1"]["null"],
                    "presence_eligible_v3_1": c["presence_v3_1"]["eligible"], "presence_eligible_v3_2": c["presence_v3_2"]["eligible"],
                    "presence_eligible_gain": c["presence_v3_2"]["eligible"] - c["presence_v3_1"]["eligible"],
                    "presence_one_v3_1": c["presence_v3_1"]["one"], "presence_one_v3_2": c["presence_v3_2"]["one"],
                    "presence_zero_v3_1": c["presence_v3_1"]["zero"], "presence_zero_v3_2": c["presence_v3_2"]["zero"],
                    "presence_null_v3_1": c["presence_v3_1"]["null"], "presence_null_v3_2": c["presence_v3_2"]["null"],
                    "s3_0_to_1": c["s3_0_to_1"], "s3_null_to_1": c["s3_null_to_1"],
                    "mean_class_eligible_unchanged": c["mean_class_eligible"], "binary_class_eligible_unchanged": c["binary_class_eligible"],
                })
            rows_by_partition[stem] = entry
        shown = {}
        for stem in a2.STEMS:
            section, buffer = _section(stem), _buffer(stem)
            if section == "test":
                continue
            for cell in a2.CELLS:
                for clump in counts[stem]["changed_ids"][cell]:
                    key = (cell, section, clump)
                    shown.setdefault(key, []).append(buffer)
        for (cell, section, clump), buffers in sorted(shown.items(), key=lambda kv: (kv[0][0], kv[0][1], int(kv[0][2]))):
            was_s3 = labels_v31[cell].loc[clump, a2.S3]
            change_rows.append({"cell": cell, "partition": section, "clump_id": clump, "primary_transition": "null->1",
                                "s3_transition": {"": "null->1", "0": "0->1"}[was_s3],
                                "in_buffers": ";".join(str(b) for b in sorted(buffers))})
        pd.DataFrame(change_rows).to_csv(stage / "presence_changes_train_validation.csv", index=False)
        pd.DataFrame(eligibility_rows).to_csv(stage / "presence_eligibility_train_validation.csv", index=False)

        summary = {
            "status": "passed",
            "parent_rows": v2_summary["parent_rows"],
            "feature_count": v2_summary["feature_count"],
            "feature_columns": v2_summary["feature_columns"],
            "core_feature_columns": v2_summary["core_feature_columns"],
            "lineage": {
                "frozen_assembly": v2_summary["lineage"]["frozen_assembly"],
                "frozen_assembly_manifest_sha256": v2_summary["lineage"]["frozen_assembly_manifest_sha256"],
                "base_assembly": str(V2_RUN.relative_to(ROOT)),
                "base_assembly_manifest_sha256": V2_SUMMARY_SHA256,
                "base_assembly_builder_sha256": V2_BUILDER_SHA256,
                "base_presence_labels": "v3.1 (Runs/2026-11-21_presence_label_v3_1)",
                "revised_labels": str(V32_RUN.relative_to(ROOT)),
                "revised_label_policy": "Policies/yso_classification_policy_v3_2.md (signed off 2026-11-29)",
                "revised_label_input_sha256": receipt_hashes["v3_2"],
                "v3_1_label_input_sha256": receipt_hashes["v3_1"],
                "historical_alternatives": list(a2.HISTORICAL_ALTS),
                "revised_alternative": a2.S3,
                "revised_alternative_note": "S3 follows v3.2: class-conflict clumps are 1, not 0",
            },
            "checks": {
                "assembly_v2_rebuilt_and_identical_to_published": rebuild,
                "writer_reproduces_v2_y_and_diagnostics_bytes_for_all_partitions": all(roundtrip.values()),
                "unchanged_files_byte_identical_to_v2": {"X": True, "X_core": True, "ids": True, "cutouts": True},
                "changes_only_on_v3_2_transition_clumps_and_only_null_to_1": True,
                "mean_class_binary_class_s0_s1_and_their_eligibility_identical_to_v2_all_rows": True,
                "buffer_consistency_and_nesting": True,
                "partition_changes_plus_unassigned_equal_v3_2_total_per_cell": True,
            },
            "added_diagnostics_columns_per_cell": list(CC_COUNTS),
            "rows_by_partition": rows_by_partition,
            "builder_and_test_sha256": {
                str(path.relative_to(ROOT)): _sha(path) for path in (Path(__file__).resolve(), *sorted((RUN / "tests").glob("*.py")))
            },
            "output_sha256": output_hashes,
            "report_files_sha256": {
                name: _sha(stage / name) for name in ("presence_changes_train_validation.csv", "presence_eligibility_train_validation.csv")
            },
            "test_label_policy": "y_test_* and diagnostics_test_* were written by the same code path; never printed, summarised or "
                                 "listed (row counts and file hashes only)",
        }
        (stage / "assembly_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        a2.publish(stage, output)
    return summary


def finalize(output: Path, tests_log: Path) -> None:
    """Attach the test log and write ``provenance.json`` (hashes of every output, input and code file)."""
    a2 = A2()
    output = output.resolve()
    summary = json.loads((output / "assembly_summary.json").read_text())
    for name, expected in {**summary["output_sha256"], **summary["report_files_sha256"]}.items():
        a2.verify_hash(output / name, expected)
    target = output / "tests.log"
    require(not target.exists(), "tests.log already exists in the outputs; outputs are never overwritten")
    shutil.copyfile(tests_log, target)
    provenance = {
        "run": RUN.name, "date": "2026-11-29", "python": sys.version, "platform": platform.platform(),
        "pandas": pd.__version__, "numpy": np.__version__,
        "input_hashes_sha256": {**summary["lineage"]["revised_label_input_sha256"], **summary["lineage"]["v3_1_label_input_sha256"],
                                 "Runs/2026-11-21_model_ready_assembly_v2/outputs/assembly_summary.json": V2_SUMMARY_SHA256,
                                 "Runs/2026-11-21_model_ready_assembly_v2/scripts/build_assembly_v2.py": V2_BUILDER_SHA256,
                                 **{f"Runs/2026-11-21_model_ready_assembly_v2/outputs/{k}": v for k, v in
                                    json.loads((V2_OUT / "assembly_summary.json").read_text())["output_sha256"].items()}},
        "code_hashes_sha256": summary["builder_and_test_sha256"],
        "output_hashes_sha256": {str((output / p.name).relative_to(ROOT)) if output.is_relative_to(ROOT) else p.name: _sha(p)
                                 for p in sorted(output.iterdir()) if p.is_file() and p.name != "provenance.json"},
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=RUN / "outputs")
    parser.add_argument("--scratch-dir", type=Path, default=None, help="where the assembly v2 rebuild is staged")
    parser.add_argument("--skip-v2-rebuild", action="store_true", help="only for tests; the published run always rebuilds v2")
    parser.add_argument("--finalize", type=Path, metavar="TESTS_LOG", help="attach a captured pytest log and write provenance.json")
    args = parser.parse_args()
    if args.finalize:
        finalize(args.output_dir, args.finalize)
        print(json.dumps({"status": "finalized", "tests_log": str(args.output_dir / "tests.log")}, indent=2))
        return
    summary = assemble(args.output_dir, args.scratch_dir, args.skip_v2_rebuild)
    print(json.dumps({"status": summary["status"], "csv_count": len(summary["output_sha256"]),
                      "checks": summary["checks"]}, indent=2))


if __name__ == "__main__":
    main()
