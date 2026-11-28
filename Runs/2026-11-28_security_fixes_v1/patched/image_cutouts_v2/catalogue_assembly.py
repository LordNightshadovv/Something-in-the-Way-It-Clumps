#!/usr/bin/env python3
"""PATCHED COPY (remediation S4, 2026-11-28) of Runs/2026-11-27_image_cutouts_v2/scripts/catalogue_assembly.py.

Differences from the original (the original is SHA-256 recorded in that run's outputs/provenance.json and is NOT edited):
  * ``assemble_sets`` no longer overwrites ``a2.EXPECTED_SPLIT_DELTAS[section]`` with the number it just counted
    (``= n_aff``), which made the v2 delta assertion a tautology that accepts any drop.  It now takes an explicit, REQUIRED
    ``expected`` dict (see ``EXPECTED``) with fixed per-sample numbers of v3.1-affected clumps per partition and, for
    train/validation, the exact clump ids.  Any difference raises ``UnexpectedAffectedClumps`` before ``revise_partition`` runs, and
    ``a2.EXPECTED_SPLIT_DELTAS`` is set to the fixed number (not the observed one) for v2's own assertion.
  * ROOT is ``parents[4]`` (this file lives one level deeper than the original).  The v1/v2 assembly modules are still loaded
    by path, unmodified.
  The numbers in ``EXPECTED`` come from the saved outputs of the build:
    outputs/catalogue_inputs/{A,B,C}/assembly_summary.json -> v3_1_affected_clumps_in_partition (2 / 5 / 5 for every buffer) and
    Runs/2026-11-21_model_ready_assembly_v2/outputs/assembly_summary.json -> affected_parent_ids and the train/validation id lists
    (November partitions 2 / 6 / 5).  The one validation clump missing from the image-dataset samples (5044) fails the section
    support in every sample (outputs/cutout_manifest.csv: status excluded_section_support; master_split_v2.csv:
    support_not_within_assigned_section).  The test number is taken from the saved summary count field, not from test rows.

Original docstring:
Catalogue-input assembly for arbitrary ID sets: the assembly v1 builder and the assembly v2 label revision, run
through the SAME functions on new partition ID lists.

Credit and what is reused
-------------------------
* ``Runs/2026-11-15_model_ready_assembly_v1/scripts/build_assembly.py`` (Codex subagent, 2026-11-15) is IMPORTED
  (loaded by path, never modified) for every check and reader it defines: ``check_recorded_hashes``,
  ``read_inputs``, ``check_labels``, ``require_key``, ``values_equal``, ``validate_split_sets`` and the constants
  ``FEATURE_COLUMNS``, ``CORE_COLUMNS``, ``TARGETS``, ``ALT_LABELS``, ``DIAGNOSTICS``.
  Its ``assemble()`` is monolithic and reads the November spatial exports, so the per-partition writer inside it is
  COPIED below (``write_partition``; the statements are unchanged, only the source of the ID lists differs).
* ``Runs/2026-11-21_model_ready_assembly_v2/scripts/build_assembly_v2.py`` (Codex subagent, 2026-11-21) is IMPORTED
  and called: ``read_label_revision`` (verifies the v3.1 receipts and hashes) and ``revise_partition`` (overlays the
  v3.1 presence labels and null reasons and writes the revised ``y`` and ``diagnostics``).  The only change is that
  ``EXPECTED_SPLIT_DELTAS`` (2 / 6 / 5 clumps per partition on the November IDs) is set to the number of v3.1-affected
  clumps that the new partition actually contains; the affected set itself is the one verified by v2.

Test partition: ``y_test_*`` and ``diagnostics_test_*`` are written by the same code path but are never printed,
read back into any analysis or summarised (row counts only); a failed test-partition check re-raises with the message
withheld.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping

sys.dont_write_bytecode = True

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
A1_PATH = ROOT / "Runs/2026-11-15_model_ready_assembly_v1/scripts/build_assembly.py"
A2_PATH = ROOT / "Runs/2026-11-21_model_ready_assembly_v2/scripts/build_assembly_v2.py"
BUFFERS = (0, 1, 5)
SECTIONS = ("train", "validation", "test")
CELLS = "ABCD"

# ---- explicit expectations (fixed constants; NOT derived from the partitions being checked) ------------------------------------
_TRAIN_IDS = frozenset({"21187", "23031"})
_VALIDATION_IDS_IMAGE_SAMPLES = frozenset({"5095", "7882", "7930", "7934", "8468"})     # 5044 fails the section support in A, B and C
_VALIDATION_IDS_NOVEMBER = _VALIDATION_IDS_IMAGE_SAMPLES | {"5044"}
EXPECTED: Dict[str, dict] = {
    "november_v2": {"counts": {"train": 2, "validation": 6, "test": 5},
                    "ids": {"train": _TRAIN_IDS, "validation": _VALIDATION_IDS_NOVEMBER}},
    **{sample: {"counts": {"train": 2, "validation": 5, "test": 5},
                "ids": {"train": _TRAIN_IDS, "validation": _VALIDATION_IDS_IMAGE_SAMPLES}} for sample in ("A", "B", "C")},
}


class UnexpectedAffectedClumps(AssertionError):
    """The v3.1-affected clumps present in a partition differ from the fixed expectation."""


def check_expected_affected(stem: str, present: set, expected: Mapping) -> None:
    """Compare the affected clumps found in partition ``stem`` with the explicit expectation.

    ``present``: affected ids contained in the partition (ids of the test partition are only counted by the caller's use here,
    never listed in ``expected``).  Count must equal ``expected["counts"][section]``; for sections with an id list the sets must be equal.
    """
    section = stem.split("_buffer_")[0]
    want_n = expected["counts"][section]
    if len(present) != want_n:
        raise UnexpectedAffectedClumps(f"{stem}: {len(present)} v3.1-affected clumps, expected {want_n}")
    want_ids = expected.get("ids", {}).get(section)
    if want_ids is not None and set(present) != set(want_ids):
        raise UnexpectedAffectedClumps(f"{stem}: affected ids differ from the expected ids: "
                                       f"missing {sorted(set(want_ids) - set(present))}, unexpected {sorted(set(present) - set(want_ids))}")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_A1 = _A2 = None


def A1():
    global _A1
    if _A1 is None:
        _A1 = _load("assembly_v1_build_assembly", A1_PATH)
    return _A1


def A2():
    global _A2
    if _A2 is None:
        _A2 = _load("assembly_v2_build_assembly_v2", A2_PATH)
    return _A2


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


class VerifiedInputs:
    """The assembly v1 inputs, loaded and checked once with the v1 functions (hashes, schema, label relationships,
    Evo-Stats and v3 readbacks, parent order).  Reused for every sample."""

    def __init__(self):
        a1 = A1()
        self.input_hashes = a1.check_recorded_hashes()
        self.row_index, self.features, self.all_y = a1.read_inputs()
        self.source_ids: List[str] = self.row_index.clump_id.astype(str).tolist()
        self.id_to_order: Dict[str, int] = dict(zip(self.source_ids, range(len(self.source_ids))))
        for cell in CELLS:
            a1.check_labels(self.all_y[cell], cell)          # mutates the three targets to numeric, as assemble() does
            primary = pd.read_csv(ROOT / f"Runs/2026-11-02_evo_stats_v1/outputs/cell_{cell}_primary_clump_stats.csv",
                                  dtype={"clump_id": "string"})
            a1.require_key(primary, "clump_id", f"Evo primary cell {cell}")
            a1.require(set(primary.clump_id.astype(str)) == set(self.source_ids), f"Evo primary cell {cell}: universe mismatch")
            primary = primary.set_index(primary.clump_id.astype(str)).loc[self.source_ids]
            import numpy as np
            for col in ("N_I", "N_II", "N_YSO", "mean_class", "binary_class"):
                left = pd.to_numeric(self.all_y[cell][col], errors="coerce").to_numpy(float)
                right = pd.to_numeric(primary[col], errors="coerce").to_numpy(float)
                a1.require(np.allclose(left, right, rtol=1e-12, atol=1e-12, equal_nan=True),
                           f"Cell {cell}: saved primary {col} differs from Evo-Stats")
            source_label = pd.read_csv(ROOT / f"Runs/2026-11-10_presence_label_v3/outputs/cell_{cell}_presence_labels.csv",
                                       dtype={"clump_id": "string"})
            source_label = source_label.set_index(source_label.clump_id.astype(str)).loc[self.source_ids]
            label_columns = [c for c in source_label.columns if c not in ("parent_order", "clump_id")]
            a1.require(set(label_columns) <= set(self.all_y[cell].columns), f"Cell {cell}: aligned target table lacks source label fields")
            for col in label_columns:
                a1.values_equal(self.all_y[cell][col], source_label[col], f"Cell {cell} v3->aligned {col}",
                                exact=(col == "presence_null_reason"))
        parent = pd.read_csv(ROOT / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv",
                             dtype={"clump_id": "string"})
        a1.require(parent.clump_id.astype(str).tolist() == self.source_ids, "Accepted parent table differs from ML row_index order")


def write_partition(vi: VerifiedInputs, output: Path, stem: str, src: pd.DataFrame) -> dict:
    """COPY of the per-partition block of ``build_assembly.assemble`` (v1), with ``src`` = the partition table
    (``clump_id`` plus, optionally, the cutout columns) in place of the November spatial export.  Returns the v1-style
    counts entry ``{"rows": n, "targets": {...}}``."""
    a1 = A1()
    features, all_y, id_to_order = vi.features, vi.all_y, vi.id_to_order
    xcols, corecols = a1.FEATURE_COLUMNS, a1.CORE_COLUMNS
    ids = src.clump_id.astype(str).tolist()
    order = [id_to_order[x] for x in ids]
    features.iloc[order][xcols].to_csv(output / f"X_{stem}.csv", index=False, na_rep="", float_format="%.17g")
    features.iloc[order][corecols].to_csv(output / f"X_core_{stem}.csv", index=False, na_rep="", float_format="%.17g")
    pd.DataFrame({"clump_id": ids, "parent_order": order}).to_csv(output / f"ids_{stem}.csv", index=False)
    cutout_cols = [c for c in ("clump_id", "cutout_file", "coverage_reason", "all_five_band_coverage") if c in src]
    src[cutout_cols].to_csv(output / f"cutouts_{stem}.csv", index=False)
    yparts, dparts = [], []
    for cell in CELLS:
        full = all_y[cell].iloc[order].copy()
        yp = pd.DataFrame({"clump_id": ids})
        for target in (*a1.TARGETS, *a1.ALT_LABELS):
            yp[f"cell_{cell}__{target}"] = full[target].to_numpy()
        yp[f"cell_{cell}__eligible_presence"] = full.has_detected_yso.notna().to_numpy(dtype=bool)
        yp[f"cell_{cell}__eligible_mean_class_regression"] = full.mean_class.notna().to_numpy(dtype=bool)
        yp[f"cell_{cell}__eligible_binary_class"] = full.binary_class.notna().to_numpy(dtype=bool)
        yparts.append(yp)
        dp = full[[c for c in a1.DIAGNOSTICS if c in full]].copy()
        dp.insert(0, "clump_id", ids)
        dp = dp.rename(columns={c: f"cell_{cell}__{c}" for c in dp if c != "clump_id"})
        dparts.append(dp)
    yout = yparts[0]
    dout = dparts[0]
    for part in yparts[1:]:
        yout = yout.merge(part, on="clump_id", validate="one_to_one")
    for part in dparts[1:]:
        dout = dout.merge(part, on="clump_id", validate="one_to_one")
    yout.to_csv(output / f"y_{stem}.csv", index=False, na_rep="", float_format="%.17g")
    dout.to_csv(output / f"diagnostics_{stem}.csv", index=False, na_rep="", float_format="%.17g")
    counts = {"rows": len(ids), "targets": {}}
    for cell in CELLS:
        for task, col in (("presence", "has_detected_yso"), ("mean_class_regression", "mean_class"), ("binary_class", "binary_class")):
            counts["targets"][f"cell_{cell}_{task}"] = {
                "eligible": int(all_y[cell].iloc[order][col].notna().sum()),
                "null": int(all_y[cell].iloc[order][col].isna().sum()),
            }
    return counts


def assemble_sets(vi: VerifiedInputs, partitions: Dict[str, pd.DataFrame], stage: Path, labels_bundle=None, *,
                  expected: Mapping = None) -> dict:
    """Write the v1-format files for every stem (``{section}_buffer_{b}arcmin``) in ``partitions`` into ``stage`` and
    then apply the v2 label revision with the v2 functions.  ``partitions[stem]`` is a DataFrame with ``clump_id`` (in
    parent-table order) and optional cutout columns.  ``expected`` is REQUIRED: one of ``EXPECTED["A"|"B"|"C"|"november_v2"]`` (or a
    dict of the same shape).  Returns {"counts_v1": ..., "counts_v2": ..., "affected": ...}."""
    if expected is None:
        raise TypeError("assemble_sets requires an explicit `expected` dict (see EXPECTED); no default is assumed")
    a1, a2 = A1(), A2()
    stage.mkdir(parents=True, exist_ok=True)
    # structural checks of the v1 builder that apply to ID lists
    split_sets: dict = {b: {} for b in BUFFERS}
    for stem, src in partitions.items():
        section, b = stem.split("_buffer_")[0], int(stem.split("_buffer_")[1].replace("arcmin", ""))
        a1.require_key(src, "clump_id", stem)
        ids = src.clump_id.astype(str).tolist()
        a1.require(set(ids) <= set(vi.source_ids), f"{stem}: IDs outside audited parent universe")
        a1.require(ids == sorted(ids, key=vi.id_to_order.get), f"{stem}: IDs not in parent-table order")
        split_sets[b][section] = set(ids)
    if all(len(split_sets[b]) == 3 for b in BUFFERS):
        a1.validate_split_sets(split_sets)
    counts_v1 = {stem: write_partition(vi, stage, stem, src) for stem, src in partitions.items()}
    # v2 revision, with the v2 functions
    labels, affected, revised_hashes = a2.read_label_revision()
    counts_v2, delta_used = {}, {}
    for stem in partitions:
        section = stem.split("_buffer_")[0]
        present = set(partitions[stem].clump_id.astype(str)) & affected
        delta_used[stem] = len(present)
        check_expected_affected(stem, present, expected)            # explicit constants: a different count or id set raises here
        saved = a2.EXPECTED_SPLIT_DELTAS[section]
        a2.EXPECTED_SPLIT_DELTAS[section] = expected["counts"][section]   # the fixed number, not the observed one
        try:
            counts_v2[stem] = a2.revise_partition(stage, stem, labels, affected, counts_v1[stem])
        except Exception:
            if section == "test":
                raise RuntimeError(f"test-partition revision check failed for {stem} (message withheld by design)") from None
            raise
        finally:
            a2.EXPECTED_SPLIT_DELTAS[section] = saved
    return {"counts_v1": counts_v1, "counts_v2": counts_v2, "affected_parent_ids_all": sorted(affected),
            "affected_in_partition": delta_used, "revised_label_input_sha256": revised_hashes}


def redact_test(counts_v2: dict) -> dict:
    """Summary-safe version: test partitions keep the row count only."""
    out = {}
    for stem, c in counts_v2.items():
        if stem.startswith("test_"):
            out[stem] = {"rows": c["rows"], "test_label_counts": "withheld by design (rows only)"}
        else:
            out[stem] = c
    return out
