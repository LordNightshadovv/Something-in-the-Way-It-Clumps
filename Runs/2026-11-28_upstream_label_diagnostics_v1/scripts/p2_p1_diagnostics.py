#!/usr/bin/env python3
"""Read-only diagnostics P2 (in-radius veto decomposition) and P1 (unclassifiable zeros).

Nothing here changes an upstream rule, a label or a frozen file. Inputs are read only.

P2 decomposes the native Class I/II detections that are excluded from counting solely because they are
`unmatched_under_policy` with `has_in_radius_candidate == True` (count_eligible False), and computes
hypothetically how many clump labels would change if `has_in_radius_candidate` counted only
GLIMPSE-AllWISE (GW) candidates.

P1 counts presence-zero clumps whose recorded GLIMPSE/AllWISE detections include no classified entity
(`N_classified == 0`) or no eligible non-excess entity (`N_eligible_non_excess == 0`), and joins those clump
IDs to the model-ready assembly v2 train and validation ID files ONLY.

Test discipline: no `*_test_*` file is opened, no model is fitted and no model metric is computed. The only
split-aware numbers are label counts in the train and validation partitions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
OUT = RUN / "outputs"
MATCH = ROOT / "Runs/2026-10-22_g3_matching_policy_validation_v1"
UPSTREAM_OUT = ROOT / "Runs/2026-10-25_yso_classification_v2/outputs"
EVO_OUT = ROOT / "Runs/2026-11-02_evo_stats_v1/outputs"
V31_OUT = ROOT / "Runs/2026-11-21_presence_label_v3_1/outputs"
V32_OUT = ROOT / "Runs/2026-11-28_presence_label_v3_2/outputs"
ASSEMBLY_OUT = ROOT / "Runs/2026-11-21_model_ready_assembly_v2/outputs"

CELLS = ("A", "B", "C", "D")
GLIMPSE, WISE, UKIDSS = "GLIMPSE I", "AllWISE", "UKIDSS GPS DR8"
CLASS_I = frozenset(("Class I", "Class I*", "Class I recovered"))
CLASS_II = frozenset(("Class II", "Class II TD"))
CLASS_YSO = CLASS_I | CLASS_II
UNMATCHED = "unmatched_under_policy"
AUDIT = {"P2_unmatched_native_yso_cell_D": 548, "P1_cell_D_zero_n_classified_0": 1007,
         "P1_cell_D_zero_n_eligible_non_excess_0": 1122, "P1_cell_A_zero_n_classified_0": 1678}
SPLIT_FILES = {  # train and validation only; the test-partition files are never named, opened or listed
    ("train", 0): "ids_train_buffer_0arcmin.csv", ("train", 1): "ids_train_buffer_1arcmin.csv",
    ("train", 5): "ids_train_buffer_5arcmin.csv", ("validation", 0): "ids_validation_buffer_0arcmin.csv",
    ("validation", 1): "ids_validation_buffer_1arcmin.csv", ("validation", 5): "ids_validation_buffer_5arcmin.csv",
}
Y_FILES = {  # same two partitions, used only to cross-check the join against the assembly's presence mask
    ("train", 0): "y_train_buffer_0arcmin.csv", ("train", 1): "y_train_buffer_1arcmin.csv",
    ("train", 5): "y_train_buffer_5arcmin.csv", ("validation", 0): "y_validation_buffer_0arcmin.csv",
    ("validation", 1): "y_validation_buffer_1arcmin.csv", ("validation", 5): "y_validation_buffer_5arcmin.csv",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2, allow_nan=False) + "\n")


# ----------------------------------------------------------------------------------- P2

def decompose_unmatched_native_yso(det: pd.DataFrame) -> pd.DataFrame:
    """Native Class I/II detections excluded by an in-radius candidate, with their candidate-type category.

    `det` has survey, source_id, terminal_status, entity_id, label, count_eligible, has_in_radius_candidate and
    the GU/GW/UW candidate counts. Categories are mutually exclusive and ordered:
    `GW_candidate` (GW > 0), `GU_only_no_GW` (GW == 0 and GU > 0), `UW_only_no_GW_no_GU` (GW == 0, GU == 0,
    UW > 0) and `no_candidate_remainder` (should be empty because has_in_radius_candidate is True).
    """
    needed = {"survey", "source_id", "terminal_status", "entity_id", "label", "count_eligible", "has_in_radius_candidate",
              "GU_candidate_count_within_radius", "GW_candidate_count_within_radius", "UW_candidate_count_within_radius"}
    missing = sorted(needed - set(det.columns))
    if missing:
        raise ValueError(f"detection table missing columns {missing}")
    mask = (
        det["terminal_status"].eq(UNMATCHED) & det["survey"].isin([GLIMPSE, WISE])
        & det["label"].isin(CLASS_YSO) & det["has_in_radius_candidate"].astype(bool)
    )
    sub = det.loc[mask].copy()
    if sub["count_eligible"].astype(bool).any():
        raise ValueError("an unmatched detection with an in-radius candidate is count-eligible; the premise fails")
    gw = sub["GW_candidate_count_within_radius"].gt(0)
    gu = sub["GU_candidate_count_within_radius"].gt(0)
    uw = sub["UW_candidate_count_within_radius"].gt(0)
    sub["category"] = np.select(
        [gw, ~gw & gu, ~gw & ~gu & uw], ["GW_candidate", "GU_only_no_GW", "UW_only_no_GW_no_GU"],
        default="no_candidate_remainder",
    )
    sub["class_group"] = np.where(sub["label"].isin(CLASS_I), "I", "II")
    sub["gw_would_free"] = ~gw
    return sub.reset_index(drop=True)


def p2_summary(sub: pd.DataFrame, links: pd.DataFrame, parents: pd.Index) -> dict:
    """Entity-level and clump-level counts per category."""
    linked = links.loc[links["entity_id"].isin(sub["entity_id"])].merge(
        sub[["entity_id", "category", "survey", "class_group"]], on="entity_id", validate="many_to_one",
    )
    linked["clump_id"] = linked["clump_id"].astype(str)
    outside = set(linked["clump_id"]) - set(parents)
    if outside:
        raise ValueError(f"links name clumps outside the parent universe: {sorted(outside)[:5]}")
    by_category = {}
    for category, part in sub.groupby("category"):
        clumps = set(linked.loc[linked["category"].eq(category), "clump_id"])
        by_category[category] = {
            "entities": int(len(part)),
            "by_survey": part["survey"].value_counts().to_dict(),
            "by_class_group": part["class_group"].value_counts().to_dict(),
            "entity_clump_links": int(linked["category"].eq(category).sum()),
            "clumps": len(clumps),
        }
    freed = linked.loc[linked["category"].ne("GW_candidate")]
    return {
        "unmatched_native_class_I_II_excluded_by_in_radius_candidate_entities": int(len(sub)),
        "by_survey": sub["survey"].value_counts().to_dict(),
        "by_category": by_category,
        "entities_that_restricting_to_GW_would_free": int(sub["gw_would_free"].sum()),
        "clumps_with_any_of_the_548": len(set(linked["clump_id"])),
        "clumps_with_a_GW_candidate_entity": len(set(linked.loc[linked["category"].eq("GW_candidate"), "clump_id"])),
        "clumps_with_a_freed_entity": len(set(freed["clump_id"])),
        "clumps_with_both_kinds": len(set(freed["clump_id"]) & set(linked.loc[linked["category"].eq("GW_candidate"), "clump_id"])),
    }


def hypothetical_gw_only(sub: pd.DataFrame, links: pd.DataFrame, primary: pd.DataFrame, v31: pd.DataFrame,
                         v32: pd.DataFrame | None) -> tuple[dict, pd.DataFrame]:
    """Presence/class changes if has_in_radius_candidate were restricted to GW. Computed only; nothing is applied.

    A freed entity becomes count-eligible, so it adds one to N_I or N_II of every clump it links to.
    `primary` carries Evo-Stats N_I, N_II, N_YSO, mean_class, binary_class indexed by clump_id.
    `v31` and `v32` are the published (v3.2: draft) presence label tables indexed by clump_id.
    """
    freed = sub.loc[sub["gw_would_free"], ["entity_id", "class_group"]]
    rows = links.loc[links["entity_id"].isin(freed["entity_id"])].merge(freed, on="entity_id", validate="many_to_one")
    rows["clump_id"] = rows["clump_id"].astype(str)
    add = rows.groupby(["clump_id", "class_group"]).size().unstack(fill_value=0).reindex(columns=["I", "II"], fill_value=0)
    table = primary.reindex(add.index)[["N_I", "N_II", "N_YSO", "mean_class", "binary_class"]].copy()
    table["freed_I"], table["freed_II"] = add["I"], add["II"]
    table["N_I_hyp"] = table["N_I"] + table["freed_I"]
    table["N_II_hyp"] = table["N_II"] + table["freed_II"]
    table["N_YSO_hyp"] = table["N_I_hyp"] + table["N_II_hyp"]
    table["mean_class_hyp"] = (table["N_I_hyp"] + 2 * table["N_II_hyp"]) / table["N_YSO_hyp"]
    table["binary_class_hyp"] = (table["mean_class_hyp"] > 1.5).astype("int64")
    table["has_detected_yso_v3_1"] = v31["has_detected_yso"].reindex(table.index)
    table["presence_null_reason_v3_1"] = v31["presence_null_reason"].reindex(table.index)
    if v32 is not None:
        table["has_detected_yso_v3_2_draft"] = v32["has_detected_yso"].reindex(table.index)
    table["has_detected_yso_hypothetical"] = 1
    old_zero = table["has_detected_yso_v3_1"].eq(0).fillna(False)
    if old_zero.any():
        raise ValueError("a clump with a freed YSO entity had presence 0; held-native logic is violated")
    old_defined = table["N_YSO"].gt(0)
    summary = {
        "clumps_with_freed_entity": int(len(table)),
        "v3_1_label_of_those_clumps": table["has_detected_yso_v3_1"].map(lambda v: "null" if pd.isna(v) else str(int(v))).value_counts().to_dict(),
        "presence_changes_null_to_1_vs_v3_1": int(table["has_detected_yso_v3_1"].isna().sum()),
        "presence_changes_0_to_1_vs_v3_1": int(old_zero.sum()),
        "v3_1_null_reasons_of_clumps_that_would_become_1": table.loc[table["has_detected_yso_v3_1"].isna(), "presence_null_reason_v3_1"].value_counts().to_dict(),
        "mean_binary_class_tasks": {
            "clumps_gaining_a_defined_mean_and_binary_class": int((~old_defined).sum()),
            "clumps_with_changed_binary_class": int((old_defined & table["binary_class"].ne(table["binary_class_hyp"])).sum()),
            "clumps_with_changed_mean_class": int((old_defined & ~np.isclose(table["mean_class"].astype(float), table["mean_class_hyp"], rtol=0, atol=1e-12)).sum()),
        },
    }
    if v32 is not None:
        summary["presence_changes_null_to_1_vs_v3_2_draft"] = int(table["has_detected_yso_v3_2_draft"].isna().sum())
        summary["v3_2_draft_label_of_those_clumps"] = table["has_detected_yso_v3_2_draft"].map(lambda v: "null" if pd.isna(v) else str(int(v))).value_counts().to_dict()
    return summary, table.reset_index()


def agree_on_shared_columns(labels: pd.DataFrame, accounting: pd.DataFrame) -> bool:
    """The label table is the accounting ledger plus entity labels, in a different row order: compare by key."""
    key = ["survey", "source_id"]
    if len(labels) != len(accounting) or labels.duplicated(key).any() or accounting.duplicated(key).any():
        return False
    other = [c for c in accounting.columns if c not in key]
    merged = accounting.merge(labels[key + other], on=key, how="inner", suffixes=("", "_labels"), validate="one_to_one")
    if len(merged) != len(accounting):
        return False
    for column in other:
        left, right = merged[column], merged[f"{column}_labels"]
        if not ((left == right) | (left.isna() & right.isna())).all():
            return False
    return True


def run_p2(cells=CELLS) -> dict:
    parents = pd.read_csv(
        ROOT / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv",
        dtype={"clump_id": "string"},
    )["clump_id"].astype(str)
    parents = pd.Index(parents, name="clump_id")
    result, tables, entity_tables = {}, [], []
    for cell in cells:
        labels = pd.read_parquet(UPSTREAM_OUT / f"cell_{cell}_detection_labels.parquet")
        accounting = pd.read_parquet(MATCH / f"four_way/cell_{cell}_detection_accounting.parquet")
        if not agree_on_shared_columns(labels, accounting):
            raise ValueError(f"Cell {cell}: detection_labels and detection_accounting disagree on shared columns")
        links = pd.read_parquet(UPSTREAM_OUT / f"cell_{cell}_entity_clump_links.parquet")
        native = pd.read_parquet(UPSTREAM_OUT / "native_classifications.parquet", columns=["survey", "source_id", "label"])
        sub = decompose_unmatched_native_yso(labels)
        merged = sub.merge(native.rename(columns={"label": "native_label"}), on=["survey", "source_id"], how="left", validate="one_to_one")
        if not merged["native_label"].eq(merged["label"]).all():
            raise ValueError(f"Cell {cell}: entity label differs from the native label for an unmatched detection")
        primary = pd.read_csv(EVO_OUT / f"cell_{cell}_primary_clump_stats.csv", dtype={"clump_id": "string"}, float_precision="round_trip")
        primary["clump_id"] = primary["clump_id"].astype(str)
        primary = primary.set_index("clump_id")
        v31 = pd.read_csv(V31_OUT / f"cell_{cell}_presence_labels.csv", dtype={"clump_id": "string"}).assign(
            clump_id=lambda d: d["clump_id"].astype(str)).set_index("clump_id")
        v32_path = V32_OUT / f"cell_{cell}_presence_labels.csv"
        v32 = (pd.read_csv(v32_path, dtype={"clump_id": "string"}).assign(clump_id=lambda d: d["clump_id"].astype(str)).set_index("clump_id")
               if v32_path.exists() else None)
        summary = p2_summary(sub, links, parents)
        hypo, table = hypothetical_gw_only(sub, links, primary, v31, v32)
        # Context: all native Class I/II unmatched detections by eligibility, for the denominator.
        context = labels.loc[labels["terminal_status"].eq(UNMATCHED) & labels["survey"].isin([GLIMPSE, WISE]) & labels["label"].isin(CLASS_YSO)]
        summary["context_unmatched_native_class_I_II"] = {
            "all": int(len(context)), "count_eligible_no_in_radius_candidate": int(context["count_eligible"].sum()),
            "excluded_by_in_radius_candidate": int((~context["count_eligible"]).sum()),
        }
        result[cell] = {**summary, "hypothetical_restrict_has_in_radius_candidate_to_GW": hypo}
        sub_out = sub[["survey", "source_id", "entity_id", "label", "category", "GU_candidate_count_within_radius",
                       "GW_candidate_count_within_radius", "UW_candidate_count_within_radius", "possible_blend_flag_on_any_candidate"]].copy()
        sub_out.insert(0, "cell", cell)
        entity_tables.append(sub_out)
        table.insert(0, "cell", cell)
        tables.append(table)
        print(f"P2 cell {cell}: {len(sub)} entities, categories {sub['category'].value_counts().to_dict()}", flush=True)
    return {"cells": result, "entity_table": pd.concat(entity_tables, ignore_index=True), "clump_table": pd.concat(tables, ignore_index=True)}


# ----------------------------------------------------------------------------------- P1

def flag_unclassifiable_zeros(stats: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Presence-zero clumps with N_classified == 0 and/or N_eligible_non_excess == 0 (stats and labels by clump_id)."""
    joined = labels[["has_detected_yso"]].join(stats[["N_classified", "N_eligible_non_excess", "N_all_entities", "N_YSO"]], how="left")
    if joined["N_classified"].isna().any():
        raise ValueError("Evo-Stats primary statistics do not cover every labelled clump")
    zero = joined["has_detected_yso"].eq(0).fillna(False)
    flagged = joined.loc[zero].copy()
    flagged["n_classified_zero"] = flagged["N_classified"].eq(0)
    flagged["n_eligible_non_excess_zero"] = flagged["N_eligible_non_excess"].eq(0)
    return flagged


def read_split_ids() -> dict:
    """Train/validation clump IDs per (split, buffer). The test-partition files are never touched."""
    ids = {}
    for key, name in SPLIT_FILES.items():
        frame = pd.read_csv(ASSEMBLY_OUT / name, dtype={"clump_id": "string"})
        ids[key] = pd.Index(frame["clump_id"].astype(str), name="clump_id")
        if ids[key].has_duplicates:
            raise ValueError(f"duplicate clump IDs in {name}")
    if not (ids[("validation", 0)].equals(ids[("validation", 1)]) and ids[("validation", 0)].equals(ids[("validation", 5)])):
        raise ValueError("validation ID files differ across buffers")
    if set(ids[("train", 0)]) & set(ids[("validation", 0)]):
        raise ValueError("train and validation overlap")
    return ids


def split_counts(cell: str, labels: pd.DataFrame, flagged: pd.DataFrame, ids: dict) -> list[dict]:
    """Label counts in the train and validation presence rows. No model is involved."""
    rows = []
    for (split, buffer), index in ids.items():
        if not index.isin(labels.index).all():
            raise ValueError("assembly IDs are not all present in the label table")
        part = labels.reindex(index)
        present = part["has_detected_yso"].notna()
        ncl = part.index.isin(flagged.index[flagged["n_classified_zero"]])
        nne = part.index.isin(flagged.index[flagged["n_eligible_non_excess_zero"]])
        n_rows, n_pos = int(present.sum()), int(part["has_detected_yso"].eq(1).sum())
        n_zero = int(part["has_detected_yso"].eq(0).sum())
        rows.append({
            "cell": cell, "split": split, "buffer_arcmin": buffer, "partition_rows": int(len(index)),
            "presence_rows": n_rows, "presence_positive": n_pos, "presence_zero": n_zero,
            "zero_with_N_classified_0": int(ncl.sum()), "zero_with_N_eligible_non_excess_0": int(nne.sum()),
            "presence_rate": n_pos / n_rows if n_rows else None,
            "presence_rate_without_N_classified_0_zeros": n_pos / (n_rows - int(ncl.sum())) if n_rows - int(ncl.sum()) else None,
            "presence_rate_without_N_eligible_non_excess_0_zeros": n_pos / (n_rows - int(nne.sum())) if n_rows - int(nne.sum()) else None,
        })
    return rows


def crosscheck_with_assembly(cell: str, labels: pd.DataFrame, ids: dict) -> dict:
    """The join must reproduce the assembly's own presence mask for train and validation (read from y_* files)."""
    out = {}
    for (split, buffer), name in Y_FILES.items():
        y = pd.read_csv(ASSEMBLY_OUT / name, usecols=["clump_id", f"cell_{cell}__has_detected_yso", f"cell_{cell}__eligible_presence"],
                        dtype={"clump_id": "string"})
        y["clump_id"] = y["clump_id"].astype(str)
        y = y.set_index("clump_id")
        mine = labels.reindex(y.index)["has_detected_yso"]
        theirs = y[f"cell_{cell}__has_detected_yso"]
        same_mask = bool((mine.notna().to_numpy() == y[f"cell_{cell}__eligible_presence"].astype(bool).to_numpy()).all())
        same_value = bool(((mine == theirs) | (mine.isna() & theirs.isna())).all())
        out[f"{split}_buffer{buffer}"] = {"presence_mask_matches": same_mask, "labels_match": same_value, "rows": int(len(y))}
        if not (same_mask and same_value and len(y) == len(ids[(split, buffer)]) and set(y.index) == set(ids[(split, buffer)])):
            raise ValueError(f"Cell {cell} {split} buffer {buffer}: v3.1 join does not reproduce the assembly presence rows")
    return out


def run_p1(cells=CELLS) -> dict:
    ids = read_split_ids()
    summary, flagged_tables, split_rows = {}, [], []
    for cell in cells:
        labels = pd.read_csv(V31_OUT / f"cell_{cell}_presence_labels.csv", dtype={"clump_id": "string"}).assign(
            clump_id=lambda d: d["clump_id"].astype(str)).set_index("clump_id")
        stats = pd.read_csv(EVO_OUT / f"cell_{cell}_primary_clump_stats.csv", dtype={"clump_id": "string"})
        stats["clump_id"] = stats["clump_id"].astype(str)
        stats = stats.set_index("clump_id")
        v2 = pd.read_csv(UPSTREAM_OUT / f"cell_{cell}_primary_clumps.csv", dtype={"clump_id": "string"})
        v2["clump_id"] = v2["clump_id"].astype(str)
        v2 = v2.set_index("clump_id")
        if not stats["N_classified"].reindex(v2.index).eq(v2["N_classified"]).all():
            raise ValueError(f"Cell {cell}: Evo-Stats and v2 N_classified differ")
        flagged = flag_unclassifiable_zeros(stats, labels)
        v32_path = V32_OUT / f"cell_{cell}_presence_labels.csv"
        zero_same_in_v32 = None
        if v32_path.exists():
            v32 = pd.read_csv(v32_path, dtype={"clump_id": "string"}).assign(clump_id=lambda d: d["clump_id"].astype(str)).set_index("clump_id")
            zero_same_in_v32 = set(labels.index[labels["has_detected_yso"].eq(0).fillna(False)]) == set(v32.index[v32["has_detected_yso"].eq(0).fillna(False)])
        zeros = int(labels["has_detected_yso"].eq(0).sum())
        n_cl, n_ne = int(flagged["n_classified_zero"].sum()), int(flagged["n_eligible_non_excess_zero"].sum())
        summary[cell] = {
            "presence_zero_clumps": zeros,
            "zero_clumps_with_N_classified_0": n_cl,
            "zero_clumps_with_N_eligible_non_excess_0": n_ne,
            "zero_with_N_eligible_non_excess_0_but_N_classified_gt_0": int((flagged["n_eligible_non_excess_zero"] & ~flagged["n_classified_zero"]).sum()),
            "fraction_of_zeros_N_classified_0": n_cl / zeros,
            "fraction_of_zeros_N_eligible_non_excess_0": n_ne / zeros,
            "zero_class_identical_in_v3_2_draft": zero_same_in_v32,
            "zero_clumps_with_N_classified_0_and_any_GLIMPSE_AllWISE_detection": int(
                (flagged["n_classified_zero"] & labels.reindex(flagged.index)["N_glimpse_allwise_associated_detections"].gt(0)).sum()),
            "crosscheck_vs_assembly_v2_train_validation_presence_rows": crosscheck_with_assembly(cell, labels, ids),
        }
        sel = flagged.loc[flagged["n_classified_zero"] | flagged["n_eligible_non_excess_zero"]].copy()
        sel.insert(0, "cell", cell)
        for (split, buffer), index in ids.items():
            sel[f"in_{split}_buffer{buffer}"] = sel.index.isin(index)
        sel["in_train_or_validation_buffer0"] = sel["in_train_buffer0"] | sel["in_validation_buffer0"]
        sel["not_in_train_or_validation_buffer0"] = ~sel["in_train_or_validation_buffer0"]
        flagged_tables.append(sel.drop(columns=["in_validation_buffer1", "in_validation_buffer5"]).reset_index())
        split_rows += split_counts(cell, labels, flagged, ids)
        print(f"P1 cell {cell}: zeros={zeros} N_classified==0: {n_cl} N_eligible_non_excess==0: {n_ne}", flush=True)
    return {"cells": summary, "flagged": pd.concat(flagged_tables, ignore_index=True), "splits": pd.DataFrame(split_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    p2 = run_p2()
    p1 = run_p1()
    p2["entity_table"].to_csv(OUT / "p2_unmatched_native_yso_entities_by_category.csv", index=False)
    p2["clump_table"].to_csv(OUT / "p2_hypothetical_gw_only_clump_table.csv", index=False, float_format="%.17g")
    p1["flagged"].to_csv(OUT / "p1_unclassifiable_zero_clumps.csv", index=False, float_format="%.17g")
    p1["splits"].to_csv(OUT / "p1_train_validation_label_counts.csv", index=False, float_format="%.17g")
    cell_d = p2["cells"]["D"]
    cats = cell_d["by_category"]
    write_json({
        "scope": "read-only diagnostics; nothing here changes an upstream rule or label",
        "split_discipline": "train and validation ID/label files only; no test-partition file read; no model fitted",
        "audit_figures": AUDIT,
        "P2": p2["cells"],
        "P2_cell_D_headline": {
            "entities_total": cell_d["unmatched_native_class_I_II_excluded_by_in_radius_candidate_entities"],
            "audit_cites": AUDIT["P2_unmatched_native_yso_cell_D"],
            "GW_candidate_count_gt_0": cats["GW_candidate"]["entities"],
            "GW_eq_0_and_GU_gt_0": cats.get("GU_only_no_GW", {}).get("entities", 0),
            "GW_eq_0_GU_eq_0_UW_gt_0": cats.get("UW_only_no_GW_no_GU", {}).get("entities", 0),
            "remainder": cats.get("no_candidate_remainder", {}).get("entities", 0),
        },
        "P1": p1["cells"],
    }, OUT / "p2_p1_results.json")
    provenance = {
        "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": sha256(Path(__file__)),
        "python": sys.version, "platform": platform.platform(), "pandas": pd.__version__, "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sorted(
            [UPSTREAM_OUT / f"cell_{c}_{k}" for c in CELLS for k in ("detection_labels.parquet", "entity_clump_links.parquet", "primary_clumps.csv")]
            + [UPSTREAM_OUT / "native_classifications.parquet"]
            + [MATCH / f"four_way/cell_{c}_detection_accounting.parquet" for c in CELLS]
            + [EVO_OUT / f"cell_{c}_primary_clump_stats.csv" for c in CELLS]
            + [V31_OUT / f"cell_{c}_presence_labels.csv" for c in CELLS]
            + [V32_OUT / f"cell_{c}_presence_labels.csv" for c in CELLS if (V32_OUT / f"cell_{c}_presence_labels.csv").exists()]
            + [ASSEMBLY_OUT / n for n in [*SPLIT_FILES.values(), *Y_FILES.values()]]
        )},
        "test_partition_files_read": [],
    }
    write_json(provenance, OUT / "p2_p1_provenance.json")
    print("P2/P1 diagnostics complete.", flush=True)


if __name__ == "__main__":
    main()
