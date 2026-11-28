#!/usr/bin/env python3
"""Build the DRAFT v3.2 presence labels for the four positional cells.

Derived from Runs/2026-11-21_presence_label_v3_1/scripts/presence_label.py (SHA-256 recorded in
config.json and provenance.json). Executes the DRAFT Policies/yso_classification_policy_v3_2.md:
count-eligible `classification_conflict_class` entities are presence-positive; mean_class,
binary_class, N_I, N_II, N_YSO and the UKIDSS-only null rule are untouched. Writes only under this
run's outputs/ directory and never modifies frozen runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import runpy
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
FROZEN_RUN = ROOT / "Runs/2026-11-10_presence_label_v3"
FROZEN_SCRIPT = FROZEN_RUN / "scripts/presence_label.py"
FROZEN_PROVENANCE = FROZEN_RUN / "outputs/provenance.json"
V31_RUN = ROOT / "Runs/2026-11-21_presence_label_v3_1"
V31_SCRIPT = V31_RUN / "scripts/presence_label.py"
V31_TEST = V31_RUN / "tests/test_presence_label.py"
V31_PROVENANCE = V31_RUN / "outputs/provenance.json"
V31_OUT = V31_RUN / "outputs"
# Execute definitions directly from the frozen source without creating a cache there.
v3 = SimpleNamespace(**runpy.run_path(str(FROZEN_SCRIPT)))
POLICY = ROOT / "Policies/yso_classification_policy_v3_2.md"
POLICY_V31 = ROOT / "Policies/yso_classification_policy_v3_1.md"
CONFIG = RUN / "config.json"
OUT = RUN / "outputs"

GLIMPSE = "GLIMPSE I"
WISE = "AllWISE"
UKIDSS = v3.UKIDSS
SURVEY_COUNT_COLUMNS = {
    GLIMPSE: "N_glimpse_i_associated_detections",
    WISE: "N_allwise_associated_detections",
    UKIDSS: "N_ukidss_associated_detections",
}
GW_DETECTIONS = "N_glimpse_allwise_associated_detections"
GW_ENTITIES = "N_glimpse_allwise_linked_entities"
REASON_NO_GW = "insufficient_evidence_no_glimpse_wise"
S3 = "has_detected_yso_s3_no_conflict_exclusion"
CARRIED_TARGETS = ("N_I", "N_II", "N_YSO", "mean_class", "binary_class")
PRIMARY_COLUMNS = ("clump_id", *CARRIED_TARGETS)
THRESHOLD = 12.0  # Used only to identify the historical Ks diagnostic columns.
HISTORICAL_DIAGNOSTICS = (
    v3.bright_col(THRESHOLD), "has_detected_yso_s0_strict_ukidss",
    f"has_detected_yso_s1_{v3.tag(THRESHOLD)}",
)
DIAGNOSTICS = (*SURVEY_COUNT_COLUMNS.values(), GW_DETECTIONS, GW_ENTITIES)
SOURCE_KEY = ["survey", "source_id"]
LINK_KEY = ["entity_id", "clump_id"]
LABEL_DTYPES = {c: "Int64" for c in (
    "has_detected_yso", S3, "binary_class", *HISTORICAL_DIAGNOSTICS[1:],
)}

# --- v3.2 additions -----------------------------------------------------------------------
CC_LABEL = "classification_conflict_class"
OTHER_CONFLICT_LABELS = frozenset(v3.CONFLICTS) - {CC_LABEL}
CC_ALL = "N_conflict_class_entities"
CC_ELIGIBLE = "N_conflict_class_eligible_entities"
CONFLICT_OTHER = "N_conflict_other_entities"
YSO_PRESENCE = "N_YSO_presence"
V32_COLUMNS = (CC_ALL, CC_ELIGIBLE, CONFLICT_OTHER, YSO_PRESENCE)
LABEL_COLUMNS = ("has_detected_yso", "presence_null_reason", S3)  # the only v3.1 columns v3.2 may change
UKIDSS_ONLY_GUARDRAIL_IDS = (
    "5044", "5095", "7882", "7930", "7934", "8468", "21187", "23031", "25525", "26470",
    "27181", "28191", "29136",
)


def normalize_keys(frame: pd.DataFrame, keys: list[str], name: str) -> pd.DataFrame:
    """Return validated textual keys without coercing invalid/missing IDs to text."""
    frame = frame.copy()
    for key in keys:
        frame[key] = frame[key].astype("string")
        if frame[key].isna().any() or frame[key].str.strip().eq("").any():
            raise ValueError(f"{name}: null or blank {key}")
    return frame


def require_known_surveys(frame: pd.DataFrame, name: str) -> None:
    unknown = set(frame["survey"].unique()) - SURVEY_COUNT_COLUMNS.keys()
    if unknown:
        raise ValueError(f"{name}: unknown surveys {sorted(unknown)}")


def normalize_associations(raw: pd.DataFrame, parents: pd.Index) -> pd.DataFrame:
    """Reconstruct the same native IDs used in the v2 source-to-entity join."""
    data = normalize_keys(raw, ["survey", "clump_id"], "source associations")
    require_known_surveys(data, "source associations")
    unknown = set(data["clump_id"]) - set(parents)
    if unknown:
        raise ValueError(f"Source associations name unknown parent clumps: {sorted(unknown)[:5]}")
    is_ukidss = data["survey"].eq(UKIDSS)
    ids = pd.to_numeric(data.loc[is_ukidss, "sourceID"], errors="raise")
    if not (np.isfinite(ids) & ids.gt(0) & ids.lt(2 ** 53) & ids.eq(np.floor(ids))).all():
        raise ValueError("Source associations contain an invalid UKIDSS sourceID")
    data["source_id"] = data["designation"].astype("string")
    data.loc[is_ukidss, "source_id"] = ids.astype("int64").astype("string")
    associations = normalize_keys(data[[*SOURCE_KEY, "clump_id"]], ["source_id"], "source associations")
    if associations.duplicated().any():
        raise ValueError("Source associations contain duplicate survey/source/clump keys")
    return associations


def association_counts(associations: pd.DataFrame, parents: pd.Index) -> pd.DataFrame:
    """Count unique native detections attached directly to each parent by survey."""
    counts = pd.DataFrame(index=parents)
    for survey, col in SURVEY_COUNT_COLUMNS.items():
        clumps = associations.loc[associations["survey"].eq(survey), "clump_id"]
        counts[col] = clumps.value_counts().reindex(parents, fill_value=0).astype("int64")
    counts[GW_DETECTIONS] = counts[SURVEY_COUNT_COLUMNS[GLIMPSE]] + counts[SURVEY_COUNT_COLUMNS[WISE]]
    return counts


def require_same_rows(left: pd.DataFrame, right: pd.DataFrame, keys: list[str], name: str) -> None:
    differences = left[keys].merge(right[keys], on=keys, how="outer", indicator=True, validate="one_to_one")
    differences = differences.loc[differences["_merge"].ne("both")]
    if not differences.empty:
        raise ValueError(f"{name}: {len(differences):,} unmatched keys, examples={differences.head().to_dict('records')}")


def verify_association_links(
    associations: pd.DataFrame, detections_raw: pd.DataFrame, entities_raw: pd.DataFrame,
    links: pd.DataFrame,
) -> dict:
    """Verify source coverage, entity native IDs, and the full union of entity/clump pairs."""
    detections = normalize_keys(detections_raw, [*SOURCE_KEY, "entity_id"], "detection ledger")
    require_known_surveys(detections, "detection ledger")
    if detections.duplicated(SOURCE_KEY).any():
        raise ValueError("Detection ledger contains duplicate survey/source keys")
    linked = associations.merge(detections, on=SOURCE_KEY, how="left", validate="many_to_one")
    if linked["entity_id"].isna().any():
        missing = linked.loc[linked["entity_id"].isna(), SOURCE_KEY].head()
        raise ValueError(f"Source associations have no detection entry: {missing.to_dict('records')}")
    if linked[SOURCE_KEY].drop_duplicates().shape[0] != len(detections):
        raise ValueError("Detection ledger has native detections without source associations")
    expected_links = linked[LINK_KEY].drop_duplicates()
    del linked
    require_same_rows(expected_links, links, LINK_KEY, "Association-derived vs recorded entity/clump links")

    if set(detections["entity_id"]) != set(entities_raw["entity_id"]):
        raise ValueError("Detection ledger and entity table entity IDs differ")
    expected_gw = []
    for entity_id, raw in entities_raw[["entity_id", "native_ids_json"]].dropna().itertuples(index=False, name=None):
        native_ids = json.loads(raw)
        if not isinstance(native_ids, dict) or not native_ids or set(native_ids) - {GLIMPSE, WISE}:
            raise ValueError(f"Invalid GLIMPSE/AllWISE native ID map for entity {entity_id}")
        if any(not isinstance(source_id, str) or not source_id.strip() for source_id in native_ids.values()):
            raise ValueError(f"Invalid native source ID for entity {entity_id}")
        expected_gw.extend((survey, source_id, entity_id) for survey, source_id in native_ids.items())
    expected_gw = pd.DataFrame(expected_gw, columns=[*SOURCE_KEY, "entity_id"])
    actual_gw = detections.loc[detections["survey"].ne(UKIDSS)]
    require_same_rows(expected_gw, actual_gw, [*SOURCE_KEY, "entity_id"], "Entity native IDs vs GLIMPSE/AllWISE detection ledger")

    only_ids = entities_raw.loc[entities_raw["native_ids_json"].isna(), "entity_id"]
    expected_ukidss = pd.DataFrame({"entity_id": only_ids, "source_id": only_ids.str[len(v3.UKIDSS_PREFIX):]})
    actual_ukidss = detections.loc[detections["entity_id"].isin(only_ids)]
    if actual_ukidss["survey"].ne(UKIDSS).any():
        raise ValueError("A UKIDSS-only entity contains a different survey in the ledger")
    require_same_rows(expected_ukidss, actual_ukidss, ["entity_id", "source_id"], "UKIDSS-only entity IDs vs detection ledger")
    return {
        "status": "match",
        "association_rows_reconciled": len(associations),
        "distinct_native_detection_keys_reconciled": len(detections),
        "distinct_entity_clump_pairs_reconciled": len(expected_links),
        "glimpse_allwise_entity_native_ids_reconciled": len(expected_gw),
        "ukidss_only_entities_reconciled": len(expected_ukidss),
    }


def linked_counts(
    cell: str, associations: pd.DataFrame, parents: pd.Index, direct_counts: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    def read(kind, columns):
        return pd.read_parquet(v3.UPSTREAM_OUT / f"cell_{cell}_{kind}.parquet", columns=columns)

    entities_raw = read("entities", ["entity_id", "label", "count_eligible", "native_ids_json"])
    entities = v3.prepare_entities(entities_raw)
    links = v3.validate_links(read("entity_clump_links", LINK_KEY), entities, parents)
    detections = read("detection_labels", [*SOURCE_KEY, "entity_id"])
    receipt = verify_association_links(associations, detections, entities_raw, links)
    del detections, entities_raw

    joined = v3.link_table(entities, links)
    cls_i, cls_ii = joined["is_class_I"], joined["is_class_II"]
    eligible = joined["count_eligible"]
    only_ukidss = joined["is_ukidss_only"]
    is_cc = joined["label"].eq(CC_LABEL)
    counts = pd.DataFrame(index=parents)
    for col, mask in {
        "N_I_entities": eligible & cls_i,
        "N_II_entities": eligible & cls_ii,
        "N_YSO_held_native_entities": cls_i | cls_ii,
        "N_conflict_entities": joined["is_conflict"],
        "N_ukidss_only_entities": only_ukidss,
        GW_ENTITIES: ~only_ukidss,
        CC_ALL: is_cc,
        CC_ELIGIBLE: is_cc & eligible,
        CONFLICT_OTHER: joined["is_conflict"] & ~is_cc,
    }.items():
        counts[col] = v3._per_clump(joined, mask, parents)
    counts["N_YSO_primary_entities"] = counts["N_I_entities"] + counts["N_II_entities"]
    direct_zero = direct_counts[GW_DETECTIONS].eq(0)
    derived_zero = counts[GW_ENTITIES].eq(0)
    if not direct_zero.equals(derived_zero):
        differing = direct_zero.index[direct_zero.ne(derived_zero)].tolist()
        raise ValueError(f"Cell {cell}: direct and entity-derived no-GLIMPSE/AllWISE clumps differ: {differing[:10]}")
    receipt["parents_without_glimpse_allwise_direct"] = int(direct_zero.sum())
    receipt["parents_without_glimpse_allwise_entity_derived"] = int(derived_zero.sum())
    return counts, receipt


def require_equal_columns(actual: pd.DataFrame, expected: pd.DataFrame, columns: tuple[str, ...], name: str) -> dict:
    """Fail on any different value or null mask after an exact clump-ID join."""
    v3.require_unique(actual.index.to_series(), f"{name}, output clump_id")
    v3.require_unique(expected.index.to_series(), f"{name}, reference clump_id")
    if set(actual.index) != set(expected.index):
        raise ValueError(f"{name}: clump universes differ")
    aligned = expected.reindex(actual.index)
    differences = {}
    for col in columns:
        left, right = actual[col], aligned[col]
        unequal = ~(left.eq(right).fillna(False) | (left.isna() & right.isna()))
        if unequal.any():
            differences[col] = {"rows": int(unequal.sum()), "examples": actual.index[unequal].tolist()[:5]}
    if differences:
        raise ValueError(f"{name}: carried/preserved column mismatch: {differences}")
    return {"status": "match", "rows": len(actual), "columns": list(columns)}


def apply_minimum_evidence(screened: pd.DataFrame, n_gw: pd.Series) -> pd.DataFrame:
    """Withhold zero where the parent has no associated GLIMPSE/AllWISE detection."""
    if not screened.index.equals(n_gw.index):
        raise ValueError("Association counts and screened labels cover different parent indexes")
    no_gw = v3._int_array(n_gw, "associated GLIMPSE/AllWISE detections") == 0
    if (screened["label"].eq(1).fillna(False) & no_gw).any():
        raise ValueError("Accepted primary YSO with no associated GLIMPSE/AllWISE detection")
    mask = screened["label"].eq(0).fillna(False) & no_gw
    revised = screened.copy()
    revised.loc[mask, "label"] = pd.NA
    revised.loc[mask, "reason"] = REASON_NO_GW
    return revised


def conflict_class_counts(counts: pd.DataFrame) -> pd.DataFrame:
    """The three v3.2 count columns. Absent columns mean 'no class-conflict entity' (v3.1 behaviour).

    The published run always supplies them from the entity/link tables, and verify_expected compares
    their totals with the expected inventory, so a silent default cannot pass the real run.
    """
    zeros = pd.Series(0, index=counts.index, dtype="int64")
    cc_all = counts[CC_ALL].astype("int64") if CC_ALL in counts else zeros
    cc_eligible = counts[CC_ELIGIBLE].astype("int64") if CC_ELIGIBLE in counts else zeros
    if (cc_eligible > cc_all).any():
        raise ValueError("count-eligible class-conflict entities exceed all class-conflict entities")
    if CONFLICT_OTHER in counts:
        other = counts[CONFLICT_OTHER].astype("int64")
    else:
        other = counts["N_conflict_entities"].astype("int64") - cc_all
    if (other < 0).any():
        raise ValueError("class-conflict entities exceed all conflict entities")
    return pd.DataFrame({CC_ALL: cc_all, CC_ELIGIBLE: cc_eligible, CONFLICT_OTHER: other})


def build_table(
    cell: str, primary: pd.DataFrame, held: pd.DataFrame, counts: pd.DataFrame,
    direct_counts: pd.DataFrame, v2_primary: pd.DataFrame, frozen: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    primary = primary.reindex(counts.index)
    held = held.reindex(counts.index)
    integrity = {
        "carried_columns_vs_v2_primary": require_equal_columns(
            primary, v2_primary, CARRIED_TARGETS, f"Cell {cell} integrity vs v2 primary",
        ),
        "carried_columns_vs_frozen_v3": require_equal_columns(
            primary, frozen, CARRIED_TARGETS, f"Cell {cell} integrity vs frozen v3",
        ),
    }
    # Keep the existing entity/link check before applying the revised rule.
    integrity["entity_link_recompute_vs_evo_stats"] = v3.recompute_check(
        counts, primary.reset_index(), held.reset_index(), cell,
    )
    # Reproduce the frozen v3 baseline with the unchanged v3 rule, exactly as v3.1 did.
    legacy = v3.presence_labels(primary["N_YSO"], held["N_YSO"], counts["N_conflict_entities"])
    legacy_s3 = v3.presence_labels(primary["N_YSO"], held["N_YSO"], counts["N_conflict_entities"], conflict_excludes=False)
    before = pd.DataFrame({
        "has_detected_yso": legacy["label"],
        "presence_null_reason": legacy["reason"],
        "N_possible_yso_unresolved": legacy["N_possible_yso_unresolved"],
        "N_conflict_entities": counts["N_conflict_entities"],
        "N_ukidss_only_entities": counts["N_ukidss_only_entities"],
        "N_YSO_held_native": held["N_YSO"],
        S3: legacy_s3["label"],
    })
    integrity["baseline_reproduced_vs_frozen_v3"] = require_equal_columns(
        before, frozen, tuple(before.columns), f"Cell {cell} integrity vs frozen v3 baseline",
    )
    # v3.2: count-eligible class-conflict entities are presence-positive; they stop acting as conflicts.
    cc = conflict_class_counts(counts)
    presence_primary = primary["N_YSO"] + cc[CC_ELIGIBLE]
    presence_held = held["N_YSO"] + cc[CC_ALL]
    revised_raw = v3.presence_labels(presence_primary, presence_held, cc[CONFLICT_OTHER])
    revised_raw_s3 = v3.presence_labels(presence_primary, presence_held, cc[CONFLICT_OTHER], conflict_excludes=False)
    revised = apply_minimum_evidence(revised_raw, direct_counts[GW_DETECTIONS])
    revised_s3 = apply_minimum_evidence(revised_raw_s3, direct_counts[GW_DETECTIONS])
    table = before.assign(
        has_detected_yso=revised["label"], presence_null_reason=revised["reason"],
        N_possible_yso_unresolved=revised_raw["N_possible_yso_unresolved"],
    )
    table[S3] = revised_s3["label"]
    table = table.join([primary[list(CARRIED_TARGETS)], frozen[list(HISTORICAL_DIAGNOSTICS)], direct_counts, counts[[GW_ENTITIES]]])
    table = table.join(cc[[CC_ALL, CC_ELIGIBLE, CONFLICT_OTHER]])
    table[YSO_PRESENCE] = presence_primary
    return table.reset_index()[v3.output_columns(THRESHOLD) + list(DIAGNOSTICS) + list(V32_COLUMNS)], integrity


def read_stats(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype={"clump_id": "string", **LABEL_DTYPES}, float_precision="round_trip")
    return v3.validate_stats(raw, str(path), columns).set_index("clump_id")


def process_cell(
    cell: str, associations: pd.DataFrame, parents: pd.Index, direct_counts: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    primary = read_stats(v3.EVO_OUT / f"cell_{cell}_primary_clump_stats.csv", PRIMARY_COLUMNS)
    held = read_stats(v3.EVO_OUT / f"cell_{cell}_held_native_clump_stats.csv", ("clump_id", "N_I", "N_II", "N_YSO"))
    v2_primary = read_stats(v3.UPSTREAM_OUT / f"cell_{cell}_primary_clumps.csv", PRIMARY_COLUMNS)
    frozen = read_stats(FROZEN_RUN / f"outputs/cell_{cell}_presence_labels.csv", tuple(v3.output_columns(THRESHOLD)))
    for name, table in (("Evo-Stats primary", primary), ("Evo-Stats held_native", held)):
        if set(table.index) != set(parents):
            raise ValueError(f"Cell {cell} {name} does not cover exactly the accepted parent IDs")
    counts, sources = linked_counts(cell, associations, parents, direct_counts)
    table, integrity = build_table(cell, primary, held, counts, direct_counts, v2_primary, frozen)
    changed = changes_by_id(table, frozen, cell)
    return table, changed, {"associations_and_entities": sources, **integrity}


def changes_by_id(table: pd.DataFrame, frozen: pd.DataFrame, cell: str) -> pd.DataFrame:
    """Frozen-v3 zeros that are null now (the minimum-detection rule, unchanged from v3.1)."""
    key = "has_detected_yso"
    reason = "presence_null_reason"
    indexed = table.set_index("clump_id")
    old = frozen.reindex(indexed.index)
    changed = indexed.loc[old[key].eq(0).fillna(False) & indexed[key].isna(), [key, reason, S3, *DIAGNOSTICS]].copy()
    changed.insert(0, "has_detected_yso_v3", old[key])
    changed.insert(3, "has_detected_yso_s3_v3", old[S3])
    changed.insert(0, "cell", cell)
    return changed.reset_index()


def verify_expected(
    table: pd.DataFrame, changed: pd.DataFrame, direct_counts: pd.DataFrame,
    config: dict, cell: str,
) -> dict:
    reported = v3.label_counts(table["has_detected_yso"])
    reported["null_no_glimpse_wise"] = int(table["presence_null_reason"].eq(REASON_NO_GW).sum())
    reported["null_possible_yso_unresolved_only"] = int(table["presence_null_reason"].eq(v3.REASON_POSSIBLE).sum())
    reported["null_conflict_only"] = int(table["presence_null_reason"].eq(v3.REASON_CONFLICT).sum())
    reported["null_both"] = int(table["presence_null_reason"].eq(f"{v3.REASON_POSSIBLE};{v3.REASON_CONFLICT}").sum())
    reported["conflict_class_entity_clump_links"] = int(table[CC_ALL].sum())
    reported["clumps_with_conflict_class_entity"] = int((table[CC_ALL] > 0).sum())
    for key, expected in config["expected_counts"][cell].items():
        if reported[key] != expected:
            raise ValueError(f"Cell {cell}: {key} readback {reported[key]} differs from expected {expected}")
    expected_ids = set(config["expected_zero_to_null_clump_ids"])
    direct_ids = set(direct_counts.index[direct_counts[GW_DETECTIONS].eq(0)])
    if not (set(changed["clump_id"]) == direct_ids == expected_ids):
        raise ValueError(f"Cell {cell}: changed, direct no-GLIMPSE/WISE, or expected IDs differ")
    if not (changed["has_detected_yso_s3_v3"].eq(0).all() and changed[S3].isna().all()):
        raise ValueError(f"Cell {cell}: revised S3 did not withhold the expected zeros")
    s3_counts = v3.label_counts(table[S3])
    for key, expected in config["expected_s3_counts"][cell].items():
        if s3_counts[key] != expected:
            raise ValueError(f"Cell {cell}: S3 {key} readback {s3_counts[key]} differs from expected {expected}")
    return reported


# ----------------------------------------------------------------------- v3.1 comparison

def independent_conflict_class_inventory(cell: str, parents: pd.Index) -> dict:
    """Class-conflict inventory straight from the v2 tables, sharing no code with the rule path."""
    entities = pd.read_parquet(
        v3.UPSTREAM_OUT / f"cell_{cell}_entities.parquet",
        columns=["entity_id", "label", "count_eligible", "terminal_status"],
    )
    links = pd.read_parquet(v3.UPSTREAM_OUT / f"cell_{cell}_entity_clump_links.parquet", columns=LINK_KEY)
    cc_entities = entities.loc[entities["label"].eq(CC_LABEL)]
    cc_links = links.merge(cc_entities[["entity_id", "count_eligible"]], on="entity_id", how="inner", validate="many_to_one")
    cc_links["clump_id"] = cc_links["clump_id"].astype(str)
    outside = set(cc_links["clump_id"]) - set(parents)
    if outside:
        raise ValueError(f"Cell {cell}: class-conflict links name clumps outside the parent universe: {sorted(outside)[:5]}")
    return {
        "entities": int(len(cc_entities)),
        "entities_count_eligible": int(cc_entities["count_eligible"].sum()),
        "entities_accepted_terminal_status": int(cc_entities["terminal_status"].isin(["accepted_pair", "accepted_multi"]).sum()),
        "entity_clump_links": int(len(cc_links)),
        "clumps": sorted(set(cc_links["clump_id"])),
        "clumps_with_count_eligible_entity": sorted(set(cc_links.loc[cc_links["count_eligible"], "clump_id"])),
    }


def read_v31(cell: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The published v3.1 table, typed and as raw text."""
    path = V31_OUT / f"cell_{cell}_presence_labels.csv"
    typed = pd.read_csv(path, dtype={"clump_id": "string", **LABEL_DTYPES}, float_precision="round_trip")
    typed["clump_id"] = typed["clump_id"].astype(str)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return typed, raw


def label_text(series: pd.Series) -> pd.Series:
    return series.map(lambda v: "null" if pd.isna(v) else str(int(v)))


def transition_table(cell: str, table: pd.DataFrame, v31: pd.DataFrame, links_cc: dict) -> pd.DataFrame:
    """One row per clump whose primary label, S3 label or null reason differs from v3.1."""
    new = table.set_index("clump_id")
    old = v31.set_index("clump_id").reindex(new.index)
    frame = pd.DataFrame(index=new.index)
    frame["has_detected_yso_v3_1"] = old["has_detected_yso"]
    frame["has_detected_yso_v3_2"] = new["has_detected_yso"]
    frame["presence_null_reason_v3_1"] = old["presence_null_reason"] if "presence_null_reason" in old else pd.NA
    frame["presence_null_reason_v3_2"] = new["presence_null_reason"]
    frame["s3_v3_1"] = old[S3]
    frame["s3_v3_2"] = new[S3]
    frame["primary_transition"] = label_text(frame["has_detected_yso_v3_1"]) + "->" + label_text(frame["has_detected_yso_v3_2"])
    frame["s3_transition"] = label_text(frame["s3_v3_1"]) + "->" + label_text(frame["s3_v3_2"])
    frame["N_conflict_class_entities"] = new[CC_ALL]
    frame["N_conflict_class_eligible_entities"] = new[CC_ELIGIBLE]
    frame["N_conflict_other_entities"] = new[CONFLICT_OTHER]
    frame["N_conflict_entities_v3_1"] = new["N_conflict_entities"]
    frame["N_possible_yso_unresolved"] = new["N_possible_yso_unresolved"]
    frame["N_YSO"] = new["N_YSO"]
    frame["in_independent_class_conflict_clump_set"] = frame.index.isin(links_cc["clumps"])
    reason_changed = ~(
        frame["presence_null_reason_v3_1"].eq(frame["presence_null_reason_v3_2"]).fillna(False)
        | (frame["presence_null_reason_v3_1"].isna() & frame["presence_null_reason_v3_2"].isna())
    )
    changed = (
        frame["primary_transition"].str.split("->").str[0].ne(frame["primary_transition"].str.split("->").str[1])
        | frame["s3_transition"].str.split("->").str[0].ne(frame["s3_transition"].str.split("->").str[1])
        | reason_changed
    )
    out = frame.loc[changed].copy()
    out.insert(0, "cell", cell)
    return out.reset_index()


def column_digest(series: pd.Series) -> str:
    return hashlib.sha256("\n".join(series.tolist()).encode()).hexdigest()


def verify_against_v31(
    cell: str, table: pd.DataFrame, stage_csv: Path, links_cc: dict, config: dict,
) -> tuple[dict, pd.DataFrame]:
    """Every claim of the policy's verification list, tested on the staged CSV against published v3.1."""
    typed31, raw31 = read_v31(cell)
    new_raw = pd.read_csv(stage_csv, dtype=str, keep_default_na=False)
    if raw31["clump_id"].tolist() != new_raw["clump_id"].tolist():
        raise ValueError(f"Cell {cell}: clump order or universe differs from v3.1")
    missing = [c for c in raw31.columns if c not in new_raw.columns]
    if missing:
        raise ValueError(f"Cell {cell}: v3.2 table lacks v3.1 columns {missing}")
    cc_clumps = set(links_cc["clumps"])
    in_cc = new_raw["clump_id"].isin(cc_clumps).to_numpy()
    identical, restricted = {}, {}
    for column in raw31.columns:
        same = raw31[column].to_numpy() == new_raw[column].to_numpy()
        if column in LABEL_COLUMNS:
            # May differ only for clumps that have a class-conflict entity.
            if not same[~in_cc].all():
                bad = new_raw.loc[~same & ~in_cc, "clump_id"].tolist()[:5]
                raise ValueError(f"Cell {cell}: {column} changed for clumps without a class-conflict entity: {bad}")
            restricted[column] = {"rows_changed": int((~same).sum()), "all_changed_rows_have_class_conflict_entity": True}
        else:
            if not same.all():
                bad = new_raw.loc[~same, "clump_id"].tolist()[:5]
                raise ValueError(f"Cell {cell}: v3.1 column {column} differs from v3.1 (examples {bad})")
            identical[column] = column_digest(new_raw[column]) == column_digest(raw31[column])
    must_match = ["N_I", "N_II", "N_YSO", "mean_class", "binary_class", "N_YSO_held_native", "N_possible_yso_unresolved"]
    for column in must_match:
        if not identical.get(column, False):
            raise ValueError(f"Cell {cell}: {column} is not byte-identical to v3.1")

    guard = new_raw["clump_id"].isin(UKIDSS_ONLY_GUARDRAIL_IDS).to_numpy()
    expected_ids = set(config["expected_zero_to_null_clump_ids"])
    if expected_ids != set(UKIDSS_ONLY_GUARDRAIL_IDS) or int(guard.sum()) != 13:
        raise ValueError(f"Cell {cell}: UKIDSS-only guardrail ID list is inconsistent")
    guarded = table.loc[table["clump_id"].isin(UKIDSS_ONLY_GUARDRAIL_IDS)]
    ok = bool(
        guarded["has_detected_yso"].isna().all() and guarded["presence_null_reason"].eq(REASON_NO_GW).all()
        and guarded[S3].isna().all() and guarded[GW_DETECTIONS].eq(0).all()
    )
    if not ok:
        raise ValueError(f"Cell {cell}: UKIDSS-only presence-null guardrail violated")
    no_gw = table[GW_DETECTIONS].eq(0)
    if not (table.loc[no_gw, "has_detected_yso"].isna().all() and no_gw.sum() == 13):
        raise ValueError(f"Cell {cell}: clumps without GLIMPSE/AllWISE are not exactly the 13 nulls")

    transitions = transition_table(cell, table, typed31, links_cc)
    if not transitions["in_independent_class_conflict_clump_set"].all():
        bad = transitions.loc[~transitions["in_independent_class_conflict_clump_set"], "clump_id"].tolist()[:5]
        raise ValueError(f"Cell {cell}: a clump changed without a class-conflict entity: {bad}")
    allowed_primary = {"null->1"}
    allowed_s3 = {"0->1", "null->1"}
    if not set(transitions["primary_transition"]).issubset(allowed_primary | {"1->1", "0->0", "null->null"}):
        raise ValueError(f"Cell {cell}: unexpected primary transitions {sorted(set(transitions['primary_transition']))}")
    moved = transitions.loc[transitions["primary_transition"].eq("null->1")]
    if not set(transitions["s3_transition"]).issubset(allowed_s3 | {"1->1", "0->0", "null->null"}):
        raise ValueError(f"Cell {cell}: unexpected S3 transitions {sorted(set(transitions['s3_transition']))}")
    zeros_same = (
        set(typed31.loc[typed31["has_detected_yso"].eq(0).fillna(False), "clump_id"])
        == set(table.loc[table["has_detected_yso"].eq(0).fillna(False), "clump_id"])
    )
    if not zeros_same:
        raise ValueError(f"Cell {cell}: the zero class changed")
    eligible_cc = set(links_cc["clumps_with_count_eligible_entity"])
    s3_zero_cc = table.loc[table["clump_id"].isin(eligible_cc) & table[S3].eq(0).fillna(False)]
    if not s3_zero_cc.empty:
        raise ValueError(f"Cell {cell}: S3 is 0 for clumps with a count-eligible class-conflict entity: {s3_zero_cc['clump_id'].tolist()[:5]}")
    # S3 may not fall below the primary label anywhere.
    primary_one = table["has_detected_yso"].eq(1).fillna(False)
    if not table.loc[primary_one, S3].eq(1).all():
        raise ValueError(f"Cell {cell}: S3 is below the primary label for some positive clumps")
    # Every clump with a count-eligible class-conflict entity is primary 1.
    forced = table.loc[table["clump_id"].isin(eligible_cc)]
    if not forced["has_detected_yso"].eq(1).all():
        raise ValueError(f"Cell {cell}: a clump with a count-eligible class-conflict entity is not presence 1")

    typed31_idx = typed31.set_index("clump_id")
    new_idx = table.set_index("clump_id")
    cc_all_mask = new_idx[CC_ALL] > 0
    v31_conflict_only = typed31_idx["presence_null_reason"].eq(v3.REASON_CONFLICT).fillna(False)
    other_only = v31_conflict_only & (new_idx[CC_ALL] == 0)
    receipt = {
        "status": "match",
        "v3_1_columns_identical_as_text": sorted(identical),
        "label_columns_changed_only_in_class_conflict_clumps": restricted,
        "mean_class_binary_class_byte_identical": {c: identical[c] for c in ("N_I", "N_II", "N_YSO", "mean_class", "binary_class")},
        "column_sha256": {c: column_digest(new_raw[c]) for c in ("N_I", "N_II", "N_YSO", "mean_class", "binary_class")},
        "ukidss_only_guardrail": {
            "ids": list(UKIDSS_ONLY_GUARDRAIL_IDS),
            "all_null_with_reason_insufficient_evidence_no_glimpse_wise_in_primary_and_s3": True,
        },
        "zero_class_identical_to_v3_1": True,
        "changed_clumps": int(len(transitions)),
        "changed_clumps_all_contain_class_conflict_entity": True,
        "primary_transitions": transitions["primary_transition"].value_counts().to_dict(),
        "s3_transitions": transitions["s3_transition"].value_counts().to_dict(),
        "null_to_one_by_v3_1_reason": moved["presence_null_reason_v3_1"].fillna("none").value_counts().to_dict(),
        "s3_never_zero_for_clumps_with_count_eligible_class_conflict_entity": True,
        "s3_not_below_primary_positive": True,
        "independent_class_conflict_inventory": {k: v for k, v in links_cc.items() if not k.startswith("clumps")},
        "independent_class_conflict_clumps": len(cc_clumps),
        "audit_reconciliation": {
            "v3_1_clumps_null_reason_conflict_only": int(v31_conflict_only.sum()),
            "v3_1_conflict_only_clumps_flipped_to_zero_in_s3": int((v31_conflict_only & typed31_idx[S3].eq(0).fillna(False)).sum()),
            "of_which_contain_class_conflict_entity": int((v31_conflict_only & cc_all_mask).sum()),
            "of_which_only_other_conflict_labels": int(other_only.sum()),
            "of_which_contain_both_class_conflict_and_other_conflict_labels": int((v31_conflict_only & cc_all_mask & (new_idx[CONFLICT_OTHER] > 0)).sum()),
            "class_conflict_clumps_with_primary_one_in_v3_1": int((cc_all_mask & typed31_idx["has_detected_yso"].eq(1).fillna(False)).sum()),
        },
    }
    return receipt, transitions


def transition_summary(transitions: pd.DataFrame, table: pd.DataFrame, cell: str) -> pd.DataFrame:
    rows = []
    if len(transitions):
        grouped = transitions.groupby(
            ["primary_transition", "s3_transition", "presence_null_reason_v3_1"], dropna=False,
        ).size().reset_index(name="clumps")
        for record in grouped.to_dict("records"):
            reason = record["presence_null_reason_v3_1"]
            rows.append({
                "cell": cell, "primary_transition": record["primary_transition"], "s3_transition": record["s3_transition"],
                "presence_null_reason_v3_1": "none" if pd.isna(reason) else reason, "clumps": int(record["clumps"]),
            })
    unchanged_with_cc = int(((table[CC_ALL] > 0) & ~table["clump_id"].isin(transitions["clump_id"])).sum())
    rows.append({
        "cell": cell, "primary_transition": "1->1", "s3_transition": "1->1", "presence_null_reason_v3_1": "none",
        "clumps": unchanged_with_cc,
    })
    return pd.DataFrame(rows)


def fingerprint_inputs() -> tuple[dict, dict]:
    """Validate frozen v3 and v3.1 ancestry; fingerprint all data, code and policy for this run."""
    original = json.loads(FROZEN_PROVENANCE.read_text())
    sources = {path: original["input_hashes_sha256"][path] for path in original["input_hashes_sha256"]
               if "unique_survey_detections/ukidss.parquet" not in path}
    sources.update(original["output_hashes_sha256"])
    snapshots = {path: v3.sha256(ROOT / path) for path in sources}
    original_policy = str(v3.POLICY_V3.relative_to(ROOT))
    bad = [path for path, expected in sources.items() if snapshots[path] != expected and path != original_policy]
    if bad:
        raise ValueError(f"Frozen v3 ancestry hashes differ from its execution receipt: {bad}")
    historical = {
        "run": FROZEN_RUN.name,
        "provenance_path": str(FROZEN_PROVENANCE.relative_to(ROOT)),
        "provenance_sha256": v3.sha256(FROZEN_PROVENANCE),
        "author_credit_as_recorded": original["authorship_statement"],
        "original_executed_policy_sha256": sources[original_policy],
        "present_v3_policy_sha256": snapshots[original_policy],
        "present_policy_bytes_match_original_execution": snapshots[original_policy] == sources[original_policy],
        "frozen_output_hashes_verified": len(original["output_hashes_sha256"]),
    }
    v31 = json.loads(V31_PROVENANCE.read_text())
    v31_recorded = {**v31["input_hashes_sha256"], **v31["output_hashes_sha256"]}
    v31_files = [V31_SCRIPT, V31_TEST, V31_RUN / "config.json", V31_RUN / "README.md", POLICY_V31, V31_PROVENANCE,
                 *sorted(p for p in V31_OUT.iterdir() if p.is_file() and p.name != "provenance.json")]
    v31_current = {str(p.relative_to(ROOT)): v3.sha256(p) for p in v31_files}
    stale = [path for path, digest in v31_current.items() if path in v31_recorded and v31_recorded[path] != digest]
    if stale:
        raise ValueError(f"v3.1 files differ from the v3.1 execution receipt: {stale}")
    script_key = str(V31_SCRIPT.relative_to(ROOT))
    historical["v3_1"] = {
        "run": V31_RUN.name,
        "provenance_path": str(V31_PROVENANCE.relative_to(ROOT)),
        "provenance_sha256": v3.sha256(V31_PROVENANCE),
        "script_path": script_key,
        "script_sha256_current": v31_current[script_key],
        "script_sha256_recorded_in_v3_1_receipt": v31_recorded.get(script_key),
        "policy_sha256": v31_current[str(POLICY_V31.relative_to(ROOT))],
        "files_checked_against_v3_1_receipt": sum(1 for path in v31_current if path in v31_recorded),
        "authorship_as_recorded": v31["authorship"],
    }
    snapshots.update(v31_current)
    revision_files = [CONFIG, POLICY, RUN / "README.md", RUN / "tests/test_presence_label_v3_2.py",
                      RUN / "tests/test_v3_1_suite_against_v3_2.py", Path(__file__), FROZEN_PROVENANCE]
    snapshots.update({str(path.relative_to(ROOT)): v3.sha256(path) for path in revision_files if path.exists()})
    return snapshots, historical


def run(tests_log: Path | None = None) -> dict:
    config = json.loads(CONFIG.read_text())
    input_hashes, historical = fingerprint_inputs()
    parents = v3.load_parent_ids(expected=config["expected_parent_clumps"])
    raw = pd.read_parquet(v3.ASSOCIATIONS, columns=["survey", "designation", "sourceID", "clump_id"])
    associations = normalize_associations(raw, parents)
    del raw
    direct_counts = association_counts(associations, parents)
    no_gw = direct_counts[GW_DETECTIONS].eq(0)
    total = direct_counts[list(SURVEY_COUNT_COLUMNS.values())].sum(axis=1)
    inventory = {
        "parents": len(parents),
        "associated_detection_rows_by_survey": {survey: int(direct_counts[col].sum()) for survey, col in SURVEY_COUNT_COLUMNS.items()},
        "parents_without_glimpse_allwise": int(no_gw.sum()),
        "parents_without_any_detections": int(total.eq(0).sum()),
        "parents_with_exactly_one_ukidss_only_detection": int((no_gw & total.eq(1)).sum()),
    }
    for key, expected in config["expected_inventory"].items():
        if inventory[key] != expected:
            raise ValueError(f"{key} readback {inventory[key]} differs from expected {expected}")

    results, verification, v31_checks, transitions_all, summary_rows, transition_rows = {}, {}, {}, [], [], []
    cc_inventories, zero_to_null = {}, []
    with tempfile.TemporaryDirectory(prefix=".presence-build-", dir=RUN) as work:
        stage = Path(work)
        outputs = []
        for cell in v3.CELLS:
            table, changed, integrity = process_cell(cell, associations, parents, direct_counts)
            counts = verify_expected(table, changed, direct_counts, config, cell)
            zero_to_null.append(changed)
            results[cell] = {"primary_v3_2": counts, "S3_v3_2": v3.label_counts(table[S3])}
            verification[cell] = integrity
            path = stage / f"cell_{cell}_presence_labels.csv"
            v3.write_csv(table, path)
            outputs.append(path)
            links_cc = independent_conflict_class_inventory(cell, parents)
            for key, expected in config["expected_conflict_class_inventory"][cell].items():
                actual = len(links_cc["clumps"]) if key == "clumps" else links_cc[key]
                if actual != expected:
                    raise ValueError(f"Cell {cell}: independent class-conflict {key} readback {actual} differs from expected {expected}")
            cc_inventories[cell] = {k: v for k, v in links_cc.items() if not k.startswith("clumps")}
            cc_inventories[cell]["clumps"] = len(links_cc["clumps"])
            v31_receipt, transitions = verify_against_v31(cell, table, path, links_cc, config)
            expected_t = config["expected_transitions"][cell]
            observed_t = {
                "primary_null_to_1": int(transitions["primary_transition"].eq("null->1").sum()),
                "s3_0_to_1": int(transitions["s3_transition"].eq("0->1").sum()),
                "s3_null_to_1": int(transitions["s3_transition"].eq("null->1").sum()),
                "changed_clumps": int(len(transitions)),
            }
            for key, expected in expected_t.items():
                if observed_t[key] != expected:
                    raise ValueError(f"Cell {cell}: transition {key} readback {observed_t[key]} differs from expected {expected}")
            v31_receipt["observed_transitions"] = observed_t
            v31_checks[cell] = v31_receipt
            transitions_all.append(transitions)
            transition_rows.append(transition_summary(transitions, table, cell))
            reference31 = read_v31(cell)[0]
            for variant, series in {
                "primary_v3_2": table["has_detected_yso"], "S3_v3_2": table[S3],
                "reference_v3_1_primary": reference31["has_detected_yso"], "reference_v3_1_S3": reference31[S3],
                "historical_v3_S0": table[HISTORICAL_DIAGNOSTICS[1]], "historical_v3_S1_K_lt_12": table[HISTORICAL_DIAGNOSTICS[2]],
            }.items():
                summary_rows.append({"cell": cell, "variant": variant, **v3.label_counts(series)})
            print(f"Cell {cell}: 1={counts['has_1']:,} 0={counts['has_0']:,} null={counts['null']:,} "
                  f"changed={len(transitions)}", flush=True)

        review = {"status": "all_match", "inventory": inventory, "cells": verification}
        review["v3_1_comparison"] = v31_checks
        review["independent_class_conflict_inventory"] = cc_inventories
        review["ukidss_only_guardrail"] = {
            "rule": "N_glimpse + N_allwise == 0 -> has_detected_yso null (v3.1 rule preserved)",
            "clump_ids": list(UKIDSS_ONLY_GUARDRAIL_IDS),
            "status_in_every_cell": "preserved",
        }
        d = v31_checks["D"]
        review["audit_reproduction_cell_D"] = {
            "audit_cites_accepted_class_conflict_entities": config["audit_figures"]["cell_D_class_conflict_entities"],
            "observed_class_conflict_entities_count_eligible": cc_inventories["D"]["entities_count_eligible"],
            "observed_class_conflict_entities_accepted": cc_inventories["D"]["entities_accepted_terminal_status"],
            "reproduced": cc_inventories["D"]["entities_count_eligible"] == config["audit_figures"]["cell_D_class_conflict_entities"],
            "audit_cites_conflict_only_clumps_flipped_to_zero_in_s3": config["audit_figures"]["cell_D_conflict_only_clumps_flipped_in_s3"],
            "observed_v3_1": d["audit_reconciliation"],
            "reproduced_as_count_of_all_conflict_labels": (
                d["audit_reconciliation"]["v3_1_conflict_only_clumps_flipped_to_zero_in_s3"]
                == config["audit_figures"]["cell_D_conflict_only_clumps_flipped_in_s3"]
            ),
            "difference_explained": (
                "266 is the count of v3.1 clumps with null reason 'conflict' (all four conflict labels), all flipped to 0 in v3.1 S3. "
                "Only the subset that contains a classification_conflict_class entity is affected by v3.2; the rest carry "
                "branch_disagreement, discordant_selection or classification_conflict_yso_vs_contaminant and are unchanged."
            ),
        }
        summary = {"state": config["state"], "meaning_of_zero": config["meaning_of_zero"],
                   "inventory": inventory, "cells": results,
                   "transitions": {c: v31_checks[c]["observed_transitions"] for c in v31_checks}}
        transitions_frame = pd.concat(transitions_all, ignore_index=True)
        for name, frame in (
            ("presence_summary.csv", pd.DataFrame(summary_rows)),
            ("zero_to_null_by_clump.csv", pd.concat(zero_to_null, ignore_index=True)),
            ("v3_1_to_v3_2_transitions_by_clump.csv", transitions_frame),
            ("transition_summary.csv", pd.concat(transition_rows, ignore_index=True)),
        ):
            path = stage / name
            v3.write_csv(frame, path)
            outputs.append(path)
        for name, data in (("verification.json", review), ("run_summary.json", summary)):
            path = stage / name
            v3.write_json(data, path)
            outputs.append(path)
        if tests_log is not None:
            path = stage / "tests.log"
            shutil.copyfile(tests_log, path)
            outputs.append(path)

        provenance = {
            "run": RUN.name, "run_date": config["date"], "state": config["state"],
            "authorship": config["authorship"], "historical_v3": historical,
            "v3_1_script_sha256_at_copy": config["derived_from"]["v3_1_script_sha256"],
            "cells": list(v3.CELLS), "python": sys.version, "platform": platform.platform(),
            "pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__,
            "input_hashes_sha256": input_hashes,
            "output_hashes_sha256": {str((OUT / path.name).relative_to(ROOT)): v3.sha256(path) for path in outputs},
            "tests_log_present": tests_log is not None,
        }
        path = stage / "provenance.json"
        v3.write_json(provenance, path)
        # Publish only after every cell and the complete evidence set pass the gates.
        OUT.mkdir(parents=True, exist_ok=True)
        for output in [*outputs, path]:
            output.replace(OUT / output.name)
        if tests_log is None:
            (OUT / "tests.log").unlink(missing_ok=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-log", type=Path, help="Attach a captured regression-test result")
    args = parser.parse_args()
    run(args.tests_log)
    print("Presence v3.2 (DRAFT) labels and integrity checks complete.", flush=True)


if __name__ == "__main__":
    main()
