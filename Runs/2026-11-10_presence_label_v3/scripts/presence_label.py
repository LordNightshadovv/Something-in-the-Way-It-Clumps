#!/usr/bin/env python3
"""Presence label (class zero) from proposed YSO classification policy v3.

Executes Policies/yso_classification_policy_v3.md (proposed; not reviewed; not
scientifically validated). Reads the v2 entity/link/detection tables, the
Evo-Stats v1 primary and held_native clump statistics, and the upstream UKIDSS
unique-source table (for Ks). Writes only under this run's outputs/ directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
UPSTREAM = ROOT / "Runs/2026-10-25_yso_classification_v2"
UPSTREAM_OUT = UPSTREAM / "outputs"
EVO = ROOT / "Runs/2026-11-02_evo_stats_v1"
EVO_OUT = EVO / "outputs"
MATCH = ROOT / "Runs/2026-10-22_g3_matching_policy_validation_v1"
UKIDSS_TABLE = MATCH / "crossmatch/unique_survey_detections/ukidss.parquet"
ASSOCIATIONS = MATCH / "crossmatch/source_clump_associations.parquet"
PARENT_CSV = ROOT / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv"
POLICY_V3 = ROOT / "Policies/yso_classification_policy_v3.md"
POLICY_V2 = ROOT / "Policies/yso_classification_policy_v2.md"
CONFIG = RUN / "config.json"
OUT = RUN / "outputs"

CELLS = ("A", "B", "C", "D")
UKIDSS = "UKIDSS GPS DR8"
UKIDSS_PREFIX = UKIDSS + ":"
CLASS_I = frozenset(("Class I", "Class I*", "Class I recovered"))
CLASS_II = frozenset(("Class II", "Class II TD"))
CONTAMINANTS = frozenset(("AGB_CBe", "AGN", "PAH_aperture", "SFG", "shock"))
CONFLICTS = frozenset(("branch_disagreement", "classification_conflict_class", "classification_conflict_yso_vs_contaminant", "discordant_selection"))
NON_EXCESS = "eligible_non_excess"
UNCLASSIFIED = "unclassified"
RESOLVED_LABELS = CLASS_I | CLASS_II | CONTAMINANTS | frozenset((NON_EXCESS,))
KNOWN_LABELS = RESOLVED_LABELS | CONFLICTS | frozenset((UNCLASSIFIED,))
SENTINEL_CUTOFF = -99.0
KS_RULES = ("min_k1_k2", "k1_only")
REASON_POSSIBLE = "possible_yso_unresolved"
REASON_CONFLICT = "conflict"
KS_BINS = (-np.inf, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, np.inf)


def tag(threshold: float) -> str:
    return f"ks{threshold:g}"


def bright_col(threshold: float) -> str:
    return f"N_bright_orphan_ukidss_{tag(threshold)}"


def output_columns(threshold: float) -> list[str]:
    return [
        "clump_id", "has_detected_yso", "presence_null_reason", "N_possible_yso_unresolved",
        "N_conflict_entities", "N_ukidss_only_entities", bright_col(threshold),
        "N_I", "N_II", "N_YSO", "mean_class", "binary_class",
        "has_detected_yso_s0_strict_ukidss", f"has_detected_yso_s1_{tag(threshold)}",
        "has_detected_yso_s3_no_conflict_exclusion", "N_YSO_held_native",
    ]


# --------------------------------------------------------------------------- helpers

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_unique(series: pd.Series, name: str) -> None:
    if series.isna().any():
        raise ValueError(f"{name} contains null keys")
    duplicate_count = int(series.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"{name} contains {duplicate_count} duplicate keys")


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, na_rep="", float_format="%.17g")


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2, allow_nan=False) + "\n")


# --------------------------------------------------------------------------- Ks handling

def clean_magnitude(values: pd.Series) -> pd.Series:
    """Finite magnitudes above the sentinel cutoff; everything else is missing (NaN)."""
    x = pd.to_numeric(values, errors="coerce").astype("float64")
    return x.where(np.isfinite(x) & (x > SENTINEL_CUTOFF))


def ukidss_ks(k1: pd.Series, k2: pd.Series, rule: str = "min_k1_k2") -> pd.Series:
    """UKIDSS Ks from the two GPS K aperture magnitudes; NaN when no valid value exists."""
    a, b = clean_magnitude(k1), clean_magnitude(k2)
    if rule == "min_k1_k2":
        return pd.concat([a, b], axis=1).min(axis=1, skipna=True)
    if rule == "k1_only":
        return a
    if rule == "k2_only":
        return b
    raise KeyError(f"Unknown Ks rule: {rule}")


def bright_orphan_mask(is_ukidss_only, gu_count, ks, threshold: float) -> np.ndarray:
    """UKIDSS-only entity with no GLIMPSE candidate in radius and a valid Ks strictly brighter than threshold."""
    only = np.asarray(is_ukidss_only, dtype=bool)
    gu = pd.to_numeric(pd.Series(np.asarray(gu_count)), errors="coerce").to_numpy(dtype="float64")
    k = pd.to_numeric(pd.Series(np.asarray(ks)), errors="coerce").to_numpy(dtype="float64")
    with np.errstate(invalid="ignore"):
        return only & (gu == 0) & np.isfinite(k) & (k > SENTINEL_CUTOFF) & (k < threshold)


# --------------------------------------------------------------------------- presence rule

def _int_array(series: pd.Series, name: str) -> np.ndarray:
    if series.isna().any():
        raise ValueError(f"{name} contains missing values")
    values = pd.to_numeric(series, errors="raise").to_numpy(dtype="float64")
    if not np.all(values == np.floor(values)):
        raise ValueError(f"{name} contains non-integer counts")
    if (values < 0).any():
        raise ValueError(f"{name} contains negative counts")
    return values.astype("int64")


def presence_labels(n_primary: pd.Series, n_held: pd.Series, n_conflict: pd.Series, conflict_excludes: bool = True) -> pd.DataFrame:
    """Policy v3 section 2. Returns label (Int64), reason (string) and N_possible_yso_unresolved."""
    if not (n_primary.index.equals(n_held.index) and n_primary.index.equals(n_conflict.index)):
        raise ValueError("primary, held_native and conflict counts must share one clump index")
    p = _int_array(n_primary, "primary N_YSO")
    h = _int_array(n_held, "held_native N_YSO")
    c = _int_array(n_conflict, "conflict entity count")
    possible = h - p
    if (possible < 0).any():
        bad = n_primary.index[possible < 0]
        raise ValueError(f"held_native N_YSO is below primary N_YSO for {int((possible < 0).sum())} clumps; examples={list(bad[:5])}")
    one = p >= 1
    poss_flag = (~one) & (h > 0)
    conf_flag = (~one) & (c > 0) & bool(conflict_excludes)
    zero = (~one) & ~poss_flag & ~conf_flag
    label = pd.Series(pd.NA, index=n_primary.index, dtype="Int64")
    label.loc[one] = 1
    label.loc[zero] = 0
    reason = pd.Series(pd.NA, index=n_primary.index, dtype="string")
    reason.loc[poss_flag & ~conf_flag] = REASON_POSSIBLE
    reason.loc[~poss_flag & conf_flag] = REASON_CONFLICT
    reason.loc[poss_flag & conf_flag] = f"{REASON_POSSIBLE};{REASON_CONFLICT}"
    return pd.DataFrame({"label": label, "reason": reason, "N_possible_yso_unresolved": possible.astype("int64")}, index=n_primary.index)


def null_would_be_zero(label: pd.Series, trigger_count: pd.Series) -> pd.Series:
    """Turn zeros into null where trigger_count >= 1 (S0, S1). Ones and existing nulls are untouched; nothing becomes 1."""
    if not label.index.equals(trigger_count.index):
        raise ValueError("label and trigger counts must share one clump index")
    trigger = _int_array(trigger_count, "trigger count") >= 1
    out = label.copy()
    out.loc[label.eq(0).fillna(False).to_numpy(dtype=bool) & trigger] = pd.NA
    return out


def label_counts(label: pd.Series) -> dict:
    return {"has_1": int(label.eq(1).sum()), "has_0": int(label.eq(0).sum()), "null": int(label.isna().sum()), "parents": int(len(label))}


# --------------------------------------------------------------------------- input validation

def validate_stats(frame: pd.DataFrame, name: str, required: tuple[str, ...]) -> pd.DataFrame:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns {missing}")
    frame = frame.copy()
    frame["clump_id"] = frame["clump_id"].astype("string")
    require_unique(frame["clump_id"], f"{name} clump_id")
    frame["clump_id"] = frame["clump_id"].astype(str)
    for col in ("N_I", "N_II", "N_YSO"):
        if col in frame.columns:
            frame[col] = pd.Series(_int_array(frame[col], f"{name} {col}"), index=frame.index)
    if {"N_I", "N_II", "N_YSO"} <= set(frame.columns) and not (frame["N_I"] + frame["N_II"]).equals(frame["N_YSO"]):
        raise ValueError(f"{name}: N_YSO differs from N_I + N_II")
    return frame


def read_stats(path: Path, name: str, required: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"clump_id": "string", "binary_class": "Int64"})
    return validate_stats(frame, name, required)


def load_parent_ids(path: Path = PARENT_CSV, expected: int = 17596) -> pd.Index:
    raw = pd.read_csv(path, dtype={"clump_id": "string"})["clump_id"]
    require_unique(raw, "parent clump IDs")
    if len(raw) != expected:
        raise ValueError(f"Expected {expected:,} parent clumps; found {len(raw)}")
    return pd.Index(raw.astype(str), name="clump_id")


def prepare_entities(entities: pd.DataFrame) -> pd.DataFrame:
    """Validate the v2 entity table and flag UKIDSS-only entities. Fails on unknown labels or key defects."""
    required = {"entity_id", "label", "count_eligible", "native_ids_json"}
    missing = sorted(required - set(entities.columns))
    if missing:
        raise ValueError(f"entity table missing columns {missing}")
    ent = entities[["entity_id", "label", "count_eligible", "native_ids_json"]].copy()
    ent["entity_id"] = ent["entity_id"].astype("string")
    require_unique(ent["entity_id"], "entity IDs")
    ent["entity_id"] = ent["entity_id"].astype(str)
    if ent["label"].isna().any():
        raise ValueError("entity table has null labels")
    ent["label"] = ent["label"].astype(str)
    unknown = sorted(set(ent["label"]) - KNOWN_LABELS)
    if unknown:
        raise ValueError(f"Unknown labels in entity table (policy v3 does not define them): {unknown[:20]}")
    flag = ent["count_eligible"]
    if flag.isna().any() or not (pd.api.types.is_bool_dtype(flag) or flag.map(lambda v: isinstance(v, (bool, np.bool_))).all()):
        raise ValueError("count_eligible must contain non-null booleans only")
    ent["count_eligible"] = flag.astype(bool)
    only = ent["native_ids_json"].isna().to_numpy()
    prefixed = ent["entity_id"].str.startswith(UKIDSS_PREFIX).to_numpy()
    if not np.array_equal(only, prefixed):
        raise ValueError(f"UKIDSS-only flag is inconsistent: native_ids_json null for {int(only.sum())} entities, entity_id prefix for {int(prefixed.sum())}, disagreement on {int((only != prefixed).sum())}")
    grouped = ~only
    if ent.loc[grouped, "native_ids_json"].astype(str).str.contains("UKIDSS", regex=False).any():
        raise ValueError("a non-UKIDSS-only entity lists a UKIDSS native ID")
    ent["is_ukidss_only"] = only
    ent["is_class_I"] = ent["label"].isin(CLASS_I)
    ent["is_class_II"] = ent["label"].isin(CLASS_II)
    ent["is_conflict"] = ent["label"].isin(CONFLICTS)
    return ent.drop(columns=["native_ids_json"])


def validate_links(links: pd.DataFrame, entities: pd.DataFrame, parents: pd.Index) -> pd.DataFrame:
    missing = sorted({"entity_id", "clump_id"} - set(links.columns))
    if missing:
        raise ValueError(f"link table missing columns {missing}")
    lk = links[["entity_id", "clump_id"]].copy()
    if lk.isna().any(axis=None):
        raise ValueError("entity-clump links contain null keys")
    lk["entity_id"] = lk["entity_id"].astype(str)
    lk["clump_id"] = lk["clump_id"].astype(str)
    duplicates = int(lk.duplicated(["entity_id", "clump_id"]).sum())
    if duplicates:
        raise ValueError(f"entity-clump links contain {duplicates} duplicate pairs")
    orphan_entities = set(lk["entity_id"]) - set(entities["entity_id"])
    if orphan_entities:
        raise ValueError(f"{len(orphan_entities)} link entity IDs are absent from the entity table; examples={sorted(orphan_entities)[:5]}")
    orphan_clumps = set(lk["clump_id"]) - set(parents)
    if orphan_clumps:
        raise ValueError(f"{len(orphan_clumps)} linked clump IDs are absent from the parent table; examples={sorted(orphan_clumps)[:5]}")
    return lk


# --------------------------------------------------------------------------- UKIDSS join

def _parse_ids(ids: pd.Series, name: str) -> np.ndarray:
    parsed = pd.to_numeric(ids, errors="raise").astype("int64")
    if not (parsed.astype(str).to_numpy() == ids.astype(str).to_numpy()).all():
        raise ValueError(f"{name} IDs do not round-trip through int64 (leading zeros or non-numeric text)")
    return parsed.to_numpy()


def attach_ukidss(entities: pd.DataFrame, det_u: pd.DataFrame, phot: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add GU count and Ks columns to UKIDSS-only entities. Fails if any join is incomplete.

    det_u: UKIDSS rows of detection_labels (source_id, entity_id, GU_candidate_count_within_radius).
    phot: UKIDSS unique-source table (sourceID, K_1AperMag3, K_2AperMag3).
    """
    for name, frame, cols in (("UKIDSS detection rows", det_u, {"source_id", "entity_id", "GU_candidate_count_within_radius"}), ("UKIDSS photometry", phot, {"sourceID", "K_1AperMag3", "K_2AperMag3"})):
        miss = sorted(cols - set(frame.columns))
        if miss:
            raise ValueError(f"{name} missing columns {miss}")
    det_ids = _parse_ids(det_u["source_id"], "UKIDSS detection source_id")
    if len(set(det_ids)) != len(det_ids):
        raise ValueError("UKIDSS detection rows contain duplicate source_id")
    phot_ids = pd.to_numeric(phot["sourceID"], errors="raise").astype("int64").to_numpy()
    if len(set(phot_ids)) != len(phot_ids):
        raise ValueError("UKIDSS photometry table contains duplicate sourceID")
    gu_raw = det_u["GU_candidate_count_within_radius"]
    if gu_raw.isna().any() or (pd.to_numeric(gu_raw) < 0).any():
        raise ValueError("GU_candidate_count_within_radius must be non-null and non-negative")
    ent = entities.copy()
    only = ent["is_ukidss_only"].to_numpy()
    n_only = int(only.sum())
    suffix = ent.loc[only, "entity_id"].str.slice(len(UKIDSS_PREFIX))
    ent_src = _parse_ids(suffix, "UKIDSS-only entity")
    det_index = pd.Index(det_ids)
    phot_index = pd.Index(phot_ids)
    det_pos = det_index.get_indexer(ent_src)
    phot_pos = phot_index.get_indexer(ent_src)
    if (det_pos < 0).any():
        raise ValueError(f"{int((det_pos < 0).sum())} UKIDSS-only entities have no UKIDSS detection row in detection_labels")
    if (phot_pos < 0).any():
        raise ValueError(f"{int((phot_pos < 0).sum())} UKIDSS-only entities have no row in the UKIDSS photometry table")
    if not (det_u["entity_id"].astype(str).to_numpy()[det_pos] == ent.loc[only, "entity_id"].to_numpy()).all():
        raise ValueError("a UKIDSS detection row maps to a different entity_id than the UKIDSS-only entity")
    gu = np.full(len(ent), np.nan)
    gu[only] = pd.to_numeric(gu_raw).to_numpy(dtype="float64")[det_pos]
    ent["gu_count"] = gu
    k1_all, k2_all = phot["K_1AperMag3"].reset_index(drop=True), phot["K_2AperMag3"].reset_index(drop=True)
    for rule in KS_RULES:
        ks_all = ukidss_ks(k1_all, k2_all, rule).to_numpy(dtype="float64")
        col = np.full(len(ent), np.nan)
        col[only] = ks_all[phot_pos]
        ent[f"ks_{rule}"] = col
    k1_valid = clean_magnitude(k1_all).to_numpy()[phot_pos]
    k2_valid = clean_magnitude(k2_all).to_numpy()[phot_pos]
    ks_min = ent.loc[only, "ks_min_k1_k2"].to_numpy()
    receipt = {
        "ukidss_detection_rows": int(len(det_u)),
        "ukidss_photometry_rows": int(len(phot)),
        "ukidss_detection_ids_in_photometry": int((phot_index.get_indexer(det_ids) >= 0).sum()),
        "ukidss_detection_ids_missing_from_photometry": int((phot_index.get_indexer(det_ids) < 0).sum()),
        "ukidss_photometry_ids_missing_from_detections": int((det_index.get_indexer(phot_ids) < 0).sum()),
        "ukidss_only_entities": n_only,
        "ukidss_only_entities_joined_to_detection_row": int((det_pos >= 0).sum()),
        "ukidss_only_entities_joined_to_photometry": int((phot_pos >= 0).sum()),
        "join_complete": True,
        "ukidss_only_entities_with_valid_K_1": int(np.isfinite(k1_valid).sum()),
        "ukidss_only_entities_with_valid_K_2": int(np.isfinite(k2_valid).sum()),
        "ukidss_only_entities_with_valid_ks_min_k1_k2": int(np.isfinite(ks_min).sum()),
        "ukidss_only_entities_with_missing_ks": int((~np.isfinite(ks_min)).sum()),
        "ukidss_only_entities_with_gu_zero": int((ent.loc[only, "gu_count"] == 0).sum()),
    }
    return ent, receipt


def link_table(entities: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """One row per entity-clump link, with entity attributes. Fails on any missing entity join."""
    joined = links.merge(entities, on="entity_id", how="left", validate="many_to_one", indicator=True)
    if (joined["_merge"] != "both").any():
        raise ValueError("entity-clump links could not be completely mapped to entity rows")
    return joined.drop(columns="_merge")


# --------------------------------------------------------------------------- per-clump counts

def _per_clump(link_tbl: pd.DataFrame, mask, parents: pd.Index) -> pd.Series:
    mask = np.asarray(mask, dtype=bool)
    counts = link_tbl.loc[mask].groupby("clump_id").size()
    return counts.reindex(parents, fill_value=0).astype("int64")


def bright_orphan_clump_counts(link_tbl: pd.DataFrame, parents: pd.Index, threshold: float, ks_col: str = "ks_min_k1_k2") -> pd.Series:
    mask = bright_orphan_mask(link_tbl["is_ukidss_only"], link_tbl["gu_count"], link_tbl[ks_col], threshold)
    return _per_clump(link_tbl, mask, parents)


def clump_counts(link_tbl: pd.DataFrame, parents: pd.Index, threshold: float) -> pd.DataFrame:
    """Entity-derived per-clump counts, indexed by parent clump_id."""
    eligible = link_tbl["count_eligible"].to_numpy()
    cls_i = link_tbl["is_class_I"].to_numpy()
    cls_ii = link_tbl["is_class_II"].to_numpy()
    counts = pd.DataFrame(index=parents)
    counts["N_I_entities"] = _per_clump(link_tbl, eligible & cls_i, parents)
    counts["N_II_entities"] = _per_clump(link_tbl, eligible & cls_ii, parents)
    counts["N_YSO_primary_entities"] = counts["N_I_entities"] + counts["N_II_entities"]
    counts["N_YSO_held_native_entities"] = _per_clump(link_tbl, cls_i | cls_ii, parents)
    counts["N_conflict_entities"] = _per_clump(link_tbl, link_tbl["is_conflict"], parents)
    counts["N_ukidss_only_entities"] = _per_clump(link_tbl, link_tbl["is_ukidss_only"], parents)
    counts[bright_col(threshold)] = bright_orphan_clump_counts(link_tbl, parents, threshold)
    return counts


def comparison_rule_zero_counts(link_tbl: pd.DataFrame, parents: pd.Index, n_primary: pd.Series) -> dict:
    """Policy v3 section 3 comparison rules. A zero needs primary N_YSO == 0 and no excluding entity."""
    resolved = link_tbl["count_eligible"].to_numpy() & link_tbl["label"].isin(RESOLVED_LABELS).to_numpy()
    only = link_tbl["is_ukidss_only"].to_numpy()
    resolved_or_unclassified = link_tbl["count_eligible"].to_numpy() & link_tbl["label"].isin(RESOLVED_LABELS | {UNCLASSIFIED}).to_numpy()
    rules = {
        "strict_all_unresolved_exclude": ~resolved,
        "ukidss_only_ignored": ~resolved & ~only,
        "ukidss_only_and_unclassified_ignored": ~only & ~resolved_or_unclassified,
    }
    result = {}
    for name, mask in rules.items():
        excluded = _per_clump(link_tbl, mask, parents)
        result[name] = int(((excluded == 0) & (n_primary.reindex(parents).to_numpy() == 0)).sum())
    return result


# --------------------------------------------------------------------------- assembling the table

def build_presence_table(primary: pd.DataFrame, held: pd.DataFrame, counts: pd.DataFrame, threshold: float = 12.0) -> pd.DataFrame:
    """Policy v3 columns plus S0/S1/S3 label columns.

    primary: clump_id, N_I, N_II, N_YSO, mean_class, binary_class (Evo-Stats v1 primary).
    held: clump_id, N_YSO (Evo-Stats v1 held_native).
    counts: indexed by clump_id with N_conflict_entities, N_ukidss_only_entities and the bright-orphan column.
    """
    primary = validate_stats(primary, "primary clump stats", ("clump_id", "N_I", "N_II", "N_YSO", "mean_class", "binary_class"))
    held = validate_stats(held, "held_native clump stats", ("clump_id", "N_YSO"))
    if set(primary["clump_id"]) != set(held["clump_id"]):
        raise ValueError("primary and held_native clump universes differ")
    ordered = primary.set_index("clump_id")
    held_n = held.set_index("clump_id")["N_YSO"].reindex(ordered.index)
    if held_n.isna().any():
        raise ValueError("held_native N_YSO missing for some primary clumps")
    if not ordered.index.equals(counts.index) and set(ordered.index) != set(counts.index):
        raise ValueError("entity-derived counts and primary clump stats cover different clumps")
    counts = counts.reindex(ordered.index)
    bc = bright_col(threshold)
    for col in ("N_conflict_entities", "N_ukidss_only_entities", bc):
        if col not in counts.columns:
            raise ValueError(f"counts table is missing {col}")
    main = presence_labels(ordered["N_YSO"], held_n, counts["N_conflict_entities"], conflict_excludes=True)
    s3 = presence_labels(ordered["N_YSO"], held_n, counts["N_conflict_entities"], conflict_excludes=False)
    table = pd.DataFrame(index=ordered.index)
    table["has_detected_yso"] = main["label"]
    table["presence_null_reason"] = main["reason"]
    table["N_possible_yso_unresolved"] = main["N_possible_yso_unresolved"]
    table["N_conflict_entities"] = counts["N_conflict_entities"].astype("int64")
    table["N_ukidss_only_entities"] = counts["N_ukidss_only_entities"].astype("int64")
    table[bc] = counts[bc].astype("int64")
    table["N_I"] = ordered["N_I"]
    table["N_II"] = ordered["N_II"]
    table["N_YSO"] = ordered["N_YSO"]
    table["mean_class"] = ordered["mean_class"]
    table["binary_class"] = ordered["binary_class"].astype("Int64")
    table["has_detected_yso_s0_strict_ukidss"] = null_would_be_zero(main["label"], counts["N_ukidss_only_entities"])
    table[f"has_detected_yso_s1_{tag(threshold)}"] = null_would_be_zero(main["label"], counts[bc])
    table["has_detected_yso_s3_no_conflict_exclusion"] = s3["label"]
    table["N_YSO_held_native"] = held_n.astype("int64")
    table.index.name = "clump_id"
    return table.reset_index()[output_columns(threshold)]


def null_breakdown(table: pd.DataFrame) -> dict:
    reason = table["presence_null_reason"]
    only_possible = reason.eq(REASON_POSSIBLE)
    only_conflict = reason.eq(REASON_CONFLICT)
    both = reason.eq(f"{REASON_POSSIBLE};{REASON_CONFLICT}")
    return {
        "null_possible_yso_unresolved_only": int(only_possible.sum()),
        "null_conflict_only": int(only_conflict.sum()),
        "null_both_reasons": int(both.sum()),
        "null_held_native_gt0_any": int((only_possible | both).sum()),
        "null_conflict_any": int((only_conflict | both).sum()),
        "null_total": int(table["has_detected_yso"].isna().sum()),
    }


def carried_columns_check(table: pd.DataFrame, v2_primary_path: Path) -> dict:
    """Compare N_I, N_II, N_YSO, mean_class, binary_class with the original v2 primary aggregate."""
    ref = pd.read_csv(v2_primary_path, dtype={"clump_id": "string", "binary_class": "Int64"})
    ref["clump_id"] = ref["clump_id"].astype(str)
    require_unique(ref["clump_id"], "v2 primary clump IDs")
    if set(ref["clump_id"]) != set(table["clump_id"]):
        return {"status": "mismatch", "reason": "clump universes differ"}
    merged = table.merge(ref, on="clump_id", suffixes=("", "_v2"), validate="one_to_one")
    bad = {}
    for col in ("N_I", "N_II", "N_YSO"):
        n = int((merged[col].to_numpy() != merged[f"{col}_v2"].to_numpy()).sum())
        if n:
            bad[col] = n
    a, b = merged["mean_class"].to_numpy(dtype=float), merged["mean_class_v2"].to_numpy(dtype=float)
    n = int((np.isnan(a) != np.isnan(b)).sum() + (~np.isnan(a) & ~np.isnan(b) & ~np.isclose(a, b, rtol=0, atol=1e-12)).sum())
    if n:
        bad["mean_class"] = n
    a = merged["binary_class"].to_numpy(dtype="float64", na_value=np.nan)
    b = merged["binary_class_v2"].to_numpy(dtype="float64", na_value=np.nan)
    n = int((np.isnan(a) != np.isnan(b)).sum() + (~np.isnan(a) & ~np.isnan(b) & (a != b)).sum())
    if n:
        bad["binary_class"] = n
    return {"status": "match" if not bad else "mismatch", "rows": int(len(merged)), "mismatching_rows_by_column": bad}


def recompute_check(counts: pd.DataFrame, primary: pd.DataFrame, held: pd.DataFrame, cell: str) -> dict:
    """The entity/link tables must reproduce the Evo-Stats N_I, N_II, N_YSO (primary) and N_YSO (held_native)."""
    p = primary.set_index("clump_id").reindex(counts.index)
    h = held.set_index("clump_id")["N_YSO"].reindex(counts.index)
    bad = {
        "primary_N_I": int((p["N_I"].to_numpy() != counts["N_I_entities"].to_numpy()).sum()),
        "primary_N_II": int((p["N_II"].to_numpy() != counts["N_II_entities"].to_numpy()).sum()),
        "primary_N_YSO": int((p["N_YSO"].to_numpy() != counts["N_YSO_primary_entities"].to_numpy()).sum()),
        "held_native_N_YSO": int((h.to_numpy() != counts["N_YSO_held_native_entities"].to_numpy()).sum()),
    }
    if any(bad.values()):
        raise ValueError(f"Cell {cell}: entity/link recomputation disagrees with Evo-Stats clump statistics: {bad}")
    return {"status": "match", "mismatching_rows": bad}


def ks_counterpart_table(det_u: pd.DataFrame, phot: pd.DataFrame, cell: str) -> pd.DataFrame:
    """Diagnostic: share of UKIDSS detections with a GLIMPSE candidate in radius, by Ks bin (Ks = min(K_1, K_2)).

    Not a completeness measurement: sources outside GLIMPSE coverage and the cell's matching radius also have a zero count.
    """
    ks_all = pd.Series(ukidss_ks(phot["K_1AperMag3"].reset_index(drop=True), phot["K_2AperMag3"].reset_index(drop=True)).to_numpy(), index=pd.to_numeric(phot["sourceID"]).astype("int64").to_numpy())
    ids = pd.to_numeric(det_u["source_id"]).astype("int64").to_numpy()
    ks = ks_all.reindex(ids).to_numpy(dtype="float64")
    gu = pd.to_numeric(det_u["GU_candidate_count_within_radius"]).to_numpy()
    valid = np.isfinite(ks)
    edges = list(KS_BINS)
    which = np.digitize(np.where(valid, ks, 0.0), edges[1:-1], right=False)

    def row(sel, low, high):
        n = int(sel.sum())
        return {"cell": cell, "ks_low": low, "ks_high": high, "n_ukidss_detections": n,
                "n_with_glimpse_candidate_in_radius": int((gu[sel] > 0).sum()), "n_without_glimpse_candidate": int((gu[sel] == 0).sum()),
                "fraction_with_glimpse_candidate": float((gu[sel] > 0).mean()) if n else None}

    rows = []
    for i in range(len(edges) - 1):
        low = None if np.isinf(edges[i]) else edges[i]
        high = None if np.isinf(edges[i + 1]) else edges[i + 1]
        rows.append(row(valid & (which == i), low, high))
    rows.append(row(~valid, None, None))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- cell driver

def process_cell(cell: str, parents: pd.Index, phot: pd.DataFrame, config: dict) -> dict:
    threshold = float(config["s1"]["primary_threshold_ks"])
    scan = [float(t) for t in config["s1"]["scan_thresholds_ks"]]
    entities_raw = pd.read_parquet(UPSTREAM_OUT / f"cell_{cell}_entities.parquet", columns=["entity_id", "label", "count_eligible", "native_ids_json"])
    links_raw = pd.read_parquet(UPSTREAM_OUT / f"cell_{cell}_entity_clump_links.parquet", columns=["entity_id", "clump_id"])
    det_u = pd.read_parquet(UPSTREAM_OUT / f"cell_{cell}_detection_labels.parquet", columns=["survey", "source_id", "entity_id", "GU_candidate_count_within_radius"], filters=[("survey", "==", UKIDSS)])
    primary = read_stats(EVO_OUT / f"cell_{cell}_primary_clump_stats.csv", f"cell {cell} primary", ("clump_id", "N_I", "N_II", "N_YSO", "mean_class", "binary_class"))
    held = read_stats(EVO_OUT / f"cell_{cell}_held_native_clump_stats.csv", f"cell {cell} held_native", ("clump_id", "N_I", "N_II", "N_YSO"))
    for name, frame in (("primary", primary), ("held_native", held)):
        if len(frame) != len(parents) or set(frame["clump_id"]) != set(parents):
            raise ValueError(f"Cell {cell} {name} clump stats do not cover exactly the {len(parents):,} accepted parents")
    entities = prepare_entities(entities_raw)
    links = validate_links(links_raw, entities, parents)
    entities, ukidss_receipt = attach_ukidss(entities, det_u, phot)
    lt = link_table(entities, links)
    counts = clump_counts(lt, parents, threshold)
    integrity = recompute_check(counts, primary, held, cell)
    table = build_presence_table(primary, held, counts, threshold)
    labelled = table.set_index("clump_id")
    base = labelled["has_detected_yso"]
    base_counts = label_counts(base)
    if base_counts["has_1"] + base_counts["has_0"] + base_counts["null"] != len(parents):
        raise ValueError("label counts do not sum to the parent count")
    write_csv(table, OUT / f"cell_{cell}_presence_labels.csv")
    rules = comparison_rule_zero_counts(lt, parents, primary.set_index("clump_id")["N_YSO"])
    would_be_zero = base.eq(0).fillna(False).to_numpy(dtype=bool)
    scan_rows = []
    for rule in KS_RULES:
        for t in scan:
            per_clump = bright_orphan_clump_counts(lt, parents, t, f"ks_{rule}")
            after = null_would_be_zero(base, per_clump.reindex(base.index))
            mask = bright_orphan_mask(lt["is_ukidss_only"], lt["gu_count"], lt[f"ks_{rule}"], t)
            counts_after = label_counts(after)
            scan_rows.append({
                "cell": cell, "ks_rule": rule, "threshold_ks": t,
                "is_primary_setting": bool(rule == "min_k1_k2" and t == threshold),
                "n_would_be_zero_primary_v3": int(would_be_zero.sum()),
                "n_has_1": counts_after["has_1"], "n_has_0": counts_after["has_0"], "n_null": counts_after["null"],
                "zeros_removed": int(base_counts["has_0"] - counts_after["has_0"]),
                "fraction_of_zeros_removed": float((base_counts["has_0"] - counts_after["has_0"]) / base_counts["has_0"]) if base_counts["has_0"] else None,
                "parents_with_bright_orphan_any_label": int((per_clump > 0).sum()),
                "unique_bright_orphan_entities_linked": int(lt.loc[mask, "entity_id"].nunique()),
            })
    s0 = labelled["has_detected_yso_s0_strict_ukidss"]
    s1 = labelled[f"has_detected_yso_s1_{tag(threshold)}"]
    s3 = labelled["has_detected_yso_s3_no_conflict_exclusion"]
    summary_rows = []

    def add(variant, definition, label, note=""):
        c = label_counts(label)
        summary_rows.append({
            "cell": cell, "variant": variant, "definition": definition, "n_parents": c["parents"],
            "n_has_1": c["has_1"], "n_has_0": c["has_0"], "n_null": c["null"],
            "delta_has_1_vs_primary_v3": c["has_1"] - base_counts["has_1"],
            "delta_has_0_vs_primary_v3": c["has_0"] - base_counts["has_0"],
            "delta_null_vs_primary_v3": c["null"] - base_counts["null"], "note": note,
        })

    add("primary_v3", "policy v3 section 2", base)
    add("S0_strict_ukidss", "any linked UKIDSS-only entity nulls a would-be zero", s0, "expected 0 zeros")
    for t in scan:
        per_clump = bright_orphan_clump_counts(lt, parents, t)
        note = "primary threshold (provisional)" if t == threshold else "diagnostic scan"
        add(f"S1_{tag(t)}", f"S1 bright orphan, Ks < {t:g}, GU count 0, Ks = min(K_1, K_2)", null_would_be_zero(base, per_clump.reindex(base.index)), note)
    add("S3_no_conflict_exclusion", "conflict entities no longer exclude", s3)
    nb = null_breakdown(table)
    n_possible = table["N_possible_yso_unresolved"]
    result = {
        "cell": cell,
        "parents": int(len(parents)),
        "primary_v3": {**base_counts, **nb},
        "S0_strict_ukidss": label_counts(s0),
        "S1_primary_threshold": {**label_counts(s1), "threshold_ks": threshold, "ks_rule": "min_k1_k2", "zeros_removed": int(base_counts["has_0"] - label_counts(s1)["has_0"])},
        "S3_no_conflict_exclusion": {**label_counts(s3), "zeros_added_vs_primary": int(label_counts(s3)["has_0"] - base_counts["has_0"])},
        "parents_with_ge1_ukidss_only_entity": int((table["N_ukidss_only_entities"] >= 1).sum()),
        "fraction_parents_with_ge1_ukidss_only_entity": float((table["N_ukidss_only_entities"] >= 1).mean()),
        "parents_with_ge1_conflict_entity": int((table["N_conflict_entities"] >= 1).sum()),
        "N_possible_yso_unresolved": {
            "definition": "held_native N_YSO minus primary N_YSO, every clump",
            "min": int(n_possible.min()), "max": int(n_possible.max()), "negative_count": int((n_possible < 0).sum()),
            "clumps_gt0": int((n_possible > 0).sum()), "clumps_gt0_with_label_1": int(((n_possible > 0) & table["has_detected_yso"].eq(1)).sum()),
            "sum": int(n_possible.sum()),
        },
        "comparison_rule_zero_counts": {**rules, "v3_presence_rule": base_counts["has_0"], "S0_strict_ukidss": label_counts(s0)["has_0"]},
        "ukidss_join": ukidss_receipt,
        "entity_link_recompute_vs_evo_stats": integrity,
        "carried_columns_vs_v2_primary_clumps": carried_columns_check(table, UPSTREAM_OUT / f"cell_{cell}_primary_clumps.csv"),
        "entities": int(len(entities)),
        "entity_clump_links": int(len(links)),
        "unlinked_entities": int(len(set(entities["entity_id"]) - set(links["entity_id"]))),
    }
    no_only = table.loc[table["N_ukidss_only_entities"] == 0, ["clump_id", "has_detected_yso", "presence_null_reason", "has_detected_yso_s0_strict_ukidss"]].copy()
    no_only.insert(0, "cell", cell)
    return {"result": result, "summary_rows": summary_rows, "scan_rows": scan_rows, "ks_table": ks_counterpart_table(det_u, phot, cell), "no_ukidss_only": no_only}


# --------------------------------------------------------------------------- verification

def verify_against_expected(config: dict, results: dict[str, dict]) -> dict:
    """Match/mismatch per expected number.

    Group "section3_reproduction": the policy v3 section 3 counts and cell A comparison rules.
    Group "section4_S0_premise": the policy v3 section 4 claim that S0 leaves 0 zeros in every cell.
    """
    checks = []

    def check(group, check_id, expected, actual):
        checks.append({"group": group, "check": check_id, "expected": int(expected), "actual": int(actual), "match": bool(int(expected) == int(actual)), "difference_actual_minus_expected": int(actual) - int(expected)})

    g3, g4 = "section3_reproduction", "section4_S0_premise"
    for cell, res in results.items():
        exp = config["expected_counts"][cell]
        p = res["primary_v3"]
        check(g3, f"{cell}.parents", config["expected_parent_clumps"], res["parents"])
        check(g3, f"{cell}.has_1", exp["has_1"], p["has_1"])
        check(g3, f"{cell}.has_0", exp["has_0"], p["has_0"])
        check(g3, f"{cell}.null_held_native_gt0", exp["null_held_native_gt0"], p["null_held_native_gt0_any"])
        check(g3, f"{cell}.null_conflict_only_not_already_held", exp["null_conflict_only"], p["null_conflict_only"])
        check(g4, f"{cell}.S0_zeros", config["expected_S0_zeros_per_cell"][cell], res["S0_strict_ukidss"]["has_0"])
    if "A" in results:
        for rule, expected in config["expected_cell_A_comparison_rules"].items():
            check(g3, f"A.rule.{rule}", expected, results["A"]["comparison_rule_zero_counts"][rule])
    bad3 = [c for c in checks if c["group"] == g3 and not c["match"]]
    bad4 = [c for c in checks if c["group"] == g4 and not c["match"]]
    return {
        "status": "all_match" if not (bad3 or bad4) else "mismatch",
        "reproduction_status": "all_match" if not bad3 else "mismatch",
        "s0_premise_status": "holds" if not bad4 else "not_supported_by_versioned_inputs",
        "n_checks": len(checks), "n_match": len(checks) - len(bad3) - len(bad4), "n_mismatch": len(bad3) + len(bad4),
        "note": "Expected values come from policy v3 sections 3 and 4 (ad hoc chat computation); this run recomputes them from versioned inputs.",
        "checks": checks,
        "per_cell_integrity": {c: {"entity_link_recompute_vs_evo_stats": r["entity_link_recompute_vs_evo_stats"], "carried_columns_vs_v2_primary_clumps": r["carried_columns_vs_v2_primary_clumps"], "ukidss_join_complete": r["ukidss_join"]["join_complete"]} for c, r in results.items()},
    }


def s0_premise_diagnostic(results: dict[str, dict], no_only: pd.DataFrame, assoc_clumps_with_ukidss: set, parents: pd.Index) -> dict:
    """Explain why S0 leaves zeros: parents with no UKIDSS-only entity, cross-checked against the raw association table."""
    no_assoc = set(map(str, parents)) - assoc_clumps_with_ukidss
    out = {
        "parents_with_no_ukidss_association_in_source_clump_associations": len(no_assoc),
        "note": "Independent of the entity tables: clumps that never appear with a UKIDSS GPS DR8 row in crossmatch/source_clump_associations.parquet.",
        "cells": {},
    }
    for cell, frame in no_only.groupby("cell"):
        ids = set(frame["clump_id"])
        out["cells"][cell] = {
            "parents_without_ukidss_only_entity": len(ids),
            "of_which_no_ukidss_association_at_all": len(ids & no_assoc),
            "of_which_have_ukidss_detections_all_merged_into_glimpse_or_allwise_entities": sorted(ids - no_assoc),
            "no_association_parents_that_still_have_a_ukidss_only_entity": len(no_assoc - ids),
            "primary_v3_labels_of_these_parents": {"has_1": int(frame["has_detected_yso"].eq(1).sum()), "has_0": int(frame["has_detected_yso"].eq(0).sum()), "null": int(frame["has_detected_yso"].isna().sum())},
            "S0_zeros": int(frame["has_detected_yso_s0_strict_ukidss"].eq(0).sum()),
            "fraction_of_parents_with_ge1_ukidss_only_entity": results[cell]["fraction_parents_with_ge1_ukidss_only_entity"],
        }
    sets = [set(g["clump_id"]) for _, g in no_only.groupby("cell")]
    out["same_parents_in_every_selected_cell"] = bool(all(x == sets[0] for x in sets))
    return out


# --------------------------------------------------------------------------- run

def run(cells: tuple[str, ...] = CELLS) -> dict:
    config = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    parents = load_parent_ids(expected=int(config["expected_parent_clumps"]))
    phot = pd.read_parquet(UKIDSS_TABLE, columns=["sourceID", "K_1AperMag3", "K_2AperMag3"])
    results, summary_rows, scan_rows, ks_tables, no_only_tables = {}, [], [], [], []
    for cell in cells:
        out = process_cell(cell, parents, phot, config)
        results[cell] = out["result"]
        summary_rows += out["summary_rows"]
        scan_rows += out["scan_rows"]
        ks_tables.append(out["ks_table"])
        no_only_tables.append(out["no_ukidss_only"])
        p = out["result"]["primary_v3"]
        print(f"Cell {cell}: has_detected_yso 1={p['has_1']:,} 0={p['has_0']:,} null={p['null']:,}", flush=True)
    write_csv(pd.DataFrame(summary_rows), OUT / "presence_summary.csv")
    write_csv(pd.DataFrame(scan_rows), OUT / "s1_threshold_scan.csv")
    write_csv(pd.concat(ks_tables, ignore_index=True), OUT / "ks_vs_glimpse_counterpart.csv")
    assoc = pd.read_parquet(ASSOCIATIONS, columns=["survey", "clump_id"], filters=[("survey", "==", UKIDSS)])
    assoc_clumps = set(assoc["clump_id"].astype(str))
    no_only = pd.concat(no_only_tables, ignore_index=True)
    no_only.insert(2, "has_ukidss_association_in_source_clump_associations", no_only["clump_id"].isin(assoc_clumps))
    write_csv(no_only, OUT / "parents_without_ukidss_only_entity.csv")
    verification = verify_against_expected(config, results)
    verification["s0_premise_diagnostic"] = s0_premise_diagnostic(results, no_only, assoc_clumps, parents)
    verification["cells_checked"] = list(cells)
    verification["complete_four_cell_run"] = tuple(cells) == CELLS
    write_json(verification, OUT / "verification.json")
    run_summary = {
        "status": "executes_proposed_policy_v3; not reviewed by Codex; not scientifically validated",
        "meaning_of_zero": "has_detected_yso = 0 means no YSO selectable by the v2 GLIMPSE/AllWISE scheme at its quality thresholds; it does not mean starless or prestellar",
        "verification_status": verification["status"],
        "reproduction_status": verification["reproduction_status"],
        "s0_premise_status": verification["s0_premise_status"],
        "s1": {"primary_threshold_ks": config["s1"]["primary_threshold_ks"], "threshold_status": config["s1"]["threshold_status"], "ks_rule": config["ukidss"]["primary_ks_rule"], "ks_columns": config["ukidss"]["ks_columns"]},
        "parent_universe_rows": int(len(parents)),
        "cells": results,
    }
    write_json(run_summary, OUT / "run_summary.json")
    write_provenance(cells, config)
    if verification["s0_premise_status"] != "holds":
        print("WARNING: the policy v3 S0 premise (S0 leaves 0 zeros) is not supported; see verification.json s0_premise_diagnostic", flush=True)
    if verification["reproduction_status"] != "all_match":
        raise SystemExit("At least one policy v3 section 3 number was not reproduced; inspect outputs/verification.json")
    return run_summary


def write_provenance(cells: tuple[str, ...], config: dict) -> None:
    inputs = [
        CONFIG, POLICY_V3, POLICY_V2, PARENT_CSV, UKIDSS_TABLE, ASSOCIATIONS,
        UPSTREAM / "config.json", UPSTREAM / "README.md", UPSTREAM / "scripts/run_pipeline.py", UPSTREAM_OUT / "run_summary.json",
        EVO / "config.json", EVO / "README.md", EVO / "scripts/evo_stats.py", EVO_OUT / "provenance.json",
        RUN / "scripts/presence_label.py", RUN / "tests/test_presence_label.py",
    ]
    for cell in cells:
        inputs += [UPSTREAM_OUT / f"cell_{cell}_{kind}.parquet" for kind in ("entities", "entity_clump_links", "detection_labels")]
        inputs.append(UPSTREAM_OUT / f"cell_{cell}_primary_clumps.csv")
        inputs += [EVO_OUT / f"cell_{cell}_{variant}_clump_stats.csv" for variant in ("primary", "held_native")]
    tests_log = OUT / "tests.log"
    outputs = sorted(p for p in OUT.iterdir() if p.is_file() and p.name not in ("provenance.json", "run.log"))
    provenance = {
        "run": RUN.name,
        "run_date": date.today().isoformat(),
        "state": config["state"],
        "authorship_statement": config["authorship"],
        "authorship_verification": "Taken from the task brief; the run cannot verify model, effort or session ID. Session ID unknown.",
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "cells": list(cells),
        "ukidss_ks_columns": config["ukidss"]["ks_columns"],
        "input_hashes_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        "output_hashes_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in outputs},
        "tests_log_present": tests_log.exists(),
    }
    write_json(provenance, OUT / "provenance.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", default="ABCD", help="Cells to process, e.g. A or ABCD (default ABCD)")
    args = parser.parse_args()
    cells = tuple(dict.fromkeys(args.cells.upper()))
    if not cells or any(c not in CELLS for c in cells):
        parser.error("--cells must contain one or more of A, B, C, D")
    run(cells)
    print("Presence-label run complete (proposed policy v3; not reviewed; not scientifically validated).", flush=True)


if __name__ == "__main__":
    main()
