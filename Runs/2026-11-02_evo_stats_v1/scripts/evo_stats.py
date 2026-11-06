#!/usr/bin/env python3
"""Independent per-clump Evo-Stats recomputation from canonical entity/link tables."""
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

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
UPSTREAM = ROOT / "Runs/2026-10-25_yso_classification_v2"
UPSTREAM_OUT = UPSTREAM / "outputs"
MATCH = ROOT / "Runs/2026-10-22_g3_matching_policy_validation_v1"
PARENT_CSV = ROOT / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv"
POLICY = ROOT / "Policies/yso_classification_policy_v2.md"
PAPER_TEXT = ROOT / "Runs/2026-10-25_yso_classification_v1/sources/Maruccia.txt"
CONFIG = RUN / "config.json"
OUT = RUN / "outputs"

CELLS = ("A", "B", "C", "D")
VARIANTS = ("primary", "g_precedence", "held_native", "held_glimpse", "global_agb", "ext_RCW49", "ext_l42")
CLASS_I = frozenset(("Class I", "Class I*", "Class I recovered"))
CLASS_II = frozenset(("Class II", "Class II TD"))
CONTAMINANTS = frozenset(("SFG", "AGN", "shock", "PAH_aperture", "AGB_CBe"))
CONFLICTS = frozenset(("branch_disagreement", "classification_conflict_class", "classification_conflict_yso_vs_contaminant", "discordant_selection"))
NON_EXCESS = "eligible_non_excess"
UNCLASSIFIED = "unclassified"
INVALID = "invalid_metadata"
COUNTED_LABELS = CLASS_I | CLASS_II | CONTAMINANTS | frozenset((NON_EXCESS,))
KNOWN_LABELS = COUNTED_LABELS | CONFLICTS | frozenset((UNCLASSIFIED, INVALID))
V2_COMPARE_COLUMNS = ("N_I", "N_II", "N_classified", "N_excluded_or_unclassified", "N_YSO", "mean_class", "binary_class", "delta_YSO")

# Each variant selects an entity-level label column and an eligibility rule.
VARIANT_SOURCE = {
    "primary": ("label", "count_eligible"),
    "g_precedence": ("g_precedence", "count_eligible"),
    "held_native": ("label", "__all_true__"),
    "held_glimpse": ("label", "held_glimpse_eligible"),
    "global_agb": ("global_agb", "count_eligible"),
    "ext_RCW49": ("ext_RCW49", "count_eligible"),
    "ext_l42": ("ext_l42", "count_eligible"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_unique(series: pd.Series, name: str) -> None:
    if series.isna().any():
        raise ValueError(f"{name} contains null keys")
    duplicate_count = int(series.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"{name} contains {duplicate_count} duplicate keys")


def load_parent_ids(path: Path = PARENT_CSV) -> pd.Index:
    """Read the actual accepted-parent table, not a downstream clump aggregate."""
    raw_parents = pd.read_csv(path, dtype={"clump_id": "string"})["clump_id"]
    require_unique(raw_parents, "parent clump IDs")
    parents = raw_parents.astype(str)
    if len(parents) != 17596:
        raise ValueError(f"Expected 17,596 parent clumps in the source table; found {len(parents)}")
    return pd.Index(parents, name="clump_id")


def validate_inputs(entities: pd.DataFrame, links: pd.DataFrame, parents: pd.Index) -> dict:
    """Fail closed on key and label defects before counting any population."""
    required_entities = {"entity_id", "label", "count_eligible", "g_precedence", "ext_RCW49", "ext_l42", "held_glimpse_eligible", "global_agb", "terminal_status"}
    required_links = {"entity_id", "clump_id"}
    missing_entity = sorted(required_entities - set(entities.columns))
    missing_links = sorted(required_links - set(links.columns))
    if missing_entity or missing_links:
        raise ValueError(f"Input schema missing fields: entity={missing_entity}, links={missing_links}")
    require_unique(entities["entity_id"], "entity IDs")
    if entities["entity_id"].isna().any():
        raise ValueError("entity table has null entity IDs")
    if links[["entity_id", "clump_id"]].isna().any(axis=None):
        raise ValueError("entity-clump links contain null keys")
    duplicate_links = int(links.duplicated(["entity_id", "clump_id"]).sum())
    if duplicate_links:
        raise ValueError(f"entity-clump links contain {duplicate_links} duplicate pairs")
    entity_ids = set(entities["entity_id"])
    link_entity_ids = set(links["entity_id"])
    orphan_links = sorted(link_entity_ids - entity_ids)
    if orphan_links:
        raise ValueError(f"{len(orphan_links)} link entity IDs are absent from the entity table; examples={orphan_links[:5]}")
    parent_ids = set(parents)
    orphan_clumps = sorted(set(links["clump_id"]) - parent_ids)
    if orphan_clumps:
        raise ValueError(f"{len(orphan_clumps)} linked clump IDs are absent from the accepted-parent table; examples={orphan_clumps[:5]}")
    label_columns = sorted({x[0] for x in VARIANT_SOURCE.values()})
    unexpected: dict[str, list[str]] = {}
    for col in label_columns:
        values = set(entities[col].dropna().astype(str))
        unknown = sorted(values - KNOWN_LABELS)
        if entities[col].isna().any() or unknown:
            unexpected[col] = (unknown + (["<null>"] if entities[col].isna().any() else []))[:20]
    if unexpected:
        raise ValueError(f"Unknown or null labels in entity table: {unexpected}")
    flag_columns = ("count_eligible", "held_glimpse_eligible")
    for col in flag_columns:
        if entities[col].isna().any() or not entities[col].map(lambda value: isinstance(value, (bool, np.bool_))).all():
            raise ValueError(f"Eligibility field {col} must contain non-null boolean values only")
        entities[col] = entities[col].astype(bool)
    return {
        "entity_rows": int(len(entities)),
        "unique_entity_ids": int(entities["entity_id"].nunique()),
        "unique_entity_clump_links": int(len(links)),
        "unique_linked_entities": int(len(link_entity_ids)),
        "unlinked_entities": int(len(entity_ids - link_entity_ids)),
        "parent_clumps": int(len(parents)),
        "parent_clumps_without_links": int(len(parent_ids - set(links["clump_id"]))),
        "orphan_entity_link_keys": 0,
        "orphan_parent_link_keys": 0,
        "duplicate_entity_keys": 0,
        "duplicate_entity_clump_keys": 0,
        "unknown_labels": {},
    }


def normalize_keys_after_null_check(entities: pd.DataFrame, links: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reject null identity/link keys in their source dtype, then standardize IDs."""
    for frame, columns, table_name in (
        (entities, ("entity_id",), "entity table"),
        (links, ("entity_id", "clump_id"), "entity-clump links"),
    ):
        for column in columns:
            if frame[column].isna().any():
                raise ValueError(f"{table_name} has null key values in {column}")
    entities["entity_id"] = entities["entity_id"].astype(str)
    links["entity_id"] = links["entity_id"].astype(str)
    links["clump_id"] = links["clump_id"].astype(str)
    return entities, links


def variant_columns(variant: str) -> tuple[str, str]:
    if variant not in VARIANT_SOURCE:
        raise KeyError(f"Unknown variant: {variant}")
    return VARIANT_SOURCE[variant]


def compute_clump_stats(entities: pd.DataFrame, links: pd.DataFrame, parents: pd.Index, variant: str) -> pd.DataFrame:
    """Compute statistics by clump from entity rows and deduplicated links."""
    label_col, eligible_col = variant_columns(variant)
    entity_index = entities.set_index("entity_id")
    work = links.copy()
    work["label"] = work["entity_id"].map(entity_index[label_col])
    if eligible_col == "__all_true__":
        work["eligible"] = True
    else:
        work["eligible"] = work["entity_id"].map(entity_index[eligible_col])
    if work["label"].isna().any() or work["eligible"].isna().any():
        raise ValueError("entity-clump links could not be completely mapped to entity rows")
    work["is_I"] = work["eligible"] & work["label"].isin(CLASS_I)
    work["is_II"] = work["eligible"] & work["label"].isin(CLASS_II)
    work["is_classified"] = work["eligible"] & work["label"].isin(COUNTED_LABELS)
    work["is_contaminant"] = work["eligible"] & work["label"].isin(CONTAMINANTS)
    work["is_non_excess"] = work["eligible"] & work["label"].eq(NON_EXCESS)
    work["is_counting_rule_excluded"] = ~work["eligible"]
    work["is_conflict_label"] = work["label"].isin(CONFLICTS)
    work["is_unclassified_label"] = work["label"].eq(UNCLASSIFIED)
    work["is_invalid_label"] = work["label"].eq(INVALID)

    table = work.groupby("clump_id", sort=False).agg(
        N_all_entities=("entity_id", "size"),
        N_count_eligible=("eligible", "sum"),
        N_I=("is_I", "sum"),
        N_II=("is_II", "sum"),
        N_classified=("is_classified", "sum"),
        N_contaminants=("is_contaminant", "sum"),
        N_eligible_non_excess=("is_non_excess", "sum"),
        N_counting_rule_excluded=("is_counting_rule_excluded", "sum"),
        N_conflict_or_discordant_labels=("is_conflict_label", "sum"),
        N_unclassified_labels=("is_unclassified_label", "sum"),
        N_invalid_metadata_labels=("is_invalid_label", "sum"),
    )
    table = table.reindex(parents, fill_value=0)
    for col in table.columns:
        table[col] = table[col].astype("int64")
    table["N_YSO"] = table["N_I"] + table["N_II"]
    table["N_excluded_or_unclassified"] = table["N_all_entities"] - table["N_classified"]
    table["mean_class"] = (table["N_I"] + 2 * table["N_II"]) / table["N_YSO"].where(table["N_YSO"] > 0)
    table["binary_class"] = pd.Series(pd.NA, index=table.index, dtype="Int64")
    has_yso = table["N_YSO"] > 0
    table.loc[has_yso, "binary_class"] = (table.loc[has_yso, "N_II"] > table.loc[has_yso, "N_I"]).astype("int64")
    table["delta_yso_classified"] = table["N_YSO"] / table["N_classified"].where(table["N_classified"] > 0)
    table["delta_yso_all_entities"] = table["N_YSO"] / table["N_all_entities"].where(table["N_all_entities"] > 0)
    table["fraction_I_among_YSOs"] = table["N_I"] / table["N_YSO"].where(table["N_YSO"] > 0)
    table["fraction_II_among_YSOs"] = table["N_II"] / table["N_YSO"].where(table["N_YSO"] > 0)
    table["threshold_tie"] = has_yso & table["N_I"].eq(table["N_II"])
    table.index.name = "clump_id"
    return table.reset_index()


def compare_upstream(computed: pd.DataFrame, reference_path: Path) -> dict:
    """Compare every legacy metric and target cell to its v2 CSV counterpart."""
    reference = pd.read_csv(reference_path, dtype={"clump_id": "string"})
    reference["clump_id"] = reference["clump_id"].astype(str)
    if reference["clump_id"].duplicated().any():
        raise ValueError(f"Upstream aggregate has duplicate clump IDs: {reference_path}")
    missing_fields = sorted((set(V2_COMPARE_COLUMNS) | {"clump_id"}) - set(reference.columns))
    if missing_fields:
        raise ValueError(f"Upstream aggregate is missing fields {missing_fields}: {reference_path}")
    if set(reference.clump_id) != set(computed.clump_id):
        return {
            "status": "mismatch",
            "reference_rows": int(len(reference)),
            "computed_rows": int(len(computed)),
            "clump_universe_match": False,
            "mismatches": {"clump_id_universe": {"reference_only": len(set(reference.clump_id) - set(computed.clump_id)), "computed_only": len(set(computed.clump_id) - set(reference.clump_id))}},
        }
    joined = computed.set_index("clump_id").reindex(reference.clump_id).reset_index()
    mismatch_by_column: dict[str, dict] = {}
    count_columns = set(V2_COMPARE_COLUMNS) - {"mean_class", "delta_YSO", "binary_class"}
    for col in V2_COMPARE_COLUMNS:
        left = pd.to_numeric(joined[col if col != "delta_YSO" else "delta_yso_classified"], errors="coerce")
        right = pd.to_numeric(reference[col], errors="coerce")
        left_na = left.isna().to_numpy()
        right_na = right.isna().to_numpy()
        bad = left_na != right_na
        both = ~left_na & ~right_na
        if col in count_columns:
            bad |= both & (left.to_numpy() != right.to_numpy())
        else:
            bad |= both & ~np.isclose(left.to_numpy(dtype=float, na_value=np.nan), right.to_numpy(dtype=float, na_value=np.nan), rtol=0.0, atol=1e-12)
        n_bad = int(bad.sum())
        if n_bad:
            mismatch_by_column[col] = {"mismatch_rows": n_bad, "example_clump_ids": reference.loc[bad, "clump_id"].astype(str).head(10).tolist()}
    return {
        "status": "match" if not mismatch_by_column else "mismatch",
        "reference_rows": int(len(reference)),
        "computed_rows": int(len(computed)),
        "clump_universe_match": True,
        "metrics_checked": list(V2_COMPARE_COLUMNS),
        "mismatches": mismatch_by_column,
    }


def label_support(entities: pd.DataFrame, links: pd.DataFrame, variant: str, cell: str) -> pd.DataFrame:
    label_col, eligible_col = variant_columns(variant)
    entity_index = entities.set_index("entity_id")
    linked = links.copy()
    linked["label"] = linked["entity_id"].map(entity_index[label_col])
    linked["eligible"] = True if eligible_col == "__all_true__" else linked["entity_id"].map(entity_index[eligible_col])
    counts = linked.groupby("label", sort=True).agg(
        unique_linked_entities=("entity_id", "nunique"),
        entity_clump_links=("entity_id", "size"),
        count_eligible_links=("eligible", "sum"),
    ).reset_index()
    counts.insert(0, "cell", cell)
    counts.insert(1, "variant", variant)
    return counts


def summarize_variant(entities: pd.DataFrame, links: pd.DataFrame, stats: pd.DataFrame, variant: str, cell: str) -> tuple[dict, pd.DataFrame]:
    label_col, eligible_col = variant_columns(variant)
    linked_ids = set(links.entity_id)
    linked_entities = entities[entities.entity_id.isin(linked_ids)].copy()
    if eligible_col == "__all_true__":
        eligible = pd.Series(True, index=linked_entities.index)
    else:
        eligible = linked_entities[eligible_col].astype(bool)
    linked_entities = linked_entities.assign(_eligible=eligible)
    linked_entities = linked_entities.assign(_label=linked_entities[label_col])
    linked_i = linked_entities["_label"].isin(CLASS_I) & linked_entities["_eligible"]
    linked_ii = linked_entities["_label"].isin(CLASS_II) & linked_entities["_eligible"]
    is_yso = linked_i | linked_ii
    yso_entity_ids = set(linked_entities.loc[is_yso, "entity_id"])
    per_yso_link = links[links["entity_id"].isin(yso_entity_ids)]
    yso_link_counts = per_yso_link.groupby("entity_id").size()
    n_clumps = stats["binary_class"].notna()
    target_counts = stats["binary_class"].value_counts(dropna=True)
    support = stats.groupby("N_YSO", sort=True).size().rename("n_clumps").reset_index()
    support.insert(0, "cell", cell)
    support.insert(1, "variant", variant)
    multi = yso_link_counts[yso_link_counts > 1]
    unique_yso = int(is_yso.sum())
    summary = {
        "cell": cell,
        "variant": variant,
        "parent_clumps": int(len(stats)),
        "clumps_with_YSO": int(n_clumps.sum()),
        "clumps_without_YSO": int((stats.N_YSO == 0).sum()),
        "single_YSO_clumps": int((stats.N_YSO == 1).sum()),
        "multi_YSO_clumps": int((stats.N_YSO > 1).sum()),
        "mean_class_threshold_ties": int(stats.threshold_tie.sum()),
        "class_0_clumps_including_ties": int(target_counts.get(0, 0)),
        "class_1_clumps": int(target_counts.get(1, 0)),
        "sum_N_I_entity_clump_links": int(stats.N_I.sum()),
        "sum_N_II_entity_clump_links": int(stats.N_II.sum()),
        "sum_N_YSO_entity_clump_links": int(stats.N_YSO.sum()),
        "unique_counted_I_entities_among_linked": int(linked_i.sum()),
        "unique_counted_II_entities_among_linked": int(linked_ii.sum()),
        "unique_counted_YSO_entities_among_linked": unique_yso,
        "unique_YSO_entities_linked_to_multiple_clumps": int(len(multi)),
        "max_clump_links_per_counted_YSO_entity": int(yso_link_counts.max()) if len(yso_link_counts) else 0,
        "total_entities_in_entity_table": int(len(entities)),
        "unique_entities_with_any_clump_link": int(len(linked_ids)),
        "entity_clump_links": int(len(links)),
        "unlinked_entities": int(len(entities) - len(linked_ids)),
        "unique_counted_contaminants_among_linked": int((linked_entities["_eligible"] & linked_entities["_label"].isin(CONTAMINANTS)).sum()),
        "unique_counted_eligible_non_excess_among_linked": int((linked_entities["_eligible"] & linked_entities["_label"].eq(NON_EXCESS)).sum()),
        "unique_conflict_or_discordant_entities_among_linked": int(linked_entities["_label"].isin(CONFLICTS).sum()),
        "unique_unclassified_entities_among_linked": int(linked_entities["_label"].eq(UNCLASSIFIED).sum()),
        "unique_invalid_metadata_entities_among_linked": int(linked_entities["_label"].eq(INVALID).sum()),
        "counted_classI_fraction_of_YSO_entities": float(linked_i.sum() / unique_yso) if unique_yso else None,
        "counted_classII_fraction_of_YSO_entities": float(linked_ii.sum() / unique_yso) if unique_yso else None,
    }
    return summary, support


def sensitivity_comparisons(stats_by_variant: dict[str, pd.DataFrame], cell: str) -> pd.DataFrame:
    baseline = stats_by_variant["primary"].set_index("clump_id")
    rows = []
    for variant, current_frame in stats_by_variant.items():
        current = current_frame.set_index("clump_id")
        primary_available = baseline["binary_class"].notna()
        current_available = current["binary_class"].notna()
        common = primary_available & current_available
        rows.append({
            "cell": cell,
            "baseline_variant": "primary",
            "variant": variant,
            "primary_target_clumps": int(primary_available.sum()),
            "variant_target_clumps": int(current_available.sum()),
            "common_labelled_clumps": int(common.sum()),
            "binary_flips_on_common": int((baseline.loc[common, "binary_class"].astype(int) != current.loc[common, "binary_class"].astype(int)).sum()),
            "label_availability_changes": int((primary_available != current_available).sum()),
        })
    return pd.DataFrame(rows)


def mean_class_distribution(stats: pd.DataFrame, variant: str, cell: str) -> pd.DataFrame:
    distribution = stats.groupby(["N_I", "N_II", "mean_class", "binary_class"], dropna=False, sort=True).size().rename("n_clumps").reset_index()
    distribution.insert(0, "cell", cell)
    distribution.insert(1, "variant", variant)
    return distribution


def paper_comparison(parents: pd.Index, summaries: list[dict], branch_funnel_path: Path) -> pd.DataFrame:
    """Write raw count differences with an explicit non-comparability qualifier."""
    figures = json.loads(CONFIG.read_text())["paper_reference"]
    sec34 = figures["section_3_4"]
    sec5 = figures["section_5"]
    funnel = json.loads(branch_funnel_path.read_text())
    native_i_ii = sum(
        count
        for survey_counts in funnel.values()
        for label, count in survey_counts.items()
        if label in {"label:Class I", "label:Class I*", "label:Class I recovered", "label:Class II", "label:Class II TD"}
    )
    rows = []

    def add(paper_section, paper_population, paper_metric, paper_value, our_scope, our_cell, our_variant, our_metric, our_value, qualifier):
        delta = None if our_value is None else float(our_value) - float(paper_value)
        pct = None if delta is None or not paper_value else 100.0 * delta / float(paper_value)
        rows.append({
            "paper_reference": "Maruccia et al. (2025), local text capture",
            "paper_section": paper_section,
            "paper_population": paper_population,
            "paper_metric": paper_metric,
            "paper_value": paper_value,
            "our_scope": our_scope,
            "our_cell": our_cell,
            "our_variant": our_variant,
            "our_metric": our_metric,
            "our_value": our_value,
            "absolute_delta_our_minus_paper": delta,
            "percent_delta_our_minus_paper": pct,
            "comparability": "not_like_for_like",
            "comparability_qualifier": qualifier,
        })

    add("§3.4", "10°≤l≤60° final catalog", "clumps", sec34["clumps"], "source parent table", "all", "all", "parent_clumps", len(parents), "The current parent table contains 17,596 clumps; the paper figure is a selected 6,940-clump catalog.")
    add("§3.4", "10°≤l≤60° final catalog", "YSOs", sec34["YSOs"], "native label funnel", "all", "all", "native_Class_I_plus_II_detection_rows", native_i_ii, "Native detection rows across GLIMPSE and AllWISE are not deduplicated entities or clump memberships; the source labels are provisional.")
    add("§5", "feature-engineering starting sample", "starting_clumps", sec5["starting_clumps"], "source parent table", "all", "all", "parent_clumps", len(parents), "Current parent universe is not the paper's 6,079-clump starting sample.")
    add("§5", "after NaN physical-feature exclusions", "final_clumps", sec5["final_clumps"], "source parent table", "all", "all", "parent_clumps", len(parents), "Current parent universe has not been restricted to the paper's physical-feature complete sample.")
    add("§3.4 to §5", "paper-internal sample transition", "unexplained_clump_difference", sec34["clumps"] - sec5["starting_clumps"], "not applicable", "all", "all", "unresolved_in_paper_text_capture", None, "Difference between the two reported paper populations; the captured text does not explain this 861-clump transition.")
    for summary in summaries:
        cell, variant = summary["cell"], summary["variant"]
        scope = "full 17,596-parent entity-clump aggregation"
        add("§3.4", "10°≤l≤60° final catalog", "YSOs", sec34["YSOs"], scope, cell, variant, "sum_N_YSO_entity_clump_links", summary["sum_N_YSO_entity_clump_links"], "The clump-link sum can count one entity in multiple clumps and uses provisional labels; not comparable to the paper's reported YSO population.")
        add("§3.4", "10°≤l≤60° final catalog", "populated_clumps", sec34["clumps"], scope, cell, variant, "clumps_with_YSO", summary["clumps_with_YSO"], "Current parent universe differs from the selected paper catalog; the source classifications are provisional.")
        add("§3.4", "10°≤l≤60° final catalog", "YSOs", sec34["YSOs"], scope, cell, variant, "unique_counted_YSO_entities_among_linked", summary["unique_counted_YSO_entities_among_linked"], "Unique linked entities are closer to a source total than link sums, but source associations, classifier scope and paper sample differ.")
        add("§5", "6075-clump ML target sample", "final_clumps", sec5["final_clumps"], scope, cell, variant, "clumps_with_binary_target", summary["clumps_with_YSO"], "Current output covers the full parent universe; it has not been filtered by the paper's physical-feature completeness rules.")
        add("§5", "6075-clump ML target sample", "class_0_clumps", sec5["class_0"], scope, cell, variant, "class_0_clumps_including_ties", summary["class_0_clumps_including_ties"], "Target counts use the paper threshold but a different parent population and provisional YSO classifications.")
        add("§5", "6075-clump ML target sample", "class_1_clumps", sec5["class_1"], scope, cell, variant, "class_1_clumps", summary["class_1_clumps"], "Target counts use the paper threshold but a different parent population and provisional YSO classifications.")
        labelled = summary["class_0_clumps_including_ties"] + summary["class_1_clumps"]
        paper_labelled = sec5["class_0"] + sec5["class_1"]
        add("§5", "6075-clump ML target sample", "class_0_fraction_of_labelled_clumps", sec5["class_0"] / paper_labelled, scope, cell, variant, "class_0_fraction_of_labelled_clumps", summary["class_0_clumps_including_ties"] / labelled if labelled else None, "Share among classifiable targets is compared descriptively; cohort and provisional source labels differ.")
        add("§5", "6075-clump ML target sample", "class_1_fraction_of_labelled_clumps", sec5["class_1"] / paper_labelled, scope, cell, variant, "class_1_fraction_of_labelled_clumps", summary["class_1_clumps"] / labelled if labelled else None, "Share among classifiable targets is compared descriptively; cohort and provisional source labels differ.")
    return pd.DataFrame(rows)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, na_rep="", float_format="%.17g")


def run(cells: tuple[str, ...] = CELLS) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text())
    upstream_summary = json.loads((UPSTREAM_OUT / "run_summary.json").read_text())
    parents = load_parent_ids()
    total_receipts: dict = {}
    all_summaries: list[dict] = []
    all_support: list[pd.DataFrame] = []
    all_mean_distributions: list[pd.DataFrame] = []
    all_sensitivities: list[pd.DataFrame] = []
    verification: dict = {"status": "complete", "scientific_validation": "pending", "cells": {}}
    key_receipts: dict[str, dict] = {}

    for cell in cells:
        entities_path = UPSTREAM_OUT / f"cell_{cell}_entities.parquet"
        links_path = UPSTREAM_OUT / f"cell_{cell}_entity_clump_links.parquet"
        entities = pd.read_parquet(entities_path, columns=["entity_id", "terminal_status", "label", "count_eligible", "g_precedence", "ext_RCW49", "ext_l42", "held_glimpse_eligible", "global_agb"])
        links = pd.read_parquet(links_path, columns=["entity_id", "clump_id"])
        entities, links = normalize_keys_after_null_check(entities, links)
        receipt = validate_inputs(entities, links, parents)
        key_receipts[cell] = receipt
        verification["cells"][cell] = {"variants": {}}
        cell_summaries: dict = {}
        stats_by_variant: dict[str, pd.DataFrame] = {}
        for variant in VARIANTS:
            stats = compute_clump_stats(entities, links, parents, variant)
            stats_by_variant[variant] = stats
            output_path = OUT / f"cell_{cell}_{variant}_clump_stats.csv"
            write_csv(stats, output_path)
            reference = UPSTREAM_OUT / f"cell_{cell}_{variant}_clumps.csv"
            # Verify the serialized file that users will consume, not only in-memory values.
            serialized = pd.read_csv(output_path, dtype={"clump_id": "string"})
            check = compare_upstream(serialized, reference)
            verification["cells"][cell]["variants"][variant] = check
            if check["status"] != "match":
                verification["status"] = "mismatch_found"
            summary, support = summarize_variant(entities, links, stats, variant, cell)
            summary["upstream_reference_check"] = check["status"]
            cell_summaries[variant] = summary
            all_summaries.append(summary)
            all_support.append(support)
            all_mean_distributions.append(mean_class_distribution(stats, variant, cell))
        all_sensitivities.append(sensitivity_comparisons(stats_by_variant, cell))
        total_receipts[cell] = receipt
        print(f"Cell {cell}: {receipt['entity_rows']:,} entities, {receipt['unique_entity_clump_links']:,} links", flush=True)

    write_csv(pd.DataFrame(all_summaries), OUT / "cell_variant_summary.csv")
    write_csv(pd.concat(all_support, ignore_index=True), OUT / "cell_variant_yso_support_distribution.csv")
    write_csv(pd.concat(all_mean_distributions, ignore_index=True), OUT / "cell_variant_mean_class_distribution.csv")
    write_csv(pd.concat(all_sensitivities, ignore_index=True), OUT / "cell_variant_sensitivity_comparisons.csv")
    write_csv(paper_comparison(parents, all_summaries, UPSTREAM_OUT / "branch_funnel.json"), OUT / "paper_comparison.csv")
    verification["cells_checked"] = len(cells)
    verification["variants_checked_per_cell"] = len(VARIANTS)
    verification["aggregate_tables_checked"] = len(cells) * len(VARIANTS)
    verification["all_reference_cells_match"] = verification["status"] == "complete"
    verification["entity_link_integrity"] = key_receipts
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2, allow_nan=False) + "\n")

    selected_cells = {c: upstream_summary.get("cells", {}).get(c, {}) for c in cells}
    run_summary = {
        "status": "arithmetic_recompute_complete" if verification["status"] == "complete" else "arithmetic_recompute_mismatch",
        "source_classification_validation": "provisional; scientific validation pending",
        "arithmetic_verification": "independent entity/link recomputation compared against all selected v2 clump aggregate tables",
        "paper_comparability": "not established; source-population reconciliation remains separate and required before acceptance",
        "cells": selected_cells,
        "variants": list(VARIANTS),
        "summary_rows": all_summaries,
        "parent_universe_rows": int(len(parents)),
        "input_upstream_run_status": upstream_summary.get("status", "unknown"),
    }
    (OUT / "run_summary.json").write_text(json.dumps(run_summary, indent=2, allow_nan=False) + "\n")

    provenance_paths = [
        CONFIG, POLICY, PARENT_CSV, PAPER_TEXT,
        UPSTREAM / "config.json", UPSTREAM / "README.md", UPSTREAM / "scripts/run_pipeline.py",
        UPSTREAM_OUT / "run_summary.json", UPSTREAM_OUT / "provenance.json",
        UPSTREAM_OUT / "branch_funnel.json",
        RUN / "scripts/evo_stats.py", RUN / "tests/test_evo_stats.py",
    ]
    for cell in cells:
        provenance_paths.extend([
            UPSTREAM_OUT / f"cell_{cell}_entities.parquet",
            UPSTREAM_OUT / f"cell_{cell}_entity_clump_links.parquet",
        ])
        provenance_paths.extend(UPSTREAM_OUT / f"cell_{cell}_{variant}_clumps.csv" for variant in VARIANTS)
    provenance = {
        "run": RUN.name,
        "run_date": date.today().isoformat(),
        "authoring_agent": "/root/evo_implementation",
        "authoring_tool": "Codex functions.exec / exec_command",
        "model_and_effort": "gpt-6-luna / xhigh (verified task configuration)",
        "source_chat_session": "01a19cc2-af92-7d00-9f00-450f249f2c6c",
        "contributor_roles": {"/root": "scope and published-paper reconciliation direction", "/root/evo_diagnostics": "independent upstream discrepancy diagnostics, if present"},
        "implementation_independence": "statistics recomputed by this script from entity and entity-clump link tables; input classification labels remain upstream",
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "input_hashes_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in provenance_paths},
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    if verification["status"] != "complete":
        raise RuntimeError("At least one independently recomputed aggregate differs from the upstream v2 aggregate; inspect outputs/verification.json")
    return run_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", default="ABCD", help="Cells to recompute, e.g. AB or ABCD (default: ABCD)")
    args = parser.parse_args()
    cells = tuple(dict.fromkeys(args.cells.upper()))
    if not cells or any(cell not in CELLS for cell in cells):
        parser.error("--cells must contain one or more of A, B, C, D")
    run(cells)
    print("Independent Evo-Stats arithmetic recomputation complete; source scientific validation remains pending.", flush=True)


if __name__ == "__main__":
    main()
