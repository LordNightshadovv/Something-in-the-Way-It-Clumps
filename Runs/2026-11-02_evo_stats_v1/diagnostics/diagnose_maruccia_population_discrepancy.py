#!/usr/bin/env python3
"""Read-only, source-linked population and counting diagnostic for Evo-Stats v1."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
V2 = ROOT / "Runs/2026-10-25_yso_classification_v2"
G3 = ROOT / "Runs/2026-10-22_g3_matching_policy_validation_v1"
Y_LABELS = {"Class I", "Class II"}
CELLS = "ABCD"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def py(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def grouped_records(frame: pd.DataFrame, keys: list[str], count_name: str) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    result = frame.groupby(keys, dropna=False, sort=True).size().rename(count_name).reset_index()
    return [{key: py(row[key]) for key in keys} | {count_name: int(row[count_name])}
            for _, row in result.iterrows()]


def hash_record(path_text: str, expected: str | None, expected_bytes: int | None = None) -> dict[str, Any]:
    path = ROOT / path_text
    record: dict[str, Any] = {
        "path": path_text,
        "exists": path.is_file(),
        "expected_sha256": expected,
        "expected_bytes": expected_bytes,
    }
    if not path.is_file():
        record["status"] = "missing"
        return record
    stat = path.stat()
    actual = sha256(path)
    record.update(actual_sha256=actual, actual_bytes=stat.st_size)
    record["status"] = "matches" if expected and actual == expected else ("changed" if expected else "no_expected_hash")
    return record


def check_hash_coverage() -> dict[str, Any]:
    v2_prov_path = V2 / "outputs/provenance.json"
    v2_prov = json.loads(v2_prov_path.read_text())
    v2_checks = [hash_record(path, digest) for path, digest in v2_prov["files"].items()]

    g3_inputs_path = G3 / "outputs/input_hashes.json"
    g3_inputs = json.loads(g3_inputs_path.read_text())
    g3_input_checks = [hash_record(path, digest) for path, digest in g3_inputs.items()]

    g3_manifest_path = G3 / "provenance_hashes.json"
    g3_manifest = json.loads(g3_manifest_path.read_text())
    relevant_names = {
        "matching_config_g3.yaml",
        "run_config.json",
        "experimental_definitions.json",
        "crossmatch_surveys_g3_v1.py",
        "build_four_way_detection_ledgers.py",
        "compare_four_cells.py",
    }
    g3_relevant_entries = []
    for entry in g3_manifest.get("files", []):
        rel = entry.get("path", "")
        if (
            Path(rel).name in relevant_names
            or rel == "Policies/positional_crossmatch_policies_v2.md"
            or rel.endswith("/unique_survey_detections/glimpse.parquet")
            or rel.endswith("/unique_survey_detections/allwise.parquet")
            or rel.endswith("/unique_survey_detections/ukidss.parquet")
        ):
            checked = hash_record(rel, entry.get("sha256"), entry.get("bytes"))
            if entry.get("sha256_at_freeze"):
                checked["freeze_sha256"] = entry["sha256_at_freeze"]
                checked["matches_freeze_sha256"] = checked.get("actual_sha256") == entry["sha256_at_freeze"]
            if entry.get("revision_note"):
                checked["manifest_revision_note"] = entry["revision_note"]
            g3_relevant_entries.append(checked)

    def coverage(checks: list[dict[str, Any]]) -> dict[str, Any]:
        counts = Counter(item["status"] for item in checks)
        return {"checked": len(checks), "status_counts": dict(sorted(counts.items())),
                "changed_paths": [item["path"] for item in checks if item["status"] == "changed"],
                "missing_paths": [item["path"] for item in checks if item["status"] == "missing"]}

    return {
        "description": "Focused SHA-256 readback against the v2 execution provenance, the G3 input hash list, and relevant entries of the G3 provenance manifest. This checks present bytes against recorded hashes; it does not reconstruct historical execution state beyond those records.",
        "v2_execution_provenance": {"manifest": str(v2_prov_path.relative_to(ROOT)), "coverage": coverage(v2_checks), "checks": v2_checks},
        "g3_recorded_input_hashes": {"manifest": str(g3_inputs_path.relative_to(ROOT)), "coverage": coverage(g3_input_checks), "checks": g3_input_checks},
        "g3_relevant_provenance_entries": {
            "manifest": str(g3_manifest_path.relative_to(ROOT)),
            "coverage": coverage(g3_relevant_entries),
            "manifest_total_entries": len(g3_manifest.get("files", [])),
            "scope": "matching configuration and code, positional policy, and unique GLIMPSE/AllWISE/UKIDSS source tables; not the full 694-entry archive manifest",
            "checks": g3_relevant_entries,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="maruccia_population_diagnostic.json",
                        help="JSON filename inside this diagnostics directory")
    args = parser.parse_args()
    out_path = (OUT_DIR / args.output).resolve()
    if out_path.parent != OUT_DIR.resolve():
        raise SystemExit("--output must name a file directly inside the diagnostics directory")

    outputs = V2 / "outputs"
    native = pd.read_parquet(outputs / "native_classifications.parquet")
    native["survey"] = native.survey.astype(str)
    native["source_id"] = native.source_id.astype(str)
    if native.duplicated(["survey", "source_id"]).any():
        raise ValueError("Native classifications are not unique by survey/source_id")

    native["is_yso"] = native.label.isin(Y_LABELS)
    native_by_survey = []
    native_route_breakdown = []
    for survey, part in native.groupby("survey", sort=True):
        native_by_survey.append({
            "survey": survey,
            "unique_native_detections": int(len(part)),
            "class_I_detections": int(part.label.eq("Class I").sum()),
            "class_II_detections": int(part.label.eq("Class II").sum()),
            "class_I_or_II_native_detections": int(part.is_yso.sum()),
            "metadata_conflict_detections": int(part.metadata_conflict.fillna(False).sum()),
        })
        native_route_breakdown.extend(
            {"survey": survey} | row
            for row in grouped_records(part, ["route", "label"], "native_detection_count")
        )
    native_yso_routes = grouped_records(native[native.is_yso], ["survey", "route", "label"], "native_detection_count")

    funnel_path = outputs / "branch_funnel.json"
    branch_funnel = json.loads(funnel_path.read_text())
    native_yso_n = int(native.is_yso.sum())
    funnel_yso_n = sum(
        int(count)
        for survey_counts in branch_funnel.values()
        for key, count in survey_counts.items()
        if key in {"label:Class I", "label:Class II"}
    )
    if native_yso_n != funnel_yso_n:
        raise ValueError(f"Native Class I/II rows ({native_yso_n}) disagree with branch-funnel labels ({funnel_yso_n})")

    assoc_path = G3 / "crossmatch/source_clump_associations.parquet"
    associations = pd.read_parquet(assoc_path, columns=["survey", "designation", "sourceID", "clump_id"])
    associations["survey"] = associations.survey.astype(str)
    # GLIMPSE and AllWISE use the string designation; UKIDSS designations
    # are null in this table and its numeric sourceID is the canonical key.
    associations["source_id"] = associations["designation"].astype("string")
    ukidss = associations.survey.eq("UKIDSS GPS DR8")
    ukidss_ids = pd.to_numeric(associations.loc[ukidss, "sourceID"], errors="coerce")
    if ukidss_ids.isna().any():
        raise ValueError("UKIDSS association rows contain missing/non-numeric sourceID values")
    associations.loc[ukidss, "source_id"] = ukidss_ids.map(lambda value: str(int(value))).to_numpy()
    if associations.source_id.isna().any():
        raise ValueError("Association source key is missing after survey-specific normalization")
    associations["source_id"] = associations.source_id.astype(str)
    associations["clump_id"] = associations.clump_id.astype(str)
    associations = associations.drop_duplicates(["survey", "source_id", "clump_id"])

    native_yso = native.loc[native.is_yso, ["survey", "source_id", "label", "route"]].copy()
    native_yso_assoc = associations.merge(native_yso, on=["survey", "source_id"], how="inner", validate="many_to_one")
    native_yso_source_clump = native_yso_assoc[["survey", "source_id", "clump_id"]].drop_duplicates()
    raw_native_links = int(len(native_yso_source_clump))
    native_yso_distinct_sources_with_clump_link = int(native_yso_source_clump[["survey", "source_id"]].drop_duplicates().shape[0])
    native_yso_no_clump_link = native_yso_n - native_yso_distinct_sources_with_clump_link

    run_summary = json.loads((outputs / "run_summary.json").read_text())
    cells: dict[str, Any] = {}
    all_native_yso_cell_rows: list[dict[str, Any]] = []
    for cell in CELLS:
        entities = pd.read_parquet(outputs / f"cell_{cell}_entities.parquet")
        entity_links = pd.read_parquet(outputs / f"cell_{cell}_entity_clump_links.parquet")
        detections = pd.read_parquet(
            outputs / f"cell_{cell}_detection_labels.parquet",
            columns=["survey", "source_id", "terminal_status", "entity_id", "label", "count_eligible", "has_in_radius_candidate"],
        )
        detections["survey"] = detections.survey.astype(str)
        detections["source_id"] = detections.source_id.astype(str)
        detections["entity_id"] = detections.entity_id.astype(str)
        if detections.duplicated(["survey", "source_id"]).any():
            raise ValueError(f"Cell {cell} detection ledger is not unique by survey/source_id")
        for frame in (entities, entity_links):
            if "entity_id" in frame:
                frame["entity_id"] = frame.entity_id.astype(str)
        entity_links["clump_id"] = entity_links.clump_id.astype(str)

        native_yso_cell = native_yso.merge(
            detections, on=["survey", "source_id"], how="left", validate="one_to_one", suffixes=("_native", "_final")
        )
        if native_yso_cell.terminal_status.isna().any():
            missing = int(native_yso_cell.terminal_status.isna().sum())
            raise ValueError(f"Cell {cell} does not account for {missing} native YSO-classified detections")
        native_yso_cell["count_eligible"] = native_yso_cell.count_eligible.fillna(False).astype(bool)
        native_yso_cell["has_in_radius_candidate"] = native_yso_cell.has_in_radius_candidate.fillna(False).astype(bool)
        status_table = grouped_records(
            native_yso_cell,
            ["terminal_status", "count_eligible", "label_final"],
            "native_yso_detections",
        )
        status_counts = grouped_records(native_yso_cell, ["terminal_status"], "native_yso_detections")
        all_native_yso_cell_rows.extend(
            {"cell": cell} | row for row in grouped_records(native_yso_cell, ["terminal_status", "count_eligible"], "native_yso_detections")
        )

        yso_entities = entities.loc[entities.label.isin(Y_LABELS)].copy()
        primary_yso_entities = yso_entities.loc[yso_entities.count_eligible.fillna(False)].copy()
        accepted_status = {"accepted_pair", "accepted_multi"}
        accepted_native = native_yso_cell.loc[native_yso_cell.terminal_status.isin(accepted_status)]
        accepted_native_primary_members = accepted_native.loc[
            accepted_native.entity_id.isin(set(primary_yso_entities.entity_id))
        ]
        entity_yso_links = entity_links.merge(
            entities[["entity_id", "terminal_status", "label", "count_eligible"]],
            on="entity_id", how="inner", validate="many_to_one",
        )
        final_primary_links = entity_yso_links.loc[
            entity_yso_links.label.isin(Y_LABELS) & entity_yso_links.count_eligible.fillna(False),
            ["entity_id", "clump_id", "terminal_status"],
        ].drop_duplicates(["entity_id", "clump_id"])

        mapped_native_yso_links = native_yso_assoc.merge(
            detections[["survey", "source_id", "entity_id", "terminal_status", "count_eligible", "label"]],
            on=["survey", "source_id"], how="left", validate="many_to_one",
        )
        if mapped_native_yso_links.entity_id.isna().any():
            raise ValueError(f"Cell {cell} failed to map native YSO source links to its detection ledger")
        raw_entity_links = mapped_native_yso_links[["entity_id", "clump_id"]].drop_duplicates()
        primary_link_keys = set(zip(final_primary_links.entity_id, final_primary_links.clump_id))
        raw_link_keys = set(zip(raw_entity_links.entity_id, raw_entity_links.clump_id))
        link_overlap = raw_link_keys & primary_link_keys

        native_source_link_status = mapped_native_yso_links.drop_duplicates(["survey", "source_id", "clump_id"])
        entity_links_with_status = final_primary_links.merge(
            entities[["entity_id", "terminal_status"]], on="entity_id", how="left", suffixes=("", "_entity"), validate="many_to_one"
        )
        reconciliation = grouped_records(
            native_yso_cell,
            ["terminal_status", "label_final", "count_eligible"],
            "native_yso_source_detections",
        )
        accepted_reconciliation = grouped_records(
            entities.loc[entities.terminal_status.isin(accepted_status)],
            ["label", "count_eligible", "uncertain_count_identity"],
            "accepted_entities",
        )
        entity_status_counts = grouped_records(
            entities, ["terminal_status", "count_eligible"], "entity_count"
        )
        yso_entity_status_counts = grouped_records(
            yso_entities, ["terminal_status", "count_eligible", "label"], "yso_labelled_entity_count"
        )

        summary_variants = {}
        cell_summary = run_summary["cells"][cell]
        for variant, counts in cell_summary["variants"].items():
            summary_variants[variant] = {key: int(value) for key, value in counts.items()
                                         if key in {"labelled_clumps", "class_0", "class_1", "YSO_links"}}

        cell_info = {
            "cell": cell,
            "detection_universe": {
                "source_detection_rows": int(len(detections)),
                "distinct_parent_clumps_in_entity_link_table": int(entity_links.clump_id.nunique()),
                "native_class_I_or_II_detections": native_yso_n,
            },
            "native_yso_detection_terminal_status": status_counts,
            "native_yso_detection_status_and_final_reconciliation_label": status_table,
            "native_yso_detection_reconciliation_outcomes": reconciliation,
            "entities": {
                "total_entity_rows": int(len(entities)),
                "count_eligible_entity_rows": int(entities.count_eligible.fillna(False).sum()),
                "count_ineligible_entity_rows": int((~entities.count_eligible.fillna(False)).sum()),
                "terminal_status_and_count_eligibility": entity_status_counts,
                "accepted_entity_reconciliation_labels": accepted_reconciliation,
                "primary_reconciled_yso_entities_all_eligibilities": int(len(yso_entities)),
                "primary_countable_yso_entities": int(len(primary_yso_entities)),
                "primary_yso_label_entities_held_or_identity_withheld": int((~yso_entities.count_eligible.fillna(False)).sum()),
                "primary_countable_yso_entities_by_terminal_status_and_class": yso_entity_status_counts,
                "accepted_native_yso_member_detections": int(len(accepted_native)),
                "accepted_native_yso_members_retained_in_primary_yso_entities": int(len(accepted_native_primary_members)),
                "accepted_primary_yso_entities": int(primary_yso_entities.terminal_status.isin(accepted_status).sum()),
                "accepted_native_yso_members_not_retained_as_countable_primary_yso": int(
                    len(accepted_native) - len(accepted_native_primary_members)
                ),
                "unresolved_native_yso_detections": int(native_yso_cell.terminal_status.eq("held_unresolved").sum()),
                "unmatched_native_yso_detections": int(native_yso_cell.terminal_status.eq("unmatched_under_policy").sum()),
                "unmatched_native_yso_detections_excluded_due_to_in_radius_candidate": int(
                    (native_yso_cell.terminal_status.eq("unmatched_under_policy")
                     & native_yso_cell.has_in_radius_candidate).sum()
                ),
                "reconciliation_label_counts_for_accepted_entities": {
                    row["label"]: row["accepted_entities"] for row in accepted_reconciliation
                },
            },
            "link_unit_comparison": {
                "native_yso_source_clump_links_unique_survey_source_clump": int(len(native_source_link_status)),
                "native_yso_source_detections_with_any_clump_link": int(
                    native_source_link_status[["survey", "source_id"]].drop_duplicates().shape[0]
                ),
                "native_yso_detections_with_no_source_clump_link": int(
                    native_yso_n - native_source_link_status[["survey", "source_id"]].drop_duplicates().shape[0]
                ),
                "native_yso_source_clump_links_by_terminal_status": grouped_records(
                    native_source_link_status, ["terminal_status", "count_eligible"], "native_yso_source_clump_links"
                ),
                "mapped_native_yso_entity_clump_pairs_before_reconciliation": int(len(raw_entity_links)),
                "primary_countable_entity_yso_clump_links": int(len(final_primary_links)),
                "overlap_mapped_native_yso_entity_clump_pairs_and_primary_countable_entity_yso_links": int(len(link_overlap)),
                "mapped_native_yso_entity_clump_pairs_not_in_primary_yso_links": int(len(raw_link_keys - primary_link_keys)),
                "primary_yso_links_without_same_clump_native_yso_member_link": int(len(primary_link_keys - raw_link_keys)),
                "count_waterfall_native_source_links_to_primary_entity_links": {
                    "native_yso_source_clump_links": int(len(native_source_link_status)),
                    "within_cell_duplicate_source_clump_pairs_collapsed_by_entity_mapping": int(len(native_source_link_status) - len(raw_entity_links)),
                    "mapped_entity_clump_pairs_excluded_or_withheld_by_primary_label_or_count_eligibility": int(len(raw_entity_links) - len(final_primary_links)),
                    "primary_countable_entity_yso_clump_links": int(len(final_primary_links)),
                    "new_primary_links_without_a_native_yso_member_in_same_clump": int(len(primary_link_keys - raw_link_keys)),
                    "arithmetic_check": int(len(native_source_link_status) - (len(native_source_link_status) - len(raw_entity_links)) - (len(raw_entity_links) - len(final_primary_links))),
                },
                "primary_entity_yso_links_by_terminal_status": grouped_records(
                    entity_links_with_status, ["terminal_status"], "primary_entity_yso_clump_links"
                ),
                "definition": "Native links are unique (survey, source_id, clump_id) pairs for detections labeled Class I/II in native_classifications.parquet. Entity links are unique (entity_id, clump_id) pairs after v2 grouping and its preserved-member membership union; primary links also require the reconciled entity label to be Class I/II and count_eligible=true. Overlap maps native YSO members through each cell's entity_id before comparing pairs.",
            },
            "published_v2_clump_stats_by_variant": summary_variants,
        }
        cells[cell] = cell_info

    expected_parent_clumps = int(json.loads((V2 / "config.json").read_text())["expected_parent_clumps"])
    primary_populated_clumps = [cells[c]["published_v2_clump_stats_by_variant"]["primary"]["labelled_clumps"] for c in CELLS]
    primary_yso_entity_links = [cells[c]["published_v2_clump_stats_by_variant"]["primary"]["YSO_links"] for c in CELLS]
    paper_yso_reported = 10600
    paper_populated_clumps_reported = 6940

    paper_text = (ROOT / "Runs/2026-10-25_yso_classification_v1/sources/Maruccia.txt").read_text(errors="replace")
    paper_lines = paper_text.splitlines()
    paper_count_excerpt_lines = [
        {"line": i + 1, "text": line.strip()}
        for i, line in enumerate(paper_lines)
        if "composed by 6940 clumps populated" in line or "of 10,600 YSOs" in line
    ]

    v2_provenance = json.loads((outputs / "provenance.json").read_text())
    parent_hash = v2_provenance["files"].get("Runs/2026-10-22_g3_matching_policy_validation_v1/crossmatch/source_clump_associations.parquet")

    consumed_paths = [
        "Runs/2026-10-25_yso_classification_v2/outputs/native_classifications.parquet",
        "Runs/2026-10-25_yso_classification_v2/outputs/branch_funnel.json",
        "Runs/2026-10-25_yso_classification_v2/outputs/run_summary.json",
        "Runs/2026-10-22_g3_matching_policy_validation_v1/crossmatch/source_clump_associations.parquet",
    ]
    consumed_paths.extend(
        f"Runs/2026-10-25_yso_classification_v2/outputs/cell_{cell}_{suffix}.parquet"
        for cell in CELLS
        for suffix in ("entities", "entity_clump_links", "detection_labels")
    )
    consumed_snapshot = []
    for rel in consumed_paths:
        path = ROOT / rel
        consumed_snapshot.append({
            "path": rel,
            "exists": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else None,
            "sha256_at_diagnostic_readback": sha256(path) if path.is_file() else None,
        })
    script_rel = str(Path(__file__).resolve().relative_to(ROOT))
    script_hash = sha256(Path(__file__).resolve())

    diagnostic = {
        "schema_version": "1.0",
        "created_date": "2026-11-02",
        "purpose": "Read-only evidence decomposition for the reported Maruccia et al. §3.4 population versus Astro x AI YSO-classification v2. The script does not alter source data, classifications, matching, or membership.",
        "authorship_and_execution": {
            "authoring_agent_tool": "Codex subagent /root/evo_diagnostics; Python diagnostic script invoked through functions.exec_command",
            "model_reasoning_effort": "GPT-6 Luna, xhigh (explicitly assigned in this task; not inferred from file metadata)",
            "date": "2026-11-02",
            "source_chat_session": "01a19cc2-af92-7d00-9f00-450f249f2c6c",
            "contributors_and_roles": [
                {"agent": "/root", "role": "task coordination and review integration"},
                {"agent": "/root/evo_implementation", "role": "separate aggregator implementation; this diagnostic independently reads its existing v2 outputs"},
                {"agent": "/root/evo_diagnostics", "role": "authored this read-only discrepancy diagnostic"},
            ],
            "independence": "The diagnostic author is separate from the aggregator implementation author. It consumes the existing outputs and does not modify the classifier, matcher, or their tables.",
            "attribution_evidence": "Current task/session assignment and recorded tool execution",
            "runtime": {"python": sys.version.split()[0], "pandas": pd.__version__},
            "script": {"path": script_rel, "sha256_at_execution": script_hash},
        },
        "paper_reference_evidence": {
            "source": "Runs/2026-10-25_yso_classification_v1/sources/Maruccia.txt",
            "section": "§3.4 Resulting features (extracted text of Maruccia et al. 2025)",
            "quoted_report": {"galactic_longitude_deg": [10, 60], "populated_clumps": paper_populated_clumps_reported, "YSOs": paper_yso_reported},
            "excerpt_lines": paper_count_excerpt_lines,
        },
        "v2_native_population": {
            "source": "Runs/2026-10-25_yso_classification_v2/outputs/native_classifications.parquet",
            "catalog_source_rows": int(len(native)),
            "unique_native_source_detections": int(native[["survey", "source_id"]].drop_duplicates().shape[0]),
            "native_class_I_or_II_detections": native_yso_n,
            "native_class_I_or_II_by_survey": native_by_survey,
            "native_class_I_or_II_by_survey_and_classifier_route": native_yso_routes,
            "native_detection_counts_by_survey_route_and_final_native_label": native_route_breakdown,
            "classifier_funnel": branch_funnel,
            "source_clump_association_rows_unique": int(len(associations)),
            "native_yso_detections_with_any_association_link": native_yso_distinct_sources_with_clump_link,
            "native_yso_detections_without_association_link": native_yso_no_clump_link,
            "native_yso_source_clump_links_unique_survey_source_clump": raw_native_links,
        },
        "cross_study_count_context": {
            "maruccia_reported_ysos": paper_yso_reported,
            "v2_native_class_I_or_II_detections": native_yso_n,
            "arithmetic_difference_reported_minus_native_detections": paper_yso_reported - native_yso_n,
            "maruccia_reported_populated_clumps": paper_populated_clumps_reported,
            "v2_parent_clump_rows": expected_parent_clumps,
            "v2_primary_populated_clump_range_by_cell": [min(primary_populated_clumps), max(primary_populated_clumps)],
            "v2_primary_yso_entity_clump_link_range_by_cell": [min(primary_yso_entity_links), max(primary_yso_entity_links)],
            "comparison_limit": "Arithmetic contrasts only: Maruccia's catalog-level YSO and populated-clump totals are not shown to use the same detection, matching, clump geometry, reconciliation, or counting units as v2. The 5,787 native detections are not an upper bound on physical YSOs, and the difference is not an estimate of missed or absent physical YSOs.",
        },
        "cell_accounting": cells,
        "provenance_hash_audit": check_hash_coverage(),
        "diagnostic_input_snapshot": {
            "purpose": "Diagnostic-time SHA-256 and byte-size readback for the produced v2 tables and source-association table actually consumed above. These are not historical run hashes because the v2 provenance does not hash all produced output tables.",
            "v2_outputs_and_parent_input": consumed_snapshot,
        },
        "interpretive_limits": [
            "A native Class I/II row is a catalog detection classified by this local v2 implementation; it is not independently verified physical identity or membership.",
            "Native source-clump links are projected positional associations. The entity-clump table preserves unioned member links and can include multiple clumps per entity.",
            "A clump with a non-null v2 mean_class has at least one countable reconciled Class I/II entity link under the stated cell and primary rules; it is not automatically equivalent to a Maruccia populated clump.",
            "The held_native scenario is an identity sensitivity case that can count unresolved native detections; it is not a validated correction, physical upper bound, or direct reconstruction of Maruccia's pipeline.",
            "The diagnostic decomposes observed differences but does not establish one causal source for the cross-study difference. Method differences and count-policy effects remain separate evidence categories.",
        ],
    }
    out_path.write_text(json.dumps(diagnostic, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "status": "complete",
        "output": str(out_path.relative_to(ROOT)),
        "native_yso_detections": native_yso_n,
        "native_yso_by_survey": native_by_survey,
        "primary_populated_clumps_by_cell": {c: cells[c]["published_v2_clump_stats_by_variant"]["primary"]["labelled_clumps"] for c in CELLS},
        "primary_yso_entity_clump_links_by_cell": {c: cells[c]["published_v2_clump_stats_by_variant"]["primary"]["YSO_links"] for c in CELLS},
        "v2_provenance_changed_files": diagnostic["provenance_hash_audit"]["v2_execution_provenance"]["coverage"]["changed_paths"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # print a compact error and retain a nonzero exit status
        print(f"diagnostic failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
