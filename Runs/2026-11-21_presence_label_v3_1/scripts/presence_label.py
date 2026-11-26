#!/usr/bin/env python3
"""Build the v3.1 presence labels for the four frozen positional cells."""
from __future__ import annotations

import argparse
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
# Execute definitions directly from the frozen source without creating a cache there.
v3 = SimpleNamespace(**runpy.run_path(str(FROZEN_SCRIPT)))
POLICY = ROOT / "Policies/yso_classification_policy_v3_1.md"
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
    counts = pd.DataFrame(index=parents)
    for col, mask in {
        "N_I_entities": eligible & cls_i,
        "N_II_entities": eligible & cls_ii,
        "N_YSO_held_native_entities": cls_i | cls_ii,
        "N_conflict_entities": joined["is_conflict"],
        "N_ukidss_only_entities": only_ukidss,
        GW_ENTITIES: ~only_ukidss,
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
    revised = apply_minimum_evidence(legacy, direct_counts[GW_DETECTIONS])
    revised_s3 = apply_minimum_evidence(legacy_s3, direct_counts[GW_DETECTIONS])
    table = before.assign(has_detected_yso=revised["label"], presence_null_reason=revised["reason"])
    table[S3] = revised_s3["label"]
    table = table.join([primary[list(CARRIED_TARGETS)], frozen[list(HISTORICAL_DIAGNOSTICS)], direct_counts, counts[[GW_ENTITIES]]])
    return table.reset_index()[v3.output_columns(THRESHOLD) + list(DIAGNOSTICS)], integrity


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
    for key, expected in config["expected_counts"][cell].items():
        if reported[key] != expected:
            raise ValueError(f"Cell {cell}: {key} readback {reported[key]} differs from expected {expected}")
    expected_ids = set(config["expected_zero_to_null_clump_ids"])
    direct_ids = set(direct_counts.index[direct_counts[GW_DETECTIONS].eq(0)])
    if not (set(changed["clump_id"]) == direct_ids == expected_ids):
        raise ValueError(f"Cell {cell}: changed, direct no-GLIMPSE/WISE, or expected IDs differ")
    if not (changed["has_detected_yso_s3_v3"].eq(0).all() and changed[S3].isna().all()):
        raise ValueError(f"Cell {cell}: revised S3 did not withhold the expected zeros")
    return reported


def fingerprint_inputs() -> tuple[dict, dict]:
    """Validate frozen ancestry and fingerprint all data, code and policy for this run."""
    original = json.loads(FROZEN_PROVENANCE.read_text())
    sources = {path: original["input_hashes_sha256"][path] for path in original["input_hashes_sha256"]
               if "unique_survey_detections/ukidss.parquet" not in path}
    sources.update(original["output_hashes_sha256"])
    snapshots = {path: v3.sha256(ROOT / path) for path in sources}
    original_policy = str(v3.POLICY_V3.relative_to(ROOT))
    bad = [path for path, expected in sources.items() if snapshots[path] != expected and path != original_policy]
    if bad:
        raise ValueError(f"Frozen v3 ancestry hashes differ from its execution receipt: {bad}")
    # The current v3 text is contextual ancestry; the original receipt describes the executed bytes.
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
    revision_files = [CONFIG, POLICY, RUN / "README.md", RUN / "tests/test_presence_label.py", Path(__file__), FROZEN_PROVENANCE]
    snapshots.update({str(path.relative_to(ROOT)): v3.sha256(path) for path in revision_files})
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

    results, verification, changes, summary_rows = {}, {}, [], []
    with tempfile.TemporaryDirectory(prefix=".presence-build-", dir=RUN) as work:
        stage = Path(work)
        outputs = []
        for cell in v3.CELLS:
            table, changed, integrity = process_cell(cell, associations, parents, direct_counts)
            counts = verify_expected(table, changed, direct_counts, config, cell)
            results[cell] = {"primary_v3_1": counts, "S3_v3_1": v3.label_counts(table[S3])}
            verification[cell] = integrity
            changes.append(changed)
            for variant, col in {
                "primary_v3_1": "has_detected_yso", "S3_v3_1": S3,
                "historical_v3_S0": HISTORICAL_DIAGNOSTICS[1],
                "historical_v3_S1_K_lt_12": HISTORICAL_DIAGNOSTICS[2],
            }.items():
                summary_rows.append({"cell": cell, "variant": variant, **v3.label_counts(table[col])})
            path = stage / f"cell_{cell}_presence_labels.csv"
            v3.write_csv(table, path)
            outputs.append(path)
            print(f"Cell {cell}: 1={counts['has_1']:,} 0={counts['has_0']:,} null={counts['null']:,}", flush=True)

        review = {"status": "all_match", "inventory": inventory, "cells": verification}
        summary = {"state": config["state"], "meaning_of_zero": config["meaning_of_zero"],
                   "inventory": inventory, "cells": results}
        for name, frame in (("presence_summary.csv", pd.DataFrame(summary_rows)),
                            ("zero_to_null_by_clump.csv", pd.concat(changes, ignore_index=True))):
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
    print("Presence v3.1 labels and integrity checks complete.", flush=True)


if __name__ == "__main__":
    main()
