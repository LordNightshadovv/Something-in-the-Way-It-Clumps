import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/presence_label.py"
SPEC = importlib.util.spec_from_file_location("presence_label_v3_1", SCRIPT)
pl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pl)


def clump_index(ids):
    return pd.Index(ids, name="clump_id")


def fixture():
    """Primary, held, link-derived and detection counts for each rule branch."""
    ids = clump_index(["positive", "empty", "ukidss_only", "mixed", "non_yso", "conflict", "held", "both"])
    counts = pd.DataFrame({
        "N_I_entities": [1, 0, 0, 0, 0, 0, 0, 0],
        "N_II_entities": [0] * 8,
        "N_YSO_primary_entities": [1, 0, 0, 0, 0, 0, 0, 0],
        "N_YSO_held_native_entities": [2, 0, 0, 0, 0, 0, 1, 1],
        "N_conflict_entities": [1, 0, 0, 0, 0, 1, 0, 1],
        "N_ukidss_only_entities": [0, 0, 2, 2, 0, 0, 0, 0],
        pl.GW_ENTITIES: [2, 0, 0, 1, 1, 1, 1, 2],
    }, index=ids)
    primary = pd.DataFrame({
        "N_I": counts["N_I_entities"], "N_II": counts["N_II_entities"], "N_YSO": counts["N_YSO_primary_entities"],
        "mean_class": [1.0, None, None, None, None, None, None, None],
        "binary_class": pd.array([0, None, None, None, None, None, None, None], dtype="Int64"),
    }, index=ids)
    held = counts[["N_YSO_held_native_entities"]].rename(columns={"N_YSO_held_native_entities": "N_YSO"})
    direct = pd.DataFrame({
        pl.SURVEY_COUNT_COLUMNS[pl.GLIMPSE]: [2, 0, 0, 1, 0, 1, 1, 2],
        pl.SURVEY_COUNT_COLUMNS[pl.WISE]: [0, 0, 0, 0, 1, 0, 0, 0],
        pl.SURVEY_COUNT_COLUMNS[pl.UKIDSS]: [0, 0, 2, 2, 0, 0, 0, 0],
        pl.GW_DETECTIONS: [2, 0, 0, 1, 1, 1, 1, 2],
    }, index=ids)
    frozen = primary.join(held.rename(columns={"N_YSO": "N_YSO_held_native"}))
    frozen = frozen.assign(
        has_detected_yso=pd.array([1, 0, 0, 0, 0, None, None, None], dtype="Int64"),
        presence_null_reason=pd.array(
            [None, None, None, None, None, "conflict", "possible_yso_unresolved", "possible_yso_unresolved;conflict"],
            dtype="string",
        ),
        N_possible_yso_unresolved=held["N_YSO"] - primary["N_YSO"],
        N_conflict_entities=counts["N_conflict_entities"],
        N_ukidss_only_entities=counts["N_ukidss_only_entities"],
        N_bright_orphan_ukidss_ks12=[0, 0, 0, 1, 0, 0, 0, 0],
        has_detected_yso_s0_strict_ukidss=pd.array([1, 0, None, None, 0, None, None, None], dtype="Int64"),
        has_detected_yso_s1_ks12=pd.array([1, 0, 0, None, 0, None, None, None], dtype="Int64"),
        has_detected_yso_s3_no_conflict_exclusion=pd.array([1, 0, 0, 0, 0, 0, None, None], dtype="Int64"),
    )
    return primary, held, counts, direct, primary.copy(), frozen


class PresenceTests(unittest.TestCase):
    def test_primary_rules_and_s3_on_full_synthetic_parent_set(self):
        args = fixture()
        table, integrity = pl.build_table("A", *args)
        result = table.set_index("clump_id")
        self.assertEqual(result["has_detected_yso"].tolist(), [1, pd.NA, pd.NA, 0, 0, pd.NA, pd.NA, pd.NA])
        self.assertEqual(
            result["presence_null_reason"].tolist(),
            [pd.NA, pl.REASON_NO_GW, pl.REASON_NO_GW, pd.NA, pd.NA, "conflict", "possible_yso_unresolved",
             "possible_yso_unresolved;conflict"],
        )
        self.assertEqual(result[pl.S3].tolist(), [1, pd.NA, pd.NA, 0, 0, 0, pd.NA, pd.NA])
        pd.testing.assert_frame_equal(result[list(pl.CARRIED_TARGETS)], args[0])
        pd.testing.assert_frame_equal(result[list(pl.HISTORICAL_DIAGNOSTICS)], args[-1][list(pl.HISTORICAL_DIAGNOSTICS)])
        self.assertEqual(integrity["carried_columns_vs_v2_primary"]["status"], "match")
        changes = pl.changes_by_id(table, args[-1], "A")
        self.assertEqual(changes["clump_id"].tolist(), ["empty", "ukidss_only"])

    def test_accepted_primary_yso_without_glimpse_or_wise_fails(self):
        primary, held, counts, direct, original, frozen = fixture()
        direct.loc["positive", pl.GW_DETECTIONS] = 0
        with self.assertRaisesRegex(ValueError, "Accepted primary YSO"):
            pl.build_table("A", primary, held, counts, direct, original, frozen)

    def test_carried_mean_mismatch_fails_even_when_presence_counts_match(self):
        primary, held, counts, direct, original, frozen = fixture()
        clean, _ = pl.build_table("A", primary, held, counts, direct, original, frozen)
        self.assertEqual(pl.v3.label_counts(clean["has_detected_yso"])["has_1"], 1)
        primary.loc["positive", "mean_class"] += 1e-15
        with self.assertRaisesRegex(ValueError, r"vs v2 primary: carried/preserved column mismatch: .*mean_class"):
            pl.build_table("A", primary, held, counts, direct, original, frozen)

    def test_carried_null_mask_and_frozen_value_mismatch_fail(self):
        primary, held, counts, direct, original, frozen = fixture()
        original.loc["empty", "binary_class"] = 0
        with self.assertRaisesRegex(ValueError, r"vs v2 primary: carried/preserved column mismatch: .*binary_class"):
            pl.build_table("A", primary, held, counts, direct, original, frozen)
        original = primary.copy()
        frozen.loc["positive", "binary_class"] = 1
        with self.assertRaisesRegex(ValueError, r"vs frozen v3: carried/preserved column mismatch: .*binary_class"):
            pl.build_table("A", primary, held, counts, direct, original, frozen)

    def test_carried_check_joins_by_id_and_rejects_missing_id(self):
        primary, held, counts, direct, original, frozen = fixture()
        result, _ = pl.build_table("A", primary, held, counts, direct, original.iloc[::-1], frozen.iloc[::-1])
        self.assertEqual(result["clump_id"].tolist(), primary.index.tolist())
        with self.assertRaisesRegex(ValueError, "clump universes differ"):
            pl.build_table("A", primary, held, counts, direct, original.iloc[1:], frozen)

    def test_run_does_not_publish_on_carried_integrity_failure(self):
        primary, held, counts, direct, original, frozen = fixture()
        primary.loc["positive", "mean_class"] = 1.125
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            out = work / "outputs"
            out.mkdir()
            snapshot = out / "cell_A_presence_labels.csv"
            snapshot.write_bytes(b"existing verified output\n")
            config = work / "config.json"
            config.write_text(json.dumps({"expected_parent_clumps": len(primary), "expected_inventory": {}}))
            with (
                patch.multiple(pl, RUN=work, CONFIG=config, OUT=out),
                patch.object(pl, "fingerprint_inputs", return_value=({}, {})),
                patch.object(pl.v3, "load_parent_ids", return_value=primary.index),
                patch.object(pl.pd, "read_parquet", return_value=pd.DataFrame()),
                patch.object(pl, "normalize_associations", return_value=pd.DataFrame()),
                patch.object(pl, "association_counts", return_value=direct),
                patch.object(pl, "read_stats", side_effect=[primary, held, original, frozen]),
                patch.object(pl, "linked_counts", return_value=(counts, {})),
            ):
                with self.assertRaisesRegex(ValueError, r"Cell A integrity vs v2 primary: .*mean_class"):
                    pl.run()
            self.assertEqual(list(out.iterdir()), [snapshot])
            self.assertEqual(snapshot.read_bytes(), b"existing verified output\n")


def ledgers():
    parents = clump_index(["p1", "p2", "p3", "empty"])
    associations = pd.DataFrame([
        [pl.GLIMPSE, "g1", None, "p1"],
        [pl.WISE, "w1", None, "p1"],
        [pl.GLIMPSE, "g1", None, "p2"],
        [pl.UKIDSS, None, 124.0, "p1"],
        [pl.UKIDSS, None, 125.0, "p3"],
    ], columns=["survey", "designation", "sourceID", "clump_id"])
    only = pl.v3.UKIDSS_PREFIX + "125"
    detections = pd.DataFrame([
        [pl.GLIMPSE, "g1", "gw1"], [pl.WISE, "w1", "gw1"],
        [pl.UKIDSS, "124", "gw1"], [pl.UKIDSS, "125", only],
    ], columns=[*pl.SOURCE_KEY, "entity_id"])
    entities = pd.DataFrame([
        ["gw1", json.dumps({pl.GLIMPSE: "g1", pl.WISE: "w1"})], [only, None],
    ], columns=["entity_id", "native_ids_json"])
    links = pd.DataFrame([["gw1", "p1"], ["gw1", "p2"], [only, "p3"]], columns=pl.LINK_KEY)
    return parents, associations, detections, entities, links


class AssociationTests(unittest.TestCase):
    def test_recorded_source_counts_are_per_parent_and_merge_overlapping_sources(self):
        parents, raw, detections, entities, links = ledgers()
        associations = pl.normalize_associations(raw, parents)
        counts = pl.association_counts(associations, parents)
        self.assertEqual(counts[pl.GW_DETECTIONS].tolist(), [2, 1, 0, 0])
        self.assertEqual(counts[pl.SURVEY_COUNT_COLUMNS[pl.UKIDSS]].tolist(), [1, 0, 1, 0])
        receipt = pl.verify_association_links(associations, detections, entities, links)
        self.assertEqual(receipt["association_rows_reconciled"], 5)
        self.assertEqual(receipt["distinct_native_detection_keys_reconciled"], 4)
        self.assertEqual(receipt["distinct_entity_clump_pairs_reconciled"], 3)

    def test_unknown_surveys_and_invalid_association_keys_fail(self):
        parents, raw, *_ = ledgers()
        for col, value, error in (
            ("survey", "Unknown", "unknown surveys"),
            ("clump_id", "absent", "unknown parent"),
            ("designation", None, "null or blank source_id"),
            ("sourceID", 125.5, "invalid UKIDSS sourceID"),
        ):
            with self.subTest(col=col, value=value):
                broken = raw.copy()
                row = 4 if col == "sourceID" else 0
                broken.loc[row, col] = value
                with self.assertRaisesRegex(ValueError, error):
                    pl.normalize_associations(broken, parents)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pl.normalize_associations(pd.concat([raw, raw.iloc[:1]], ignore_index=True), parents)

    def test_unknown_detection_survey_and_duplicate_native_keys_fail(self):
        parents, raw, detections, entities, links = ledgers()
        associations = pl.normalize_associations(raw, parents)
        broken = detections.copy()
        broken.loc[0, "survey"] = "Other"
        with self.assertRaisesRegex(ValueError, "unknown surveys"):
            pl.verify_association_links(associations, broken, entities, links)
        with self.assertRaisesRegex(ValueError, "duplicate survey/source keys"):
            pl.verify_association_links(associations, pd.concat([detections, detections.iloc[:1]]), entities, links)

    def test_missing_detection_association_or_entity_link_fails(self):
        parents, raw, detections, entities, links = ledgers()
        associations = pl.normalize_associations(raw, parents)
        with self.assertRaisesRegex(ValueError, "no detection entry"):
            pl.verify_association_links(associations, detections.iloc[1:], entities, links)
        with self.assertRaisesRegex(ValueError, "without source associations"):
            pl.verify_association_links(associations.iloc[:-1], detections, entities, links)
        with self.assertRaisesRegex(ValueError, "vs recorded entity/clump links"):
            pl.verify_association_links(associations, detections, entities, links.iloc[:-1])

    def test_native_id_disagreement_fails_even_with_matching_entity_links(self):
        parents, raw, detections, entities, links = ledgers()
        associations = pl.normalize_associations(raw, parents)
        entities.loc[0, "native_ids_json"] = json.dumps({pl.GLIMPSE: "g1", pl.WISE: "different"})
        with self.assertRaisesRegex(ValueError, "Entity native IDs vs"):
            pl.verify_association_links(associations, detections, entities, links)


if __name__ == "__main__":
    unittest.main()
