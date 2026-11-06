import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evo_stats import (
    compare_upstream,
    compute_clump_stats,
    normalize_keys_after_null_check,
    summarize_variant,
    validate_inputs,
    variant_columns,
    write_csv,
)


def entity(entity_id, label="Class I", eligible=True):
    return {
        "entity_id": entity_id,
        "terminal_status": "accepted_pair",
        "label": label,
        "count_eligible": eligible,
        "g_precedence": label,
        "ext_RCW49": label,
        "ext_l42": label,
        "global_agb": label,
        "held_glimpse_eligible": eligible,
    }


def small_entities_and_links():
    entities = pd.DataFrame([
        entity("i", "Class I"),
        entity("ii", "Class II"),
        entity("field", "eligible_non_excess"),
        entity("conflict", "discordant_selection"),
    ])
    links = pd.DataFrame([
        {"entity_id": "i", "clump_id": "a"},
        {"entity_id": "i", "clump_id": "b"},
        {"entity_id": "ii", "clump_id": "a"},
        {"entity_id": "field", "clump_id": "a"},
        {"entity_id": "conflict", "clump_id": "a"},
    ])
    return entities, links


class EvoStatsTests(unittest.TestCase):
    def test_marccuia_threshold_tie_is_class_zero_and_zero_yso_is_null(self):
        entities = pd.DataFrame([
            {"entity_id": "i", "label": "Class I", "count_eligible": True, "g_precedence": "Class I", "held_glimpse_eligible": True, "global_agb": "Class I", "ext_RCW49": "Class I", "ext_l42": "Class I"},
            {"entity_id": "ii", "label": "Class II", "count_eligible": True, "g_precedence": "Class II", "held_glimpse_eligible": True, "global_agb": "Class II", "ext_RCW49": "Class II", "ext_l42": "Class II"},
            {"entity_id": "field", "label": "eligible_non_excess", "count_eligible": True, "g_precedence": "eligible_non_excess", "held_glimpse_eligible": True, "global_agb": "eligible_non_excess", "ext_RCW49": "eligible_non_excess", "ext_l42": "eligible_non_excess"},
        ])
        links = pd.DataFrame([
            {"entity_id": "i", "clump_id": "tie"},
            {"entity_id": "ii", "clump_id": "tie"},
            {"entity_id": "field", "clump_id": "field_only"},
        ])
        stats = compute_clump_stats(entities, links, pd.Index(["tie", "field_only", "empty"], name="clump_id"), "primary").set_index("clump_id")
        self.assertEqual(stats.loc["tie", "N_I"], 1)
        self.assertEqual(stats.loc["tie", "N_II"], 1)
        self.assertEqual(stats.loc["tie", "mean_class"], 1.5)
        self.assertEqual(stats.loc["tie", "binary_class"], 0)
        self.assertTrue(stats.loc["tie", "threshold_tie"])
        self.assertEqual(stats.loc["tie", "N_all_entities"], 2)
        self.assertEqual(stats.loc["field_only", "N_YSO"], 0)
        self.assertEqual(stats.loc["field_only", "N_classified"], 1)
        self.assertTrue(pd.isna(stats.loc["field_only", "mean_class"]))
        self.assertTrue(pd.isna(stats.loc["field_only", "binary_class"]))
        self.assertEqual(stats.loc["field_only", "delta_yso_classified"], 0.0)
        self.assertEqual(stats.loc["field_only", "delta_yso_all_entities"], 0.0)
        self.assertTrue(pd.isna(stats.loc["field_only", "fraction_I_among_YSOs"]))
        self.assertTrue(pd.isna(stats.loc["empty", "delta_yso_all_entities"]))

    def test_entity_link_membership_counts_once_per_clump_and_across_clumps(self):
        entities = pd.DataFrame([
            {"entity_id": "shared", "label": "Class I*", "count_eligible": True, "g_precedence": "Class I*", "held_glimpse_eligible": True, "global_agb": "Class I*", "ext_RCW49": "Class I*", "ext_l42": "Class I*"},
            {"entity_id": "ii", "label": "Class II TD", "count_eligible": True, "g_precedence": "Class II TD", "held_glimpse_eligible": True, "global_agb": "Class II TD", "ext_RCW49": "Class II TD", "ext_l42": "Class II TD"},
        ])
        links = pd.DataFrame([
            {"entity_id": "shared", "clump_id": "a"},
            {"entity_id": "shared", "clump_id": "b"},
            {"entity_id": "ii", "clump_id": "a"},
        ])
        stats = compute_clump_stats(entities, links, pd.Index(["a", "b"], name="clump_id"), "primary").set_index("clump_id")
        self.assertEqual(stats.loc["a", "N_YSO"], 2)
        self.assertEqual(stats.loc["a", "N_all_entities"], 2)
        self.assertEqual(stats.loc["a", "mean_class"], 1.5)
        self.assertEqual(stats.loc["b", "N_YSO"], 1)
        self.assertEqual(stats.loc["b", "mean_class"], 1.0)

    def test_held_native_changes_eligibility_only(self):
        entities = pd.DataFrame([
            {"entity_id": "held", "label": "Class II", "count_eligible": False, "g_precedence": "Class II", "held_glimpse_eligible": False, "global_agb": "Class II", "ext_RCW49": "Class II", "ext_l42": "Class II"},
        ])
        links = pd.DataFrame([{"entity_id": "held", "clump_id": "c"}])
        parents = pd.Index(["c"], name="clump_id")
        primary = compute_clump_stats(entities, links, parents, "primary").iloc[0]
        held = compute_clump_stats(entities, links, parents, "held_native").iloc[0]
        self.assertTrue(pd.isna(primary.mean_class))
        self.assertEqual(held.mean_class, 2.0)
        self.assertEqual(held.binary_class, 1)
        self.assertEqual(held.N_counting_rule_excluded, 0)

    def test_variant_mapping_is_explicit(self):
        self.assertEqual(variant_columns("held_native"), ("label", "__all_true__"))
        self.assertEqual(variant_columns("held_glimpse"), ("label", "held_glimpse_eligible"))
        with self.assertRaises(KeyError):
            variant_columns("detection_labels")

    def test_validation_rejects_duplicate_orphan_unknown_and_non_boolean_inputs(self):
        parents = pd.Index(["a", "b"], name="clump_id")
        entities, links = small_entities_and_links()
        validate_inputs(entities.copy(), links.copy(), parents)

        duplicate_entity = pd.concat([entities, entities.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate keys"):
            validate_inputs(duplicate_entity, links.copy(), parents)

        duplicate_link = pd.concat([links, links.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate pairs"):
            validate_inputs(entities.copy(), duplicate_link, parents)

        orphan_entity_link = links.copy()
        orphan_entity_link.loc[0, "entity_id"] = "missing"
        with self.assertRaisesRegex(ValueError, "absent from the entity table"):
            validate_inputs(entities.copy(), orphan_entity_link, parents)

        orphan_parent_link = links.copy()
        orphan_parent_link.loc[0, "clump_id"] = "outside"
        with self.assertRaisesRegex(ValueError, "absent from the accepted-parent table"):
            validate_inputs(entities.copy(), orphan_parent_link, parents)

        unknown_label = entities.copy()
        unknown_label.loc[0, "label"] = "mystery"
        with self.assertRaisesRegex(ValueError, "Unknown or null labels"):
            validate_inputs(unknown_label, links.copy(), parents)

        invalid_flag = entities.copy()
        invalid_flag["count_eligible"] = invalid_flag["count_eligible"].astype(object)
        invalid_flag.loc[0, "count_eligible"] = "False"
        with self.assertRaisesRegex(ValueError, "boolean values only"):
            validate_inputs(invalid_flag, links.copy(), parents)

    def test_null_keys_are_rejected_before_string_normalization(self):
        entities, links = small_entities_and_links()
        entities.loc[0, "entity_id"] = pd.NA
        with self.assertRaisesRegex(ValueError, "null key values"):
            normalize_keys_after_null_check(entities, links)

        entities, links = small_entities_and_links()
        links.loc[0, "clump_id"] = pd.NA
        with self.assertRaisesRegex(ValueError, "null key values"):
            normalize_keys_after_null_check(entities, links)

    def test_summary_and_serialized_aggregate_crosscheck(self):
        entities, links = small_entities_and_links()
        parents = pd.Index(["a", "b", "empty"], name="clump_id")
        stats = compute_clump_stats(entities, links, parents, "primary")
        summary, _ = summarize_variant(entities, links, stats, "primary", "A")
        self.assertEqual(summary["unique_counted_YSO_entities_among_linked"], 2)
        self.assertEqual(summary["sum_N_YSO_entity_clump_links"], 3)
        self.assertEqual(summary["unique_YSO_entities_linked_to_multiple_clumps"], 1)
        self.assertEqual(summary["unique_conflict_or_discordant_entities_among_linked"], 1)

        legacy = stats[["clump_id", "N_I", "N_II", "N_classified", "N_excluded_or_unclassified", "N_YSO", "mean_class", "binary_class", "delta_yso_classified"]].rename(columns={"delta_yso_classified": "delta_YSO"})
        with tempfile.TemporaryDirectory() as directory:
            new_path = Path(directory) / "new_stats.csv"
            reference_path = Path(directory) / "reference.csv"
            write_csv(stats, new_path)
            round_trip = pd.read_csv(new_path, dtype={"clump_id": "string"})
            write_csv(legacy, reference_path)
            result = compare_upstream(round_trip, reference_path)
        self.assertEqual(result["status"], "match")
        self.assertEqual(result["metrics_checked"], ["N_I", "N_II", "N_classified", "N_excluded_or_unclassified", "N_YSO", "mean_class", "binary_class", "delta_YSO"])


if __name__ == "__main__":
    unittest.main()
