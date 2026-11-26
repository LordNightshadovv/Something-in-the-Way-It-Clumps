import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_splits import (  # noqa: E402
    UnionFind,
    assign_section,
    build_components,
    crossing_component_ids,
    distance_to_train_boundary_arcmin,
    descriptive_counts,
    included_for_buffer,
    has_full_image_coverage,
    support_within_section,
)
from verify_exports import _same_values  # noqa: E402


class SplitBoundaryTests(unittest.TestCase):
    def test_exact_center_boundaries(self):
        expected = {
            9.999: "outside", 10: "validation", 16.999999: "validation",
            17: "train", 46.999999: "train", 47: "test", 60: "test", 60.001: "outside",
        }
        for lon, section in expected.items():
            with self.subTest(lon=lon):
                self.assertEqual(assign_section(lon), section)


class IdentityTests(unittest.TestCase):
    def test_transitive_entity_component_crosses_sections(self):
        # 1--2 share E1, 2--3 share E2; a transitive connected component matters.
        links = pd.DataFrame({"entity_id": ["E1", "E1", "E2", "E2"],
                              "clump_id": ["1", "2", "2", "3"]})
        empty_assoc = pd.DataFrame(columns=["designation", "clump_id", "survey", "sourceID"])
        ids, sizes, summary = build_components(["1", "2", "3", "4"], [links], empty_assoc)
        self.assertEqual(ids["1"], ids["2"])
        self.assertEqual(ids["2"], ids["3"])
        self.assertNotEqual(ids["3"], ids["4"])
        self.assertEqual([sizes[x] for x in ("1", "2", "3")], [3, 3, 3])
        self.assertEqual(summary["multi_clump_components"], 1)
        section_by_id = {"1": "validation", "2": "train", "3": "train", "4": "test"}
        crossing = crossing_component_ids(pd.Series(ids), pd.Series(section_by_id))
        self.assertIn(ids["1"], crossing)
        self.assertNotIn(ids["4"], crossing)

    def test_shared_observed_source_joins_clumps_within_survey(self):
        empty = pd.DataFrame(columns=["entity_id", "clump_id"])
        assoc = pd.DataFrame({"designation": ["same", "same", "same"],
                              "clump_id": ["1", "2", "3"],
                              "survey": ["GLIMPSE I", "GLIMPSE I", "AllWISE"],
                              "sourceID": [None, None, None]})
        ids, sizes, _ = build_components(["1", "2", "3"], [empty], assoc)
        self.assertEqual(ids["1"], ids["2"])
        # Identical text across distinct survey namespaces is not equated.
        self.assertNotEqual(ids["2"], ids["3"])
        self.assertEqual(sizes["1"], 2)


class BufferTests(unittest.TestCase):
    def test_buffer_is_monotonic_and_only_removes_training(self):
        d = 2.5
        included = [included_for_buffer("train", True, d, b) for b in (0, 1, 5)]
        self.assertEqual(included, [True, True, False])
        for b in (0, 1, 5):
            self.assertTrue(included_for_buffer("validation", True, 0, b))
            self.assertTrue(included_for_buffer("test", True, 0, b))
            self.assertFalse(included_for_buffer("train", False, 0, b))
        self.assertTrue(included_for_buffer("train", True, 0, 0))

    def test_boundary_buffer_is_independent_of_heldout_footprints(self):
        # Train support is 0.5 arcmin from l=17. No validation/test footprint
        # is supplied to the rule; boundary strips still apply.
        row = pd.Series({"support_glon_min_deg": 17 + .5 / 60,
                         "support_glon_max_deg": 17 + 1.5 / 60,
                         "support_glat_min_deg": 0, "support_glat_max_deg": 0,
                         "spatial_section": "train"})
        self.assertTrue(support_within_section(row))
        dist = distance_to_train_boundary_arcmin(row)
        self.assertAlmostEqual(dist, .5, places=5)
        self.assertTrue(included_for_buffer("train", True, dist, 0))
        self.assertFalse(included_for_buffer("train", True, dist, 1))
        self.assertFalse(included_for_buffer("train", True, dist, 5))

    def test_boundary_distance_uses_great_circle_cross_track_formula(self):
        import math
        row = pd.Series({"support_glon_min_deg": 17 + 1.0 / 60,
                         "support_glon_max_deg": 17 + 2.0 / 60,
                         "support_glat_min_deg": 60, "support_glat_max_deg": 60,
                         "spatial_section": "train"})
        expected = math.degrees(math.asin(math.cos(math.radians(60)) * math.sin(math.radians(1 / 60)))) * 60
        self.assertAlmostEqual(distance_to_train_boundary_arcmin(row), expected, places=8)

    def test_full_support_must_stay_in_center_section(self):
        row = pd.Series({"support_glon_min_deg": 16.9, "support_glon_max_deg": 17.1,
                         "support_glat_min_deg": -1, "support_glat_max_deg": 1,
                         "spatial_section": "validation"})
        self.assertFalse(support_within_section(row))
        row = pd.Series({"support_glon_min_deg": 17.0, "support_glon_max_deg": 46.999,
                         "support_glat_min_deg": -1, "support_glat_max_deg": 1,
                         "spatial_section": "train"})
        self.assertTrue(support_within_section(row))
        row = pd.Series({"support_glon_min_deg": 47.0, "support_glon_max_deg": 60.0,
                         "support_glat_min_deg": -1, "support_glat_max_deg": 1,
                         "spatial_section": "test"})
        self.assertTrue(support_within_section(row))


class LabelNullTests(unittest.TestCase):
    def test_namespaced_join_preserves_every_nullable_label_variant(self):
        master = pd.DataFrame({"clump_id": ["1", "2"]})
        labels = pd.DataFrame({"clump_id": ["1", "2"], "has_detected_yso": [1, pd.NA],
                               "has_detected_yso_s0_strict_ukidss": [pd.NA, 0]})
        renamed = labels.rename(columns={c: f"cell_A__{c}" for c in labels.columns if c != "clump_id"})
        joined = master.merge(renamed, on="clump_id", validate="one_to_one")
        self.assertEqual(joined.loc[0, "cell_A__has_detected_yso"], 1)
        self.assertTrue(pd.isna(joined.loc[1, "cell_A__has_detected_yso"]))
        self.assertTrue(pd.isna(joined.loc[0, "cell_A__has_detected_yso_s0_strict_ukidss"]))
        self.assertEqual(joined.loc[1, "cell_A__has_detected_yso_s0_strict_ukidss"], 0)

    def test_descriptive_counts_keep_null_separate_from_zero(self):
        self.assertEqual(descriptive_counts(pd.Series([0.0, 1.0, float("nan"), 0.0])),
                         {"0": 2, "1": 1, "<null>": 1})

    def test_full_coverage_requires_every_band_and_cutout_file(self):
        row = pd.Series({"all5valid": True, "cutout_file_exists": True,
                         **{f"valid_{w}um": True for w in (70, 160, 250, 350, 500)}})
        self.assertTrue(has_full_image_coverage(row))
        row["valid_500um"] = False
        self.assertFalse(has_full_image_coverage(row))
        row["valid_500um"] = True
        row["cutout_file_exists"] = False
        self.assertFalse(has_full_image_coverage(row))

    def test_readback_comparison_preserves_null_distinction(self):
        self.assertTrue(_same_values(pd.Series([0.0, float("nan"), 1.0]), pd.Series([0, pd.NA, 1])))
        self.assertFalse(_same_values(pd.Series([0.0, float("nan")]), pd.Series([0, 0])))


if __name__ == "__main__":
    unittest.main()
