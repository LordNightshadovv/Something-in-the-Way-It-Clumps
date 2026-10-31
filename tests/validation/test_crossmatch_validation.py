"""Independent synthetic checks for the provisional survey matcher.

These tests intentionally exercise public pipeline functions and a small end-to-end
three-catalog run. They do not modify the production pipeline.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

import crossmatch_surveys as pipeline


SPEC = {"id": "source_id", "ra": "ra", "dec": "dec", "clump": "clump_id"}


class CandidateSearchTests(unittest.TestCase):
    def test_unique_match_and_ra_wrap(self):
        left = pd.DataFrame({"source_id": ["L"], "ra": [359.99999], "dec": [0.0]})
        right = pd.DataFrame({"source_id": ["R"], "ra": [0.00001], "dec": [0.0]})
        found = pipeline.search_candidates(left, right, SPEC, SPEC, 1.0)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found.iloc[0].separation_arcsec, 0.072, places=4)
        self.assertTrue(bool(found.iloc[0].mutual_nearest))
        self.assertEqual(int(found.iloc[0].left_candidate_count), 1)
        self.assertEqual(int(found.iloc[0].right_candidate_count), 1)

    def test_competing_neighbors_have_correct_directional_counts(self):
        left = pd.DataFrame({"source_id": ["L"], "ra": [10.0], "dec": [0.0]})
        right = pd.DataFrame({
            "source_id": ["R1", "R2"],
            "ra": [10.0 + 0.2 / 3600, 10.0 + 0.4 / 3600],
            "dec": [0.0, 0.0],
        })
        found = pipeline.search_candidates(left, right, SPEC, SPEC, 5.0)
        self.assertEqual(len(found), 2)
        self.assertEqual(found.left_candidate_count.tolist(), [2, 2])
        self.assertEqual(found.right_candidate_count.tolist(), [1, 1])
        self.assertEqual(found.left_rank.tolist(), [1, 2])
        self.assertEqual(found.right_rank.tolist(), [1, 1])
        self.assertEqual(found.mutual_nearest.tolist(), [True, False])

    def test_one_wise_detection_competing_with_two_resolved_sources_is_blend_candidate(self):
        high_resolution = pd.DataFrame({
            "source_id": ["H1", "H2"],
            "ra": [20.0 - 0.2 / 3600, 20.0 + 0.2 / 3600],
            "dec": [0.0, 0.0],
        })
        wise = pd.DataFrame({"source_id": ["W"], "ra": [20.0], "dec": [0.0]})
        found = pipeline.search_candidates(high_resolution, wise, SPEC, SPEC, 1.0)
        self.assertEqual(len(found), 2)
        self.assertTrue(found.right_candidate_count.eq(2).all())

    def test_boundary_candidate_keeps_pairwise_survey_id_order(self):
        left_primary = pd.DataFrame({"source_id": ["L0"], "ra": [30.0], "dec": [0.0]})
        left_boundary = pd.DataFrame({"source_id": ["L-outside"], "ra": [30.0 + 0.2 / 3600], "dec": [0.0]})
        right_primary = pd.DataFrame({"source_id": ["R"], "ra": [30.0 + 0.3 / 3600], "dec": [0.0]})
        empty_right = right_primary.iloc[0:0].copy()
        found = pipeline.boundary_pair_candidates(
            left_primary, right_primary, left_boundary, empty_right, SPEC, SPEC, 1.0
        )
        self.assertEqual(len(found), 1)
        self.assertEqual(found.iloc[0].left_source_id, "L-outside")
        self.assertEqual(found.iloc[0].right_source_id, "R")

    def test_shared_clump_membership_survives_source_consolidation(self):
        rows = pd.DataFrame({
            "source_id": ["same", "same", "other"],
            "clump_id": ["c1", "c2", "c1"],
            "ra": [5.0, 5.0, 6.0],
            "dec": [1.0, 1.0, 2.0],
            "measurement": [10, 10, 20],
        })
        unique, associations = pipeline.consolidate(rows, "test", SPEC)
        self.assertEqual(len(unique), 2)
        self.assertEqual(len(associations), 3)
        self.assertEqual(set(associations.loc[associations.source_id == "same", "clump_id"]), {"c1", "c2"})

    def test_allwise_cosigma_is_converted_to_covariance(self):
        """AllWISE sigradec is a signed co-sigma in arcsec, not covariance."""
        left = pd.DataFrame({"source_id": ["L"], "ra": [0.0], "dec": [0.0],
                             "sigra": [1.0], "sigdec": [2.0], "sigradec": [0.5]})
        right = pd.DataFrame({"source_id": ["R"], "ra": [1.0 / 3600], "dec": [0.0],
                              "sigra": [1.0], "sigdec": [2.0], "sigradec": [0.5]})
        candidate = pd.DataFrame({"left_row": [0], "right_row": [0], "separation_arcsec": [1.0]})
        wise_spec = {
            **SPEC,
            "uncertainty": {
                "east_sigma": "sigra", "north_sigma": "sigdec",
                "correlation": "sigradec", "covariance_rule": "sigradec_signed_square",
            },
        }
        scored = pipeline.uncertainty_metrics(candidate, left, right, wise_spec, wise_spec)
        # Each catalog covariance is 0.5*|0.5|=0.25 arcsec^2; combined
        # variances are 2 and 8, covariance is 0.5. For (1,0), chi2=8/15.75.
        self.assertAlmostEqual(float(scored.iloc[0].offset_chi2_2d), 8.0 / 15.75, places=5)


class ThreeSurveyConsistencyTests(unittest.TestCase):
    def test_chunked_multiwavelength_writer_preserves_ids_and_survey_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"surveys": {
                "GLIMPSE I": {"slug": "glimpse", "id": "source_id"},
                "UKIDSS GPS DR8": {"slug": "ukidss", "id": "source_id"},
            }}
            lookup = {
                "GLIMPSE I": pd.DataFrame({"source_id": ["G-001"], "flux": [1.25]}).assign(_sid_key=["G-001"]).set_index("_sid_key", drop=False),
                "UKIDSS GPS DR8": pd.DataFrame({"source_id": [123456789], "band": ["K"]}).assign(_sid_key=["123456789"]).set_index("_sid_key", drop=False),
            }
            rows = [{
                "provisional_group_id": "MW00000001", "survey_count": 2, "member_count": 2,
                "members_json": '[{"survey":"GLIMPSE I","source_id":"G-001"},{"survey":"UKIDSS GPS DR8","source_id":"123456789"}]',
                "group_status": "provisional_unambiguous",
            }]
            path = root / "multi.parquet"
            pipeline.write_multiwavelength_sources(rows, lookup, config, path, chunk_size=1)
            result = pd.read_parquet(path)
            self.assertEqual(len(result), 1)
            self.assertEqual(result.loc[0, "glimpse__source_id"], "G-001")
            self.assertEqual(int(result.loc[0, "ukidss__source_id"]), 123456789)
            self.assertAlmostEqual(float(result.loc[0, "glimpse__flux"]), 1.25)
            self.assertEqual(result.loc[0, "ukidss__band"], "K")

    def test_pairwise_chain_without_endpoint_match_is_not_a_single_source(self):
        """A-B and B-C pass 1.2 arcsec; A-C is 2.0 arcsec and must remain unresolved."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            survey_specs = {
                "GLIMPSE I": ("glimpse", "G", 0.0),
                "UKIDSS GPS DR8": ("ukidss", "U", 1.0 / 3600),
                "AllWISE": ("allwise", "W", 2.0 / 3600),
            }
            surveys = {}
            for name, (slug, source_id, ra) in survey_specs.items():
                path = root / f"{slug}.csv"
                pd.DataFrame({
                    "source_id": [source_id], "clump_id": ["c1"],
                    "ra": [ra], "dec": [0.0], "measurement": [slug],
                }).to_csv(path, index=False)
                surveys[name] = {
                    "slug": slug, "id": "source_id", "clump": "clump_id",
                    "ra": "ra", "dec": "dec", "filtered_path": str(path),
                    "expected_unique": 1,
                }
            parent_path = root / "parents.csv"
            pd.DataFrame({"clump_id": ["c1"], "pmw_ra": [0.0], "pmw_dec": [0.0],
                          "FWHMA": [10.0], "FWHMB": [5.0], "PA": [0.0]}).to_csv(parent_path, index=False)
            pairs = [["GLIMPSE I", "UKIDSS GPS DR8"],
                     ["GLIMPSE I", "AllWISE"],
                     ["UKIDSS GPS DR8", "AllWISE"]]
            policies = {
                f"{a}__{b}": {"radius_arcsec": 1.2, "rule": "synthetic"}
                for a, b in pairs
            }
            config = {
                "output_dir": str(root / "out"), "parent_geometry_path": str(parent_path),
                "parent_ra": "pmw_ra", "parent_dec": "pmw_dec",
                "retrieval_radius_arcsec": 65.0, "thresholds_arcsec": [1.2, 5.0],
                "control_shift_arcsec": 45.0,
                "surveys": surveys, "pairs": pairs, "proposed_pair_policy": policies,
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config))

            old_root = pipeline.ROOT
            pipeline.ROOT = root
            try:
                import sys
                old_argv = sys.argv
                sys.argv = ["crossmatch_surveys.py", "--config", str(config_path), "--skip-pa"]
                try:
                    pipeline.main()
                finally:
                    sys.argv = old_argv
            finally:
                pipeline.ROOT = old_root

            merged = pd.read_parquet(root / "out" / "provisional_multiwavelength_sources.parquet")
            accepted = pd.read_parquet(root / "out" / "provisionally_accepted_associations.parquet")
            self.assertEqual(len(accepted), 2)
            # A transitive A-B-C chain cannot be emitted as one multiwavelength
            # source without A-C support; it belongs in an unresolved candidate table.
            self.assertTrue(merged.empty)


if __name__ == "__main__":
    unittest.main()
