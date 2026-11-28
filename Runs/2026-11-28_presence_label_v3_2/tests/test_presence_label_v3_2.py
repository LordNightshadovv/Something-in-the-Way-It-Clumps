"""Regression tests for the DRAFT v3.2 presence labels (policy v3.2).

Synthetic tests cover every branch of the amended rule. `RealInputTests` recompute all four cells from the
frozen v2 / Evo-Stats / v3 / v3.1 inputs (read only) and require the policy's verification list to pass,
including the preserved UKIDSS-only null rule for the 13 parents. They do not read any model or split file.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/presence_label_v3_2.py"
SPEC = importlib.util.spec_from_file_location("presence_label_v3_2", SCRIPT)
pl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pl)

IDS = [
    "cc_only", "cc_plus_discordant", "cc_plus_held", "cc_noneligible", "discordant_only", "ukidss_only",
    "plain_zero", "positive", "held_plus_discordant", "cc_and_positive",
]


def clump_index(ids):
    return pd.Index(ids, name="clump_id")


def fixture():
    """Primary, held, link-derived and detection counts, one clump per rule branch."""
    ids = clump_index(IDS)
    n = len(IDS)

    def col(**values):
        series = [0] * n
        for name, value in values.items():
            series[IDS.index(name)] = value
        return series

    counts = pd.DataFrame({
        "N_I_entities": col(positive=1, cc_and_positive=1),
        "N_II_entities": [0] * n,
        "N_YSO_primary_entities": col(positive=1, cc_and_positive=1),
        # held-native YSO entities, not counting class-conflict entities
        "N_YSO_held_native_entities": col(positive=1, cc_plus_held=1, held_plus_discordant=1, cc_and_positive=1),
        "N_conflict_entities": col(cc_only=1, cc_plus_discordant=2, cc_plus_held=1, cc_noneligible=1,
                                   discordant_only=1, held_plus_discordant=1, cc_and_positive=1),
        "N_ukidss_only_entities": col(ukidss_only=3, plain_zero=1),
        pl.GW_ENTITIES: col(cc_only=1, cc_plus_discordant=2, cc_plus_held=2, cc_noneligible=1, discordant_only=1,
                            plain_zero=2, positive=1, held_plus_discordant=2, cc_and_positive=2),
        pl.CC_ALL: col(cc_only=1, cc_plus_discordant=1, cc_plus_held=1, cc_noneligible=1, cc_and_positive=1),
        pl.CC_ELIGIBLE: col(cc_only=1, cc_plus_discordant=1, cc_plus_held=1, cc_and_positive=1),
        pl.CONFLICT_OTHER: col(cc_plus_discordant=1, discordant_only=1, held_plus_discordant=1),
    }, index=ids)
    primary = pd.DataFrame({
        "N_I": counts["N_I_entities"], "N_II": counts["N_II_entities"], "N_YSO": counts["N_YSO_primary_entities"],
        "mean_class": [1.0 if i in ("positive", "cc_and_positive") else None for i in IDS],
        "binary_class": pd.array([0 if i in ("positive", "cc_and_positive") else None for i in IDS], dtype="Int64"),
    }, index=ids)
    held = counts[["N_YSO_held_native_entities"]].rename(columns={"N_YSO_held_native_entities": "N_YSO"})
    gw = counts[pl.GW_ENTITIES]
    direct = pd.DataFrame({
        pl.SURVEY_COUNT_COLUMNS[pl.GLIMPSE]: gw,
        pl.SURVEY_COUNT_COLUMNS[pl.WISE]: [0] * n,
        pl.SURVEY_COUNT_COLUMNS[pl.UKIDSS]: counts["N_ukidss_only_entities"],
        pl.GW_DETECTIONS: gw,
    }, index=ids)
    # The frozen-v3 baseline is, by definition, the unchanged v3 rule applied to the four conflict labels.
    legacy = pl.v3.presence_labels(primary["N_YSO"], held["N_YSO"], counts["N_conflict_entities"])
    legacy_s3 = pl.v3.presence_labels(primary["N_YSO"], held["N_YSO"], counts["N_conflict_entities"], conflict_excludes=False)
    frozen = primary.join(held.rename(columns={"N_YSO": "N_YSO_held_native"})).assign(
        has_detected_yso=legacy["label"], presence_null_reason=legacy["reason"],
        N_possible_yso_unresolved=legacy["N_possible_yso_unresolved"],
        N_conflict_entities=counts["N_conflict_entities"], N_ukidss_only_entities=counts["N_ukidss_only_entities"],
        N_bright_orphan_ukidss_ks12=[0] * n,
        has_detected_yso_s0_strict_ukidss=pd.array([None] * n, dtype="Int64"),
        has_detected_yso_s1_ks12=pd.array([None] * n, dtype="Int64"),
        has_detected_yso_s3_no_conflict_exclusion=legacy_s3["label"],
    )
    return primary, held, counts, direct, primary.copy(), frozen


def build():
    args = fixture()
    table, integrity = pl.build_table("A", *args)
    return table.set_index("clump_id"), integrity, args


class RuleTests(unittest.TestCase):
    def test_class_conflict_entity_is_presence_positive_and_s3_is_never_zero(self):
        result, _, _ = build()
        for clump in ("cc_only", "cc_plus_discordant", "cc_plus_held", "cc_and_positive"):
            with self.subTest(clump=clump):
                self.assertEqual(result.at[clump, "has_detected_yso"], 1)
                self.assertTrue(pd.isna(result.at[clump, "presence_null_reason"]))
                self.assertEqual(result.at[clump, pl.S3], 1)
        self.assertEqual(result.at["cc_only", pl.YSO_PRESENCE], 1)
        eligible = result.index[result[pl.CC_ELIGIBLE] > 0]
        self.assertFalse(result.loc[eligible, pl.S3].eq(0).any())

    def test_conflict_class_without_eligibility_is_unresolved_not_positive(self):
        result, _, _ = build()
        self.assertTrue(pd.isna(result.at["cc_noneligible", "has_detected_yso"]))
        self.assertEqual(result.at["cc_noneligible", "presence_null_reason"], pl.v3.REASON_POSSIBLE)
        self.assertEqual(result.at["cc_noneligible", "N_possible_yso_unresolved"], 1)
        self.assertTrue(pd.isna(result.at["cc_noneligible", pl.S3]))

    def test_other_conflict_labels_still_withhold_and_s3_still_flips_them(self):
        result, _, _ = build()
        self.assertTrue(pd.isna(result.at["discordant_only", "has_detected_yso"]))
        self.assertEqual(result.at["discordant_only", "presence_null_reason"], pl.v3.REASON_CONFLICT)
        self.assertEqual(result.at["discordant_only", pl.S3], 0)
        self.assertTrue(pd.isna(result.at["held_plus_discordant", "has_detected_yso"]))
        self.assertEqual(
            result.at["held_plus_discordant", "presence_null_reason"],
            f"{pl.v3.REASON_POSSIBLE};{pl.v3.REASON_CONFLICT}",
        )
        self.assertTrue(pd.isna(result.at["held_plus_discordant", pl.S3]))

    def test_ukidss_only_clump_stays_null_guardrail(self):
        """Policy v3.1 rule preserved: no GLIMPSE/AllWISE detection -> presence null, never 0 or 1."""
        result, _, _ = build()
        self.assertTrue(pd.isna(result.at["ukidss_only", "has_detected_yso"]))
        self.assertEqual(result.at["ukidss_only", "presence_null_reason"], pl.REASON_NO_GW)
        self.assertTrue(pd.isna(result.at["ukidss_only", pl.S3]))
        self.assertEqual(result.at["ukidss_only", pl.GW_DETECTIONS], 0)
        self.assertEqual(result.at["plain_zero", "has_detected_yso"], 0)

    def test_class_conflict_without_glimpse_or_wise_detection_is_an_input_error(self):
        primary, held, counts, direct, original, frozen = fixture()
        direct.loc["cc_only", pl.GW_DETECTIONS] = 0
        with self.assertRaisesRegex(ValueError, "Accepted primary YSO"):
            pl.build_table("A", primary, held, counts, direct, original, frozen)

    def test_mean_class_binary_class_and_counts_are_untouched(self):
        result, integrity, args = build()
        pd.testing.assert_frame_equal(result[list(pl.CARRIED_TARGETS)], args[0])
        self.assertTrue(pd.isna(result.at["cc_only", "mean_class"]))
        self.assertTrue(pd.isna(result.at["cc_only", "binary_class"]))
        self.assertEqual(result.at["cc_only", "N_YSO"], 0)
        self.assertEqual(integrity["carried_columns_vs_v2_primary"]["status"], "match")

    def test_labels_differ_from_the_v3_1_rule_only_for_clumps_with_a_class_conflict_entity(self):
        result, _, args = build()
        primary, held, counts, direct, _, _ = args
        old = pl.apply_minimum_evidence(
            pl.v3.presence_labels(primary["N_YSO"], held["N_YSO"], counts["N_conflict_entities"]), direct[pl.GW_DETECTIONS],
        )["label"]
        old_s3 = pl.apply_minimum_evidence(
            pl.v3.presence_labels(primary["N_YSO"], held["N_YSO"], counts["N_conflict_entities"], conflict_excludes=False),
            direct[pl.GW_DETECTIONS],
        )["label"]
        changed = ~(old.eq(result["has_detected_yso"]).fillna(False) | (old.isna() & result["has_detected_yso"].isna()))
        changed_s3 = ~(old_s3.eq(result[pl.S3]).fillna(False) | (old_s3.isna() & result[pl.S3].isna()))
        has_cc = result[pl.CC_ALL] > 0
        self.assertFalse((changed & ~has_cc).any())
        self.assertFalse((changed_s3 & ~has_cc).any())
        self.assertEqual(sorted(result.index[changed]), ["cc_only", "cc_plus_discordant", "cc_plus_held"])
        self.assertEqual(old.loc[changed].isna().sum(), 3)  # every change is null -> 1
        self.assertTrue(result.loc[changed, "has_detected_yso"].eq(1).all())

    def test_class_conflict_count_columns_validate(self):
        counts = fixture()[2]
        cc = pl.conflict_class_counts(counts)
        self.assertEqual(cc.loc["cc_only", pl.CC_ALL], 1)
        bad = counts.copy()
        bad.loc["cc_noneligible", pl.CC_ELIGIBLE] = 2
        with self.assertRaisesRegex(ValueError, "exceed all class-conflict"):
            pl.conflict_class_counts(bad)
        bad = counts.copy()
        bad.loc["cc_only", pl.CONFLICT_OTHER] = -1
        with self.assertRaisesRegex(ValueError, "exceed all conflict entities"):
            pl.conflict_class_counts(bad)
        legacy = counts.drop(columns=[pl.CC_ALL, pl.CC_ELIGIBLE, pl.CONFLICT_OTHER])
        absent = pl.conflict_class_counts(legacy)
        self.assertTrue(absent[pl.CC_ALL].eq(0).all() and absent[pl.CC_ELIGIBLE].eq(0).all())
        self.assertTrue(absent[pl.CONFLICT_OTHER].equals(legacy["N_conflict_entities"].astype("int64")))

    def test_carried_mean_mismatch_still_fails(self):
        primary, held, counts, direct, original, frozen = fixture()
        primary.loc["positive", "mean_class"] += 1e-15
        with self.assertRaisesRegex(ValueError, r"vs v2 primary: carried/preserved column mismatch: .*mean_class"):
            pl.build_table("A", primary, held, counts, direct, original, frozen)


class TransitionTests(unittest.TestCase):
    def test_transition_table_lists_exactly_the_changed_clumps(self):
        table, _, args = build()
        table = table.reset_index()
        frozen = args[-1]
        v31 = frozen.reset_index().assign(clump_id=lambda d: d["clump_id"].astype(str))
        old = pl.apply_minimum_evidence(
            pl.v3.presence_labels(args[0]["N_YSO"], args[1]["N_YSO"], args[2]["N_conflict_entities"]), args[3][pl.GW_DETECTIONS],
        )
        old_s3 = pl.apply_minimum_evidence(
            pl.v3.presence_labels(args[0]["N_YSO"], args[1]["N_YSO"], args[2]["N_conflict_entities"], conflict_excludes=False),
            args[3][pl.GW_DETECTIONS],
        )
        v31["has_detected_yso"] = old["label"].to_numpy()
        v31["presence_null_reason"] = old["reason"].to_numpy()
        v31[pl.S3] = old_s3["label"].to_numpy()
        links = {"clumps": ["cc_only", "cc_plus_discordant", "cc_plus_held", "cc_noneligible", "cc_and_positive"]}
        transitions = pl.transition_table("A", table, v31, links)
        # cc_noneligible keeps a null label but its reason moves from `conflict` to `possible_yso_unresolved`
        # (and S3 from 0 to null): it is listed so that reason changes are never hidden.
        self.assertEqual(
            sorted(transitions["clump_id"]), ["cc_noneligible", "cc_only", "cc_plus_discordant", "cc_plus_held"],
        )
        by_clump = transitions.set_index("clump_id")
        self.assertEqual(
            by_clump["primary_transition"].to_dict(),
            {"cc_noneligible": "null->null", "cc_only": "null->1", "cc_plus_discordant": "null->1", "cc_plus_held": "null->1"},
        )
        self.assertEqual(
            by_clump["s3_transition"].to_dict(),
            {"cc_noneligible": "0->null", "cc_only": "0->1", "cc_plus_discordant": "0->1", "cc_plus_held": "null->1"},
        )
        self.assertTrue(transitions["in_independent_class_conflict_clump_set"].all())
        summary = pl.transition_summary(transitions, table, "A")
        self.assertEqual(int(summary.loc[summary["primary_transition"].eq("null->1"), "clumps"].sum()), 3)
        self.assertEqual(int(summary.loc[summary["primary_transition"].eq("1->1"), "clumps"].sum()), 1)  # cc_and_positive


class AssociationTests(unittest.TestCase):
    def test_recorded_source_counts_are_per_parent(self):
        parents = clump_index(["p1", "p2", "empty"])
        raw = pd.DataFrame([
            [pl.GLIMPSE, "g1", None, "p1"], [pl.WISE, "w1", None, "p1"], [pl.GLIMPSE, "g1", None, "p2"],
            [pl.UKIDSS, None, 124.0, "p1"],
        ], columns=["survey", "designation", "sourceID", "clump_id"])
        counts = pl.association_counts(pl.normalize_associations(raw, parents), parents)
        self.assertEqual(counts[pl.GW_DETECTIONS].tolist(), [2, 1, 0])


class ConfigTests(unittest.TestCase):
    def test_config_is_self_consistent_and_records_the_guardrail(self):
        config = json.loads(pl.CONFIG.read_text())
        self.assertEqual(config["expected_zero_to_null_clump_ids"], list(pl.UKIDSS_ONLY_GUARDRAIL_IDS))
        self.assertEqual(len(pl.UKIDSS_ONLY_GUARDRAIL_IDS), 13)
        v31_counts = {"A": (3129, 13353, 1114), "B": (3656, 13272, 668), "C": (3742, 13284, 570), "D": (3732, 13268, 596)}
        for cell, (one, zero, null) in v31_counts.items():
            expected = config["expected_counts"][cell]
            moved = config["expected_transitions"][cell]["primary_null_to_1"]
            self.assertEqual(expected["has_1"], one + moved)
            self.assertEqual(expected["has_0"], zero)
            self.assertEqual(expected["null"], null - moved)
            self.assertEqual(expected["has_1"] + expected["has_0"] + expected["null"], 17596)
            self.assertEqual(
                expected["null"],
                expected["null_no_glimpse_wise"] + expected["null_possible_yso_unresolved_only"]
                + expected["null_conflict_only"] + expected["null_both"],
            )
        self.assertEqual(config["audit_figures"]["cell_D_class_conflict_entities"], 72)
        self.assertEqual(config["derived_from"]["v3_1_script_sha256"], pl.v3.sha256(pl.V31_SCRIPT))


class RealInputTests(unittest.TestCase):
    """Recompute every cell from the frozen inputs and apply the policy's verification list (read only)."""

    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(pl.CONFIG.read_text())
        cls.parents = pl.v3.load_parent_ids(expected=cls.config["expected_parent_clumps"])
        raw = pd.read_parquet(pl.v3.ASSOCIATIONS, columns=["survey", "designation", "sourceID", "clump_id"])
        cls.associations = pl.normalize_associations(raw, cls.parents)
        cls.direct = pl.association_counts(cls.associations, cls.parents)

    def test_all_cells_match_expected_counts_v3_1_columns_and_the_ukidss_only_guardrail(self):
        for cell in pl.v3.CELLS:
            with self.subTest(cell=cell):
                table, changed, _ = pl.process_cell(cell, self.associations, self.parents, self.direct)
                pl.verify_expected(table, changed, self.direct, self.config, cell)
                links_cc = pl.independent_conflict_class_inventory(cell, self.parents)
                with tempfile.TemporaryDirectory() as tmp:
                    staged = Path(tmp) / "table.csv"
                    pl.v3.write_csv(table, staged)
                    receipt, transitions = pl.verify_against_v31(cell, table, staged, links_cc, self.config)
                self.assertEqual(receipt["status"], "match")
                self.assertEqual(sorted(changed["clump_id"]), sorted(pl.UKIDSS_ONLY_GUARDRAIL_IDS))
                guarded = table.set_index("clump_id").loc[list(pl.UKIDSS_ONLY_GUARDRAIL_IDS)]
                self.assertTrue(guarded["has_detected_yso"].isna().all())
                self.assertTrue(guarded["presence_null_reason"].eq(pl.REASON_NO_GW).all())
                self.assertEqual(len(transitions), self.config["expected_transitions"][cell]["changed_clumps"])
                self.assertTrue(transitions["primary_transition"].eq("null->1").all())


if __name__ == "__main__":
    unittest.main()
