import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import presence_label as pl  # noqa: E402

SENTINEL = -999999488.0
U = pl.UKIDSS


def counts_frame(rows, threshold=12.0):
    """rows: clump -> (primary N_YSO, held N_YSO, conflicts, ukidss_only, bright_orphans)."""
    index = pd.Index(list(rows), name="clump_id")
    data = np.array(list(rows.values()), dtype="int64")
    return (
        pd.Series(data[:, 0], index=index), pd.Series(data[:, 1], index=index), pd.Series(data[:, 2], index=index),
        pd.DataFrame({"N_conflict_entities": data[:, 2], "N_ukidss_only_entities": data[:, 3], pl.bright_col(threshold): data[:, 4]}, index=index),
    )


def stats_frames(rows):
    """Evo-Stats-like primary and held tables from clump -> (primary N_I, N_II, held N_YSO)."""
    primary, held = [], []
    for clump, (n_i, n_ii, held_n) in rows.items():
        n = n_i + n_ii
        primary.append({"clump_id": clump, "N_I": n_i, "N_II": n_ii, "N_YSO": n,
                        "mean_class": (n_i + 2 * n_ii) / n if n else np.nan,
                        "binary_class": (int((n_i + 2 * n_ii) / n > 1.5) if n else pd.NA)})
        held.append({"clump_id": clump, "N_I": 0, "N_II": held_n, "N_YSO": held_n})
    p = pd.DataFrame(primary)
    p["binary_class"] = p["binary_class"].astype("Int64")
    return p, pd.DataFrame(held)


def entity_row(entity_id, label, eligible=True, ukidss_only=False):
    return {"entity_id": entity_id, "label": label, "count_eligible": eligible,
            "native_ids_json": None if ukidss_only else json.dumps({"GLIMPSE I": entity_id})}


class PresenceBranchTests(unittest.TestCase):
    def labels(self, rows, **kwargs):
        p, h, c, _ = counts_frame(rows)
        return pl.presence_labels(p, h, c, **kwargs)

    def test_each_presence_branch_and_both_null_reasons(self):
        out = self.labels({
            "one": (2, 2, 0, 5, 0),            # primary >= 1 -> 1
            "one_with_noise": (1, 3, 2, 5, 0),  # still 1 despite unresolved + conflict
            "zero": (0, 0, 0, 7, 0),           # no YSO, nothing unresolved, UKIDSS-only ignored
            "held": (0, 2, 0, 1, 0),           # possible_yso_unresolved
            "conflict": (0, 0, 3, 1, 0),       # conflict
            "both": (0, 1, 1, 1, 0),           # both reasons
        })
        self.assertEqual(out["label"].astype(object).tolist(), [1, 1, 0, pd.NA, pd.NA, pd.NA])
        self.assertEqual(out["reason"].astype(object).tolist(), [pd.NA, pd.NA, pd.NA, "possible_yso_unresolved", "conflict", "possible_yso_unresolved;conflict"])
        self.assertEqual(out["label"].dtype.name, "Int64")

    def test_null_is_never_promoted_to_one(self):
        out = self.labels({"held": (0, 4, 0, 0, 0), "conflict": (0, 0, 1, 0, 0)})
        self.assertFalse(out["label"].eq(1).any())

    def test_n_possible_is_held_minus_primary_for_every_clump(self):
        out = self.labels({"a": (2, 5, 0, 0, 0), "b": (0, 0, 0, 0, 0), "c": (3, 3, 0, 0, 0)})
        self.assertEqual(out["N_possible_yso_unresolved"].tolist(), [3, 0, 0])

    def test_negative_difference_fails(self):
        with self.assertRaisesRegex(ValueError, "below primary"):
            self.labels({"bad": (3, 2, 0, 0, 0), "ok": (0, 0, 0, 0, 0)})

    def test_negative_or_fractional_or_missing_counts_fail(self):
        idx = pd.Index(["a"])
        good = pd.Series([0], index=idx)
        with self.assertRaises(ValueError):
            pl.presence_labels(pd.Series([-1], index=idx), good, good)
        with self.assertRaises(ValueError):
            pl.presence_labels(good, pd.Series([0.5], index=idx), good)
        with self.assertRaises(ValueError):
            pl.presence_labels(good, pd.Series([np.nan], index=idx), good)
        with self.assertRaises(ValueError):
            pl.presence_labels(good, good, pd.Series([0], index=pd.Index(["other"])))

    def test_s3_conflict_exclusion_off(self):
        rows = {"conflict_only": (0, 0, 2, 0, 0), "held": (0, 1, 0, 0, 0), "both": (0, 1, 1, 0, 0), "one": (1, 1, 1, 0, 0)}
        off = self.labels(rows, conflict_excludes=False)
        self.assertEqual(off["label"].astype(object).tolist(), [0, pd.NA, pd.NA, 1])
        self.assertEqual(off["reason"].astype(object).tolist(), [pd.NA, "possible_yso_unresolved", "possible_yso_unresolved", pd.NA])


class SensitivityTests(unittest.TestCase):
    def test_s0_nulls_only_would_be_zeros(self):
        rows = {"zero_with_ukidss": (0, 0, 0, 3, 0), "zero_without": (0, 0, 0, 0, 0), "one": (1, 1, 0, 9, 0), "held": (0, 1, 0, 9, 0)}
        p, h, c, counts = counts_frame(rows)
        main = pl.presence_labels(p, h, c)["label"]
        s0 = pl.null_would_be_zero(main, counts["N_ukidss_only_entities"])
        self.assertEqual(s0.astype(object).tolist(), [pd.NA, 0, 1, pd.NA])
        self.assertEqual(main.astype(object).tolist(), [0, 0, 1, pd.NA])
        self.assertFalse(s0.eq(1).sum() > main.eq(1).sum())

    def test_s0_every_parent_with_ukidss_only_leaves_no_zeros(self):
        rows = {f"c{i}": (0, 0, 0, 1 + i, 0) for i in range(5)}
        p, h, c, counts = counts_frame(rows)
        s0 = pl.null_would_be_zero(pl.presence_labels(p, h, c)["label"], counts["N_ukidss_only_entities"])
        self.assertEqual(int(s0.eq(0).sum()), 0)

    def test_s1_nulls_only_would_be_zeros_with_bright_orphan(self):
        rows = {"zero_orphan": (0, 0, 0, 2, 1), "zero_clean": (0, 0, 0, 2, 0), "one_orphan": (1, 1, 0, 2, 3), "held_orphan": (0, 1, 0, 2, 1)}
        p, h, c, counts = counts_frame(rows)
        main = pl.presence_labels(p, h, c)["label"]
        s1 = pl.null_would_be_zero(main, counts[pl.bright_col(12.0)])
        self.assertEqual(s1.astype(object).tolist(), [pd.NA, 0, 1, pd.NA])

    def test_ks_sentinel_and_missing_values_are_missing(self):
        k1 = pd.Series([SENTINEL, np.nan, -99.0, -100.0, 11.0, np.inf, 13.0])
        k2 = pd.Series([SENTINEL, SENTINEL, 15.0, np.nan, np.nan, 10.0, 12.5])
        cleaned = pl.clean_magnitude(k1)
        self.assertEqual(cleaned.isna().tolist(), [True, True, True, True, False, True, False])
        ks = pl.ukidss_ks(k1, k2, "min_k1_k2")
        self.assertTrue(np.isnan(ks.iloc[0]) and np.isnan(ks.iloc[1]))  # all missing stays missing
        self.assertEqual(ks.iloc[2], 15.0)       # K_1 at the cutoff is missing, K_2 valid
        self.assertTrue(np.isnan(ks.iloc[3]))    # both missing
        self.assertEqual(ks.iloc[4], 11.0)
        self.assertEqual(ks.iloc[5], 10.0)       # inf K_1 is missing, K_2 valid
        self.assertEqual(ks.iloc[6], 12.5)       # brighter of the two valid values
        k1_only = pl.ukidss_ks(k1, k2, "k1_only")
        self.assertEqual(k1_only.isna().tolist(), [True, True, True, True, False, True, False])
        with self.assertRaises(KeyError):
            pl.ukidss_ks(k1, k2, "nope")

    def test_bright_orphan_mask_missing_ks_and_sentinel_never_trigger(self):
        only = [True, True, True, True, True, False]
        gu = [0, 0, 0, 1, 0, 0]
        ks = [SENTINEL, np.nan, 11.99, 5.0, 12.0, 5.0]
        # sentinel is handled upstream by clean_magnitude; the mask still must not fire on non-finite values
        cleaned = pl.clean_magnitude(pd.Series(ks)).to_numpy()
        mask = pl.bright_orphan_mask(only, gu, cleaned, 12.0)
        self.assertEqual(mask.tolist(), [False, False, True, False, False, False])
        # the mask is also defensive: a raw, uncleaned sentinel must not trigger either
        raw = pl.bright_orphan_mask(only, gu, np.array(ks), 12.0)
        self.assertEqual(raw.tolist(), [False, False, True, False, False, False])

    def test_bright_orphan_threshold_is_strict_and_monotonic(self):
        only = np.ones(6, dtype=bool)
        gu = np.zeros(6)
        ks = np.array([9.0, 10.0, 11.0, 12.0, 13.0, 14.0])
        sizes = [int(pl.bright_orphan_mask(only, gu, ks, t).sum()) for t in (10.0, 11.0, 12.0, 13.0, 14.0)]
        self.assertEqual(sizes, [1, 2, 3, 4, 5])


def small_world():
    entities = pl.prepare_entities(pd.DataFrame([
        entity_row("g1", "Class I"),
        entity_row("g2", "Class II"),
        entity_row("g_held", "Class II", eligible=False),
        entity_row("g_conf", "discordant_selection"),
        entity_row("g_pah", "PAH_aperture"),
        entity_row("g_unc", "unclassified"),
        entity_row(f"{U}:101", "unclassified", eligible=False, ukidss_only=True),
        entity_row(f"{U}:102", "unclassified", eligible=False, ukidss_only=True),
        entity_row(f"{U}:103", "unclassified", eligible=False, ukidss_only=True),
        entity_row(f"{U}:104", "unclassified", eligible=False, ukidss_only=True),
    ]))
    det_u = pd.DataFrame({
        "source_id": ["101", "102", "103", "104", "105"],
        "entity_id": [f"{U}:101", f"{U}:102", f"{U}:103", f"{U}:104", "grouped"],
        "GU_candidate_count_within_radius": [0, 0, 1, 0, 1],
    })
    phot = pd.DataFrame({
        "sourceID": [101, 102, 103, 104, 105],
        "K_1AperMag3": [10.0, SENTINEL, 9.0, 11.5, 8.0],
        "K_2AperMag3": [SENTINEL, SENTINEL, SENTINEL, 11.0, SENTINEL],
    })
    links = pd.DataFrame([
        ("g1", "a"), ("g1", "b"), ("g2", "a"),               # clump a: 2 YSO; clump b: 1 YSO
        ("g_held", "c"), ("g_conf", "d"), ("g_pah", "e"),
        ("g_unc", "e"), (f"{U}:101", "e"), (f"{U}:102", "f"),
        (f"{U}:103", "g"), (f"{U}:104", "h"), (f"{U}:104", "e"),
    ], columns=["entity_id", "clump_id"])
    return entities, det_u, phot, links


class EntityAggregationTests(unittest.TestCase):
    def test_counts_per_clump_including_multi_clump_entity(self):
        entities, det_u, phot, links = small_world()
        parents = pd.Index(list("abcdefgh") + ["empty"], name="clump_id")
        links = pl.validate_links(links, entities, parents)
        entities, receipt = pl.attach_ukidss(entities, det_u, phot)
        lt = pl.link_table(entities, links)
        counts = pl.clump_counts(lt, parents, 12.0)
        self.assertEqual(counts.loc["a", "N_YSO_primary_entities"], 2)
        self.assertEqual(counts.loc["b", "N_I_entities"], 1)
        self.assertEqual(counts.loc["c", "N_YSO_primary_entities"], 0)       # count-excluded YSO is not primary
        self.assertEqual(counts.loc["c", "N_YSO_held_native_entities"], 1)    # but it is a held_native YSO
        self.assertEqual(counts.loc["d", "N_conflict_entities"], 1)
        self.assertEqual(counts.loc["e", "N_ukidss_only_entities"], 2)        # 101 and 104
        self.assertEqual(counts.loc["empty"].sum(), 0)                        # parent with no links
        # bright orphans at Ks<12: 101 (K1=10, GU=0) -> e; 102 sentinel -> none; 103 GU=1 -> none; 104 min(11.5,11.0)=11 -> h and e
        self.assertEqual(counts.loc["e", pl.bright_col(12.0)], 2)
        self.assertEqual(counts.loc["f", pl.bright_col(12.0)], 0)
        self.assertEqual(counts.loc["g", pl.bright_col(12.0)], 0)
        self.assertEqual(counts.loc["h", pl.bright_col(12.0)], 1)
        self.assertEqual(receipt["ukidss_only_entities"], 4)
        self.assertEqual(receipt["ukidss_only_entities_with_missing_ks"], 1)
        self.assertTrue(receipt["join_complete"])

    def test_k1_only_rule_differs_from_min_rule(self):
        entities, det_u, phot, links = small_world()
        parents = pd.Index(list("abcdefgh"), name="clump_id")
        links = pl.validate_links(links, entities, parents)
        entities, _ = pl.attach_ukidss(entities, det_u, phot)
        lt = pl.link_table(entities, links)
        both = pl.bright_orphan_clump_counts(lt, parents, 11.2, "ks_min_k1_k2")
        k1 = pl.bright_orphan_clump_counts(lt, parents, 11.2, "ks_k1_only")
        self.assertEqual(int(both["h"]), 1)   # min(11.5, 11.0) = 11.0 < 11.2
        self.assertEqual(int(k1["h"]), 0)     # K_1 alone is 11.5

    def test_s1_scan_on_full_table(self):
        entities, det_u, phot, links = small_world()
        parents = pd.Index(list("abcdefgh"), name="clump_id")
        links = pl.validate_links(links, entities, parents)
        entities, _ = pl.attach_ukidss(entities, det_u, phot)
        lt = pl.link_table(entities, links)
        counts = pl.clump_counts(lt, parents, 12.0)
        primary, held = stats_frames({
            "a": (1, 1, 2), "b": (1, 0, 1), "c": (0, 0, 1), "d": (0, 0, 0), "e": (0, 0, 0), "f": (0, 0, 0), "g": (0, 0, 0), "h": (0, 0, 0)})
        # held_native counts come from the entity table in the real run; here a and b carry the YSO counts
        held["N_YSO"] = counts["N_YSO_held_native_entities"].reindex(held["clump_id"]).to_numpy()
        held["N_II"] = held["N_YSO"]
        primary["N_I"] = counts["N_I_entities"].reindex(primary["clump_id"]).to_numpy()
        primary["N_II"] = counts["N_II_entities"].reindex(primary["clump_id"]).to_numpy()
        primary["N_YSO"] = primary["N_I"] + primary["N_II"]
        table = pl.build_presence_table(primary, held, counts, 12.0)
        t = table.set_index("clump_id")
        self.assertEqual(t.loc["a", "has_detected_yso"], 1)
        self.assertTrue(pd.isna(t.loc["c", "has_detected_yso"]))                       # held YSO
        self.assertEqual(t.loc["c", "presence_null_reason"], "possible_yso_unresolved")
        self.assertTrue(pd.isna(t.loc["d", "has_detected_yso"]))                       # conflict
        self.assertEqual(t.loc["d", "presence_null_reason"], "conflict")
        self.assertEqual(t.loc["d", "has_detected_yso_s3_no_conflict_exclusion"], 0)
        self.assertEqual(t.loc["e", "has_detected_yso"], 0)
        self.assertTrue(pd.isna(t.loc["e", "has_detected_yso_s1_ks12"]))               # bright orphans
        self.assertEqual(t.loc["f", "has_detected_yso_s1_ks12"], 0)                    # sentinel Ks never triggers
        self.assertEqual(t.loc["g", "has_detected_yso_s1_ks12"], 0)                    # GU counterpart present
        self.assertTrue(pd.isna(t.loc["h", "has_detected_yso_s1_ks12"]))
        self.assertTrue(t["has_detected_yso_s0_strict_ukidss"].isna().sum() >= 4)
        self.assertEqual(list(table.columns), pl.output_columns(12.0))
        self.assertTrue((table.loc[table["has_detected_yso"] == 0, ["N_I", "N_II", "N_YSO"]] == 0).all().all())


class KeyAndSchemaFailureTests(unittest.TestCase):
    def test_duplicate_clump_key_in_stats_fails(self):
        primary, held = stats_frames({"a": (1, 0, 1), "b": (0, 0, 0)})
        dup = pd.concat([primary, primary.iloc[[0]]], ignore_index=True)
        _, _, _, counts = counts_frame({"a": (1, 1, 0, 0, 0), "b": (0, 0, 0, 0, 0)})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pl.build_presence_table(dup, held, counts)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pl.build_presence_table(primary, pd.concat([held, held.iloc[[1]]], ignore_index=True), counts)

    def test_duplicate_entity_id_fails(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pl.prepare_entities(pd.DataFrame([entity_row("x", "Class I"), entity_row("x", "Class II")]))

    def test_duplicate_link_pair_fails(self):
        entities = pl.prepare_entities(pd.DataFrame([entity_row("x", "Class I")]))
        links = pd.DataFrame({"entity_id": ["x", "x"], "clump_id": ["a", "a"]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pl.validate_links(links, entities, pd.Index(["a"]))

    def test_unknown_label_fails(self):
        for bad in ("Class III", "invalid_metadata"):
            with self.assertRaisesRegex(ValueError, "Unknown labels"):
                pl.prepare_entities(pd.DataFrame([entity_row("x", bad)]))

    def test_missing_entity_join_and_unknown_clump_fail(self):
        entities = pl.prepare_entities(pd.DataFrame([entity_row("x", "Class I")]))
        with self.assertRaisesRegex(ValueError, "absent from the entity table"):
            pl.validate_links(pd.DataFrame({"entity_id": ["ghost"], "clump_id": ["a"]}), entities, pd.Index(["a"]))
        with self.assertRaisesRegex(ValueError, "absent from the parent table"):
            pl.validate_links(pd.DataFrame({"entity_id": ["x"], "clump_id": ["zzz"]}), entities, pd.Index(["a"]))
        with self.assertRaisesRegex(ValueError, "could not be completely mapped"):
            pl.link_table(entities, pd.DataFrame({"entity_id": ["ghost"], "clump_id": ["a"]}))

    def test_ukidss_only_flag_must_agree_with_entity_id_prefix(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            pl.prepare_entities(pd.DataFrame([entity_row("plain", "unclassified", ukidss_only=True)]))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            pl.prepare_entities(pd.DataFrame([entity_row(f"{U}:1", "unclassified", ukidss_only=False)]))

    def test_incomplete_ukidss_joins_fail(self):
        entities, det_u, phot, _ = small_world()
        with self.assertRaisesRegex(ValueError, "no UKIDSS detection row"):
            pl.attach_ukidss(entities, det_u.iloc[1:].reset_index(drop=True), phot)
        with self.assertRaisesRegex(ValueError, "no row in the UKIDSS photometry"):
            pl.attach_ukidss(entities, det_u, phot.iloc[1:].reset_index(drop=True))
        bad_det = det_u.copy()
        bad_det.loc[0, "entity_id"] = "other"
        with self.assertRaisesRegex(ValueError, "different entity_id"):
            pl.attach_ukidss(entities, bad_det, phot)
        dup = pd.concat([phot, phot.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate sourceID"):
            pl.attach_ukidss(entities, det_u, dup)
        nan_gu = det_u.copy()
        nan_gu["GU_candidate_count_within_radius"] = nan_gu["GU_candidate_count_within_radius"].astype(float)
        nan_gu.loc[0, "GU_candidate_count_within_radius"] = np.nan
        with self.assertRaisesRegex(ValueError, "non-null"):
            pl.attach_ukidss(entities, nan_gu, phot)

    def test_clump_universe_mismatch_fails(self):
        primary, held = stats_frames({"a": (1, 0, 1), "b": (0, 0, 0)})
        _, _, _, counts = counts_frame({"a": (1, 1, 0, 0, 0), "b": (0, 0, 0, 0, 0)})
        with self.assertRaisesRegex(ValueError, "universes differ"):
            pl.build_presence_table(primary, held.iloc[:1], counts)

    def test_negative_difference_fails_in_table_build(self):
        primary, held = stats_frames({"a": (2, 1, 1), "b": (0, 0, 0)})  # held 1 < primary 3
        _, _, _, counts = counts_frame({"a": (3, 1, 0, 0, 0), "b": (0, 0, 0, 0, 0)})
        with self.assertRaisesRegex(ValueError, "below primary"):
            pl.build_presence_table(primary, held, counts)

    def test_entity_recompute_mismatch_fails(self):
        primary, held = stats_frames({"a": (1, 0, 1), "b": (0, 0, 0)})
        index = pd.Index(["a", "b"], name="clump_id")
        counts = pd.DataFrame({"N_I_entities": [1, 0], "N_II_entities": [0, 0], "N_YSO_primary_entities": [1, 0], "N_YSO_held_native_entities": [2, 0]}, index=index)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            pl.recompute_check(counts, primary, held, "T")
        counts["N_YSO_held_native_entities"] = [1, 0]
        self.assertEqual(pl.recompute_check(counts, primary, held, "T")["status"], "match")


class ComparisonRuleTests(unittest.TestCase):
    def test_strict_and_relaxed_rules(self):
        rows = []
        # zero_all_resolved: only a counted contaminant and a UKIDSS-only entity
        # zero_with_unclassified: also an eligible unclassified GLIMPSE entity
        # held_unclassified: a non-eligible unclassified entity
        # conflict: a conflict-labelled eligible entity
        # yso: has a primary YSO, never a zero
        spec = {
            "zero_all_resolved": [("SFG", True, False), ("unclassified", False, True)],
            "zero_with_unclassified": [("eligible_non_excess", True, False), ("unclassified", True, False), ("unclassified", False, True)],
            "held_unclassified": [("unclassified", False, False)],
            "conflict": [("branch_disagreement", True, False)],
            "yso": [("Class II", True, False), ("unclassified", False, True)],
        }
        ents, links = [], []
        n = 0
        for clump, members in spec.items():
            for label, eligible, only in members:
                n += 1
                eid = f"{U}:{n}" if only else f"e{n}"
                ents.append(entity_row(eid, label, eligible=eligible, ukidss_only=only))
                links.append((eid, clump))
        entities = pl.prepare_entities(pd.DataFrame(ents))
        parents = pd.Index(list(spec), name="clump_id")
        lt = pl.link_table(entities, pl.validate_links(pd.DataFrame(links, columns=["entity_id", "clump_id"]), entities, parents))
        n_primary = pd.Series([0, 0, 0, 0, 1], index=parents)
        out = pl.comparison_rule_zero_counts(lt, parents, n_primary)
        self.assertEqual(out["strict_all_unresolved_exclude"], 0)           # every clump has a UKIDSS-only or unclassified record, or a conflict
        self.assertEqual(out["ukidss_only_ignored"], 1)                     # only zero_all_resolved
        self.assertEqual(out["ukidss_only_and_unclassified_ignored"], 2)    # plus zero_with_unclassified


class ExpectedCountsAndConfigTests(unittest.TestCase):
    def test_config_label_sets_match_code(self):
        cfg = json.loads(pl.CONFIG.read_text())
        labels = cfg["labels"]
        self.assertEqual(set(labels["class_I"]), set(pl.CLASS_I))
        self.assertEqual(set(labels["class_II"]), set(pl.CLASS_II))
        self.assertEqual(set(labels["contaminants"]), set(pl.CONTAMINANTS))
        self.assertEqual(set(labels["conflict_labels_that_exclude"]), set(pl.CONFLICTS))
        self.assertEqual(cfg["s1"]["primary_threshold_ks"], 12.0)
        self.assertEqual(pl.bright_col(12.0), "N_bright_orphan_ukidss_ks12")

    def test_verify_against_expected_reports_mismatch_and_separates_s0_premise(self):
        cfg = {"expected_parent_clumps": 4, "expected_counts": {"A": {"has_1": 1, "has_0": 2, "null_held_native_gt0": 1, "null_conflict_only": 0}},
               "expected_cell_A_comparison_rules": {"v3_presence_rule": 2}, "expected_S0_zeros_per_cell": {"A": 0}}
        res = {"A": {"parents": 4, "primary_v3": {"has_1": 1, "has_0": 2, "null_held_native_gt0_any": 1, "null_conflict_only": 0},
                     "comparison_rule_zero_counts": {"v3_presence_rule": 2}, "S0_strict_ukidss": {"has_0": 0},
                     "entity_link_recompute_vs_evo_stats": {}, "carried_columns_vs_v2_primary_clumps": {}, "ukidss_join": {"join_complete": True}}}
        ok = pl.verify_against_expected(cfg, res)
        self.assertEqual((ok["status"], ok["reproduction_status"], ok["s0_premise_status"]), ("all_match", "all_match", "holds"))
        res["A"]["comparison_rule_zero_counts"]["v3_presence_rule"] = 3
        bad = pl.verify_against_expected(cfg, res)
        self.assertEqual((bad["reproduction_status"], bad["s0_premise_status"]), ("mismatch", "holds"))
        self.assertEqual([c["check"] for c in bad["checks"] if not c["match"]], ["A.rule.v3_presence_rule"])
        res["A"]["comparison_rule_zero_counts"]["v3_presence_rule"] = 2
        res["A"]["S0_strict_ukidss"]["has_0"] = 31
        s0 = pl.verify_against_expected(cfg, res)
        self.assertEqual((s0["status"], s0["reproduction_status"], s0["s0_premise_status"]), ("mismatch", "all_match", "not_supported_by_versioned_inputs"))
        self.assertEqual(s0["n_mismatch"], 1)

    def test_s0_premise_diagnostic_cross_checks_raw_associations(self):
        parents = pd.Index(["a", "b", "c", "d"])
        no_only = pd.DataFrame({"cell": ["A", "A"], "clump_id": ["c", "d"], "has_detected_yso": pd.array([0, pd.NA], dtype="Int64"),
                                "has_detected_yso_s0_strict_ukidss": pd.array([0, pd.NA], dtype="Int64")})
        results = {"A": {"fraction_parents_with_ge1_ukidss_only_entity": 0.5}}
        out = pl.s0_premise_diagnostic(results, no_only, {"a", "b", "d"}, parents)   # c has no UKIDSS association, d does
        cell = out["cells"]["A"]
        self.assertEqual(out["parents_with_no_ukidss_association_in_source_clump_associations"], 1)
        self.assertEqual(cell["parents_without_ukidss_only_entity"], 2)
        self.assertEqual(cell["of_which_no_ukidss_association_at_all"], 1)
        self.assertEqual(cell["of_which_have_ukidss_detections_all_merged_into_glimpse_or_allwise_entities"], ["d"])
        self.assertEqual(cell["S0_zeros"], 1)

    def test_null_breakdown_separates_reasons(self):
        p, h, c, counts = counts_frame({"h": (0, 1, 0, 0, 0), "c": (0, 0, 1, 0, 0), "b": (0, 1, 1, 0, 0), "z": (0, 0, 0, 0, 0), "o": (1, 1, 0, 0, 0)})
        out = pl.presence_labels(p, h, c)
        frame = pd.DataFrame({"has_detected_yso": out["label"], "presence_null_reason": out["reason"]})
        nb = pl.null_breakdown(frame)
        self.assertEqual(nb["null_possible_yso_unresolved_only"], 1)
        self.assertEqual(nb["null_conflict_only"], 1)
        self.assertEqual(nb["null_both_reasons"], 1)
        self.assertEqual(nb["null_held_native_gt0_any"], 2)
        self.assertEqual(nb["null_total"], 3)

    def test_csv_roundtrip_keeps_nullable_labels_blank(self):
        primary, held = stats_frames({"a": (1, 0, 1), "b": (0, 0, 1), "c": (0, 0, 0)})
        _, _, _, counts = counts_frame({"a": (1, 1, 0, 1, 0), "b": (0, 1, 0, 1, 0), "c": (0, 0, 0, 1, 0)})
        table = pl.build_presence_table(primary, held, counts)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.csv"
            pl.write_csv(table, path)
            back = pd.read_csv(path, dtype={"clump_id": str}, keep_default_na=True)
            raw = path.read_text().splitlines()
        self.assertEqual(back["has_detected_yso"].tolist()[0], 1)
        self.assertTrue(pd.isna(back["has_detected_yso"].tolist()[1]))
        self.assertEqual(back["has_detected_yso"].tolist()[2], 0)
        self.assertTrue(pd.isna(back["presence_null_reason"].tolist()[0]))
        self.assertEqual(back["presence_null_reason"].tolist()[1], "possible_yso_unresolved")
        self.assertNotIn("<NA>", "\n".join(raw))


if __name__ == "__main__":
    unittest.main()
