"""Tests for the read-only P1, P2 and P4 diagnostics (synthetic cases, plus a read-only recomputation on the frozen inputs).

No test reads a test-partition file or fits a model.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


p2 = load("p2_p1_diagnostics")
p4 = load("p4_uw_edge_diagnostics")


# ------------------------------------------------------------------------------------------------ P2

def detections():
    rows = []

    def add(survey, source, status, label, eligible, in_radius, gu=0, gw=0, uw=0, entity=None):
        rows.append({
            "survey": survey, "source_id": source, "terminal_status": status, "entity_id": entity or f"{survey}:{source}",
            "label": label, "count_eligible": eligible, "has_in_radius_candidate": in_radius,
            "GU_candidate_count_within_radius": gu, "GW_candidate_count_within_radius": gw, "UW_candidate_count_within_radius": uw,
        })

    add(p2.GLIMPSE, "g_gw", p2.UNMATCHED, "Class I", False, True, gu=1, gw=1)          # GW candidate (also has GU)
    add(p2.GLIMPSE, "g_gu", p2.UNMATCHED, "Class II", False, True, gu=2)               # GU only -> freed
    add(p2.WISE, "w_gw", p2.UNMATCHED, "Class I", False, True, gw=1, uw=1)             # GW candidate
    add(p2.WISE, "w_uw", p2.UNMATCHED, "Class II TD", False, True, uw=1)               # UW only -> freed
    add(p2.GLIMPSE, "g_free", p2.UNMATCHED, "Class I*", True, False)                   # eligible: not in the 548 analogue
    add(p2.GLIMPSE, "g_other", p2.UNMATCHED, "eligible_non_excess", False, True, gu=1)  # not a YSO
    add(p2.UKIDSS, "u1", p2.UNMATCHED, "unclassified", False, True, gu=1)              # not a native YSO survey
    add(p2.GLIMPSE, "g_acc", "accepted_pair", "Class I", True, False, entity="grp1")
    return pd.DataFrame(rows)


def test_decomposition_categories_are_exclusive_and_exhaustive():
    sub = p2.decompose_unmatched_native_yso(detections())
    assert sorted(sub["source_id"]) == ["g_gu", "g_gw", "w_gw", "w_uw"]
    categories = sub.set_index("source_id")["category"].to_dict()
    assert categories == {"g_gw": "GW_candidate", "g_gu": "GU_only_no_GW", "w_gw": "GW_candidate", "w_uw": "UW_only_no_GW_no_GU"}
    assert sub["gw_would_free"].sum() == 2
    assert not (sub["category"] == "no_candidate_remainder").any()


def test_decomposition_rejects_a_count_eligible_premise_violation():
    d = detections()
    d.loc[d["source_id"].eq("g_gu"), "count_eligible"] = True
    with pytest.raises(ValueError, match="premise fails"):
        p2.decompose_unmatched_native_yso(d)


def test_p2_summary_counts_entities_and_clumps():
    sub = p2.decompose_unmatched_native_yso(detections())
    links = pd.DataFrame({"entity_id": [f"{p2.GLIMPSE}:g_gw", f"{p2.GLIMPSE}:g_gu", f"{p2.WISE}:w_gw", f"{p2.WISE}:w_uw", f"{p2.WISE}:w_uw"],
                          "clump_id": ["c1", "c1", "c2", "c3", "c4"]})
    summary = p2.p2_summary(sub, links, pd.Index(["c1", "c2", "c3", "c4", "c5"]))
    assert summary["by_category"]["GW_candidate"]["entities"] == 2
    assert summary["by_category"]["UW_only_no_GW_no_GU"]["entity_clump_links"] == 2
    assert summary["entities_that_restricting_to_GW_would_free"] == 2
    assert summary["clumps_with_any_of_the_548"] == 4
    assert summary["clumps_with_both_kinds"] == 1  # c1 holds a GW-candidate and a freed entity
    with pytest.raises(ValueError, match="outside the parent universe"):
        p2.p2_summary(sub, links, pd.Index(["c1"]))


def test_hypothetical_gw_only_changes_presence_only_for_null_clumps_and_updates_class_counts():
    sub = p2.decompose_unmatched_native_yso(detections())
    links = pd.DataFrame({"entity_id": [f"{p2.GLIMPSE}:g_gu", f"{p2.WISE}:w_uw", f"{p2.WISE}:w_uw", f"{p2.GLIMPSE}:g_gw"],
                          "clump_id": ["c1", "c1", "c2", "c3"]})
    primary = pd.DataFrame({"N_I": [1, 0, 0], "N_II": [0, 0, 0], "N_YSO": [1, 0, 0], "mean_class": [1.0, np.nan, np.nan],
                            "binary_class": [0.0, np.nan, np.nan]}, index=pd.Index(["c1", "c2", "c3"], name="clump_id"))
    v31 = pd.DataFrame({"has_detected_yso": pd.array([1, pd.NA, pd.NA], dtype="Int64"),
                        "presence_null_reason": [pd.NA, "possible_yso_unresolved", "possible_yso_unresolved"]}, index=primary.index)
    summary, table = p2.hypothetical_gw_only(sub, links, primary, v31, None)
    assert summary["clumps_with_freed_entity"] == 2          # c3 holds only a GW-candidate entity, which stays vetoed
    assert summary["presence_changes_null_to_1_vs_v3_1"] == 1  # c2
    assert summary["mean_binary_class_tasks"]["clumps_gaining_a_defined_mean_and_binary_class"] == 1
    # c1: one Class I plus two freed Class II entities -> mean 5/3, binary class flips from 0 to 1
    assert summary["mean_binary_class_tasks"]["clumps_with_changed_binary_class"] == 1
    row = table.set_index("clump_id").loc["c1"]
    assert row["N_I_hyp"] == 1 and row["N_II_hyp"] == 2 and np.isclose(row["mean_class_hyp"], 5 / 3) and row["binary_class_hyp"] == 1
    assert summary["mean_binary_class_tasks"]["clumps_with_changed_mean_class"] == 1


def test_hypothetical_gw_only_refuses_a_presence_zero_clump():
    sub = p2.decompose_unmatched_native_yso(detections())
    links = pd.DataFrame({"entity_id": [f"{p2.GLIMPSE}:g_gu"], "clump_id": ["c1"]})
    primary = pd.DataFrame({"N_I": [0], "N_II": [0], "N_YSO": [0], "mean_class": [np.nan], "binary_class": [np.nan]}, index=pd.Index(["c1"], name="clump_id"))
    v31 = pd.DataFrame({"has_detected_yso": pd.array([0], dtype="Int64"), "presence_null_reason": [pd.NA]}, index=primary.index)
    with pytest.raises(ValueError, match="presence 0"):
        p2.hypothetical_gw_only(sub, links, primary, v31, None)


def test_label_and_accounting_agree_check_is_order_independent_and_catches_changes():
    accounting = pd.DataFrame({"survey": ["a", "a", "b"], "source_id": ["1", "2", "1"], "terminal_status": ["x", "y", "z"], "n": [1, 2, 3]})
    labels = accounting.iloc[::-1].assign(label=["p", "q", "r"])
    assert p2.agree_on_shared_columns(labels, accounting)
    labels.loc[labels["source_id"].eq("2"), "n"] = 9
    assert not p2.agree_on_shared_columns(labels, accounting)


# ------------------------------------------------------------------------------------------------ P1

def test_unclassifiable_zero_flags():
    index = pd.Index(["a", "b", "c", "d"], name="clump_id")
    labels = pd.DataFrame({"has_detected_yso": pd.array([0, 0, 1, pd.NA], dtype="Int64")}, index=index)
    stats = pd.DataFrame({"N_classified": [0, 2, 0, 0], "N_eligible_non_excess": [0, 0, 0, 0], "N_all_entities": [5, 5, 5, 5], "N_YSO": [0, 0, 1, 0]}, index=index)
    flagged = p2.flag_unclassifiable_zeros(stats, labels)
    assert list(flagged.index) == ["a", "b"]  # presence 1 and presence null are not zeros
    assert flagged["n_classified_zero"].tolist() == [True, False]
    assert flagged["n_eligible_non_excess_zero"].tolist() == [True, True]
    with pytest.raises(ValueError, match="do not cover"):
        p2.flag_unclassifiable_zeros(stats.drop(index="a"), labels)


def test_split_counts_use_only_the_given_ids():
    index = pd.Index(["a", "b", "c", "d", "e"], name="clump_id")
    labels = pd.DataFrame({"has_detected_yso": pd.array([0, 0, 1, pd.NA, 0], dtype="Int64")}, index=index)
    flagged = pd.DataFrame({"n_classified_zero": [True, False], "n_eligible_non_excess_zero": [True, True]}, index=pd.Index(["a", "b"], name="clump_id"))
    ids = {("train", 0): pd.Index(["a", "c", "d"]), ("validation", 0): pd.Index(["b", "e"])}
    rows = p2.split_counts("D", labels, flagged, ids)
    train, valid = rows
    assert (train["presence_rows"], train["presence_positive"], train["presence_zero"], train["zero_with_N_classified_0"]) == (2, 1, 1, 1)
    assert (valid["presence_rows"], valid["presence_zero"], valid["zero_with_N_classified_0"], valid["zero_with_N_eligible_non_excess_0"]) == (2, 2, 0, 1)
    assert np.isclose(train["presence_rate_without_N_classified_0_zeros"], 1.0)
    with pytest.raises(ValueError, match="not all present"):
        p2.split_counts("D", labels, flagged, {("train", 0): pd.Index(["zzz"])})


def test_split_file_tables_name_no_test_partition():
    names = [*p2.SPLIT_FILES.values(), *p2.Y_FILES.values()]
    assert names and all("_test" not in n for n in names)
    assert {k[0] for k in p2.SPLIT_FILES} == {"train", "validation"}


# ------------------------------------------------------------------------------------------------ P4

def edge_sets(gu=(), gw=(), uw=()):
    return {"GU": set(gu), "GW": set(gw), "UW": set(uw)}


def test_triangle_survives_uw_deletion():
    edges = edge_sets(gu=[("g1", "u1")], gw=[("g1", "w1")], uw=[("u1", "w1")])
    assert p4.hub_deletion(edges) == set()
    analysis = p4.analyse_edges("C", edges, {("g1", "u1", "w1")})
    assert analysis["deleted_uw"] == [("u1", "w1")]
    assert analysis["records"] == [] and analysis["split_edges"] == []
    assert list(analysis["edge_classes"].items())[0][0][2] == "stays_connected"


def test_chain_with_failed_gw_edge_is_disconnected_and_would_be_held():
    edges = edge_sets(gu=[("g1", "u1")], uw=[("u1", "w1")])
    analysis = p4.analyse_edges("D", edges, set())
    assert len(analysis["split_edges"]) == 1 and len(analysis["records"]) == 1
    record = analysis["records"][0]
    assert (record["nodes"], record["pre_status"], record["pieces"]) == (3, "held_unresolved", 2)
    assert record["piece_statuses"] == "accepted_pair;unmatched_single"
    assert (record["entities_pre"], record["entities_post"]) == (3, 2)
    assert analysis["post_status"][(p4.G, "g1")] == "accepted_pair"


def test_chain_closing_into_an_accepted_triplet_is_still_listed_as_a_split():
    # Same shape, but the triple is a recorded accepted triplet: without the deletion it would be one accepted_multi entity.
    edges = edge_sets(gu=[("g1", "u1")], uw=[("u1", "w1")])
    analysis = p4.analyse_edges("D", edges, {("g1", "u1", "w1")})
    assert analysis["records"][0]["pre_status"] == "accepted_multi"
    assert (analysis["records"][0]["entities_pre"], analysis["records"][0]["entities_post"]) == (1, 2)


def test_double_hub_chain_splits_into_two_pairs():
    edges = edge_sets(gu=[("g1", "u1")], gw=[("g2", "w1")], uw=[("u1", "w1")])
    analysis = p4.analyse_edges("C", edges, set())
    record = analysis["records"][0]
    assert (record["nodes"], record["n_G"], record["n_U"], record["n_W"], record["pre_status"], record["pieces"]) == (4, 2, 1, 1, "held_unresolved", 2)
    assert record["piece_statuses"] == "accepted_pair;accepted_pair"
    assert analysis["split_edges"][0][2] == "U_has_GU+W_has_GW"


def test_uw_edge_away_from_the_hub_is_kept():
    edges = edge_sets(gu=[("g1", "u1")], uw=[("u9", "w9")])
    assert p4.hub_deletion(edges) == {("u9", "w9")}
    analysis = p4.analyse_edges("C", edges, set())
    assert analysis["deleted_uw"] == [] and analysis["records"] == []


def test_group_ids_and_status_follow_the_frozen_rules():
    nodes = [(p4.U, "5"), (p4.G, "a"), (p4.W, "b")]
    assert p4.group_id("D", nodes) == p4.group_id("D", list(reversed(nodes)))
    assert p4.group_id("D", nodes).startswith("D_") and len(p4.group_id("D", nodes)) == 18
    assert p4.status_of(nodes, {("a", "5", "b")}) == "accepted_multi"
    assert p4.status_of(nodes, set()) == "held_unresolved"
    assert p4.status_of(nodes[:2], set()) == "accepted_pair"
    assert p4.status_of([(p4.G, "a"), (p4.G, "b")], set()) == "held_unresolved"


def test_reconstruction_check_flags_a_changed_group():
    edges = edge_sets(gu=[("g1", "u1")], uw=[("u1", "w1")])
    analysis = p4.analyse_edges("D", edges, set())
    analysis["_triplets"] = set()
    rows = []
    for nodes in analysis["post_groups"]:
        for survey, source in nodes:
            rows.append({"survey": survey, "source_id": source, "terminal_status": p4.status_of(nodes, set()), "group_id": p4.group_id("D", nodes)})
    rows.append({"survey": p4.W, "source_id": "w1", "terminal_status": "unmatched_under_policy", "group_id": None})
    saved = pd.DataFrame(rows)
    assert p4.reconstruction_vs_saved("D", analysis, saved)["exact_match"]
    saved.loc[saved["source_id"].eq("g1"), "group_id"] = "D_wrong"
    assert not p4.reconstruction_vs_saved("D", analysis, saved)["exact_match"]


def test_position_gate_and_proxy_gate_reproduce_the_frozen_logic():
    d = pd.DataFrame({
        "left_source_id": ["g1", "g2", "g2", "g3"], "right_source_id": ["w1", "w2", "w3", "w4"],
        "mutual_nearest": [True, True, False, True], "possible_blend": [False, False, False, True],
        "left_candidate_only_outside_ellipse": [False, False, False, True], "right_candidate_only_outside_ellipse": [False, False, False, False],
    })
    gate = p4.position_gate(d)
    assert gate.tolist() == [True, False, False, False]  # g2 has two candidates; g3 is outside the ellipse
    proxies = pd.DataFrame({"glimpse_id": ["g1", "g2"], "wise_id": ["w1", "w2"], "proxy_assessment_status": ["assessed_both_bands", "blend_unassessed"],
                            "share36": [0.9, 0.9], "share45": [0.85, 0.95]})
    assert p4.clean_proxy_mask(d, proxies).tolist() == [True, False, False, False]
    proxies.loc[0, "share45"] = 0.79
    assert not p4.clean_proxy_mask(d, proxies)[0]
    with pytest.raises(ValueError, match="duplicate proxy"):
        p4.clean_proxy_mask(d, pd.concat([proxies, proxies.iloc[:1]]))


def test_hypothetical_restore_counts_presence_losses():
    yso = pd.DataFrame({"entity_id": ["e1", "e2", "e3"], "entity_label": ["Class I", "Class II", "Class I"], "count_eligible_now": [True, True, False]})
    links = pd.DataFrame({"entity_id": ["e1", "e2", "e3"], "clump_id": ["c1", "c2", "c2"]})
    stats = pd.DataFrame({"N_YSO": [1, 2]}, index=pd.Index(["c1", "c2"], name="clump_id"))
    labels = pd.DataFrame({"has_detected_yso": pd.array([1, 1], dtype="Int64")}, index=stats.index)
    result = p4.hypothetical_restore(yso, links, stats, labels)
    assert result["count_eligible_native_class_I_II_entities_that_would_become_held"] == 2
    assert result["presence_1_to_null"] == 1 and result["presence_unchanged_still_positive"] == 1


# ----------------------------------------------------------------- recomputation from the frozen inputs

def test_p2_cell_d_reproduces_the_audit_figures_from_the_frozen_tables():
    result = p2.run_p2(cells=("D",))["cells"]["D"]
    assert result["unmatched_native_class_I_II_excluded_by_in_radius_candidate_entities"] == 548
    categories = result["by_category"]
    assert categories["GW_candidate"]["entities"] == 321
    assert categories["GU_only_no_GW"]["entities"] == 218
    assert categories["UW_only_no_GW_no_GU"]["entities"] == 9
    assert "no_candidate_remainder" not in categories
    assert result["entities_that_restricting_to_GW_would_free"] == 227
    assert result["hypothetical_restrict_has_in_radius_candidate_to_GW"]["presence_changes_null_to_1_vs_v3_1"] == 151


def test_p1_reproduces_the_audit_figures_from_the_frozen_tables():
    result = p2.run_p1(cells=("A", "D"))["cells"]
    assert result["D"]["zero_clumps_with_N_classified_0"] == 1007
    assert result["D"]["zero_clumps_with_N_eligible_non_excess_0"] == 1122
    assert result["A"]["zero_clumps_with_N_classified_0"] == 1678
    for cell in ("A", "D"):
        checks = result[cell]["crosscheck_vs_assembly_v2_train_validation_presence_rows"]
        assert len(checks) == 6 and all(c["presence_mask_matches"] and c["labels_match"] for c in checks.values())


def test_p4_reconstruction_is_exact_for_cells_c_and_d():
    yso_nodes = p4.native_yso_nodes()
    for cell, components in (("C", 30), ("D", 49)):
        summary, records, yso = p4.run_cell(cell, yso_nodes)
        assert summary["reconstruction_vs_frozen_accounting"]["exact_match"]
        assert summary["components_disconnected"] == components == len(records)
        assert set(records["pre_status"]) == {"held_unresolved"}
