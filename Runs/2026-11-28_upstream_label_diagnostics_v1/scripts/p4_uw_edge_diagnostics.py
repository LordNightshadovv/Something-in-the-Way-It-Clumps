#!/usr/bin/env python3
"""Read-only diagnostic P4: what does deleting U-W edges on hub members disconnect in cells C and D?

`Runs/2026-10-22_g3_matching_policy_validation_v1/scripts/build_four_way_detection_ledgers.py` lines 46-49
(frozen) do, for cells C and D only:

    linked_u = {u for g, u in edges['GU']}; linked_w = {w for g, w in edges['GW']}
    edges['UW'] = {(u, w) for u, w in edges['UW'] if u not in linked_u and w not in linked_w}

so every gated U-W edge touching a UKIDSS source that has a G-U edge, or an AllWISE source that has a G-W
edge, is dropped before connected components are formed. When the dropped edge was the only link between a
G-U pair and a W source (G1-U1 + U1-W1 with G1-W1 failed or absent), or between a G-U pair and a G-W pair
(G1-U1-W1-G2), the component falls apart.

This module reconstructs the gated edge sets read-only with the same gate code, rebuilds the actual
components and checks them against the frozen `cell_{C,D}_detection_accounting.parquet` (status and group
ID of every grouped detection), then rebuilds the hypothetical components that keep every U-W edge and
reports which components differ. Nothing is written outside this run's outputs/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
OUT = RUN / "outputs"
MATCH = ROOT / "Runs/2026-10-22_g3_matching_policy_validation_v1"
UPSTREAM_OUT = ROOT / "Runs/2026-10-25_yso_classification_v2/outputs"
EVO_OUT = ROOT / "Runs/2026-11-02_evo_stats_v1/outputs"
V31_OUT = ROOT / "Runs/2026-11-21_presence_label_v3_1/outputs"

G, U, W = "GLIMPSE I", "UKIDSS GPS DR8", "AllWISE"
PAIRFILE = {"GU": "glimpse__ukidss.parquet", "GW": "glimpse__allwise.parquet", "UW": "ukidss__allwise.parquet"}
RADII = {"GU": 1.0, "GW": 2.0, "UW": 1.2}
CLASS_YSO = frozenset(("Class I", "Class I*", "Class I recovered", "Class II", "Class II TD"))
HUB_CELLS = ("C", "D")
AUDIT_CELLS = ("A", "B", "C", "D")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# ------------------------------------------------------------------------- frozen gate code, re-expressed

def position_gate(d: pd.DataFrame) -> pd.Series:
    """Identical logic to build_four_way_detection_ledgers.py line 14-16."""
    left = d.left_source_id.astype(str)
    right = d.right_source_id.astype(str)
    left_counts, right_counts = left.value_counts(), right.value_counts()
    return (
        d.mutual_nearest.fillna(False) & left.map(left_counts).eq(1) & right.map(right_counts).eq(1)
        & ~d.left_candidate_only_outside_ellipse.fillna(False) & ~d.right_candidate_only_outside_ellipse.fillna(False)
    )


def clean_proxy_mask(sub: pd.DataFrame, proxies: pd.DataFrame) -> np.ndarray:
    """The cell B/D G-W proxy gate: assessed in both bands and share36, share45 >= 0.8; unknown pairs fail."""
    keys = proxies[["glimpse_id", "wise_id", "proxy_assessment_status", "share36", "share45"]].copy()
    keys["glimpse_id"], keys["wise_id"] = keys["glimpse_id"].astype(str), keys["wise_id"].astype(str)
    if keys.duplicated(["glimpse_id", "wise_id"]).any():
        raise ValueError("duplicate proxy assessments; the frozen code treats duplicates as failing, not reproduced here")
    probe = pd.DataFrame({"glimpse_id": sub.left_source_id.astype(str).to_numpy(), "wise_id": sub.right_source_id.astype(str).to_numpy()})
    merged = probe.merge(keys, on=["glimpse_id", "wise_id"], how="left")
    ok = (merged["proxy_assessment_status"].eq("assessed_both_bands") & merged["share36"].ge(0.8) & merged["share45"].ge(0.8))
    return ok.fillna(False).to_numpy(dtype=bool)


def gated_edges(cell: str, candidates: dict[str, pd.DataFrame], proxies: pd.DataFrame | None) -> dict[str, set]:
    """Gated candidate edges per pair type, before the hub U-W deletion (lines 21-45 of the frozen script)."""
    edges = {}
    for code in ("GU", "GW", "UW"):
        d = candidates[code]
        sub = d[d.separation_arcsec <= RADII[code]].copy()
        pos = position_gate(sub)
        base = pos & ~sub.possible_blend.fillna(False)
        if code == "GU":
            gate = pos
        elif code == "GW":
            if cell in ("A", "C"):
                gate = base
            else:
                gate = pos & pd.Series(clean_proxy_mask(sub, proxies), index=sub.index)
        else:
            gate = base
        allowed = sub.loc[gate, ["left_source_id", "right_source_id"]]
        edges[code] = set(zip(allowed.left_source_id.astype(str), allowed.right_source_id.astype(str)))
    return edges


def hub_deletion(edges: dict[str, set]) -> set:
    """The U-W edges that survive the frozen hub rule (lines 47-49): neither end is already in a G-U / G-W edge."""
    linked_u = {u for _, u in edges["GU"]}
    linked_w = {w for _, w in edges["GW"]}
    return {(u, w) for u, w in edges["UW"] if u not in linked_u and w not in linked_w}


# ------------------------------------------------------------------------------------- graph handling

def node_edges(edges: dict[str, set]) -> list[tuple]:
    out = [((G, g), (U, u)) for g, u in edges["GU"]]
    out += [((G, g), (W, w)) for g, w in edges["GW"]]
    out += [((U, u), (W, w)) for u, w in edges["UW"]]
    return out


def components(pairs: list[tuple]) -> tuple[dict, list[list]]:
    """Connected components of an undirected edge list. Returns node -> component index, and node lists."""
    adjacency = defaultdict(set)
    for a, b in pairs:
        adjacency[a].add(b)
        adjacency[b].add(a)
    seen, index, groups = set(), {}, []
    for start in adjacency:
        if start in seen:
            continue
        stack, nodes = [start], []
        seen.add(start)
        while stack:
            q = stack.pop()
            nodes.append(q)
            for z in adjacency[q]:
                if z not in seen:
                    seen.add(z)
                    stack.append(z)
        for q in nodes:
            index[q] = len(groups)
        groups.append(nodes)
    return index, groups


def status_of(nodes: list, triplets: set) -> str:
    """accepted_multi / accepted_pair / held_unresolved exactly as in build_four_way_detection_ledgers.py."""
    surveys = [q[0] for q in nodes]
    ids = {s: i for s, i in nodes}
    triplet = (ids.get(G), ids.get(U), ids.get(W))
    if len(nodes) == 3 and len(set(surveys)) == 3 and triplet in triplets:
        return "accepted_multi"
    if len(nodes) == 2 and len(set(surveys)) == 2:
        return "accepted_pair"
    return "held_unresolved"


def group_id(cell: str, nodes: list) -> str:
    return f"{cell}_" + hashlib.sha1("|".join(sorted(f"{s}:{i}" for s, i in nodes)).encode()).hexdigest()[:16]


def entity_count(status: str, size: int) -> int:
    """Accepted groups are one merged entity; held members and unmatched singles are one entity per detection."""
    return 1 if status.startswith("accepted") else size


def analyse_edges(cell: str, edges: dict[str, set], triplets: set) -> dict:
    """Pre-deletion vs post-deletion components for one cell. Pure function of the gated edge sets."""
    kept_uw = hub_deletion(edges)
    deleted = sorted(edges["UW"] - kept_uw)
    post_edges = {"GU": edges["GU"], "GW": edges["GW"], "UW": kept_uw}
    pre_edges = {"GU": edges["GU"], "GW": edges["GW"], "UW": edges["UW"]}
    post_index, post_groups = components(node_edges(post_edges))
    pre_index, pre_groups = components(node_edges(pre_edges))
    linked_u = {u for _, u in edges["GU"]}
    linked_w = {w for _, w in edges["GW"]}
    g_of_u = defaultdict(set)
    for g, u in edges["GU"]:
        g_of_u[u].add(g)
    g_of_w = defaultdict(set)
    for g, w in edges["GW"]:
        g_of_w[w].add(g)

    def post_component(node):
        return post_index.get(node, ("singleton", node))

    classes = defaultdict(int)
    split_edges = []
    for u, w in deleted:
        triangle = bool(g_of_u.get(u, set()) & g_of_w.get(w, set()))
        splits = post_component((U, u)) != post_component((W, w))
        kind = ("U_has_GU" if u in linked_u else "") + ("+" if u in linked_u and w in linked_w else "") + ("W_has_GW" if w in linked_w else "")
        classes[(kind, "triangle" if triangle else "no_triangle", "splits" if splits else "stays_connected")] += 1
        if splits:
            split_edges.append((u, w, kind))
    split_pre = sorted({pre_index[(U, u)] for u, _, _ in split_edges})
    records = []
    for pre_id in split_pre:
        nodes = pre_groups[pre_id]
        pieces = {}
        for node in nodes:
            pieces.setdefault(post_component(node), []).append(node)
        piece_status = {key: (status_of(members, triplets) if len(members) > 1 else "unmatched_single") for key, members in pieces.items()}
        pre_status = status_of(nodes, triplets)
        surveys = sorted(q[0] for q in nodes)
        pre_entities = entity_count(pre_status, len(nodes))
        post_entities = sum(entity_count(s, len(pieces[k])) for k, s in piece_status.items())
        records.append({
            "cell": cell, "pre_group_id": group_id(cell, nodes), "nodes": len(nodes),
            "n_G": surveys.count(G), "n_U": surveys.count(U), "n_W": surveys.count(W),
            "pre_status": pre_status, "pieces": len(pieces),
            "piece_statuses": ";".join(sorted(piece_status.values())),
            "pieces_accepted_pair_or_multi": sum(s.startswith("accepted") for s in piece_status.values()),
            "pieces_held": sum(s == "held_unresolved" for s in piece_status.values()),
            "pieces_unmatched_single": sum(s == "unmatched_single" for s in piece_status.values()),
            "entities_pre": pre_entities, "entities_post": post_entities,
            "n_split_edges": sum(1 for u, w, _ in split_edges if pre_index[(U, u)] == pre_id),
            "node_ids": ";".join(f"{s}:{i}" for s, i in sorted(nodes)),
        })
    return {
        "kept_uw": kept_uw, "deleted_uw": deleted, "post_index": post_index, "post_groups": post_groups,
        "pre_groups": pre_groups, "edge_classes": dict(classes), "split_edges": split_edges, "records": records,
        "post_status": {node: status_of(post_groups[i], triplets) for node, i in post_index.items()},
    }


def reconstruction_vs_saved(cell: str, analysis: dict, saved: pd.DataFrame) -> dict:
    """Every grouped detection must carry the same status and group ID as the frozen accounting file."""
    mine = {}
    for nodes in analysis["post_groups"]:
        status, gid = status_of(nodes, analysis["_triplets"]), group_id(cell, nodes)
        for node in nodes:
            mine[node] = (status, gid)
    grouped = saved.loc[saved["terminal_status"].ne("unmatched_under_policy")]
    saved_map = {(s, str(i)): (t, g) for s, i, t, g in zip(grouped["survey"], grouped["source_id"], grouped["terminal_status"], grouped["group_id"])}
    only_mine = set(mine) - set(saved_map)
    only_saved = set(saved_map) - set(mine)
    different = [n for n in set(mine) & set(saved_map) if mine[n] != saved_map[n]]
    return {
        "reconstructed_grouped_detections": len(mine), "saved_grouped_detections": len(saved_map),
        "only_in_reconstruction": len(only_mine), "only_in_saved": len(only_saved),
        "status_or_group_id_differences": len(different), "exact_match": not (only_mine or only_saved or different),
    }


# ------------------------------------------------------------------------------------------- driver

def load_inputs(cell: str):
    candidates = {code: pd.read_parquet(MATCH / f"crossmatch/pairwise_match_candidates/{name}",
                                        columns=["left_source_id", "right_source_id", "separation_arcsec", "mutual_nearest", "possible_blend",
                                                 "left_candidate_only_outside_ellipse", "right_candidate_only_outside_ellipse"])
                  for code, name in PAIRFILE.items()}
    proxies = pd.read_parquet(MATCH / "archive/proxy_assessments.parquet") if cell in ("B", "D") else None
    trips = pd.read_parquet(MATCH / f"four_way/cell_{cell}_triplets.parquet")
    triplets = set(zip(trips.glimpse_id.astype(str), trips.ukidss_id.astype(str), trips.wise_id.astype(str)))
    saved = pd.read_parquet(MATCH / f"four_way/cell_{cell}_detection_accounting.parquet", columns=["survey", "source_id", "terminal_status", "group_id"])
    saved["source_id"] = saved["source_id"].astype(str)
    return candidates, proxies, triplets, saved


def native_yso_nodes() -> set:
    native = pd.read_parquet(UPSTREAM_OUT / "native_classifications.parquet", columns=["survey", "source_id", "label"])
    native = native.loc[native["label"].isin(CLASS_YSO)]
    return set(zip(native["survey"], native["source_id"].astype(str)))


def hypothetical_restore(yso: pd.DataFrame, links: pd.DataFrame, stats: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Presence/class effect if the deleted U-W edges were kept (computed only; nothing is applied).

    With the U-W edges kept, each disconnected chain is a three-member held_unresolved group, whose members
    are native entities that are not count-eligible. The count-eligible native Class I/II entities of the
    disconnected components would therefore leave N_I / N_II of every clump they link to.
    """
    eligible = yso.loc[yso["count_eligible_now"] & yso["entity_label"].isin(CLASS_YSO)] if len(yso) else yso
    if not len(eligible):
        return {"count_eligible_native_class_I_II_entities_that_would_become_held": 0, "clumps_affected": 0,
                "presence_1_to_null": 0, "presence_unchanged_still_positive": 0, "clumps_losing_defined_mean_binary_class": 0}
    rows = links.loc[links["entity_id"].isin(eligible["entity_id"])].merge(eligible[["entity_id"]].drop_duplicates(), on="entity_id")
    removed = rows.groupby("clump_id").size()
    table = stats.reindex(removed.index)[["N_YSO"]].copy()
    table["removed"] = removed
    table["N_YSO_hyp"] = table["N_YSO"] - table["removed"]
    if (table["N_YSO_hyp"] < 0).any():
        raise ValueError("more eligible entities removed than a clump counts")
    before = labels["has_detected_yso"].reindex(table.index)
    after_positive = table["N_YSO_hyp"] >= 1
    return {
        "count_eligible_native_class_I_II_entities_that_would_become_held": int(eligible["entity_id"].nunique()),
        "clumps_affected": int(len(table)),
        "v3_1_label_of_affected_clumps": before.map(lambda v: "null" if pd.isna(v) else str(int(v))).value_counts().to_dict(),
        "presence_1_to_null": int((before.eq(1) & ~after_positive).sum()),
        "presence_unchanged_still_positive": int((before.eq(1) & after_positive).sum()),
        "clumps_losing_defined_mean_binary_class": int((~after_positive).sum()),
        "clumps_with_changed_N_YSO_but_still_defined": int(after_positive.sum()),
    }


def run_cell(cell: str, yso_nodes: set) -> tuple[dict, pd.DataFrame]:
    candidates, proxies, triplets, saved = load_inputs(cell)
    edges = gated_edges(cell, candidates, proxies)
    del candidates
    analysis = analyse_edges(cell, edges, triplets)
    analysis["_triplets"] = triplets
    receipt = reconstruction_vs_saved(cell, analysis, saved)
    if not receipt["exact_match"]:
        raise ValueError(f"Cell {cell}: reconstruction does not reproduce the frozen accounting: {receipt}")
    detections = pd.read_parquet(UPSTREAM_OUT / f"cell_{cell}_detection_labels.parquet",
                                 columns=["survey", "source_id", "entity_id", "label", "count_eligible", "terminal_status", "has_in_radius_candidate"])
    detections["source_id"] = detections["source_id"].astype(str)
    links = pd.read_parquet(UPSTREAM_OUT / f"cell_{cell}_entity_clump_links.parquet")
    links["clump_id"] = links["clump_id"].astype(str)
    records = pd.DataFrame(analysis["records"])
    split_nodes = set()
    node_to_record = {}
    for rec in analysis["records"]:
        for token in rec["node_ids"].split(";"):
            survey, _, source = token.partition(":")
            split_nodes.add((survey, source))
            node_to_record[(survey, source)] = rec["pre_group_id"]
    affected_yso = {node for node in split_nodes if node in yso_nodes}
    keyed = detections.set_index(["survey", "source_id"])
    rows = []
    for node in sorted(affected_yso):
        row = keyed.loc[node]
        rows.append({"survey": node[0], "source_id": node[1], "pre_group_id": node_to_record[node], "entity_id": row["entity_id"],
                     "entity_label": row["label"], "count_eligible_now": bool(row["count_eligible"]), "terminal_status_now": row["terminal_status"]})
    yso = pd.DataFrame(rows)
    clumps = set(links.loc[links["entity_id"].isin(yso["entity_id"]), "clump_id"]) if len(yso) else set()
    pre_status_by_group = records.set_index("pre_group_id")["pre_status"].to_dict() if len(records) else {}
    if len(yso):
        yso["pre_status_if_uw_kept"] = yso["pre_group_id"].map(pre_status_by_group)
    stats = pd.read_csv(EVO_OUT / f"cell_{cell}_primary_clump_stats.csv", usecols=["clump_id", "N_YSO"], dtype={"clump_id": "string"})
    stats["clump_id"] = stats["clump_id"].astype(str)
    labels = pd.read_csv(V31_OUT / f"cell_{cell}_presence_labels.csv", usecols=["clump_id", "has_detected_yso"], dtype={"clump_id": "string"})
    labels["clump_id"] = labels["clump_id"].astype(str)
    restore = hypothetical_restore(yso, links, stats.set_index("clump_id"), labels.set_index("clump_id"))
    deleted = analysis["deleted_uw"]
    classes = {" | ".join(k): v for k, v in sorted(analysis["edge_classes"].items())}
    split_kinds = defaultdict(int)
    for _, _, kind in analysis["split_edges"]:
        split_kinds[kind] += 1
    summary = {
        "cell": cell,
        "gated_edges": {code: len(edges[code]) for code in ("GU", "GW", "UW")},
        "uw_edges_kept_after_hub_rule": len(analysis["kept_uw"]),
        "uw_edges_deleted_by_hub_rule": len(deleted),
        "reconstruction_vs_frozen_accounting": receipt,
        "deleted_uw_edge_classes": classes,
        "deleted_edges_that_stay_connected_through_other_edges": sum(v for k, v in analysis["edge_classes"].items() if k[2] == "stays_connected"),
        "deleted_edges_that_disconnect": len(analysis["split_edges"]),
        "disconnecting_edges_by_end_in_hub": dict(split_kinds),
        "components_disconnected": int(len(records)),
        "pre_status_of_disconnected_components": records["pre_status"].value_counts().to_dict() if len(records) else {},
        "pre_component_size_distribution": records["nodes"].value_counts().sort_index().to_dict() if len(records) else {},
        "pre_component_composition": (records.groupby(["n_G", "n_U", "n_W"]).size().rename("components").reset_index().to_dict("records") if len(records) else []),
        "post_deletion_pieces": int(records["pieces"].sum()) if len(records) else 0,
        "extra_connected_groups_created_by_deletion": int((records["pieces"] - 1).sum()) if len(records) else 0,
        "piece_status_counts": {
            "accepted_pair_or_multi": int(records["pieces_accepted_pair_or_multi"].sum()) if len(records) else 0,
            "held_unresolved": int(records["pieces_held"].sum()) if len(records) else 0,
            "unmatched_single": int(records["pieces_unmatched_single"].sum()) if len(records) else 0,
        },
        "entities_if_uw_edges_were_kept": int(records["entities_pre"].sum()) if len(records) else 0,
        "entities_after_deletion_as_run": int(records["entities_post"].sum()) if len(records) else 0,
        "extra_entities_created_by_deletion": int((records["entities_post"] - records["entities_pre"]).sum()) if len(records) else 0,
        "detections_in_disconnected_components": len(split_nodes),
        "native_class_I_II_detections_in_disconnected_components": len(affected_yso),
        "native_class_I_II_by_survey": yso["survey"].value_counts().to_dict() if len(yso) else {},
        "native_yso_count_eligible_now": int(yso["count_eligible_now"].sum()) if len(yso) else 0,
        "native_yso_terminal_status_now": yso["terminal_status_now"].value_counts().to_dict() if len(yso) else {},
        "native_yso_pre_status_if_uw_kept": yso["pre_status_if_uw_kept"].value_counts().to_dict() if len(yso) else {},
        "clumps_linked_to_affected_native_yso_entities": len(clumps),
        "hypothetical_restore_uw_edges": restore,
    }
    return summary, records, yso


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", default="CD")
    args = parser.parse_args()
    cells = tuple(dict.fromkeys(args.cells.upper()))
    if any(c not in AUDIT_CELLS for c in cells):
        parser.error("--cells must use A-D")
    OUT.mkdir(parents=True, exist_ok=True)
    yso_nodes = native_yso_nodes()
    summaries = {}
    for cell in cells:
        summary, records, yso = run_cell(cell, yso_nodes)
        summaries[cell] = summary
        records.to_csv(OUT / f"p4_disconnected_components_cell_{cell}.csv", index=False)
        yso.to_csv(OUT / f"p4_native_yso_in_disconnected_components_cell_{cell}.csv", index=False)
        print(f"P4 cell {cell}: deleted UW edges {summary['uw_edges_deleted_by_hub_rule']}, disconnecting "
              f"{summary['deleted_edges_that_disconnect']}, components {summary['components_disconnected']}, "
              f"native YSOs {summary['native_class_I_II_detections_in_disconnected_components']}", flush=True)
    result = {
        "scope": "read-only reconstruction of build_four_way_detection_ledgers.py lines 46-49; no upstream file changed",
        "hub_deletion_rule": "UW edge kept only if its UKIDSS end has no G-U edge and its AllWISE end has no G-W edge (cells C and D)",
        "cells": summaries,
    }
    (OUT / "p4_uw_edge_deletion_summary.json").write_text(json.dumps(jsonable(result), indent=2, allow_nan=False) + "\n")
    script = Path(__file__).resolve()
    provenance = {
        "script": str(script.relative_to(ROOT)), "script_sha256": sha256(script), "python": sys.version, "platform": platform.platform(),
        "pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__,
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sorted(
            [MATCH / f"crossmatch/pairwise_match_candidates/{n}" for n in PAIRFILE.values()]
            + [MATCH / "archive/proxy_assessments.parquet", MATCH / "scripts/build_four_way_detection_ledgers.py"]
            + [MATCH / f"four_way/cell_{c}_{k}.parquet" for c in cells for k in ("triplets", "detection_accounting")]
            + [UPSTREAM_OUT / f"cell_{c}_{k}.parquet" for c in cells for k in ("detection_labels", "entity_clump_links")]
            + [UPSTREAM_OUT / "native_classifications.parquet"]
            + [EVO_OUT / f"cell_{c}_primary_clump_stats.csv" for c in cells]
            + [V31_OUT / f"cell_{c}_presence_labels.csv" for c in cells]
        )},
        "test_partition_files_read": [],
    }
    (OUT / "p4_provenance.json").write_text(json.dumps(jsonable(provenance), indent=2) + "\n")
    print("P4 diagnostics complete.", flush=True)


if __name__ == "__main__":
    main()
