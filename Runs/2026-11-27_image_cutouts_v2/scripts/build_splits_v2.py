#!/usr/bin/env python3
"""Step 3: spatial splits on the new 150" footprint, for samples A, B and C and training buffers 0 / 1 / 5 arcmin.

This is ``Runs/2026-11-15_spatial_datasets_v1/scripts/build_splits.py`` re-run with the new support bounds.  The
functions of that script are IMPORTED (loaded by path, never modified) and called with the same inputs:

* section rule ``assign_section`` (validation [10,17), train [17,47), test [47,60]);
* ``support_within_section``: the whole conservative support must lie in the centre's section (here the new support
  is the 150" square + 29.7" interpolation guard, spec v1 s9, from ``cutout_manifest.csv``);
* shared-identity component screen: ``build_components`` over the four final cell A-D entity-to-clump link tables and
  the G3 source-to-clump association table (the same files build_splits.py reads); ``crossing_component_ids``;
* training buffers 0 / 1 / 5 arcmin: ``distance_to_train_boundary_arcmin`` (exact cross-track distance from the
  conservative support box to the l = 17 / 47 meridians, most conservative latitude) and ``included_for_buffer``
  (buffers remove TRAINING rows only; validation and test are fixed across buffers).

What differs from build_splits.py: the support bounds (new footprint), and the image-coverage criterion, which is the
sample's rule (A: every band complete in a single map; B: v1.1 option B; C: every clump passing section support;
freeze record).  The master and partition exports are slim: identifiers, section, flags, distance, component ids,
reasons and the cutout pointer.  They carry NO labels, so no test label is copied into any split file.

Outputs in ``outputs/splits``: master_split_v2.csv, {A,B,C}/{train,validation,test}_buffer_{0,1,5}arcmin.csv,
component_check.json (rebuilt components vs the November ``component_members.csv``), split_counts.json,
split_differences.json, split_membership_changes.csv, verification.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import cutouts_v2_lib as C

L, O = C.L, C.O
ROOT = C.ROOT
SPATIAL = ROOT / "Runs/2026-11-15_spatial_datasets_v1"
BS_PATH = SPATIAL / "scripts/build_splits.py"
SAMPLES, PARTS, BUFFERS = C.SAMPLES, C.PARTS, C.BUFFERS
COVERAGE_COLUMN = {"A": "strict_coverage", "B": "B_coverage", "C": "C_fillable"}

# Counts stated in the freeze record (zero-buffer set, "provisional"; train / validation / test)
FREEZE_COUNTS = {"B": (11199, 2834, 3429), "A": (11152, 2802, 3425), "C": (11201, 2840, 3429)}
# Option B README, all 17,596 parents (section support only changes nothing else)
OPTION_B_ALL_PARENTS = {"A": (11152, 2802, 3425), "B": (11201, 2834, 3429), "C": (11227, 2858, 3432)}


def load_bs():
    spec = importlib.util.spec_from_file_location("v1_build_splits", BS_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v1_build_splits"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_master(BS, man: pd.DataFrame, verbose=print) -> tuple:
    """Return (master, component_summary).  ``man`` is cutout_manifest.csv."""
    parent = BS.load_parent()                     # parent-table order, string clump_id (same function as v1)
    keep = ["clump_id", "pmw_glon_deg", "pmw_glat_deg"]
    master = parent[keep].copy()
    m = man.assign(clump_id=man.clump_id.astype(str))
    sup = m[["clump_id", "support_glon_min", "support_glon_max", "support_glat_min", "support_glat_max",
             "cutout_file", "row", "sample", "section_support_pass", "strict_coverage", "B_coverage", "C_fillable",
             "reason_A", "reason_B", "reason_C"]].rename(columns={
        "support_glon_min": "support_glon_min_deg", "support_glon_max": "support_glon_max_deg",
        "support_glat_min": "support_glat_min_deg", "support_glat_max": "support_glat_max_deg",
        "row": "array_row", "section_support_pass": "section_support_pass_manifest"})
    master = master.merge(sup, on="clump_id", how="left", validate="one_to_one")
    if master.support_glon_min_deg.isna().any():
        raise ValueError("manifest does not cover every parent")
    # shared-identity components, exactly as build_splits.py main() does it (same inputs)
    link_frames, link_files = [], {}
    for cell in "ABCD":
        p = BS.V2 / f"cell_{cell}_entity_clump_links.parquet"
        link_frames.append(pd.read_parquet(p, columns=["entity_id", "clump_id"]))
        link_files[str(p.relative_to(ROOT))] = BS.source_hash(p)
    assoc = pd.read_parquet(BS.G3, columns=["designation", "clump_id", "survey", "sourceID"])
    cid, csize, identity_summary = BS.build_components(master.clump_id, link_frames, assoc)
    master["shared_entity_component_id"] = master.clump_id.map(cid)
    master["shared_entity_component_size"] = master.clump_id.map(csize)
    master["spatial_section"] = master.pmw_glon_deg.map(BS.assign_section)
    master["support_not_within_assigned_section"] = ~master.apply(BS.support_within_section, axis=1)
    crossing = BS.crossing_component_ids(master.shared_entity_component_id, master.spatial_section)
    master["shared_identity_crosses_sections"] = master.shared_entity_component_id.isin(crossing)
    master["inside_requested_longitude_range"] = master.spatial_section.ne("outside")
    train = master[master.spatial_section.eq("train")]
    dist = {r.clump_id: BS.distance_to_train_boundary_arcmin(r) for _, r in train.iterrows()}
    master["distance_to_nearest_section_boundary_arcmin"] = master.clump_id.map(dist)
    for S in SAMPLES:
        cov = master[COVERAGE_COLUMN[S]].astype(bool)
        base = (master.inside_requested_longitude_range & ~master.support_not_within_assigned_section
                & ~master.shared_identity_crosses_sections & cov)
        master[f"base_included_{S}"] = base
        reason = pd.Series("", index=master.index, dtype=object)
        for mask, token in [(master.spatial_section.eq("outside"), "outside_requested_longitude_range"),
                            (master.support_not_within_assigned_section, "support_not_within_assigned_section"),
                            (master.shared_identity_crosses_sections, "shared_identity_component_crosses_sections"),
                            (~cov, f"image_coverage_rule_{S}_not_met")]:
            reason[mask] = reason[mask].map(lambda x, t=token: f"{x};{t}" if x else t)
        master[f"base_exclusion_reason_{S}"] = reason
        for b in BUFFERS:
            flag = f"included_{S}_buffer_{b}arcmin"
            rc = f"exclusion_reason_{S}_buffer_{b}arcmin"
            master[rc] = reason
            if b:
                near = master.spatial_section.eq("train") & master["distance_to_nearest_section_boundary_arcmin"].le(b)
                master.loc[near, rc] = master.loc[near, rc].map(lambda x, b=b: f"{x};within_{b}arcmin_buffer" if x else f"within_{b}arcmin_buffer")
            master[flag] = [BS.included_for_buffer(s, bool(ok), float(d) if pd.notna(d) else float("nan"), b)
                            for s, ok, d in zip(master.spatial_section, base, master.distance_to_nearest_section_boundary_arcmin)]
            vt = master.spatial_section.isin(["validation", "test"])
            master.loc[vt, rc] = reason[vt]
            master.loc[master.spatial_section.eq("train") & master[flag], rc] = ""
    summary = {"identity_scope": identity_summary, "crossing_components": len(crossing),
               "crossing_rows": int(master.shared_identity_crosses_sections.sum()), "link_file_sha256": link_files}
    return master, summary


def export_columns(master: pd.DataFrame, S: str) -> list:
    return ["clump_id", "array_row", "spatial_section", "sample", "pmw_glon_deg", "pmw_glat_deg",
            "shared_entity_component_id", "shared_identity_crosses_sections",
            "distance_to_nearest_section_boundary_arcmin", "support_glon_min_deg", "support_glon_max_deg",
            "support_glat_min_deg", "support_glat_max_deg", "cutout_file", f"base_included_{S}"]


def write_exports(master: pd.DataFrame, out: Path) -> dict:
    counts = {}
    for S in SAMPLES:
        d = out / S
        d.mkdir(parents=True, exist_ok=True)
        counts[S] = {}
        for b in BUFFERS:
            counts[S][str(b)] = {}
            for part in PARTS:
                sel = master[(master.spatial_section == part) & master[f"included_{S}_buffer_{b}arcmin"]]
                O.atomic_to_csv(sel[export_columns(master, S)], d / f"{part}_buffer_{b}arcmin.csv")
                counts[S][str(b)][part] = int(len(sel))
            counts[S][str(b)]["total"] = int(sum(counts[S][str(b)][p] for p in PARTS))
    return counts


def read_november_flags() -> pd.DataFrame:
    """November (v1 spatial) include flags only: no label column is read."""
    cols = ["clump_id", "spatial_section", "base_included", "all_five_band_coverage", "support_not_within_assigned_section",
            "distance_to_nearest_section_boundary_arcmin", "included_buffer_0arcmin", "included_buffer_1arcmin",
            "included_buffer_5arcmin", "exclusion_reason_buffer_0arcmin", "exclusion_reason_buffer_1arcmin",
            "exclusion_reason_buffer_5arcmin"]
    nov = pd.read_csv(SPATIAL / "outputs/master_spatial_catalogue.csv", usecols=cols, dtype={"clump_id": "string"})
    return nov.rename(columns={c: f"nov_{c}" for c in cols if c not in ("clump_id",)})


def verify(master: pd.DataFrame, counts: dict, out: Path) -> dict:
    """Invariants of build_splits.py / verify_exports.py (adapted to the slim exports)."""
    res = {"checks": {}}
    ok_all = True

    def rec(name, ok, detail=None):
        nonlocal ok_all
        res["checks"][name] = {"pass": bool(ok), **({"detail": detail} if detail is not None and not ok else {})}
        ok_all &= bool(ok)

    sets = {}
    for S in SAMPLES:
        sets[S] = {}
        for b in BUFFERS:
            sets[S][b] = {}
            for part in PARTS:
                f = pd.read_csv(out / S / f"{part}_buffer_{b}arcmin.csv", dtype={"clump_id": "string"})
                sets[S][b][part] = f.clump_id.tolist()
    rec("export_ids_unique_within_file", all(len(v) == len(set(v)) for S in sets for b in sets[S] for v in sets[S][b].values()))
    rec("no_overlap_between_partitions", all(not (set(sets[S][b]["train"]) & set(sets[S][b]["validation"])
                                                  or set(sets[S][b]["train"]) & set(sets[S][b]["test"])
                                                  or set(sets[S][b]["validation"]) & set(sets[S][b]["test"]))
                                             for S in SAMPLES for b in BUFFERS))
    rec("validation_test_fixed_across_buffers", all(sets[S][b][p] == sets[S][0][p] for S in SAMPLES for b in (1, 5)
                                                    for p in ("validation", "test")))
    rec("train_nested_5_in_1_in_0", all(set(sets[S][5]["train"]) <= set(sets[S][1]["train"]) <= set(sets[S][0]["train"])
                                         for S in SAMPLES))
    rec("samples_nested_A_in_B_in_C", all(set(sets["A"][b][p]) <= set(sets["B"][b][p]) <= set(sets["C"][b][p])
                                          for b in BUFFERS for p in PARTS))
    mi = master.set_index("clump_id")
    rec("exports_equal_master_flags", all(
        sets[S][b][p] == master.loc[master.spatial_section.eq(p) & master[f"included_{S}_buffer_{b}arcmin"], "clump_id"].tolist()
        for S in SAMPLES for b in BUFFERS for p in PARTS))
    rec("no_crossing_component_exported", not any(
        mi.loc[v, "shared_identity_crosses_sections"].any() for S in sets for b in sets[S] for v in sets[S][b].values()))
    rec("exported_rows_satisfy_sample_rule_and_support", all(
        mi.loc[v, COVERAGE_COLUMN[S]].all() and (~mi.loc[v, "support_not_within_assigned_section"]).all()
        for S in sets for b in sets[S] for v in sets[S][b].values()))
    rec("section_support_pass_matches_manifest", bool((master.support_not_within_assigned_section.to_numpy()
                                                       == ~master.section_support_pass_manifest.astype(bool).to_numpy()).all()))
    rec("train_buffer_distance_rule", all(
        (mi.loc[sets[S][b]["train"], "distance_to_nearest_section_boundary_arcmin"] > b).all() for S in SAMPLES for b in (1, 5)))
    rec("counts_match_files", all(counts[S][str(b)][p] == len(sets[S][b][p]) for S in SAMPLES for b in BUFFERS for p in PARTS))
    res["passed"] = ok_all
    return res


def differences(master: pd.DataFrame, counts: dict, nov: pd.DataFrame) -> tuple:
    """Counts against the freeze record, option B and the November buffers; membership changes per clump."""
    d = master.merge(nov, on="clump_id", how="left")
    out = {"freeze_record_zero_buffer_counts": {}, "option_b_all_parents_counts": {}, "november_counts_by_buffer": {},
           "membership_changes_vs_november": {}, "buffer_counts_new_vs_november": {}}
    for S in SAMPLES:
        new0 = tuple(counts[S]["0"][p] for p in PARTS)
        out["freeze_record_zero_buffer_counts"][S] = {
            "freeze": dict(zip(PARTS, FREEZE_COUNTS[S])), "new_buffer_0": dict(zip(PARTS, new0)),
            "difference": dict(zip(PARTS, [a - b for a, b in zip(new0, FREEZE_COUNTS[S])]))}
        out["option_b_all_parents_counts"][S] = {
            "option_b_readme": dict(zip(PARTS, OPTION_B_ALL_PARENTS[S])), "new_buffer_0": dict(zip(PARTS, new0)),
            "difference": dict(zip(PARTS, [a - b for a, b in zip(new0, OPTION_B_ALL_PARENTS[S])]))}
    nov_counts = {}
    for b in BUFFERS:
        nov_counts[str(b)] = {p: int((d.nov_spatial_section.eq(p) & d[f"nov_included_buffer_{b}arcmin"].fillna(False)).sum())
                              for p in PARTS}
    out["november_counts_by_buffer"] = nov_counts
    for S in SAMPLES:
        out["buffer_counts_new_vs_november"][S] = {
            str(b): {p: {"new": counts[S][str(b)][p], "november": nov_counts[str(b)][p],
                         "difference": counts[S][str(b)][p] - nov_counts[str(b)][p]} for p in PARTS}
            for b in BUFFERS}
    rows = []
    for S in SAMPLES:
        for b in BUFFERS:
            new = d[f"included_{S}_buffer_{b}arcmin"].astype(bool)
            old = d[f"nov_included_buffer_{b}arcmin"].fillna(False).astype(bool)
            ch = d[new != old]
            for r in ch.itertuples():
                rows.append({"sample": S, "buffer_arcmin": b, "clump_id": r.clump_id, "section": r.spatial_section,
                             "change": "added_vs_november" if getattr(r, f"included_{S}_buffer_{b}arcmin") else "dropped_vs_november",
                             "new_reason": getattr(r, f"exclusion_reason_{S}_buffer_{b}arcmin") or "included",
                             "november_reason": getattr(r, f"nov_exclusion_reason_buffer_{b}arcmin") or "included",
                             "reason_A": r.reason_A, "reason_B": r.reason_B, "reason_C": r.reason_C,
                             "distance_new_arcmin": r.distance_to_nearest_section_boundary_arcmin,
                             "distance_nov_arcmin": r.nov_distance_to_nearest_section_boundary_arcmin})
    ch = pd.DataFrame(rows)
    if len(ch):
        summ = (ch.groupby(["sample", "buffer_arcmin", "section", "change"]).size().rename("n").reset_index())
        out["membership_changes_vs_november"] = summ.to_dict("records")
    return out, ch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs")
    args = ap.parse_args()
    out = args.out_dir / "splits"
    out.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "progress").mkdir(parents=True, exist_ok=True)
    logf = open(args.out_dir / "progress" / "build_splits.log", "a")
    log = lambda m: C.log_line(logf, m)  # noqa: E731
    t0 = time.time()
    BS = load_bs()
    man = pd.read_csv(args.out_dir / "cutout_manifest.csv", float_precision="round_trip")   # exact float parse (support bounds)
    log("building master (components rebuilt with the build_splits.py functions)")
    master, comp = build_master(BS, man)
    # components must equal the November component_members.csv (same inputs, same code)
    cm = pd.read_csv(SPATIAL / "outputs/component_members.csv", dtype={"clump_id": "string", "shared_entity_component_id": "string"})
    cm = cm.set_index("clump_id").loc[master.clump_id]
    same_id = (cm.shared_entity_component_id.to_numpy() == master.shared_entity_component_id.to_numpy()).all()
    same_size = (cm.shared_entity_component_size.to_numpy() == master.shared_entity_component_size.to_numpy()).all()
    same_cross = (cm.shared_identity_crosses_sections.astype(bool).to_numpy() == master.shared_identity_crosses_sections.to_numpy()).all()
    comp.update({"equals_november_component_members": {"component_id": bool(same_id), "component_size": bool(same_size),
                                                       "crosses_sections": bool(same_cross)},
                 "november_component_members_sha256": BS.source_hash(SPATIAL / "outputs/component_members.csv")})
    C.atomic_write_json(out / "component_check.json", comp)
    log(f"components: {comp['identity_scope']}; equal to November: {comp['equals_november_component_members']}")
    O.atomic_to_csv(master, out / "master_split_v2.csv")
    counts = write_exports(master, out)
    nov = read_november_flags()
    diff, changes = differences(master, counts, nov)
    O.atomic_to_csv(changes, out / "split_membership_changes.csv")
    C.atomic_write_json(out / "split_counts.json", {"counts_by_sample_buffer_partition": counts,
                                                    "section_counts_all_parents": master.spatial_section.value_counts().to_dict(),
                                                    "exclusion_reason_counts": {
                                                        S: {str(b): master.loc[master.spatial_section.eq("train"),
                                                                               f"exclusion_reason_{S}_buffer_{b}arcmin"].value_counts().to_dict()
                                                            for b in BUFFERS} for S in SAMPLES}})
    C.atomic_write_json(out / "split_differences.json", diff)
    ver = verify(master, counts, out)
    ver["components_equal_november"] = comp["equals_november_component_members"]
    C.atomic_write_json(out / "verification.json", ver)
    log(f"splits written; verification passed={ver['passed']}; elapsed {time.time() - t0:.0f} s")
    for S in SAMPLES:
        log(f"  {S}: " + "; ".join(f"buffer {b}: " + "/".join(str(counts[S][str(b)][p]) for p in PARTS) for b in BUFFERS))
    if not ver["passed"]:
        raise SystemExit("split verification failed")
    logf.close()


if __name__ == "__main__":
    main()
