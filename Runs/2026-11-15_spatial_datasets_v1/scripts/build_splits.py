#!/usr/bin/env python3
"""Build leakage-aware spatial catalogue splits; no model fitting occurs here."""
from __future__ import annotations

import argparse
from collections import Counter
import functools
import hashlib
import importlib.metadata
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "Runs/2026-11-15_spatial_datasets_v1"
PARENT = ROOT / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv"
ELIA = ROOT / "Maps & Catalog/Catalogs/Hi-GAL 360º physical properties (Elia 2021)/higal-elia-2021.csv"
LABEL_DIR = ROOT / "Runs/2026-11-10_presence_label_v3/outputs"
G3 = ROOT / "Runs/2026-10-22_g3_matching_policy_validation_v1/crossmatch/source_clump_associations.parquet"
V2 = ROOT / "Runs/2026-10-25_yso_classification_v2/outputs"
BOUNDS = [10.0, 17.0, 47.0, 60.0]
BUFFER_ARCMIN = (0, 1, 5)


class UnionFind:
    def __init__(self, values: Iterable[str]):
        self.parent = {str(v): str(v) for v in values}
        self.rank = {str(v): 0 for v in values}

    def find(self, x: str) -> str:
        x = str(x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        a, b = self.find(str(a)), self.find(str(b))
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def assign_section(lon: float) -> str:
    """Exact center rules: validation [10,17), train [17,47), test [47,60]."""
    if not np.isfinite(lon):
        return "outside"
    if 10 <= lon < 17:
        return "validation"
    if 17 <= lon < 47:
        return "train"
    if 47 <= lon <= 60:
        return "test"
    return "outside"


def support_within_section(row: pd.Series) -> bool:
    """Require the full conservative image support to lie in its center section."""
    lon_min, lon_max = row.get("support_glon_min_deg", np.nan), row.get("support_glon_max_deg", np.nan)
    lat_min, lat_max = row.get("support_glat_min_deg", np.nan), row.get("support_glat_max_deg", np.nan)
    if not all(np.isfinite(v) for v in (lon_min, lon_max, lat_min, lat_max)) or lon_min > lon_max or lat_min > lat_max:
        return False
    bounds = {"validation": (10.0, 17.0, False), "train": (17.0, 47.0, False), "test": (47.0, 60.0, True)}
    section = row.get("spatial_section")
    if section not in bounds:
        return False
    lo, hi, include_hi = bounds[section]
    return float(lon_min) >= lo and (float(lon_max) <= hi if include_hi else float(lon_max) < hi)


def distance_to_train_boundary_arcmin(row: pd.Series) -> float:
    """Minimum angular distance from a training support box to meridians 17/47.

    Exact cross-track spherical point-to-meridian separation is evaluated at
    the most conservative support latitude (largest |b|), with longitude from
    the nearest support edge. Section checks ensure support does not cross it.
    """
    lo, hi, b0, b1 = (row.get(k, np.nan) for k in ("support_glon_min_deg", "support_glon_max_deg", "support_glat_min_deg", "support_glat_max_deg"))
    if not all(np.isfinite(v) for v in (lo, hi, b0, b1)):
        return float("nan")
    dlon = min(max(0.0, float(lo) - 17.0), max(0.0, 47.0 - float(hi)))
    lat = math.radians(max(abs(float(b0)), abs(float(b1))))
    delta = math.radians(dlon)
    sep = math.asin(min(1.0, abs(math.cos(lat) * math.sin(delta))))
    return math.degrees(sep) * 60.0


def included_for_buffer(section: str, base_included: bool, nearest_boundary_arcmin: float, buffer_arcmin: float) -> bool:
    """Apply a section-boundary buffer to training records only."""
    if not base_included:
        return False
    if section != "train":
        return True
    if buffer_arcmin <= 0:
        return True
    return nearest_boundary_arcmin > buffer_arcmin


def crossing_component_ids(component_ids: pd.Series, sections: pd.Series) -> set[str]:
    """Return components represented in more than one in-range section."""
    frame = pd.DataFrame({"component": component_ids.astype(str), "section": sections.astype(str)})
    section_sets = frame.groupby("component").section.agg(lambda x: set(x) - {"outside"})
    return {str(k) for k, values in section_sets.items() if len(values) > 1}


def _groups_to_union(uf: UnionFind, frame: pd.DataFrame, group_col: str, clump_col: str = "clump_id") -> int:
    """Union clumps sharing an entity/source key; return number of groups used."""
    n_groups = 0
    pairs = frame[[group_col, clump_col]].dropna().drop_duplicates()
    pairs = pairs.loc[pairs[group_col].duplicated(keep=False)]
    for _, group in pairs.groupby(group_col, sort=False):
        ids = group[clump_col].astype(str).unique()
        if len(ids) > 1:
            n_groups += 1
            first = ids[0]
            for other in ids[1:]:
                uf.union(first, other)
    return n_groups


def build_components(parent_ids: Iterable[str], link_frames: Iterable[pd.DataFrame], assoc: pd.DataFrame) -> tuple[dict[str, str], dict[str, int], dict]:
    """Build conservative connected components from final entities and source associations."""
    ids = [str(x) for x in parent_ids]
    idset = set(ids)
    uf = UnionFind(ids)
    entity_groups = source_groups = 0
    for links in link_frames:
        x = links[["entity_id", "clump_id"]].copy()
        x["clump_id"] = x.clump_id.astype(str)
        x = x[x.clump_id.isin(idset)]
        entity_groups += _groups_to_union(uf, x, "entity_id")
    a = assoc.copy()
    a["clump_id"] = a.clump_id.astype(str)
    a = a[a.clump_id.isin(idset)]
    # G3's source table has survey-native designation (GLIMPSE/AllWISE) and
    # sourceID (UKIDSS). Never equate IDs across surveys.
    a["source_key"] = a["designation"].astype("string")
    is_ukidss = a.survey.eq("UKIDSS GPS DR8")
    # Mirrors the authoritative v2 pipeline normalization. sourceID values fit
    # exactly in float64 here, then are cast through int64 before stringifying.
    a.loc[is_ukidss, "source_key"] = a.loc[is_ukidss, "sourceID"].astype("int64").astype("string")
    a["identity_key"] = a["survey"].astype("string") + "::" + a["source_key"].astype("string")
    a = a[a.source_key.notna() & ~a.source_key.astype(str).str.strip().isin(["", "nan", "<NA>"])]
    source_groups = _groups_to_union(uf, a, "identity_key")
    members: dict[str, list[str]] = {}
    for x in ids:
        members.setdefault(uf.find(x), []).append(x)
    # Stable, human-readable ID independent of union-find traversal order.
    component_id, component_size = {}, {}
    for items in members.values():
        ordered = sorted(items, key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else s))
        cid = ordered[0]
        for x in items:
            component_id[x] = cid
            component_size[x] = len(items)
    return component_id, component_size, {"entity_shared_groups": entity_groups, "source_shared_groups": source_groups,
        "components": len(members), "multi_clump_components": sum(len(x) > 1 for x in members.values()),
        "largest_component_size": max(map(len, members.values()), default=0)}


@functools.lru_cache(maxsize=None)
def source_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def descriptive_counts(series: pd.Series) -> dict[str, int]:
    """Count label values without collapsing nulls or rendering integer floats as 1.0."""
    counts: Counter[str] = Counter()
    for value in series:
        if pd.isna(value):
            key = "<null>"
        elif isinstance(value, (float, np.floating)) and float(value).is_integer():
            key = str(int(value))
        else:
            key = str(value)
        counts[key] += 1
    return dict(counts)


def as_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def has_full_image_coverage(row: pd.Series) -> bool:
    if not as_bool(row.get("all5valid", False)):
        return False
    band_cols = [f"valid_{wave}um" for wave in (70, 160, 250, 350, 500)]
    if all(c in row.index for c in band_cols) and not all(as_bool(row[c]) for c in band_cols):
        return False
    return as_bool(row.get("cutout_file_exists", False))


def load_parent() -> pd.DataFrame:
    p = pd.read_csv(PARENT, dtype={"clump_id": "string", "elia_id": "string"})
    if len(p) != 17596 or p.clump_id.nunique() != 17596:
        raise ValueError(f"Expected 17,596 unique accepted parent clumps; got rows={len(p)} unique={p.clump_id.nunique()}")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--footprint-manifest", type=Path, required=True,
                    help="Image sibling manifest with actual Galactic min/max footprint bounds and five-band coverage.")
    ap.add_argument("--output-dir", type=Path, default=RUN / "outputs")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    parent = load_parent()
    footprint = pd.read_csv(args.footprint_manifest, dtype={"clump_id": "string"})
    required_fp = {"clump_id", "glon_min_deg", "glon_max_deg", "glat_min_deg", "glat_max_deg",
                   "support_glon_min_deg", "support_glon_max_deg", "support_glat_min_deg", "support_glat_max_deg",
                   "all5valid", "cutout_file", *{f"valid_{w}um" for w in (70, 160, 250, 350, 500)}}
    if missing := required_fp - set(footprint.columns):
        raise ValueError(f"Footprint manifest missing required columns: {sorted(missing)}")
    if footprint.clump_id.duplicated().any():
        raise ValueError("Footprint manifest must have one row per clump_id")
    parent_ids = set(parent.clump_id.astype(str))
    if set(footprint.clump_id.astype(str)) != parent_ids:
        raise ValueError("Footprint manifest clump_id set does not exactly match accepted parent table")
    footprint["clump_id"] = footprint.clump_id.astype(str)
    def cutout_exists(value: object) -> bool:
        p = Path(str(value))
        if not p.is_absolute():
            p = RUN / p
        return p.is_file()
    footprint["cutout_file_exists"] = footprint.cutout_file.map(cutout_exists)
    image_summary_path = RUN / "outputs/image_build_summary.json"
    image_summary = json.loads(image_summary_path.read_text())
    if image_summary.get("manifest_rows") != len(footprint):
        raise ValueError("Image summary manifest row count differs from the loaded coverage manifest")
    if image_summary.get("cutout_files") != int(footprint.cutout_file_exists.sum()):
        raise ValueError("Image summary cutout file count differs from files present on disk")
    if image_summary.get("all5valid") != int(footprint.all5valid.map(as_bool).sum()):
        raise ValueError("Image summary all-five-band count differs from the coverage manifest")
    parent["clump_id"] = parent.clump_id.astype(str)
    parent = parent.merge(footprint, on="clump_id", how="left", validate="one_to_one", suffixes=("", "_footprint"))

    # Elia physical properties: exact established id mapping only, namespaced.
    elia = pd.read_csv(ELIA, dtype={"id": "Int64"})
    parent_elia_int = pd.to_numeric(parent.elia_id, errors="raise").astype("Int64")
    if parent_elia_int.duplicated().any():
        raise ValueError("Accepted parent Elia IDs are not unique after integer normalization")
    parent["elia_id"] = parent_elia_int.astype("string")
    if elia.id.duplicated().any():
        raise ValueError("Elia catalogue id is not unique; refusing ambiguous join")
    elia["id"] = elia.id.astype("string")
    elia = elia.rename(columns={c: f"elia__{c}" for c in elia.columns if c != "id"})
    parent = parent.merge(elia, left_on="elia_id", right_on="id", how="left", validate="one_to_one")
    parent = parent.drop(columns=["id"])
    # Record explicit mapping status without treating unmatched physical fields as zeros.
    parent["elia_physical_row_matched"] = parent["elia__designation"].notna()
    if not parent.elia_physical_row_matched.all():
        raise ValueError(f"Established Elia id join did not match all parents: {int((~parent.elia_physical_row_matched).sum())} unmatched")

    label_hashes = {}
    for cell in "ABCD":
        path = LABEL_DIR / f"cell_{cell}_presence_labels.csv"
        labels = pd.read_csv(path, dtype={"clump_id": "string"})
        if labels.clump_id.duplicated().any() or set(labels.clump_id.astype(str)) != parent_ids:
            raise ValueError(f"Cell {cell} labels do not contain exactly one row per parent clump")
        labels = labels.rename(columns={c: f"cell_{cell}__{c}" for c in labels.columns if c != "clump_id"})
        parent = parent.merge(labels, on="clump_id", how="left", validate="one_to_one")
        label_hashes[str(path.relative_to(ROOT))] = source_hash(path)

    link_frames = []
    link_hashes = {}
    for cell in "ABCD":
        path = V2 / f"cell_{cell}_entity_clump_links.parquet"
        link_frames.append(pd.read_parquet(path, columns=["entity_id", "clump_id"]))
        link_hashes[str(path.relative_to(ROOT))] = source_hash(path)
    assoc = pd.read_parquet(G3, columns=["designation", "clump_id", "survey", "sourceID"])
    cid, csize, identity_summary = build_components(parent.clump_id, link_frames, assoc)
    parent["shared_entity_component_id"] = parent.clump_id.map(cid)
    parent["shared_entity_component_size"] = parent.clump_id.map(csize)

    parent["spatial_section"] = parent.pmw_glon_deg.map(assign_section)
    parent["support_not_within_assigned_section"] = ~parent.apply(support_within_section, axis=1)
    # A connected entity/source component in >1 section is dropped in full.
    crossing_components = crossing_component_ids(parent.shared_entity_component_id, parent.spatial_section)
    parent["shared_identity_crosses_sections"] = parent.shared_entity_component_id.isin(crossing_components)
    parent["inside_requested_longitude_range"] = parent.spatial_section.ne("outside")
    parent["all_five_band_coverage"] = parent.apply(has_full_image_coverage, axis=1)
    parent["base_included"] = (parent.inside_requested_longitude_range & ~parent.support_not_within_assigned_section &
                                ~parent.shared_identity_crosses_sections & parent.all_five_band_coverage)
    parent["base_exclusion_reason"] = ""
    reasons = [
        (parent.spatial_section.eq("outside"), "outside_requested_longitude_range"),
        (parent.support_not_within_assigned_section, "support_not_within_assigned_section"),
        (parent.shared_identity_crosses_sections, "shared_identity_component_crosses_sections"),
        (~parent.all_five_band_coverage, "missing_or_invalid_five_band_coverage_or_cutout_file"),
    ]
    for mask, reason in reasons:
        parent.loc[mask, "base_exclusion_reason"] = parent.loc[mask, "base_exclusion_reason"].map(
            lambda x: f"{x};{reason}" if x else reason)

    # Training-side angular buffers from support edges to the section meridians.
    train = parent[parent.spatial_section.eq("train")].copy()
    dist_min = {row.clump_id: distance_to_train_boundary_arcmin(row) for _, row in train.iterrows()}
    for buffer in BUFFER_ARCMIN:
        flag = f"included_buffer_{buffer}arcmin"
        reason_col = f"exclusion_reason_buffer_{buffer}arcmin"
        parent[flag] = False
        parent[reason_col] = parent.base_exclusion_reason
        parent["distance_to_nearest_section_boundary_arcmin"] = parent.clump_id.map(dist_min)
        if buffer:
            near = parent.spatial_section.eq("train") & parent["distance_to_nearest_section_boundary_arcmin"].le(buffer)
            parent.loc[near, reason_col] = parent.loc[near, reason_col].map(lambda x: f"{x};within_{buffer}arcmin_buffer" if x else f"within_{buffer}arcmin_buffer")
        parent[flag] = [included_for_buffer(s, bool(ok), float(d) if pd.notna(d) else float("nan"), buffer)
                        for s, ok, d in zip(parent.spatial_section, parent.base_included,
                                           parent["distance_to_nearest_section_boundary_arcmin"])]
        # Validation/test are identical across buffer settings and always retained if base-eligible.
        parent.loc[parent.spatial_section.isin(["validation", "test"]), reason_col] = parent.loc[
            parent.spatial_section.isin(["validation", "test"]), "base_exclusion_reason"]
        parent.loc[parent.spatial_section.eq("train") & parent[flag], reason_col] = ""

    # Persist master and partition exports. Full master retains all label variants and reasons.
    master_path = out / "master_spatial_catalogue.csv"
    parent.to_csv(master_path, index=False)
    section_map = {"validation": "validation", "test": "test", "train": "train"}
    counts = {"input_parent_rows": len(parent), "elia_physical_rows_matched": int(parent.elia_physical_row_matched.sum()),
              "five_band_coverage_rows": int(parent.all_five_band_coverage.sum()),
              "center_section_rows": {str(k): int(v) for k, v in parent.spatial_section.value_counts().items()},
              "base_eligible_rows": int(parent.base_included.sum()),
              "base_exclusion_reason_counts": {str(k): int(v) for k, v in parent.loc[parent.base_exclusion_reason.ne(""), "base_exclusion_reason"].value_counts().items()},
              "shared_identity_crossing_components": len(crossing_components),
              "shared_identity_crossing_rows": int(parent.shared_identity_crosses_sections.sum()),
              "supports_not_within_assigned_section": int(parent.support_not_within_assigned_section.sum()),
              "identity_scope": identity_summary, "buffers": {}}
    counts["image_build_summary"] = {key: image_summary[key] for key in
                                     ("manifest_rows", "cutout_files", "all5valid", "partial_coverage",
                                      "coverage_reason_counts", "multi_source_cutouts_by_band", "total_cutout_bytes",
                                      "source_list_order", "builder_sha256", "finalizer_sha256")}
    image_state_path = RUN / "outputs/run_state.json"
    image_state = json.loads(image_state_path.read_text())
    image_index_counts = {str(b): 0 for b in (70, 160, 250, 350, 500)}
    for entry in image_state.get("ds9_image_inventory", []):
        match = re.search(r"_(70|160|250|350|500)um_image\.fits$", entry.get("path", ""))
        if match:
            image_index_counts[match.group(1)] += 1
    if image_index_counts != {str(b): 26 for b in (70, 160, 250, 350, 500)}:
        raise ValueError(f"Image run state does not record 26 source images per band: {image_index_counts}")
    counts["source_index_counts"] = {"ds9_ready_images_by_band": image_index_counts, "total": sum(image_index_counts.values()),
                                     "expected_per_band": 26, "source": "image run_state.json ds9_image_inventory"}
    label_columns = {c: [x for x in parent.columns if x.startswith(f"cell_{c}__")]
                     for c in "ABCD"}
    counts["label_counts_by_section"] = {
        "description": "Descriptive distributions over retained exports; no label or target selected.",
        "by_buffer": {}}
    for b in BUFFER_ARCMIN:
        counts["buffers"][str(b)] = {}
        counts["buffers"][str(b)]["train_exclusion_reason_counts"] = {
            str(k): int(v) for k, v in parent.loc[
                parent.spatial_section.eq("train") & parent[f"exclusion_reason_buffer_{b}arcmin"].ne(""),
                f"exclusion_reason_buffer_{b}arcmin"].value_counts().items()}
        counts["label_counts_by_section"]["by_buffer"][str(b)] = {}
        for sec, split in section_map.items():
            flag = f"included_buffer_{b}arcmin"
            selected = parent[(parent.spatial_section == sec) & parent[flag]]
            selected.to_csv(out / f"{split}_buffer_{b}arcmin.csv", index=False)
            counts["buffers"][str(b)][sec] = int(len(selected))
            counts["label_counts_by_section"]["by_buffer"][str(b)][sec] = {
                cell: {col.removeprefix(f"cell_{cell}__"): descriptive_counts(selected[col])
                       for col in cols}
                for cell, cols in label_columns.items()}
        counts["buffers"][str(b)]["total"] = int(parent[f"included_buffer_{b}arcmin"].sum())
    # Validation/test are invariant across buffer settings; train is nested.
    for section in ("validation", "test"):
        vals = [counts["buffers"][str(b)][section] for b in BUFFER_ARCMIN]
        if len(set(vals)) != 1:
            raise AssertionError(f"{section} counts vary with the training buffer: {vals}")
    train_counts = [counts["buffers"][str(b)]["train"] for b in BUFFER_ARCMIN]
    if not (train_counts[0] >= train_counts[1] >= train_counts[2]):
        raise AssertionError(f"Training counts are not monotonic across buffers: {train_counts}")
    parent[["clump_id", "shared_entity_component_id", "shared_entity_component_size", "spatial_section",
            "shared_identity_crosses_sections"]].to_csv(out / "component_members.csv", index=False)
    (out / "summary_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    roles = {
        "run_status": "Joined spatial dataset for review; not an approved ML matrix.",
        "label_columns": {f"cell_{c}__*": "Provisional label variant or label-derived diagnostic; preserve nullable semantics; not selected as a target or feature." for c in "ABCD"},
        "identifiers_split_provenance": ["clump_id", "elia_id", "clump_id_01", "pmw_rowid", "shared_entity_component_id", "spatial_section", "*_included*", "*_exclusion_reason*", "footprint/cutout paths", "provenance fields"],
        "candidate_physical_geometry": [c for c in parent.columns if c.startswith("elia__")] + ["FWHMA", "FWHMB", "PA", "Constr", "fitst", "r_fwhm_arcsec"],
        "feature_decision": "Candidate physical/geometry columns are included for provenance and later scientific review. No feature eligibility decision or fitting has occurred.",
        "target_decision": "No target selected. Null labels remain null and are never converted to negative labels.",
    }
    (out / "column_roles.json").write_text(json.dumps(roles, indent=2) + "\n")
    inputs = [PARENT, ELIA, G3, *[LABEL_DIR / f"cell_{c}_presence_labels.csv" for c in "ABCD"],
              *[V2 / f"cell_{c}_entity_clump_links.parquet" for c in "ABCD"], args.footprint_manifest,
              image_state_path, RUN / "scripts/build_cutouts.py",
              image_summary_path,
              ROOT / "Maps & Catalog/Images/HiGAL_PACS_footprint/download_manifest.json",
              ROOT / "Maps & Catalog/Images/HiGAL_SPIRE_footprint/download_manifest.json",
              ROOT / "Maps & Catalog/Images/HiGAL_SPIRE_footprint/ds9_manifest.json",
              Path(__file__), Path(__file__).resolve().parent / "verify_exports.py",
              Path(__file__).resolve().parents[1] / "tests/test_build_splits.py"]
    provenance = {"run": "spatial datasets v1", "date": "2026-11-15", "input_sha256": {
        str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): source_hash(p) for p in inputs},
        "entity_link_sha256": link_hashes, "label_sha256": label_hashes,
        "split_rule": {"validation": "10 <= pmw_glon_deg < 17", "train": "17 <= pmw_glon_deg < 47", "test": "47 <= pmw_glon_deg <= 60"},
        "buffer_arcmin": list(BUFFER_ARCMIN), "buffer_side": "train only; exact angular separation from conservative image/interpolation support to nearest 17/47 degree section meridian",
        "image_source_index_counts": counts["source_index_counts"],
        "images": "five-band images provide inputs; all five bands must have full valid coverage",
        "target_handling": "all cell-specific label columns preserved as namespaced nullable values; no target selected; nulls are not negatives",
        "feature_handling": "no features selected; no model or feature fitting",
        "identity_scope": "union of current final v2 cell A-D entity_clump_links and current G3 source associations using the authoritative v2 source_id rule: designation for GLIMPSE/AllWISE; sourceID cast int64 then string for UKIDSS; survey namespaced; conservative observed-identity leakage screen, not cross-survey re-identification",
        "label_status": "Presence label v3 is provisional; has_detected_yso=0 means no YSO selectable by that scheme, not starless/prestellar."}
    provenance["runtime"] = {"python": __import__("sys").version, "pandas": pd.__version__, "numpy": np.__version__,
                             "astropy": importlib.metadata.version("astropy"), "pyarrow": importlib.metadata.version("pyarrow")}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
