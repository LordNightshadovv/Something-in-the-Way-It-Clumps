#!/usr/bin/env python3
"""Join audited catalogue features and provisional labels to spatial partitions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "Runs/2026-11-15_model_ready_assembly_v1"
ML = ROOT / "Runs/2026-11-15_ml_dataset_v1"
SPATIAL = ROOT / "Runs/2026-11-15_spatial_datasets_v1"
BUFFERS = (0, 1, 5)
SECTIONS = ("train", "validation", "test")
CELLS = "ABCD"
FEATURE_COLUMNS = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "diam", "evol_flag",
                   "l_bol_over_mass", "f70", "f70_tot", "f70_add_tot", "f160", "f160_add", "f250",
                   "f350", "fsc350", "f500", "fsc500", "f21", "f21_tot", "f22", "f22_tot", "f24",
                   "f24_tot", "f870", "f1100"]
CORE_COLUMNS = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "diam", "evol_flag", "l_bol_over_mass"]
TARGETS = ("has_detected_yso", "mean_class", "binary_class")
ALT_LABELS = ("has_detected_yso_s0_strict_ukidss", "has_detected_yso_s1_ks12",
              "has_detected_yso_s3_no_conflict_exclusion")
DIAGNOSTICS = ("presence_null_reason", "N_possible_yso_unresolved", "N_conflict_entities",
               "N_ukidss_only_entities", "N_bright_orphan_ukidss_ks12", "N_I", "N_II",
               "N_YSO", "N_YSO_held_native")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def require_key(frame: pd.DataFrame, key: str, where: str) -> None:
    require(key in frame, f"{where}: missing {key}")
    require(frame[key].notna().all(), f"{where}: null {key}")
    require(not frame[key].astype(str).duplicated().any(), f"{where}: duplicate {key}")


def validate_feature_schema(columns: list[str]) -> None:
    require(columns == FEATURE_COLUMNS, "Feature columns differ from audited X_eligible allowlist/order")
    forbidden = set(TARGETS + ALT_LABELS + DIAGNOSTICS) | {"clump_id", "parent_order", "N_I", "N_II", "N_YSO"}
    require(not forbidden.intersection(columns), f"Target/diagnostic leakage into X: {sorted(forbidden.intersection(columns))}")


def values_equal(actual: pd.Series, expected: pd.Series, where: str, exact: bool = False) -> None:
    a, b = actual.reset_index(drop=True), expected.reset_index(drop=True)
    require(len(a) == len(b), f"{where}: length mismatch")
    if exact:
        require(a.fillna("<NULL>").astype(str).equals(b.fillna("<NULL>").astype(str)), f"{where}: exact values/nulls differ")
        return
    an, bn = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    require((a.isna() | an.notna()).all() and (b.isna() | bn.notna()).all(), f"{where}: malformed numeric string")
    require(np.allclose(an.to_numpy(float), bn.to_numpy(float), rtol=1e-12, atol=1e-12, equal_nan=True), f"{where}: numeric values/nulls differ")


def align_targets(row_index: pd.DataFrame, y: pd.DataFrame, cell: str) -> pd.DataFrame:
    require_key(y, "clump_id", f"y cell {cell}")
    source = row_index.clump_id.astype(str).tolist()
    require(set(y.clump_id.astype(str)) == set(source), f"y cell {cell} ID universe drift")
    aligned = y.assign(clump_id=y.clump_id.astype(str)).set_index("clump_id").loc[source].reset_index()
    require(aligned.parent_order.tolist() == row_index.parent_order.tolist(), f"y cell {cell} parent order mismatch")
    return aligned


def validate_split_sets(split_sets: dict[int, dict[str, set[str]]]) -> None:
    for b in BUFFERS:
        a, v, t = split_sets[b]["train"], split_sets[b]["validation"], split_sets[b]["test"]
        require(not (a & v or a & t or v & t), f"Buffer {b}: split IDs overlap")
        if b:
            require(split_sets[b]["validation"] == split_sets[0]["validation"] and split_sets[b]["test"] == split_sets[0]["test"], "Validation/test IDs vary by buffer")
    require(split_sets[5]["train"] <= split_sets[1]["train"] <= split_sets[0]["train"], "Training IDs are not nested across buffers")


def check_recorded_hashes() -> dict:
    """Verify every ML dataset input/output fingerprint and relevant spatial fingerprints."""
    ml_hashes = json.loads((ML / "outputs/provenance_hashes.json").read_text())
    checked = {}
    context = {}
    for path_text, record in ml_hashes["source_inputs"].items():
        p = ROOT / path_text
        require(p.is_file(), f"Recorded ML source missing: {path_text}")
        require(sha256(p) == record["sha256"], f"ML source hash drift: {path_text}")
        checked[path_text] = record["sha256"]
    for name, record in ml_hashes["outputs"].items():
        p = ML / "outputs" / name
        require(p.is_file(), f"Recorded ML output missing: {p}")
        require(sha256(p) == record["sha256"], f"ML output hash drift: {p}")
        checked[str(p.relative_to(ROOT))] = record["sha256"]
    for p in (ML / "outputs/manifest.json", ML / "outputs/provenance_hashes.json", SPATIAL / "outputs/provenance.json",
              ROOT / "Runs/2026-11-02_evo_stats_v1/outputs/provenance.json"):
        context[str(p.relative_to(ROOT))] = sha256(p)
    sp = json.loads((SPATIAL / "outputs/provenance.json").read_text())
    relevant = {
        "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv",
        "Maps & Catalog/Catalogs/Hi-GAL 360º physical properties (Elia 2021)/higal-elia-2021.csv",
        "Runs/2026-11-15_spatial_datasets_v1/outputs/footprint_coverage_manifest.csv",
        "Runs/2026-11-15_spatial_datasets_v1/outputs/run_state.json",
        "Runs/2026-11-15_spatial_datasets_v1/scripts/build_splits.py",
        "Runs/2026-11-15_spatial_datasets_v1/scripts/verify_exports.py",
    }
    relevant.update(x for x in sp["input_sha256"] if "presence_label_v3/outputs/cell_" in x)
    for path_text in sorted(relevant):
        expected = sp["input_sha256"].get(path_text)
        require(expected is not None, f"Spatial provenance does not record required input: {path_text}")
        p = ROOT / path_text
        require(p.is_file(), f"Recorded spatial input missing: {path_text}")
        require(sha256(p) == expected, f"Spatial input hash drift: {path_text}")
        checked[path_text] = expected
    evo_provenance = json.loads((ROOT / "Runs/2026-11-02_evo_stats_v1/outputs/provenance.json").read_text())
    for cell in CELLS:
        path_text = f"Runs/2026-11-02_evo_stats_v1/outputs/cell_{cell}_primary_clump_stats.csv"
        p = ROOT / path_text
        require(p.is_file(), f"Evo-Stats primary table missing: {path_text}")
        expected = evo_provenance.get("output_hashes_sha256", {}).get(path_text)
        if expected is not None:
            require(sha256(p) == expected, f"Evo-Stats primary output hash drift: {path_text}")
        context[path_text] = sha256(p)
    return {"verified_recorded": checked, "fingerprinted_context": context}


def read_inputs():
    row_index = pd.read_csv(ML / "outputs/row_index.csv", dtype={"clump_id": "string"})
    require_key(row_index, "clump_id", "row_index")
    require(row_index.parent_order.tolist() == list(range(len(row_index))), "row_index parent_order not contiguous")
    x_eligible = pd.read_csv(ML / "outputs/X_eligible.csv")
    x_core = pd.read_csv(ML / "outputs/X_core.csv")
    require(len(row_index) == len(x_eligible) == len(x_core), "X tables and row_index lengths differ")
    require(x_core.columns.tolist() == CORE_COLUMNS, "X_core feature schema/order differs from fixed audited allowlist")
    require(list(x_core.columns) == list(x_eligible.columns[:len(x_core.columns)]), "X_core not a prefix subset of X_eligible")
    for c in CORE_COLUMNS:
        require(np.allclose(pd.to_numeric(x_core[c], errors="coerce").to_numpy(float),
                            pd.to_numeric(x_eligible[c], errors="coerce").to_numpy(float),
                            rtol=1e-12, atol=1e-12, equal_nan=True), f"X_core differs from X_eligible for {c}")
    validate_feature_schema(x_eligible.columns.tolist())
    manifest_columns = json.loads((ML / "outputs/manifest.json").read_text())["feature_groups"]["X_eligible"]["columns"]
    require(x_eligible.columns.tolist() == manifest_columns, "X feature schema differs from recorded manifest")
    features = x_eligible.copy()
    features.insert(0, "clump_id", row_index.clump_id.astype(str))
    features.insert(1, "parent_order", row_index.parent_order)
    targets = {}
    for cell in CELLS:
        y = pd.read_csv(ML / f"outputs/y_cell_{cell}.csv", dtype={"clump_id": "string"})
        targets[cell] = align_targets(row_index, y, cell)
    return row_index, features, targets


def check_labels(y: pd.DataFrame, cell: str) -> None:
    for c in ("has_detected_yso", "mean_class", "binary_class"):
        raw = y[c]
        parsed = pd.to_numeric(raw, errors="coerce")
        require((raw.isna() | parsed.notna()).all(), f"Cell {cell}: nonnumeric values in {c}")
        require(np.isfinite(parsed.dropna().to_numpy(dtype=float)).all(), f"Cell {cell}: infinite values in {c}")
        y[c] = parsed
    numeric_counts = []
    for c in ("N_I", "N_II", "N_YSO"):
        parsed = pd.to_numeric(y[c], errors="coerce")
        require((y[c].notna() & parsed.isna()).sum() == 0, f"Cell {cell}: nonnumeric values in {c}")
        require(parsed.notna().all() and np.isfinite(parsed.to_numpy(float)).all(), f"Cell {cell}: null/nonfinite {c}")
        require(np.equal(parsed.to_numpy(float), np.floor(parsed.to_numpy(float))).all(), f"Cell {cell}: fractional counts in {c}")
        numeric_counts.append(parsed)
    n_i, n_ii, n_yso = numeric_counts
    require(y[["N_I", "N_II", "N_YSO"]].notna().all().all(), f"Cell {cell}: primary counts contain null")
    require((n_i.ge(0) & n_ii.ge(0) & n_yso.ge(0)).all(), f"Cell {cell}: negative primary counts")
    require((n_i + n_ii).eq(n_yso).all(), f"Cell {cell}: N_YSO != N_I + N_II")
    presence = y.has_detected_yso
    require(presence.dropna().isin([0, 1]).all(), f"Cell {cell}: presence outside binary domain")
    require(y.mean_class.dropna().between(1, 2).all(), f"Cell {cell}: mean_class outside [1,2]")
    require(y.binary_class.dropna().isin([0, 1]).all(), f"Cell {cell}: binary_class outside binary domain")
    expected_yso = n_yso.gt(0)
    require((~presence.eq(1) | expected_yso).all(), f"Cell {cell}: presence 1 disagrees with N_YSO")
    require((~presence.eq(0) | n_yso.eq(0)).all(), f"Cell {cell}: presence 0 disagrees with N_YSO")
    has_stats = y.mean_class.notna() | y.binary_class.notna()
    require((y.mean_class.notna() == y.binary_class.notna()).all(), f"Cell {cell}: mean/binary null masks differ")
    require((y.mean_class.notna() == (presence.eq(1) & has_stats)).all(), f"Cell {cell}: mean_class eligibility disagrees with presence")
    expected_mean = (n_i + 2 * n_ii) / n_yso.replace(0, np.nan)
    require(np.allclose(y.mean_class.to_numpy(float), expected_mean.to_numpy(float), rtol=1e-12, atol=1e-12, equal_nan=True), f"Cell {cell}: mean_class relationship invalid")
    # Upstream binary convention is class II majority (ties resolve to class I).
    expected_binary = n_ii.gt(n_i).astype(float).where(n_yso.gt(0))
    require(np.allclose(y.binary_class.to_numpy(float), expected_binary.to_numpy(float), equal_nan=True), f"Cell {cell}: binary_class relationship invalid")


def assemble(output: Path = RUN / "outputs") -> dict:
    output.mkdir(parents=True, exist_ok=True)
    input_hashes = check_recorded_hashes()
    row_index, features, all_y = read_inputs()
    xcols = FEATURE_COLUMNS
    corecols = CORE_COLUMNS
    source_ids = row_index.clump_id.astype(str).tolist()
    id_to_order = dict(zip(source_ids, range(len(source_ids))))
    for cell in CELLS:
        check_labels(all_y[cell], cell)
        # Verify the full primary Evo-Stats tuple against both the saved v3 label table
        # and the upstream primary aggregate, by clump ID rather than row position.
        primary = pd.read_csv(ROOT / f"Runs/2026-11-02_evo_stats_v1/outputs/cell_{cell}_primary_clump_stats.csv",
                              dtype={"clump_id": "string"})
        require_key(primary, "clump_id", f"Evo primary cell {cell}")
        require(set(primary.clump_id.astype(str)) == set(source_ids), f"Evo primary cell {cell}: parent ID universe mismatch")
        primary = primary.set_index(primary.clump_id.astype(str)).loc[source_ids]
        for col in ("N_I", "N_II", "N_YSO", "mean_class", "binary_class"):
            left = pd.to_numeric(all_y[cell][col], errors="coerce").to_numpy(float)
            right = pd.to_numeric(primary[col], errors="coerce").to_numpy(float)
            require(np.allclose(left, right, rtol=1e-12, atol=1e-12, equal_nan=True), f"Cell {cell}: saved primary {col} differs from Evo-Stats")

    spatial_out = SPATIAL / "outputs"
    master = pd.read_csv(spatial_out / "master_spatial_catalogue.csv", dtype={"clump_id": "string"})
    require_key(master, "clump_id", "spatial master")
    require(len(master) == 17596 and master.clump_id.astype(str).tolist() == source_ids,
            "Spatial master ID universe/order differs from audited parent order")
    parent = pd.read_csv(ROOT / "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv", dtype={"clump_id": "string"})
    require(parent.clump_id.astype(str).tolist() == source_ids, "Accepted parent table differs from ML row_index order")
    for cell in CELLS:
        source_label = pd.read_csv(ROOT / f"Runs/2026-11-10_presence_label_v3/outputs/cell_{cell}_presence_labels.csv", dtype={"clump_id": "string"})
        source_label = source_label.set_index(source_label.clump_id.astype(str)).loc[source_ids]
        label_columns = [c for c in source_label.columns if c not in ("parent_order", "clump_id")]
        require(set(label_columns) <= set(all_y[cell].columns), f"Cell {cell}: aligned target table lacks source label fields")
        for col in label_columns:
            values_equal(all_y[cell][col], source_label[col], f"Cell {cell} v3→aligned {col}", exact=(col == "presence_null_reason"))
            namespaced = f"cell_{cell}__{col}"
            require(namespaced in master, f"Spatial master lacks {namespaced}")
            values_equal(master[namespaced], source_label[col], f"Cell {cell} v3→master {col}", exact=(col == "presence_null_reason"))
    split_sets: dict[int, dict[str, set[str]]] = {}
    for b in BUFFERS:
        split_sets[b] = {}
        for section in SECTIONS:
            f = pd.read_csv(spatial_out / f"{section}_buffer_{b}arcmin.csv", dtype={"clump_id": "string"})
            require_key(f, "clump_id", f"{section} buffer {b}")
            ids = f.clump_id.astype(str).tolist()
            require(set(ids) <= set(source_ids), f"{section} buffer {b}: IDs outside audited parent universe")
            expected = master.loc[master.spatial_section.eq(section) & master[f"included_buffer_{b}arcmin"].fillna(False), "clump_id"].astype(str).tolist()
            require(ids == expected, f"{section} buffer {b}: IDs/order disagree with spatial master include flags")
            require(f.all_five_band_coverage.eq(True).all() and f.cutout_file_exists.eq(True).all(), f"{section} buffer {b}: incomplete/missing cutout exported")
            require(f.spatial_section.eq(section).all(), f"{section} buffer {b}: split section mismatch")
            require(not f.shared_identity_crosses_sections.fillna(True).any(), f"{section} buffer {b}: shared-identity component crosses sections")
            for rel in f.cutout_file.astype(str):
                require((SPATIAL / rel).is_file(), f"{section} buffer {b}: cutout path missing: {rel}")
            master_by_id = master.set_index(master.clump_id.astype(str))
            f_by_id = f.set_index(f.clump_id.astype(str))
            require(f_by_id.cutout_file.astype(str).equals(master_by_id.loc[ids].cutout_file.astype(str)),
                    f"{section} buffer {b}: cutout pointers differ from master by ID")
            master_cutouts = master_by_id.loc[ids, "cutout_file"].astype(str).reset_index(drop=True)
            values_equal(f_by_id.cutout_file.astype(str), master_cutouts, f"{section} buffer {b} master→partition cutout pointer", exact=True)
            for cell in CELLS:
                source_label = pd.read_csv(ROOT / f"Runs/2026-11-10_presence_label_v3/outputs/cell_{cell}_presence_labels.csv", dtype={"clump_id": "string"})
                label_columns = [c for c in source_label.columns if c not in ("parent_order", "clump_id")]
                ordered_source = source_label.set_index(source_label.clump_id.astype(str)).loc[ids]
                for col in label_columns:
                    namespaced = f"cell_{cell}__{col}"
                    require(namespaced in f, f"{section} buffer {b}: missing {namespaced}")
                    values_equal(f[namespaced], ordered_source[col], f"{section} buffer {b} v3→partition {namespaced}", exact=(col == "presence_null_reason"))
                    values_equal(f[namespaced], master_by_id.loc[ids, namespaced],
                                 f"{section} buffer {b} master→partition {namespaced}", exact=(col == "presence_null_reason"))
            split_sets[b][section] = set(ids)
        a, v, t = split_sets[b]["train"], split_sets[b]["validation"], split_sets[b]["test"]
        require(not (a & v or a & t or v & t), f"Buffer {b}: split IDs overlap")
        if b:
            require(split_sets[b]["validation"] == split_sets[0]["validation"] and split_sets[b]["test"] == split_sets[0]["test"], "Validation/test IDs vary by buffer")
    validate_split_sets(split_sets)

    # Build one file for each partition and buffer. Identifiers, labels, diagnostics,
    # and image pointers are sidecars; feature tables contain only the 27 audited X columns.
    counts = {}
    for b in BUFFERS:
        for section in SECTIONS:
            src = pd.read_csv(spatial_out / f"{section}_buffer_{b}arcmin.csv", dtype={"clump_id": "string"})
            ids = src.clump_id.astype(str).tolist()
            order = [id_to_order[x] for x in ids]
            stem = f"{section}_buffer_{b}arcmin"
            features.iloc[order][xcols].to_csv(output / f"X_{stem}.csv", index=False, na_rep="", float_format="%.17g")
            features.iloc[order][corecols].to_csv(output / f"X_core_{stem}.csv", index=False, na_rep="", float_format="%.17g")
            pd.DataFrame({"clump_id": ids, "parent_order": order}).to_csv(output / f"ids_{stem}.csv", index=False)
            cutout_cols = [c for c in ("clump_id", "cutout_file", "coverage_reason", "all_five_band_coverage") if c in src]
            src[cutout_cols].to_csv(output / f"cutouts_{stem}.csv", index=False)
            yparts, dparts = [], []
            for cell in CELLS:
                full = all_y[cell].iloc[order].copy()
                yp = pd.DataFrame({"clump_id": ids})
                for target in (*TARGETS, *ALT_LABELS):
                    yp[f"cell_{cell}__{target}"] = full[target].to_numpy()
                yp[f"cell_{cell}__eligible_presence"] = full.has_detected_yso.notna().to_numpy(dtype=bool)
                yp[f"cell_{cell}__eligible_mean_class_regression"] = full.mean_class.notna().to_numpy(dtype=bool)
                yp[f"cell_{cell}__eligible_binary_class"] = full.binary_class.notna().to_numpy(dtype=bool)
                yparts.append(yp)
                dp = full[[c for c in DIAGNOSTICS if c in full]].copy()
                dp.insert(0, "clump_id", ids)
                dp = dp.rename(columns={c: f"cell_{cell}__{c}" for c in dp if c != "clump_id"})
                dparts.append(dp)
            yout = yparts[0]
            dout = dparts[0]
            for part in yparts[1:]: yout = yout.merge(part, on="clump_id", validate="one_to_one")
            for part in dparts[1:]: dout = dout.merge(part, on="clump_id", validate="one_to_one")
            yout.to_csv(output / f"y_{stem}.csv", index=False, na_rep="", float_format="%.17g")
            dout.to_csv(output / f"diagnostics_{stem}.csv", index=False, na_rep="", float_format="%.17g")
            counts[stem] = {"rows": len(ids), "targets": {}}
            for cell in CELLS:
                for task, col in (("presence", "has_detected_yso"), ("mean_class_regression", "mean_class"), ("binary_class", "binary_class")):
                    counts[stem]["targets"][f"cell_{cell}_{task}"] = {
                        "eligible": int(all_y[cell].iloc[order][col].notna().sum()),
                        "null": int(all_y[cell].iloc[order][col].isna().sum()),
                    }
    return {"status": "passed", "parent_rows": len(row_index), "feature_count": len(xcols),
            "feature_columns": xcols, "core_feature_columns": corecols,
            "rows_by_partition": counts,
            "verified_input_sha256": input_hashes["verified_recorded"],
            "fingerprinted_context_sha256": input_hashes["fingerprinted_context"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUN / "outputs")
    args = parser.parse_args()
    report = assemble(args.output_dir)
    script_files = [Path(__file__), *sorted((RUN / "tests").glob("*.py"))]
    report["builder_and_test_sha256"] = {str(p.relative_to(ROOT)): sha256(p) for p in script_files}
    report["output_sha256"] = {p.name: sha256(p) for p in sorted(args.output_dir.glob("*.csv"))}
    for p in (SPATIAL / "outputs/master_spatial_catalogue.csv", *[SPATIAL / "outputs" / f"{s}_buffer_{b}arcmin.csv" for b in BUFFERS for s in SECTIONS]):
        report["fingerprinted_context_sha256"][str(p.relative_to(ROOT))] = sha256(p)
    (args.output_dir / "assembly_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "parent_rows": report["parent_rows"],
                      "feature_count": report["feature_count"], "rows_by_partition": {
                          k: v["rows"] for k, v in report["rows_by_partition"].items()}}, indent=2))


if __name__ == "__main__":
    main()
