"""Independent readback checks by Codex primary, 2026-11-21; no builder imports."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(__file__).resolve().parent

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return pd.read_csv(p, dtype={"clump_id": str}).set_index("clump_id")

def main():
    runs = ROOT / "Runs"
    prior = runs / "2026-11-10_presence_label_v3/outputs"
    revised = runs / "2026-11-21_presence_label_v3_1/outputs"
    old_assembly = runs / "2026-11-15_model_ready_assembly_v1/outputs"
    new_assembly = runs / "2026-11-21_model_ready_assembly_v2/outputs"
    associations = pd.read_parquet(runs / "2026-10-22_g3_matching_policy_validation_v1/crossmatch/source_clump_associations.parquet")
    assert associations.clump_id.notna().all()
    associations.clump_id = associations.clump_id.astype(str)
    assert set(associations.survey) == {"GLIMPSE I", "AllWISE", "UKIDSS GPS DR8"}
    gw_ids = set(associations.loc[associations.survey.isin(["GLIMPSE I", "AllWISE"]), "clump_id"])
    result = {"cells": {}, "partitions": {}, "unchanged_export_files": []}
    for cell in "ABCD":
        old = read(prior / f"cell_{cell}_presence_labels.csv")
        new = read(revised / f"cell_{cell}_presence_labels.csv")
        assert old.index.is_unique and new.index.is_unique and old.index.equals(new.index)
        absent = set(old.index) - gw_ids
        assert len(absent) == 13
        assert set(old.index) <= set(associations.clump_id)
        expected = old.has_detected_yso.copy()
        assert expected.loc[sorted(absent)].eq(0).all()
        expected.loc[sorted(absent)] = float("nan")
        pd.testing.assert_series_equal(new.has_detected_yso, expected, check_dtype=False)
        reason = old.presence_null_reason.copy()
        reason.loc[sorted(absent)] = "insufficient_evidence_no_glimpse_wise"
        pd.testing.assert_series_equal(new.presence_null_reason, reason, check_dtype=False)
        for survey, column in (("GLIMPSE I", "N_glimpse_i_associated_detections"), ("AllWISE", "N_allwise_associated_detections"), ("UKIDSS GPS DR8", "N_ukidss_associated_detections")):
            expected_count = associations.loc[associations.survey.eq(survey)].groupby("clump_id").size().reindex(new.index, fill_value=0)
            pd.testing.assert_series_equal(new[column], expected_count, check_names=False, check_dtype=False)
        assert new.N_glimpse_allwise_associated_detections.equals(new.N_glimpse_i_associated_detections + new.N_allwise_associated_detections)
        for col in old:
            if col in {"has_detected_yso", "presence_null_reason"}:
                continue
            expected_col = old[col].copy()
            if col == "has_detected_yso_s3_no_conflict_exclusion":
                expected_col.loc[sorted(absent)] = float("nan")
            pd.testing.assert_series_equal(new[col], expected_col, check_dtype=False)
        result["cells"][cell] = {"changed_ids": sorted(absent), "ones": int(new.has_detected_yso.eq(1).sum()), "zeros": int(new.has_detected_yso.eq(0).sum()), "null": int(new.has_detected_yso.isna().sum())}
    for buffer in (0, 1, 5):
        for section, expected_removed in (("train", 2), ("validation", 6), ("test", 5)):
            stem = f"{section}_buffer_{buffer}arcmin"
            for prefix in ("X", "X_core", "ids", "cutouts"):
                name = f"{prefix}_{stem}.csv"
                assert digest(old_assembly / name) == digest(new_assembly / name), name
                result["unchanged_export_files"].append(name)
            old_y, new_y = read(old_assembly / f"y_{stem}.csv"), read(new_assembly / f"y_{stem}.csv")
            old_d, new_d = read(old_assembly / f"diagnostics_{stem}.csv"), read(new_assembly / f"diagnostics_{stem}.csv")
            assert old_y.index.equals(new_y.index) and old_d.index.equals(new_d.index)
            assert list(old_y) == list(new_y)
            for cell in "ABCD":
                source = read(revised / f"cell_{cell}_presence_labels.csv").loc[new_y.index]
                for label in ("has_detected_yso", "mean_class", "binary_class", "has_detected_yso_s0_strict_ukidss", "has_detected_yso_s1_ks12", "has_detected_yso_s3_no_conflict_exclusion"):
                    pd.testing.assert_series_equal(new_y[f"cell_{cell}__{label}"], source[label], check_names=False, check_dtype=False)
                for target, mask in (("has_detected_yso", "eligible_presence"), ("mean_class", "eligible_mean_class_regression"), ("binary_class", "eligible_binary_class")):
                    assert new_y[f"cell_{cell}__{mask}"].equals(source[target].notna())
                removed = int(old_y[f"cell_{cell}__eligible_presence"].sum() - new_y[f"cell_{cell}__eligible_presence"].sum())
                assert removed == expected_removed
                for col in old_d:
                    if col.startswith(f"cell_{cell}__"):
                        bare = col.split("__", 1)[1]
                        pd.testing.assert_series_equal(new_d[col], source[bare], check_names=False, check_dtype=False)
            result["partitions"][stem] = {"presence_eligibility_removed_per_cell": expected_removed, "rows": len(new_y)}
    snapshots = json.loads((EVIDENCE / "historical_hashes_before.json").read_text())
    drift = [p for p, h in snapshots.items() if digest(ROOT / p) != h]
    assert not drift, drift
    result["historical_files_unchanged"] = len(snapshots)
    result["status"] = "pass"
    (EVIDENCE / "independent_readback.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
