"""Checks of the round-3 training run on its REAL outputs (2026-11-29; train and validation only): the PLAN's "Checks before any number is quoted"
that can be verified from files in the repository, the saved heads, and the external-hook prediction files.

Written by the Claude Sonnet subagent that ran the round-3 training (README, "Round 3 training run").  Reads only outputs of this run, the
tabular run's shared-cohort membership (train / validation rows) and the saved heads; no held-out file.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
OUT = RUN / "outputs"
HEADS = ROOT / "Models/round3_post_antigravity/image_probe_v2/2026-11-28_image_probe_v2__label_v3_2"
MEMBERSHIP = ROOT / "Runs/2026-11-28_tabular_fair_comparison_v1/outputs/inputs_v3_2/membership.csv"
COHORTS = {("B", "presence"): 1809, ("A", "presence"): 1790, ("B", "binary_class"): 436, ("A", "binary_class"): 428}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def test_extraction_checks_of_the_real_run_pass():
    d = json.loads((OUT / "pt10_logs/extraction_checks_v2.json").read_text())
    assert d["ok"] and d["problems"] == [] and d["n_jobs_configured"] == 44 and d["n_jobs_in_summary_params_unchanged"] == 44
    assert d["n_feature_files"] == 96 and d["total_bytes"] == 14921074688
    assert d["v1_reproduction"]["all_equal"] and d["v1_reproduction"]["n_compared"] == 8        # bit-identical to image probe v1's features
    assert d["rerun_determinism"]["all_equal"] and d["rerun_determinism"]["n_jobs"] == 4         # a second extraction gives identical SHA-256
    man = pd.read_csv(OUT / "pt10_logs/features_manifest_v2.csv")
    assert len(man) == 96 and man.finite.all() and (man.dtype == "float32").all()
    assert _sha(OUT / "pt10_logs/features_manifest_v2.csv") == d["features_manifest_sha256"]


def test_gpu_tests_and_head_verification_logs_of_the_real_run():
    assert "24 passed" in (OUT / "pt10_logs/tests_gpu.log").read_text() and "EXIT 0" in (OUT / "pt10_logs/tests_gpu.log").read_text()
    v = json.loads((OUT / "pt10_logs/heads_verification_v2.json").read_text())
    assert v["n_configurations"] == 540 and v["n_penalty_heads_checked"] == 10380 and v["n_problems"] == 0
    assert v["max_abs_diff_prediction_over_all"] < 1e-12 and v["max_abs_diff_standardisation_over_all"] == 0.0


def test_the_540_fits_and_their_saved_heads_are_complete_and_consistent():
    fits = sorted((OUT / "fits").glob("*.json"))
    assert len(fits) == 540 and len(list((OUT / "fits").glob("*.npz"))) == 540
    heads = sorted(HEADS.glob("*.npz"))
    assert len(heads) == 540 and {p.stem for p in heads} == {p.stem for p in fits}
    man = {r["path"]: r["sha256"] for r in csv.DictReader(open(HEADS / "manifest.csv"))}
    assert len(man) == 1081 and man["saving.json"] == _sha(HEADS / "saving.json")
    n_nonconv_cfg = 0
    for jf in fits:
        fit = json.loads(jf.read_text())
        side = json.loads((HEADS / jf.name).read_text())
        assert fit["label_version"] == side["label_version"] == "v3.2" and fit["primary_variant"] == side["primary_variant"] == "allsub"
        assert side["saving_mode"] == "all" and side["saved_grid_indices"] == list(range(len(fit["lambda_grid"])))
        assert side["npz_sha256"] == man[f"{jf.stem}.npz"] and not side["smoke"]
        n_nonconv_cfg += any(not g["converged"] for g in fit["grid"])
    assert n_nonconv_cfg == 68
    assert max(p.stat().st_size for p in HEADS.glob("*")) < 5 * 1024 * 1024                      # nothing needs a .gitignore line
    z = np.load(heads[0], allow_pickle=False)                                                    # no pickle in a head
    assert {"coef", "intercept", "lam", "feature_mean", "feature_scale", "grid_index"} <= set(z.files)


def test_aggregation_of_the_real_fits_and_the_reproduction_check_against_v1():
    s = json.loads((OUT / "aggregate_summary_v2.json").read_text())
    assert s["label_version"] == "v3.2" and s["primary_variant"] == "allsub" and s["n_configs"] == 540 and s["n_boot"] == 1000
    assert s["primary_variant_recorded_in_fits"] == ["allsub"] and s["max_abs_discrepancy_stored_vs_recomputed"] < 1e-9
    rc = json.loads((OUT / "reproduction_check_vs_v1_v1grid.json").read_text())
    assert rc["label_version"] == "v3.2" and rc["tasks_compared"] == ["binary_class", "mean_class"] and rc["n_compared"] == 24
    assert rc["max_abs_diff_main_metric"] < 1e-4
    res = pd.read_csv(OUT / "results_validation_v2.csv")
    sel = res[res.family != "constant"]
    assert (sel.loc[sel.family == "cnn", "selected_converged"]).all()                            # every selected CNN head converged
    assert sel[~sel.selected_converged].shape[0] == 2 and (sel[~sel.selected_converged].family == "control").all()


def test_external_hook_files_cover_exactly_the_shared_validation_cohorts():
    mem = pd.read_csv(MEMBERSHIP, dtype={"clump_id": str})
    assert set(mem["partition"]) <= {"train", "validation"}
    man = json.loads((OUT / "external_hook/external_hook_manifest.json").read_text())
    for (S, task), n in COHORTS.items():
        shared = mem[(mem["sample"] == S) & (mem.task == task) & (mem.partition == "validation")].clump_id.tolist()
        p = OUT / f"external_hook/image_probe_v2__{S}_{task}_validation.csv"
        d = pd.read_csv(p, dtype={"clump_id": str}, float_precision="round_trip")
        assert len(d) == n == len(shared) and d.clump_id.tolist() == shared and d.clump_id.is_unique
        probs = d.drop(columns=["clump_id", "y"])
        assert probs.shape[1] == 18 and np.isfinite(probs.to_numpy()).all() and ((probs > 0) & (probs < 1)).all().all()
        assert set(d.y.unique()) <= {0.0, 1.0} and man["files"][p.name]["sha256"] == _sha(p) and man["files"][p.name]["labels_equal_tabular_bundle"]
    assert len(man["external_args"]) == 4 * 18
