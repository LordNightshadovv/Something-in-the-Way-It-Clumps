"""The two command-line stages on real train/validation rows (small cohort: sample A, fast forests and a linear model)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tfc_common as C

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run(script, *args, check=True):
    return subprocess.run([sys.executable, "-B", str(SCRIPTS / script), *map(str, args)], capture_output=True, text=True,
                          env={"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "PATH": "/usr/bin:/bin"}, check=check)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e")
    preds = out / "preds"
    r = run("02_fit_tabular.py", "--samples", "A", "--tasks", "binary_class", "--feature-sets", "full", "herschel_only",
            "--comparators", "rf_frozen", "rf_logloss_optimal", "linear_l2_plain", "linear_l2_missing_ind",
            "--jobs", 2, "--out-dir", preds)
    return out, preds, r


def test_fit_stage_writes_matched_seeds_and_skips_the_alias_comparator(fitted):
    out, preds, r = fitted
    names = sorted(p.stem for p in preds.glob("*.json") if p.name != "feature_set_aliases.json")
    rf = [n for n in names if "__rf_frozen__" in n]
    assert len(rf) == 2 * 3                                             # 2 canonical feature sets x 3 seeds
    assert not [n for n in names if "rf_logloss_optimal" in n]          # binary class: same setting as frozen -> alias
    assert not [n for n in names if "herschel_only" in n]               # fitted once, as no_midir_derived
    assert len([n for n in names if "linear_l2" in n]) == 2 * 2
    aliases = json.loads((preds / "feature_set_aliases.json").read_text())
    assert "herschel_only" in aliases and "rf_logloss_optimal@binary_class" in aliases
    one = json.loads(next(preds.glob("A__binary_class__full__p1-none__rf_frozen__native__s42.json")).read_text())
    assert one["n_val"] == 428 and one["n_train"] == 2187 and one["setting"] == "leaf15"
    assert one["label_version"] == "v3.2" and one["label_receipt"]["assembly_summary_sha256"].startswith("b6cb1d74")
    assert one["n_predict_vs_strict_disagreements"] == 0
    d = pd.read_csv(preds / "A__binary_class__full__p1-none__rf_frozen__native__s42.csv")
    assert list(d.columns) == ["clump_id", "y", "probability_class_1", "predicted"] and len(d) == 428
    assert (d.predicted.to_numpy() == (d.probability_class_1.to_numpy() > 0.5)).all()


def test_fit_stage_refuses_to_overwrite_and_resumes(fitted):
    out, preds, _ = fitted
    args = ("--samples", "A", "--tasks", "binary_class", "--feature-sets", "full", "--comparators", "rf_frozen",
            "--jobs", 2, "--out-dir", preds)
    again = run("02_fit_tabular.py", *args, check=False)
    assert again.returncode != 0 and "exists" in again.stderr
    resumed = run("02_fit_tabular.py", *args, "--resume")
    assert resumed.returncode == 0 and resumed.stdout.count("skip (exists)") == 3


def test_aggregate_stage_reports_both_aggregations_and_the_image_rows(fitted):
    out, preds, _ = fitted
    res = out / "results"
    run("03_aggregate.py", "--preds-dir", preds, "--out-dir", res)
    agg = pd.read_csv(res / "aggregated_metrics.csv")
    assert set(agg.aggregation) == {"seed42", "mean3"}
    for comp, g in agg.groupby("comparator"):
        assert set(g.aggregation) == {"seed42", "mean3"}, comp
    sbs = pd.read_csv(res / "side_by_side_A_binary_class_mean3.csv")
    assert {"ResNet-18 field+target (image probe)", "ConvNeXt-Tiny field+target (image probe)", "brightness-only control",
            "constant (shared-train rate)"} <= set(sbs.model)
    assert (sbs.n_val == 428).all()
    abl = pd.read_csv(res / "m4_feature_set_ablation.csv")
    assert {"full", "no_midir_derived", "herschel_only (== no_midir_derived)"} == set(abl.feature_set)
    a = abl[(abl.comparator == "rf_frozen") & (abl.aggregation == "seed42")].set_index("feature_set")
    assert a.loc["no_midir_derived", "log_loss"] == a.loc["herschel_only (== no_midir_derived)", "log_loss"]
    assert a.loc["full", "d_log_loss_vs_full"] == 0
    assert (res / "results.md").read_text().count("## Sample A, binary_class") == 2
    # both log-loss definitions flow through every table (primary: clip 1e-15; extra: scikit-learn's default clip)
    for table in (agg, sbs, pd.read_csv(res / "per_seed_metrics.csv"), abl):
        assert "log_loss_sklearn_eps" in table.columns
    assert (agg.log_loss_sklearn_eps >= agg.log_loss - 1e-12).all()      # the smaller clip never lowers the loss of a wrong prediction
    assert "log_loss_sklearn_eps" in next(l for l in (res / "results.md").read_text().splitlines() if l.startswith("| model |"))


def test_p1_modes_flow_through_both_stages(tmp_path):
    preds, res = tmp_path / "preds", tmp_path / "res"
    run("02_fit_tabular.py", "--samples", "A", "--tasks", "presence", "--feature-sets", "full", "--comparators",
        "rf_logloss_optimal", "--p1-modes", "none", "n_classified", "n_eligible_non_excess", "--jobs", 2, "--out-dir", preds)
    meta = {m: json.loads(next(preds.glob(f"A__presence__full__p1-{m}__rf_logloss_optimal__native__s42.json")).read_text())
            for m in ("none", "n_classified", "n_eligible_non_excess")}
    # label version v3.2 (default): sample A presence 10,257 / 1,790 (v3.1: 10,229 / 1,787); the P1 exclusions only remove y = 0 rows,
    # so their counts (558 / 126 / 618 / 137) are the same under both versions
    assert all(m["label_version"] == "v3.2" for m in meta.values())
    assert meta["none"]["n_train"] == 10257 and meta["none"]["n_val"] == 1790
    assert meta["n_classified"]["n_train"] == 10257 - 558 and meta["n_classified"]["n_val"] == 1790 - 126
    assert meta["n_eligible_non_excess"]["n_train"] == 10257 - 618 and meta["n_eligible_non_excess"]["n_val"] == 1790 - 137
    run("03_aggregate.py", "--preds-dir", preds, "--out-dir", res)
    md = (res / "results.md").read_text()
    assert "Label version: **v3.2**" in md and "ROUND-2 outputs" in md and "round2_intersection" in md
    assert json.loads((res / "run_metadata.json").read_text())["label_version"] == "v3.2"
    inter = pd.read_csv(res / "side_by_side_A_presence_seed42_round2_intersection.csv")
    assert (inter.n_val == 1787).all() and {"ResNet-18 field+target (image probe)", "random forest, log_loss-optimal"} <= set(inter.model)
    main = pd.read_csv(res / "side_by_side_A_presence_seed42.csv").set_index("model")
    assert main.loc["random forest, log_loss-optimal", "n_val"] == 1790 and main.loc["ResNet-18 field+target (image probe)", "n_val"] == 1787
    p1 = pd.read_csv(res / "p1_sensitivity.csv")
    assert set(p1.p1_mode) == {"none", "n_classified", "n_eligible_non_excess"}
    for col in ("val_base_rate", "constant_log_loss", "log_loss_skill_vs_constant",
                "d_val_base_rate_vs_none", "d_constant_log_loss_vs_none", "d_log_loss_skill_vs_none"):
        assert col in p1.columns and p1[col].notna().all(), col
    base = p1[p1.p1_mode == "none"]
    assert np.allclose(base.d_log_loss_vs_none, 0) and np.allclose(base.d_log_loss_skill_vs_none, 0)
    assert (p1[p1.p1_mode != "none"].d_val_base_rate_vs_none > 0).all()
    again_agg = run("03_aggregate.py", "--preds-dir", preds, "--out-dir", res, check=False)
    assert again_agg.returncode != 0


def test_lightgbm_comparators_are_planned_without_lightgbm(tmp_path):
    r = run("02_fit_tabular.py", "--dry-run", "--tasks", "presence", "--comparators", "lgbm_frozen", "lgbm_logloss_optimal",
            "--out-dir", tmp_path / "x")
    assert "'deterministic': True" in r.stdout and "'force_col_wise': True" in r.stdout and "'device_type': 'cpu'" in r.stdout
    assert "fits planned" in r.stderr + r.stdout


def test_cuda_dry_run_demands_three_repeats(tmp_path):
    r = run("02_fit_tabular.py", "--dry-run", "--device", "cuda", "--cuda-repeats", 2, "--comparators", "lgbm_frozen",
            "--out-dir", tmp_path / "x", check=False)
    assert r.returncode != 0 and "n_repeats >= 3" in r.stderr


def test_external_comparator_flows_into_the_side_by_side_table(fitted, tmp_path):
    import tfc_cohort as K
    out, preds, _ = fitted
    va = K.shared_frame("A", "binary_class", "validation")
    ext = tmp_path / "stand_in_probe.csv"
    pd.DataFrame({"clump_id": va.clump_id, "y": va.y, "probability_class_1": np.clip(0.3 + 0.4 * va.y, 0.05, 0.95)}).to_csv(ext, index=False)
    res = tmp_path / "res"
    run("03_aggregate.py", "--preds-dir", preds, "--out-dir", res, "--external", f"A/binary_class:probe v2 stand-in={ext}")
    sbs = pd.read_csv(res / "side_by_side_A_binary_class_seed42.csv")
    row = sbs[sbs.model == "probe v2 stand-in"]
    assert len(row) == 1 and row.iloc[0].n_val == 428 and row.iloc[0].roc_auc > 0.9
    wrong = tmp_path / "wrong.csv"
    pd.DataFrame({"clump_id": va.clump_id[:-3], "y": va.y[:-3], "probability_class_1": 0.5}).to_csv(wrong, index=False)
    r = run("03_aggregate.py", "--preds-dir", preds, "--out-dir", tmp_path / "res2", "--external",
            f"A/binary_class:bad={wrong}", check=False)
    assert r.returncode != 0 and "clump set differs" in r.stderr
