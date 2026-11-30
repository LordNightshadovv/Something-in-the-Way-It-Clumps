"""Tests of the shared-train follow-up (A2 refit, A1 bootstrap).  Train / validation only; nothing here opens a held-out file.

Real-data tests use the files copied back from pt10 (``outputs/cohort``, ``outputs/fits``, ``outputs/external_hook_shared_train``) and skip while
they are absent.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import boot_lib as B
import st_lib as S

RUN = Path(__file__).resolve().parents[1]
FP, V, HD, LB, M = S.load_probe_modules()
BUNDLE = S.TAB_RUN / "outputs/inputs_v3_2"
COHORT = RUN / "outputs/cohort/cohort_rows.csv"
FITS = RUN / "outputs/fits"
HOOK = RUN / "outputs/external_hook_shared_train"
needs_refit = pytest.mark.skipif(not (COHORT.exists() and FITS.exists() and HOOK.exists()), reason="refit outputs not copied back yet")


def _boot_module():
    spec = importlib.util.spec_from_file_location("bootstrap04", RUN / "scripts/04_bootstrap_paired.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---- cohort ----------------------------------------------------------------------------------------------------------------------------
def test_cohort_sizes_equal_the_tabular_bundles():
    mem = S.read_membership()
    for (sample, task), (ntr, nva) in S.COHORT_SIZES.items():
        assert len(S.cohort_ids(mem, sample, task, "train")) == ntr and len(S.cohort_ids(mem, sample, task, "validation")) == nva
        if task == "mean_class":
            continue                                           # the tabular bundle has presence and binary class only
        for part, n in (("train", ntr), ("validation", nva)):
            b = pd.read_csv(BUNDLE / f"catalogue_{task}_{part}.csv", usecols=["clump_id"], dtype={"clump_id": str})
            assert set(b.clump_id) >= set(S.cohort_ids(mem, sample, task, part))
    # the bundle holds both samples' rows of a task: B presence validation 1,809 + A 1,790 clumps in the union (A is a subset of B)
    bv = pd.read_csv(BUNDLE / "catalogue_presence_validation.csv", usecols=["clump_id"])
    assert len(bv) >= 1809


@needs_refit
def test_refit_cohort_rows_are_exactly_the_shared_train_and_validation_rows():
    mem = S.read_membership()
    c = pd.read_csv(COHORT)
    assert set(c.partition) == {"train", "validation"}
    for (sample, task), (ntr, nva) in S.COHORT_SIZES.items():
        for part, n in (("train", ntr), ("validation", nva)):
            got = c[(c["sample"] == sample) & (c.task == task) & (c.partition == part)]
            assert len(got) == n and got.clump_id.is_unique
            assert set(got.clump_id.astype(np.int64).astype(str)) == set(S.cohort_ids(mem, sample, task, part))
        if task != "mean_class":
            for part in ("train", "validation"):
                b = pd.read_csv(BUNDLE / f"catalogue_{task}_{part}.csv", usecols=["clump_id", "y"], dtype={"clump_id": str}).set_index("clump_id")
                got = c[(c["sample"] == sample) & (c.task == task) & (c.partition == part)]
                ids = got.clump_id.astype(np.int64).astype(str)
                assert np.array_equal(b.loc[ids, "y"].to_numpy(float), got.y.to_numpy(float))      # same labels as the tabular bundle


@needs_refit
def test_fits_are_the_shared_train_fits():
    specs = S.build_specs(V)
    assert len(specs) == 60 and len({s.key() for s in specs}) == 60
    frozen_fits = S.PROBE_RUN / "outputs/fits"
    for s in specs:
        assert (frozen_fits / f"{s.key()}.json").exists(), s.key()                      # only configurations of the frozen run
        fit = json.loads((FITS / f"{s.key()}.json").read_text())
        assert fit["label_version"] == "v3.2" and fit["primary_variant"] == "allsub"
        assert fit["n_train"] == S.COHORT_SIZES[(s.sample, s.task)][0] and fit["n_val"] == S.COHORT_SIZES[(s.sample, s.task)][1]
        own = json.loads((frozen_fits / f"{s.key()}.json").read_text())
        assert own["lambda_grid"] == fit["lambda_grid"]                                  # same penalty grid
        assert own["max_iter"] == fit["max_iter"] and own["tol"] == fit["tol"] and own["n_features"] == fit["n_features"]
        assert fit["n_train"] < own["n_train"]                                           # a strict subset of the image probe's own training rows


def test_build_specs_covers_exactly_the_requested_configurations():
    specs = S.build_specs(V)
    cnn = [s for s in specs if s.family == "cnn"]
    ctl = [s for s in specs if s.family == "control"]
    assert len(cnn) == 2 * 3 * 4 and len(ctl) == 2 * 3 * 6
    assert {(s.variant, s.rep, s.ln, s.area, s.buffer) for s in cnn} == {("allsub", "gray", "none", "none", 0)}
    assert {(s.net, s.variant, s.area, s.buffer) for s in ctl} == {(n, v, "none", 0) for n in S.CONTROLS for v in S.VARIANTS}
    assert {s.task for s in specs} == set(S.TASKS) and {s.sample for s in specs} == {"A", "B"}


# ---- selection rule ----------------------------------------------------------------------------------------------------------------------
def test_selected_prediction_follows_the_frozen_rule():
    grid = [{"val": {"log_loss": v}} for v in (0.5, 0.4, 0.4, 0.6)]
    fit = {"task": "presence", "grid": grid}
    z = {"val_pred_raw": np.arange(4)[:, None] * np.ones((4, 3)) / 10}
    pred, best = S.selected_prediction(V, fit, z)
    assert best == 2 and np.allclose(pred, 0.2)                                          # ties go to the stronger (later) penalty
    fit = {"task": "mean_class", "grid": [{"val": {"rmse": 0.3}}, {"val": {"rmse": 0.2}}]}
    z = {"val_pred_raw": np.array([[0.5, 1.5], [2.7, 1.2]])}
    pred, best = S.selected_prediction(V, fit, z)
    assert best == 1 and np.allclose(pred, [2.0, 1.2])                                   # clipped to [1, 2]


# ---- head round trip -------------------------------------------------------------------------------------------------------------------------
def test_head_round_trip_on_synthetic_data(tmp_path):
    rng = np.random.default_rng(3)
    n, p = 300, 12
    Ftr, Fva = rng.normal(size=(n, p)), rng.normal(size=(120, p))
    ytr = (Ftr[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(float)
    spec = V.Spec("B", 0, "cnn", "allsub", "gray", "resnet18", "none", "field", "none", "presence")
    grid = V.penalty_grid(False)
    recs = [FP.fit_predict_model("clf", lam, n, *V.standardize_with_area(Ftr, Fva, None, None, "none")[:1], ytr,
                                 V.standardize_with_area(Ftr, Fva, None, None, "none")[1], 500, 1e-6) for lam in grid]
    mu, sd, ar = V.standardization_params(Ftr, None, "none")
    decision = HD.choose_mode("all", [spec])
    saver = HD.HeadSaver(tmp_path / "heads", decision, label_version="v3.2", label_receipt={}, run_id="t", smoke=True, primary_variant="allsub")
    vals = np.array([np.mean((r[0] - 0.5) ** 2) for r in recs])
    saver.save(spec, coef=np.vstack([r[5] for r in recs]), intercept=np.array([r[6] for r in recs]), lam=grid,
               sk_param=[V.sk_param("clf", lam, n) for lam in grid], std_mu=mu, std_sd=sd, area_scale=ar, selected=HD.selected_indices(grid, vals),
               n_train=n, n_val=120, max_iter=500, tol=1e-6, input_files={})
    saver.finish()
    head = HD.SavedHead(tmp_path / "heads" / f"{spec.key()}.npz", expected_sha256=json.loads((tmp_path / "heads" / f"{spec.key()}.json").read_text())["npz_sha256"])
    for row, gi in enumerate(head.grid_index.tolist()):
        assert np.max(np.abs(head.predict_raw(Fva, None, row) - recs[gi][0])) < 1e-12
    assert HD.check_sidecars(tmp_path / "heads", "v3.2") == []
    with np.load(str(tmp_path / "heads" / f"{spec.key()}.npz"), allow_pickle=False) as z:           # no pickle needed
        assert z["coef"].shape == (len(grid), p)


def _saved_heads_dir():
    ds = sorted(p for p in (S.REPO / "Models/round3_post_antigravity/image_probe_v2_shared_train").glob("*") if p.is_dir())
    return ds[-1] if ds else None


@pytest.mark.skipif(_saved_heads_dir() is None, reason="shared-train heads not copied to Models/ yet")
def test_saved_shared_train_heads_are_consistent():
    d = _saved_heads_dir()
    assert HD.check_sidecars(d, "v3.2") == []
    specs = S.build_specs(V)
    for s in specs:
        side = json.loads((d / f"{s.key()}.json").read_text())
        assert side["label_version"] == "v3.2" and side["smoke"] is False and side["primary_variant"] == "allsub"
        assert side["n_train"] == S.COHORT_SIZES[(s.sample, s.task)][0] and side["n_val"] == S.COHORT_SIZES[(s.sample, s.task)][1]
        head = HD.SavedHead(d / f"{s.key()}.npz", expected_sha256=side["npz_sha256"])
        assert head.coef.shape[1] == side["n_features"] and len(head.grid_index) == len(side["saved_grid_indices"]) > 0
    assert (d / "manifest.csv").exists() and (d / "cohort_receipt.txt").exists()
    ver = RUN / "outputs/heads_verification_shared_train.json"
    if ver.exists():
        v = json.loads(ver.read_text())
        assert v["n_configurations"] == 60 and v["n_problems"] == 0 and v["max_abs_diff_prediction_over_all"] <= 1e-12
        assert v["max_abs_diff_standardisation_over_all"] == 0.0


@needs_refit
def test_hook_files_match_the_fits_and_the_cohort():
    mem = S.read_membership()
    for sample in S.SAMPLES:
        for task in S.TASKS:
            d = pd.read_csv(HOOK / f"image_probe_v2_shared_train__{sample}_{task}_validation.csv", dtype={"clump_id": str}, float_precision="round_trip")
            ids = S.cohort_ids(mem, sample, task, "validation")
            assert d.clump_id.tolist() == ids and d.clump_id.is_unique
            for s in [s for s in S.build_specs(V) if s.sample == sample and s.task == task]:
                fit, npz = S.read_fit(FITS, s.key())
                pred, best = S.selected_prediction(V, fit, npz)
                col = d[S.column_name(s)].to_numpy(float)
                main = V.TASK_MAIN_METRIC[task]
                assert M.all_metrics(task, d.y.to_numpy(float), col)[main] == pytest.approx(fit["grid"][best]["val"][main], abs=1e-9)
                assert np.isfinite(col).all() and (task != "mean_class" or (col.min() >= 1.0 and col.max() <= 2.0))


# ---- bootstrap -----------------------------------------------------------------------------------------------------------------------------
def test_weighted_auc_matches_scikit_learn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.3).astype(float)
    s = np.round(rng.random(400) * 0.6 + 0.3 * y, 2)                                      # coarse scores: many ties
    W = rng.multinomial(400, np.full(400, 1 / 400), size=5).astype(float)
    auc = B.weighted_auc(y, s, W)
    for i in range(5):
        assert auc[i] == pytest.approx(roc_auc_score(y, s, sample_weight=W[i]), abs=1e-12)
    assert B.weighted_auc(y, s, np.ones(400))[0] == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert np.isnan(B.weighted_auc(np.zeros(5), np.arange(5.0), np.ones(5))[0])


def test_cluster_bootstrap_keeps_clusters_whole_and_is_reproducible():
    labels = np.repeat(np.arange(40), 5)
    w1 = V.bootstrap_weights("cluster", len(labels), 50, 7, labels)
    w2 = V.bootstrap_weights("cluster", len(labels), 50, 7, labels)
    w3 = V.bootstrap_weights("cluster", len(labels), 50, 8, labels)
    assert np.array_equal(w1, w2) and not np.array_equal(w1, w3)
    assert (w1.reshape(50, 40, 5) == w1.reshape(50, 40, 5)[:, :, :1]).all()               # every clump of a cluster has the cluster's draw count
    assert (w1.reshape(50, 40, 5)[:, :, 0].sum(axis=1) == 40).all()                       # K draws of K clusters


def _fake_models(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(float)
    base = 0.2 + 0.3 * y
    a = np.clip(base + 0.1 * rng.normal(size=n), 0.02, 0.98)
    b = np.clip(base + 0.2 * rng.normal(size=n), 0.02, 0.98)
    return y, a, [np.clip(b + 0.02 * k, 0.02, 0.98) for k in range(3)]


def test_paired_bootstrap_is_reproducible_with_a_fixed_seed_and_matches_point_metrics():
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
    y, a, bs = _fake_models()
    labels = np.repeat(np.arange(60), 5)
    m1 = B.Model("a", "a", "x", [[a]])
    m2 = B.Model("b", "b", "x", [[p] for p in bs])                                       # three seeds: mean of the per-seed metrics
    seeds = {"cluster": 11, "iid": 12, "tile": 13}
    runs = []
    for _ in range(2):
        W = B.make_weights(V, len(y), {"cluster": labels, "tile": labels // 6}, 200, seeds)
        runs.append({k: (m1.metrics(V, "presence", y, W[k]), m2.metrics(V, "presence", y, W[k])) for k in B.SCHEMES})
    for k in B.SCHEMES:
        for i in (0, 1):
            for metric in B.CLF_METRICS:
                assert np.array_equal(runs[0][k][i][metric], runs[1][k][i][metric])     # identical with the same seeds
    one = np.ones((1, len(y)))
    pa = m1.metrics(V, "presence", y, one)
    assert pa["log_loss"][0] == pytest.approx(log_loss(y, a), abs=1e-12)
    assert pa["average_precision"][0] == pytest.approx(average_precision_score(y, a), abs=1e-12)
    assert pa["roc_auc"][0] == pytest.approx(roc_auc_score(y, a), abs=1e-12)
    pb = m2.metrics(V, "presence", y, one)
    assert pb["log_loss"][0] == pytest.approx(np.mean([log_loss(y, p) for p in bs]), abs=1e-12)      # mean of metrics, not metric of the mean probability
    assert pb["roc_auc"][0] == pytest.approx(np.mean([roc_auc_score(y, p) for p in bs]), abs=1e-12)
    d = runs[0]["cluster"][0]["log_loss"] - runs[0]["cluster"][1]["log_loss"]             # paired difference of the same resamples
    lo, hi = B.interval(V, d)
    assert lo < np.nanmean(d) < hi


@needs_refit
def test_real_bootstrap_runs_reproducibly_on_a_small_cohort():
    mod = _boot_module()
    mem = S.read_membership()
    cohort = pd.read_csv(COHORT)
    r1 = mod.run_sample_task("A", "binary_class", mem, cohort, HOOK, V, 60)
    r2 = mod.run_sample_task("A", "binary_class", mem, cohort, HOOK, V, 60)
    for n in r1["models"]:
        for sc in B.SCHEMES:
            for k, arr in r1["boot"][n][sc].items():
                assert np.array_equal(arr, r2["boot"][n][sc][k], equal_nan=True)
    assert r1["ids"] == S.cohort_ids(mem, "A", "binary_class", "validation") and len(r1["ids"]) == 428
    assert r1["cluster_check"]["same_partition"]
    for n in ("shared:allsub__convnext_tiny__field_target", "own:allsub__convnext_tiny__field_target", "constant", r1["best"]):
        assert n in r1["models"]
    assert r1["models"][r1["best"]].role == "best_catalogue"
    p, q = mod.rows_for(r1, 60, V)
    assert set(p.metric) == set(B.CLF_METRICS) and p.headline.any()
    assert (p.lo_cluster <= p.hi_cluster).all()


# ---- outputs agree with each other and with the frozen aggregation -------------------------------------------------------------------------
AGG = RUN / "outputs/results_v3_2_shared_vs_own_train"
BOOT = RUN / "outputs/bootstrap"


@pytest.mark.skipif(not (AGG.exists() and (BOOT / "point_metrics_shared_validation.csv").exists()), reason="aggregation / bootstrap not run yet")
def test_tabular_aggregation_and_bootstrap_point_metrics_agree():
    pts = pd.read_csv(BOOT / "point_metrics_shared_validation.csv")
    n = 0
    for sample in S.SAMPLES:
        for task in ("presence", "binary_class"):
            sbs = pd.read_csv(AGG / f"side_by_side_{sample}_{task}_mean3.csv").set_index("model")
            d = pts[(pts["sample"] == sample) & (pts.task == task)]
            for model in d.model.unique():
                if not model.startswith(("shared:", "own:", "cat:")):
                    continue
                kind, cfg = model.split(":", 1)
                if kind == "cat":
                    key = {"lgbm_frozen": "LightGBM, frozen (macro_f1@0.5-selected)", "lgbm_logloss_optimal": "LightGBM, log_loss-optimal",
                           "rf_frozen": "random forest, frozen (macro_f1@0.5-selected)", "rf_logloss_optimal": "random forest, log_loss-optimal",
                           "linear_l2_plain": "linear L2, no missingness indicators", "linear_l2_missing_ind": "linear L2, with missingness indicators"}[cfg]
                else:
                    key = "image_probe_v2 " + ("shared-train " if kind == "shared" else "own-train ") + cfg.replace("__", " ")
                for metric in ("log_loss", "average_precision", "roc_auc"):
                    v = float(d[(d.model == model) & (d.metric == metric)].value.iloc[0])
                    assert v == pytest.approx(float(sbs.loc[key, metric]), abs=1e-8), (sample, task, model, metric)
                n += 1
    assert n == 26 + 26 + 24 + 24          # 20 image models + 6 (presence) or 4 (binary class) catalogue models per cohort


def test_frozen_runs_still_verify_against_their_freeze_records():
    import subprocess
    import sys
    img = S.PROBE_RUN
    if (img / "FROZEN_round3.json").exists():
        r = subprocess.run([sys.executable, "-B", str(img / "scripts/make_frozen_round3.py"), "--verify"], cwd=img, capture_output=True, text=True)
        assert r.returncode == 0 and "differences: none" in r.stdout, r.stdout + r.stderr
    tab = S.TAB_RUN
    if (tab / "FROZEN_round3.json").exists():
        r = subprocess.run([sys.executable, "-B", str(tab / "freeze_round3.py")], cwd=tab, capture_output=True, text=True)      # dry run: verifies, writes nothing
        assert r.returncode == 0 and "DRY RUN: nothing written" in r.stdout, r.stdout[-600:] + r.stderr[-600:]
