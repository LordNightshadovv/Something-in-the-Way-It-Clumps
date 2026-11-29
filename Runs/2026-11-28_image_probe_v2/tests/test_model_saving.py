"""Saved probe heads: round trips on random data, modes and the size estimate, the smoke rule, the manifest."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fit_probe_v2 as FP
import v2_heads as HD
import v2_labels as LB
import v2_lib as V

RUN = Path(__file__).resolve().parents[1]
SPEC_FILE = RUN / "configs/rerun_config.json"


def toy(n=400, p=80, seed=0, task="presence"):
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, p)).astype(np.float32)
    F[:, 0] *= 5
    F[:, 3] += 10
    logn = rng.normal(5.0, 0.4, n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(F[:, 1] + 0.5 * F[:, 2])))).astype(float) if task != "mean_class" else \
        np.clip(1.5 + 0.2 * F[:, 1] + rng.normal(0, 0.2, n), 1.0, 2.0)
    tr, va = np.arange(300), np.arange(300, n)
    return F, logn, y, tr, va


def spec_for(area="none", task="presence", family="cnn", net="resnet18"):
    if family == "cnn":
        return V.Spec("B", 0, "cnn", "v1", "gray", net, "none", "field", area, task)
    return V.Spec("B", 0, "control", "v1", "", net, "none", "", area, task)


def run_one(tmp_path, spec, mode="all", F=None, smoke=True, **kw):
    Fm, logn, y, tr, va = toy(task=spec.task)
    F = Fm if F is None else F
    dest = tmp_path / "heads"
    decision = {"mode": mode, "requested": mode, "n_configurations": 1}
    saver = HD.HeadSaver(dest, decision, label_version="v3.2", label_receipt={"label_version": "v3.2"}, run_id="unit", smoke=smoke)
    fits = tmp_path / "fits"
    fits.mkdir(exist_ok=True)
    out = FP.run_spec(spec, F, logn, tr, va, y, fits, 1, 500, 1e-6, saver, "v3.2", {"export_labels": SPEC_FILE}, None)
    saver.finish()
    return dest, fits, out, (F, logn, y, tr, va)


@pytest.mark.parametrize("task", ["presence", "binary_class", "mean_class"])
@pytest.mark.parametrize("area", ["none", "logN", "logN_free"])
def test_every_saved_penalty_reproduces_the_fits_validation_predictions(tmp_path, task, area):
    spec = spec_for(area, task)
    dest, fits, out, (F, logn, y, tr, va) = run_one(tmp_path, spec, "all")
    head = HD.SavedHead(dest / f"{spec.key()}.npz")
    assert len(head.lam) == 19 and head.grid_index.tolist() == list(range(19)) and head.kind == V.TASK_KIND[task]
    stored = np.load(fits / f"{spec.key()}.npz")["val_pred_raw"]
    Fva = F[va]
    lva = None if area == "none" else logn[va]
    for row, gi in enumerate(head.grid_index):
        np.testing.assert_allclose(head.predict_raw(Fva, lva, row), stored[gi], rtol=0, atol=1e-12)
    # the saved standardisation is the fit's own, bit for bit
    _, zva = V.standardize_with_area(F[tr], Fva, None if area == "none" else logn[tr], lva, area)
    np.testing.assert_array_equal(head.standardize(Fva, lva), zva)
    assert head.a["feature_mean"].shape == (F.shape[1] + (area != "none"),) and float(head.a["area_scale"]) == (V.AREA_SCALE[area] or 1.0)


def test_controls_with_the_unregularised_option_and_the_area_only_control(tmp_path):
    for net, area in (("bright_ell", "none"), ("bright_field", "logN"), ("area_only", "logN_free")):
        spec = spec_for(area, "presence", "control", net)
        F = None if net == "area_only" else toy(p=20 if net == "bright_ell" else 10)[0]
        Fm, logn, y, tr, va = toy(p=20)
        if net == "bright_field":
            F = Fm[:, :10]
        elif net == "bright_ell":
            F = Fm
        dest = tmp_path / net
        saver = HD.HeadSaver(dest, {"mode": "all", "requested": "all", "n_configurations": 1}, label_version="v3.2", label_receipt={}, run_id="u", smoke=True)
        fits = tmp_path / f"fits_{net}"
        fits.mkdir()
        FP.run_spec(spec, F, logn, tr, va, y, fits, 1, 500, 1e-6, saver, "v3.2", {}, FP.Workspace.feature_names(spec))
        head = HD.SavedHead(dest / f"{spec.key()}.npz")
        assert len(head.lam) == 20 and head.lam[0] == 0.0 and np.isnan(head.a["sk_param"][0])             # lambda = 0: unregularised
        stored = np.load(fits / f"{spec.key()}.npz")["val_pred_raw"]
        for row, gi in enumerate(head.grid_index):
            np.testing.assert_allclose(head.predict_raw(None if F is None else F[va], None if area == "none" else logn[va], row), stored[gi], rtol=0, atol=1e-12)
        names = [str(x) for x in head.a["feature_names"]]
        assert (names[-1] == "log_n_ellipse") == (area != "none") and (len(names) > 0)


def test_selected_mode_saves_only_the_penalties_the_aggregation_can_select(tmp_path):
    spec = spec_for("none", "mean_class")
    dest, fits, out, _ = run_one(tmp_path, spec, "selected")
    head = HD.SavedHead(dest / f"{spec.key()}.npz")
    side = json.loads((dest / f"{spec.key()}.json").read_text())
    roles = side["roles"]
    assert set(roles) == {"full_grid", "v1_subgrid", "full_grid_unclipped", "v1_subgrid_unclipped"} and sorted(set(roles.values())) == head.grid_index.tolist() == side["saved_grid_indices"]
    # the roles are what aggregate_v2 selects: smallest main metric, ties to the stronger penalty, full grid / v1's 13 values
    grid = out["grid"]
    vals = [g["val"]["rmse"] for g in grid]
    assert roles["full_grid"] == V.select_best(vals)
    keep = [i for i, l in enumerate(out["lambda_grid"]) if l >= 1e-4 * (1 - 1e-9) and l > 0]
    assert len(keep) == 13 and roles["v1_subgrid"] == keep[V.select_best([vals[i] for i in keep])]
    assert roles["full_grid_unclipped"] == V.select_best([g["val_unclipped"]["rmse"] for g in grid])
    # a classifier has two roles
    cspec = spec_for("none", "presence")
    d2, _, _, _ = run_one(tmp_path / "c", cspec, "selected")
    assert set(json.loads((d2 / f"{cspec.key()}.json").read_text())["roles"]) == {"full_grid", "v1_subgrid"}
    # saved heads still reproduce the stored predictions
    stored = np.load(fits / f"{spec.key()}.npz")["val_pred_raw"]
    F, logn, y, tr, va = toy(task="mean_class")
    for row, gi in enumerate(head.grid_index):
        np.testing.assert_allclose(head.predict_raw(F[va], None, row), stored[gi], rtol=0, atol=1e-12)
    assert len(head.grid_index) < 19


def test_the_size_estimate_matches_the_bytes_written_and_the_full_plan_is_far_below_two_gb(tmp_path):
    spec = spec_for("logN", "presence")
    for mode in ("all", "selected"):
        dest, _, _, _ = run_one(tmp_path / mode, spec, mode)
        actual = (dest / f"{spec.key()}.npz").stat().st_size
        # compare the formula of estimate_bytes on this p (80 features + log N)
        p = 81
        k = 19 if mode == "all" else 2
        assert abs(actual - (k * (p * 8 + 32) + 2 * p * 8)) < 0.25 * actual + 3000
    cfg = V.load_config(SPEC_FILE)
    specs = V.enumerate_specs(cfg)
    d = HD.choose_mode("auto", specs)
    assert d["n_configurations"] == 540 and d["mode"] == "all" and 0.2 < d["estimated_gb_all"] < 0.6 and d["estimated_gb_selected"] < 0.12
    assert HD.choose_mode("auto", specs, max_all_gb=0.1)["mode"] == "selected"                       # above the limit: selected only
    assert HD.choose_mode("selected", specs)["mode"] == "selected" and HD.choose_mode("all", specs, max_all_gb=0.001)["mode"] == "all"   # a flag forces it
    with pytest.raises(ValueError):
        HD.choose_mode("everything", specs)
    assert cfg["model_saving"]["mode"] == "auto" and cfg["model_saving"]["all_heads_max_gb"] == 2.0


def test_smoke_runs_refuse_models_directories_and_default_to_the_work_directory(tmp_path):
    work = tmp_path / "w"
    assert HD.resolve_models_dir(None, smoke=True, work=work, run_id="r") == work / "saved_heads" / "r"
    assert HD.resolve_models_dir(None, smoke=False, work=work, run_id="r") == work / "Models" / "round3_post_antigravity" / "image_probe_v2" / "r"
    for bad in (work / "Models" / "x", RUN.parents[1] / "Models" / "round3_post_antigravity" / "image_probe_v2" / "r", tmp_path / "models"):
        with pytest.raises(HD.ModelDirError, match="smoke"):
            HD.resolve_models_dir(bad, smoke=True, work=work, run_id="r")
        with pytest.raises(HD.ModelDirError, match="smoke"):
            HD.HeadSaver(bad / "h", {"mode": "all"}, label_version="v3.2", label_receipt={}, run_id="r", smoke=True)
    HD.resolve_models_dir(work / "Models" / "x", smoke=False, work=work, run_id="r")               # a real run may use one
    # the command line: a smoke run needs --work, 'none' is for smoke runs only
    base = [sys.executable, "-B", str(RUN / "scripts/fit_probe_v2.py"), "--config", str(SPEC_FILE)]
    r = subprocess.run(base + ["--smoke", "--dry-run"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and "--smoke needs an explicit --work" in (r.stderr + r.stdout)
    r = subprocess.run(base + ["--save-heads", "none", "--dry-run"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and "only allowed in a --smoke run" in (r.stderr + r.stdout)
    r = subprocess.run(base + ["--smoke", "--work", str(tmp_path / "w"), "--models-dir", str(tmp_path / "Models" / "x"), "--tiers", "buffer", "--samples", "B",
                               "--buffers", "1", "--controls-only", "--dry-run"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0 and "label_version v3.2" in r.stdout and "mode all" in r.stdout        # (the dry run stops before any directory is made)


def test_manifest_hashes_sidecars_and_the_refresh_command(tmp_path):
    spec = spec_for("none", "presence")
    dest, _, _, _ = run_one(tmp_path, spec, "all")
    man = pd.read_csv(dest / "manifest.csv")
    assert set(man.path) == {f"{spec.key()}.npz", f"{spec.key()}.json", "saving.json"} and list(man.columns) == ["path", "sha256", "bytes", "kind", "key"]
    for r in man.itertuples():
        assert HD.sha256_file(dest / r.path) == r.sha256
    assert HD.check_sidecars(dest, "v3.2") == [] and any("label_version" in p for p in HD.check_sidecars(dest, "v3.1"))
    side = json.loads((dest / f"{spec.key()}.json").read_text())
    assert side["n_train"] == 300 and side["npz_sha256"] == HD.sha256_file(dest / f"{spec.key()}.npz") and side["seed"] is None and side["smoke"] is True
    with pytest.raises(HD.ModelDirError):
        HD.SavedHead(dest / f"{spec.key()}.npz", "0" * 64)
    (dest / f"{spec.key()}.npz").write_bytes(b"changed")
    assert any("different SHA-256" in p for p in HD.check_sidecars(dest))
    with pytest.raises(FileExistsError):
        HD.HeadSaver(dest, {"mode": "all"}, label_version="v3.2", label_receipt={}, run_id="u", smoke=True).save(
            spec, coef=np.zeros((19, 2)), intercept=np.zeros(19), lam=V.penalty_grid(False), sk_param=[1.0] * 19, std_mu=np.zeros(2), std_sd=np.ones(2),
            area_scale=1.0, selected={"full_grid": 0}, n_train=1, n_val=1, max_iter=1, tol=1.0, input_files={})


def test_a_finished_fit_without_its_head_is_not_silently_skipped(tmp_path):
    spec = spec_for("none", "presence")
    Fm, logn, y, tr, va = toy()
    fits = tmp_path / "fits"
    fits.mkdir()
    FP.run_spec(spec, Fm, logn, tr, va, y, fits, 1, 500, 1e-6)                              # fitted without saving
    saver = HD.HeadSaver(tmp_path / "h", {"mode": "all"}, label_version="v3.2", label_receipt={}, run_id="u", smoke=True)
    with pytest.raises(RuntimeError, match="without saving its head"):
        FP.run_spec(spec, Fm, logn, tr, va, y, fits, 1, 500, 1e-6, saver, "v3.2")
