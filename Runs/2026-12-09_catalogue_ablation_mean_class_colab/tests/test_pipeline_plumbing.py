"""Pipeline plumbing on synthetic inputs: loading and verification, cache and resume, tables, results.md, plots, packaging, code origin, versions."""
import copy
import hashlib
import json
import shutil
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import abl_features as F
import abl_models_mc as M
import abl_pipeline_mc as P
from conftest import CODE

SMALL_SETS = ("full",) + tuple(f"drop_group_{g}" for g in F.GROUP_NAMES) + ("det70_only",)


def _cfg(**kw):
    base = dict(feature_sets=SMALL_SETS, models=M.MODEL_NAMES, n_boot=40, repeats=2, n_jobs=2)
    base.update(kw)
    return P.Config(**base)


# --- loading and verification -------------------------------------------------------------------------------------------------------
def test_load_inputs_reads_the_synthetic_directory(synth_inputs):
    tr, va = synth_inputs.split()
    assert len(tr) == 300 and len(va) == 120 and tuple(tr.columns) == P.DATA_COLUMNS
    assert synth_inputs.train_mean == float(tr["y"].mean())
    assert set(synth_inputs.ref_preds.columns) >= set(P.REF_PRED_COLUMNS.values())


def _copy_dir(src, dst):
    shutil.copytree(src, dst)
    return dst


def _rewrite(d, name, new_bytes):
    """Replace a member and keep the receipt consistent (a forged-consistent receipt), as a determined edit would."""
    (d / name).write_bytes(new_bytes)
    rec = json.loads((d / "receipt.json").read_text())
    rec["files"][name] = {"sha256": hashlib.sha256(new_bytes).hexdigest(), "bytes": len(new_bytes)}
    if name == "plan.json":
        rec["plan_json_sha256"] = rec["files"][name]["sha256"]
    (d / "receipt.json").write_text(json.dumps(rec))


def test_load_inputs_refuses_a_changed_file_and_a_changed_plan(synth_dir, tmp_path):
    d = _copy_dir(synth_dir, tmp_path / "x")
    P.load_inputs(d)
    (d / "data" / "mean_class_train.csv").write_bytes((d / "data" / "mean_class_train.csv").read_bytes() + b"\n")
    with pytest.raises(P.InputError, match="SHA-256"):
        P.load_inputs(d)
    d2 = _copy_dir(synth_dir, tmp_path / "y")
    plan = json.loads((d2 / "plan.json").read_text())
    plan["bootstrap"]["n_boot"] = 1000
    (d2 / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    with pytest.raises(P.InputError, match="plan.json"):
        P.load_inputs(d2)


@pytest.mark.parametrize("edit,match", [
    (lambda df: df.assign(partition="validation"), "partition"),
    (lambda df: df.assign(y=df["y"].where(df.index != 0, 2.5)), r"\[1, 2\]"),
    (lambda df: df.assign(y=df["y"].where(df.index != 0, np.nan)), r"\[1, 2\]"),
    (lambda df: df.assign(clump_id=df["clump_id"].where(df.index != 1, df["clump_id"].iloc[0])), "duplicate"),
    (lambda df: df.assign(pmw_glon_deg=df["pmw_glon_deg"].where(df.index != 2, np.nan)), "position"),
    (lambda df: df.assign(f24=1.0), "columns|Forbidden"),
    (lambda df: df.drop(columns=["mass"]), "columns"),
    (lambda df: df.iloc[:-1], "rows"),
])
def test_load_inputs_refuses_bad_train_data_even_with_a_consistent_receipt(synth_dir, tmp_path, edit, match):
    d = _copy_dir(synth_dir, tmp_path / "x")
    name = "data/mean_class_train.csv"
    df = pd.read_csv(d / name, dtype={"clump_id": str, "component": str}, float_precision="round_trip")
    new = edit(df).to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    _rewrite(d, name, new)
    with pytest.raises((P.InputError, AssertionError), match=match):
        P.load_inputs(d)


def test_load_inputs_refuses_shared_components_and_wrong_cohort(synth_dir, tmp_path):
    d = _copy_dir(synth_dir, tmp_path / "x")
    name = "data/mean_class_validation.csv"
    df = pd.read_csv(d / name, dtype={"clump_id": str, "component": str}, float_precision="round_trip")
    df.loc[0, "component"] = "tc0"                                              # a train component
    _rewrite(d, name, df.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode())
    with pytest.raises(P.InputError, match="share"):
        P.load_inputs(d)
    d2 = _copy_dir(synth_dir, tmp_path / "y")
    rec = json.loads((d2 / "receipt.json").read_text())
    rec["sample"] = "A"
    (d2 / "receipt.json").write_text(json.dumps(rec))
    with pytest.raises(P.InputError, match="sample B"):
        P.load_inputs(d2)
    d3 = _copy_dir(synth_dir, tmp_path / "z")
    rec = json.loads((d3 / "receipt.json").read_text())
    rec["partitions_present"] = ["train", "validation", "other"]
    (d3 / "receipt.json").write_text(json.dumps(rec))
    with pytest.raises(P.InputError, match="partitions"):
        P.load_inputs(d3)


def test_load_inputs_refuses_misaligned_reference_predictions(synth_dir, tmp_path):
    d = _copy_dir(synth_dir, tmp_path / "x")
    name = "reference/round2_full_validation_predictions.csv"
    df = pd.read_csv(d / name, dtype={"clump_id": str}, float_precision="round_trip").iloc[::-1]
    _rewrite(d, name, df.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode())
    with pytest.raises(P.InputError, match="aligned"):
        P.load_inputs(d)


def test_zip_member_check_accepts_the_synthetic_zip_and_refuses_foreign_members(synth_zip, tmp_path):
    P.verify_zip_members(synth_zip)
    marker = "te" + "st"
    for member in (f"data/{marker}_buffer_0arcmin.csv", "data/mean_class_extra.csv", "notes.txt", f"x/{marker}.csv", "code/sub/dir.py", "../escape.py"):
        out = tmp_path / "bad.zip"
        with zipfile.ZipFile(synth_zip) as zin, zipfile.ZipFile(out, "w") as zout:
            for n in zin.namelist():
                zout.writestr(n, zin.read(n))
            zout.writestr(member, "clump_id\n1\n")
        with pytest.raises(P.InputError):
            P.verify_zip_members(out)
    out = tmp_path / "tampered.zip"
    with zipfile.ZipFile(synth_zip) as zin, zipfile.ZipFile(out, "w") as zout:
        for n in zin.namelist():
            zout.writestr(n, zin.read(n) + (b"x" if n == "plan.json" else b""))
    with pytest.raises(P.InputError, match="SHA-256"):
        P.verify_zip_members(out)
    out = tmp_path / "missing.zip"
    with zipfile.ZipFile(synth_zip) as zin, zipfile.ZipFile(out, "w") as zout:
        for n in zin.namelist():
            if n != "reference/round2_reference.json":
                zout.writestr(n, zin.read(n))
    with pytest.raises(P.InputError, match="missing"):
        P.verify_zip_members(out)


def test_the_allow_list_regex_accepts_exactly_the_planned_names():
    ok = ["receipt.json", "plan.json", "data/mean_class_train.csv", "data/mean_class_validation.csv", "reference/round2_reference.json",
          "reference/round2_full_validation_predictions.csv", "code/abl_pipeline_mc.py", "code/tfc_features.py"]
    marker = "te" + "st"
    bad = [f"data/mean_class_{marker}.csv", "data/presence_train.csv", "data/mean_class_train.csv.bak", "code/x.pyc", "code/a/b.py", "other.json", "data/../plan.json",
           f"reference/round3_full_validation_predictions.csv", f"data/{marker}_buffer_0arcmin.csv"]
    assert all(P.ALLOWED_ZIP_NAMES.match(n) for n in ok) and not any(P.ALLOWED_ZIP_NAMES.match(n) for n in bad)
    assert all(P.HELD_OUT_NAME.search(n) for n in (f"{marker}_buffer_0arcmin.csv", f"a/{marker}.csv", f"frozen_{marker}_x", f"data/mean_class_{marker}.csv"))
    assert not P.HELD_OUT_NAME.search("data/mean_class_train.csv") and not P.HELD_OUT_NAME.search("latest.csv")


# --- cache and resume ----------------------------------------------------------------------------------------------------------------
def test_cache_resume_gives_identical_predictions_with_no_refit(fake_lightgbm, synth_inputs, sig, tmp_path):
    cfg = _cfg()
    c1 = P.FitCache(tmp_path / "cache", sig)
    p1 = P.run_fits(synth_inputs, cfg, c1, progress=lambda *a: None)
    assert c1.misses == len(p1) and c1.hits == 0 and len(p1) == len(SMALL_SETS) * 2 * 3
    c2 = P.FitCache(tmp_path / "cache", sig)
    p2 = P.run_fits(synth_inputs, cfg, c2, progress=lambda *a: None)
    assert c2.hits == len(p2) and c2.misses == 0 and all(np.array_equal(p1[k], p2[k]) for k in p1)


def test_resume_after_a_partial_run_refits_only_the_missing_fits(fake_lightgbm, synth_inputs, sig, tmp_path):
    cfg = _cfg()
    P.run_fits(synth_inputs, cfg, P.FitCache(tmp_path / "cache", sig), P.job_list(cfg, fs_names=("full",)), progress=lambda *a: None)
    c = P.FitCache(tmp_path / "cache", sig)
    P.run_fits(synth_inputs, cfg, c, progress=lambda *a: None)
    assert c.hits == 2 * 3 and c.misses == (len(SMALL_SETS) - 1) * 2 * 3


def test_cache_refuses_another_plan_or_other_library_versions(synth_inputs, sig, tmp_path):
    P.FitCache(tmp_path / "cache2", sig)
    with pytest.raises(P.InputError, match="plan_sha256"):
        P.FitCache(tmp_path / "cache2", {**sig, "plan_sha256": "0" * 64})
    with pytest.raises(P.InputError, match="receipt_sha256"):
        P.FitCache(tmp_path / "cache2", {**sig, "receipt_sha256": "0" * 64})
    with pytest.raises(P.InputError, match="library versions"):
        P.FitCache(tmp_path / "cache2", {**sig, "versions": {**sig["versions"], "scikit-learn": "0.0"}})
    P.FitCache(tmp_path / "cache2", {**sig, "versions": {**sig["versions"], "scikit-learn": "0.0"}}, allow_env_change=True)


def test_job_list_covers_sets_models_and_seeds(plan_template):
    cfg = P.config_from_plan(plan_template, 2)
    jobs = P.job_list(cfg)
    assert len(jobs) == 25 * 2 * 3 and jobs[0] == ("full", "lgbm_regressor", 42) and len(set(jobs)) == len(jobs)
    assert {j[2] for j in jobs} == set(M.SEEDS) and {j[0] for j in jobs} == set(F.FEATURE_SET_NAMES)
    assert P.job_list(cfg, fs_names=("full",)) == [("full", m, s) for m in M.MODEL_NAMES for s in M.SEEDS]


# --- config ---------------------------------------------------------------------------------------------------------------------------
def test_config_from_plan_and_smoke_detection(plan_template, synth_inputs):
    cfg = P.config_from_plan(plan_template, 3)
    assert cfg.n_boot == 2000 and cfg.repeats == 20 and cfg.base_seed == 20261209 and cfg.seeds == (42, 17, 103) and cfg.n_jobs == 3
    assert cfg.feature_sets[0] == "full" and len(cfg.feature_sets) == 25 and cfg.models == M.MODEL_NAMES
    assert not cfg.is_smoke(plan_template) and cfg.missing_models(plan_template) == []
    for kw in ({"n_boot": 10}, {"repeats": 1}, {"seeds": (42,)}, {"base_seed": 1}, {"feature_sets": ("full",)}):
        assert P.Config(**{**cfg.__dict__, **kw}).is_smoke(plan_template), kw
    assert P.config_from_plan(plan_template, 2, models=("rf_regressor",)).missing_models(plan_template) == ["lgbm_regressor"]
    sc = P.smoke_config(cfg)
    assert sc.is_smoke(plan_template) and sc.n_boot == 50 and "full" in sc.feature_sets and set(sc.feature_sets) <= set(F.FEATURE_SET_NAMES)
    bad = copy.deepcopy(plan_template)
    bad["feature_sets"]["not_a_set"] = {"kind": "x", "columns": ["mass"]}
    with pytest.raises(P.InputError, match="not_a_set|does not define|defines"):
        P.config_from_plan(bad, 1)


def test_compat_smoke_runs_and_names_the_failing_model(fake_lightgbm, synth_inputs, monkeypatch):
    cfg = _cfg()
    P.compat_smoke(synth_inputs, cfg, progress=lambda *a: None)
    orig = M.fit_model

    def boom(name, *a, **k):
        if name == "lgbm_regressor":
            raise TypeError("incompatible")
        return orig(name, *a, **k)

    monkeypatch.setattr(M, "fit_model", boom)
    with pytest.raises(RuntimeError, match="COMPATIBILITY CHECK FAILED for lgbm_regressor"):
        P.compat_smoke(synth_inputs, cfg, progress=lambda *a: None)


# --- tables, results.md, plots, zip ---------------------------------------------------------------------------------------------------
@pytest.fixture()
def finished(fake_lightgbm, synth_inputs, sig, tmp_path):
    cfg = _cfg()
    inputs = synth_inputs
    metas = {}
    preds = P.run_fits(inputs, cfg, P.FitCache(tmp_path / "cache", sig), metas=metas, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    deltas = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    perm = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    verdict = P.decide(deltas, inputs.plan, cfg.models)
    gate = P.gate_table(inputs, preds, cfg)
    const = P.constant_baseline(inputs)
    chk = P.seed_statistics_check(preds, agg, cfg)
    run = {"started": "now", "environment": P.environment_record(2), "determinism": {"n_jobs": 2, "repeat_bit_identical": True},
           "lightgbm": {"round2": "4.6.0 (CUDA build)", "pin": "4.6.0", "installed_before": "4.4.0", "action": "installed lightgbm==4.6.0", "installed_after": "4.6.0",
                        "in_use": "4.6.0"}, "groups": P.group_record(inputs), "seed_statistic_check": chk.to_dict("records")}
    return types.SimpleNamespace(inputs=inputs, cfg=cfg, preds=preds, metas=metas, per=per, agg=agg, deltas=deltas, perm=perm, verdict=verdict, gate=gate, const=const,
                                 run=run, chk=chk)


def test_point_tables_have_seed42_and_mean3_and_the_constant_baseline(finished):
    f = finished
    assert set(f.agg.aggregation) == {"seed42", "mean3"} and len(f.per) == len(f.preds)
    rf = f.agg[(f.agg.model == "rf_regressor") & (f.agg.feature_set == "full")]
    assert rf[rf.aggregation == "mean3"].sd_rmse.iloc[0] > 0 and rf[rf.aggregation == "seed42"].sd_rmse.isna().all()
    s42 = f.per[(f.per.model == "rf_regressor") & (f.per.feature_set == "full") & (f.per.seed == 42)].rmse.iloc[0]
    assert rf[rf.aggregation == "seed42"].rmse.iloc[0] == pytest.approx(s42)
    assert rf[rf.aggregation == "mean3"].rmse.iloc[0] == pytest.approx(f.per[(f.per.model == "rf_regressor") & (f.per.feature_set == "full")].rmse.mean())
    c = f.const.iloc[0]
    y = f.inputs.frames["validation"]["y"].to_numpy()
    assert c["train_mean"] == f.inputs.train_mean and c["rmse"] == pytest.approx(np.sqrt(np.mean((y - c["train_mean"]) ** 2))) and c["n_validation"] == len(y)
    assert c["mae"] == pytest.approx(np.mean(np.abs(y - c["train_mean"])))
    assert f.agg.n_features[f.agg.feature_set == "det70_only"].eq(1).all() and f.agg.n_features[f.agg.feature_set == "full"].eq(14).all()


def test_results_markdown_states_the_scope_the_gate_the_verdict_and_the_constant(finished):
    f = finished
    md = P.build_results_md(f.inputs, f.cfg, f.run, f.per, f.agg, f.deltas, f.perm, f.verdict, f.gate, f.const, f.metas)
    assert "SMOKE RUN" in md and f.inputs.plan_sha256 in md and f.inputs.receipt_sha256 in md
    for needle in ("Reproduction gate", "Pre-registered verdict", "constant RMSE", "train mean", "Grouped permutation importance", "## Notes",
                   "Seed statistics check (measured)", "Leave-one-group-out: Delta MAE", "Delta R^2 against the constant", "Group-only sets", "70 micron controls",
                   "Leave-one-feature-out", "Validation clumps: 120 in", "sky blocks of 0.5 x 0.5 degrees", "CUDA", "CPU only"):
        assert needle in md, needle
    assert "LightGBM version record: round 2 used 4.6.0 (CUDA build); pin 4.6.0; installed before this run: 4.4.0; action: installed lightgbm==4.6.0" in md
    assert "INCOMPLETE RUN" not in md and "Groups called important:" in md
    md2 = P.build_results_md(f.inputs, f.cfg, {k: v for k, v in f.run.items() if k not in ("seed_statistic_check", "lightgbm", "groups", "determinism")},
                             f.per, f.agg, f.deltas, f.perm, f.verdict, f.gate, f.const)
    assert "The check was not run." in md2


def test_results_markdown_flags_an_incomplete_run(fake_lightgbm, synth_inputs, sig, tmp_path):
    cfg = _cfg(models=("rf_regressor",))
    inputs = synth_inputs
    metas = {}
    preds = P.run_fits(inputs, cfg, P.FitCache(tmp_path / "c", sig), metas=metas, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    deltas = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    perm = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    verdict = P.decide(deltas, inputs.plan, cfg.models)
    assert set(verdict.verdict) == {"not_evaluated"}
    gate = P.gate_table(inputs, preds, cfg)
    run = {"started": "now", "environment": P.environment_record(2)}
    md = P.build_results_md(inputs, cfg, run, per, agg, deltas, perm, verdict, gate, P.constant_baseline(inputs))
    assert "INCOMPLETE RUN: not run: lgbm_regressor" in md and "not_evaluated" in md
    out = tmp_path / "out"
    figs = P.make_plots(out, cfg, agg, deltas, perm, P.constant_baseline(inputs))
    assert len(figs) == 4 and "fig2_leave_one_feature_out_mean_class.png" not in figs        # the small configuration has no leave-one-feature-out sets
    assert all((out / f).stat().st_size > 3000 for f in figs)


def test_tables_plots_and_zip(finished, tmp_path):
    f = finished
    out = tmp_path / "out"
    names = P.write_tables(out, {"aggregated_metrics": f.agg, "paired_differences": f.deltas, "permutation_importance": f.perm, "verdict": f.verdict,
                                 "reproduction_gate": f.gate, "constant_baseline": f.const, "fit_metadata": P.fit_metadata_table(f.metas),
                                 "validation_predictions": P.predictions_frame(f.inputs, f.preds)})
    assert all((out / n).exists() for n in names)
    pf = pd.read_csv(out / "validation_predictions.csv")
    assert len(pf) == 120 and pf.shape[1] == 2 + len(f.preds) and "full__lgbm_regressor__42" in pf.columns and "drop_group_G3_70um__rf_regressor__103" in pf.columns
    fm = pd.read_csv(out / "fit_metadata.csv")
    assert len(fm) == len(f.preds) and fm.n_train.eq(300).all() and set(fm.n_features) == {1, 9, 10, 11, 12, 14}
    figs = P.make_plots(out, f.cfg, f.agg, f.deltas, f.perm, f.const)
    assert set(figs) == {"fig1_leave_one_group_out_mean_class.png", "fig3_group_only_and_70um_controls_mean_class.png",
                         "fig4_permutation_importance_mean_class.png", "fig5_rmse_levels_mean_class.png"}       # (no leave-one-feature-out set in this configuration)
    assert all((out / x).stat().st_size > 3000 for x in figs)
    sha = P.zip_outputs(out, tmp_path / "o.zip")
    with zipfile.ZipFile(tmp_path / "o.zip") as z:
        assert set(z.namelist()) >= set(names) | set(figs) and len(sha) == 64
    with pytest.raises(ValueError):
        P.zip_outputs(out, out / "inside.zip")


def test_the_verdict_table_covers_the_four_groups(finished):
    assert list(finished.verdict.group) == list(F.GROUP_NAMES) and set(finished.verdict.verdict) <= {"important", "not_important", "removal_improves"}


def test_fit_metadata_records_clipping_columns_and_threads(finished):
    mt = P.fit_metadata_table(finished.metas)
    assert (mt.n_jobs == 2).all() and (mt.n_clipped >= 0).all()
    meta = finished.metas[("det70_only", "rf_regressor", 42)]
    assert meta["columns"] == ["det70"] and meta["selected_features"] == ["det70"] and meta["device"] == "cpu"


# --- code origin, versions -----------------------------------------------------------------------------------------------------------
def test_assert_code_from_accepts_the_code_dir_and_refuses_strangers(monkeypatch, tmp_path):
    for name, f in list(P.code_modules_in_use().items()):                              # modules other tests imported from elsewhere
        if f is None or not Path(f).is_relative_to(CODE.resolve()):
            monkeypatch.delitem(sys.modules, name)
    mods = P.assert_code_from(CODE)
    assert {"abl_pipeline_mc", "abl_models_mc", "tfc_features", "abl_boot", "abl_features", "abl_metrics_mc"} <= set(mods)
    with pytest.raises(P.InputError, match="outside"):
        P.assert_code_from(tmp_path)
    fake = types.ModuleType("tfc_elsewhere")
    fake.__file__ = str(tmp_path / "tfc_elsewhere.py")
    monkeypatch.setitem(sys.modules, "tfc_elsewhere", fake)
    with pytest.raises(P.InputError, match="tfc_elsewhere"):
        P.assert_code_from(CODE)
    monkeypatch.delitem(sys.modules, "tfc_elsewhere")
    nofile = types.ModuleType("abl_nofile")
    monkeypatch.setitem(sys.modules, "abl_nofile", nofile)
    with pytest.raises(P.InputError, match="abl_nofile"):
        P.assert_code_from(CODE)
    monkeypatch.delitem(sys.modules, "abl_nofile")
    stale = types.ModuleType("_abl_frozen_model")
    stale.__file__ = str(tmp_path / "maruccia_model_frozen.py")
    monkeypatch.setitem(sys.modules, "_abl_frozen_model", stale)
    with pytest.raises(P.InputError, match="_abl_frozen_model"):
        P.assert_code_from(CODE)


def test_versions_report_the_lightgbm_module_in_use(monkeypatch):
    monkeypatch.delitem(sys.modules, "lightgbm", raising=False)
    before = P.versions()["lightgbm"]
    live = types.ModuleType("lightgbm")
    live.__version__ = "9.9.9"
    monkeypatch.setitem(sys.modules, "lightgbm", live)
    assert P.versions()["lightgbm"] == "9.9.9"
    monkeypatch.delitem(sys.modules, "lightgbm")
    assert P.versions()["lightgbm"] == before


def test_lightgbm_available_reflects_importability(monkeypatch):
    monkeypatch.setitem(sys.modules, "lightgbm", None)                    # a None entry makes `import lightgbm` fail
    assert P.lightgbm_available() is False
    monkeypatch.setitem(sys.modules, "lightgbm", types.ModuleType("lightgbm"))
    assert P.lightgbm_available() is True


def test_environment_record_is_cpu_only(synth_inputs):
    rec = P.environment_record(3)
    assert rec["n_jobs"] == 3 and rec["lightgbm_device_type"] == "cpu" and rec["cpu_count"] >= 1
    assert "NOT used" in rec["gpu"] or "no NVIDIA" in rec["gpu"]
