"""Pipeline plumbing on the real inputs with a small configuration: cache and resume, results.md, plots, packaging."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import abl_pipeline as P


@pytest.fixture(scope="module")
def small(inputs, tmp_path_factory):
    cfg = P.Config(tasks=("presence", "binary_class"), feature_sets=("full",) + tuple(f"drop_group_{g}" for g in ("G1_sed_bulk", "G2_luminosity", "G3_70um", "G4_cold_dust")) + ("det70_only",),
                   models=("linear_l2_missing_ind", "rf_logloss_optimal"), n_boot=40, repeats=2, n_jobs=2)
    d = tmp_path_factory.mktemp("work")
    sig = {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()}
    return cfg, d, sig


def test_cache_resume_gives_identical_predictions_with_no_refit(inputs, small):
    cfg, d, sig = small
    c1 = P.FitCache(d / "cache", sig)
    p1 = P.run_fits(inputs, cfg, c1, progress=lambda *a: None)
    assert c1.misses == len(p1) and c1.hits == 0
    c2 = P.FitCache(d / "cache", sig)
    p2 = P.run_fits(inputs, cfg, c2, progress=lambda *a: None)
    assert c2.hits == len(p2) and c2.misses == 0
    assert all(np.array_equal(p1[k], p2[k]) for k in p1)
    assert len(p1) == 2 * 6 * (1 + 3)                                  # tasks x sets x (linear + 3 forest seeds)


def test_cache_refuses_another_plan_or_other_library_versions(inputs, small):
    cfg, d, sig = small
    P.FitCache(d / "cache2", sig)
    with pytest.raises(P.InputError, match="plan_sha256"):
        P.FitCache(d / "cache2", {**sig, "plan_sha256": "0" * 64})
    with pytest.raises(P.InputError, match="library versions"):
        P.FitCache(d / "cache2", {**sig, "versions": {**sig["versions"], "scikit-learn": "0.0"}})
    P.FitCache(d / "cache2", {**sig, "versions": {**sig["versions"], "scikit-learn": "0.0"}}, allow_env_change=True)


def test_tables_results_markdown_plots_and_zip(inputs, small, tmp_path):
    cfg, d, sig = small
    cache = P.FitCache(d / "cache", sig)
    metas = {}
    preds = P.run_fits(inputs, cfg, cache, metas=metas, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    assert set(agg.aggregation) == {"seed42", "mean3"}
    lin = agg[(agg.model == "linear_l2_missing_ind") & (agg.feature_set == "full")]
    assert (lin.sd_log_loss.fillna(0) == 0).all()                       # seedless model: no spread
    rf = agg[(agg.model == "rf_logloss_optimal") & (agg.feature_set == "full") & (agg.task == "presence")]
    assert rf[rf.aggregation == "mean3"].sd_log_loss.iloc[0] > 0
    s42 = per[(per.model == "rf_logloss_optimal") & (per.feature_set == "full") & (per.task == "presence") & (per.seed == 42)].log_loss.iloc[0]
    assert rf[rf.aggregation == "seed42"].log_loss.iloc[0] == pytest.approx(s42)
    const = P.constant_baseline(inputs, cfg)
    deltas = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    perm = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    verdict = P.decide(deltas, inputs.plan, cfg.models)
    assert set(verdict.verdict) == {"not_evaluated"}                    # LightGBM was not run here
    gate = P.gate_table(inputs, preds, cfg, metas=metas)
    run = {"started": "now", "environment": P.environment_record(2), "determinism": None}
    md = P.build_results_md(inputs, cfg, run, per, agg, deltas, perm, verdict, gate, const)
    assert "SMOKE RUN" in md and "INCOMPLETE RUN" in md and inputs.plan_sha256 in md and "Pre-registered verdict" in md
    out = tmp_path / "out"
    names = P.write_tables(out, {"aggregated_metrics": agg, "paired_differences": deltas})
    figs = P.make_plots(out, cfg, agg, deltas, perm, const)
    assert "fig1_leave_one_group_out_presence.png" in figs and all((out / f).stat().st_size > 5000 for f in figs)
    sha = P.zip_outputs(out, tmp_path / "o.zip")
    with zipfile.ZipFile(tmp_path / "o.zip") as z:
        assert set(z.namelist()) >= set(names) | set(figs) and len(sha) == 64
    with pytest.raises(ValueError):
        P.zip_outputs(out, out / "inside.zip")


def test_metadata_and_prediction_tables(inputs, small):
    cfg, d, sig = small
    metas, cache = {}, P.FitCache(d / "cache", sig)
    preds = P.run_fits(inputs, cfg, cache, metas=metas, progress=lambda *a: None)
    mt = P.fit_metadata_table(metas)
    assert len(mt) == len(preds) and mt[mt.model == "linear_l2_missing_ind"].selected_C.notna().all()
    pf = P.predictions_frame(inputs, preds, "presence")
    assert len(pf) == 1809 and pf.shape[1] == 2 + len([k for k in preds if k[0] == "presence"])


def test_compat_smoke_and_smoke_config(inputs, small):
    cfg, _, _ = small
    P.compat_smoke(inputs, cfg, progress=lambda *a: None)
    sc = P.smoke_config(P.config_from_plan(inputs.plan, 2))
    assert sc.is_smoke(inputs.plan) and sc.n_boot == 50 and "full" in sc.feature_sets
    assert not P.config_from_plan(inputs.plan, 2).is_smoke(inputs.plan)
    assert P.config_from_plan(inputs.plan, 2, models=("linear_l2_missing_ind",)).missing_models(inputs.plan) == ["lgbm_logloss_optimal", "rf_logloss_optimal"]


# ---------------------------------------------------------------------------------------------------------------------------------
# plan revision 3: gate scope and flags, seed statistics check, selected C, code origin, versions
# ---------------------------------------------------------------------------------------------------------------------------------
import sys
import types
from pathlib import Path

import abl_features as F
import abl_models as M
from conftest import CODE


def _gate_row(task, model, passed):
    return {"task": task, "model": model, "passed": passed, "log_loss_mean3": 0.5, "round3_mean3": 0.49, "abs_diff": 0.01, "tolerance": 1e-3,
            "matched_environment": False}


def _table(failing=()):
    return pd.DataFrame([_gate_row(t, m, (t, m) not in failing) for t in P.TASKS for m in M.MODEL_NAMES])


@pytest.mark.parametrize("task", P.TASKS)
@pytest.mark.parametrize("model", ["lgbm_logloss_optimal", "linear_l2_missing_ind"])
def test_a_decision_model_gate_failure_stops_the_run(task, model):
    with pytest.raises(P.GateFailure, match="REPRODUCTION GATE FAILED") as e:
        P.raise_if_gate_failed(_table(failing={(task, model)}))
    assert f"{task}/{model}" in str(e.value)


@pytest.mark.parametrize("failing", [{("presence", "rf_logloss_optimal")}, {("binary_class", "rf_logloss_optimal")},
                                     {("presence", "rf_logloss_optimal"), ("binary_class", "rf_logloss_optimal")}])
def test_a_forest_only_gate_failure_is_a_loud_warning_not_a_stop(failing, capsys):
    warn = P.raise_if_gate_failed(_table(failing=failing))
    out = capsys.readouterr().out
    assert warn and "WARNING" in warn and "RANDOM FOREST" in warn and P.STATUS_NOT in warn and out.strip() == warn.strip()
    for t, m in failing:
        assert f"{t}/{m}" in warn


def test_a_forest_failure_together_with_a_decision_model_failure_still_stops():
    with pytest.raises(P.GateFailure):
        P.raise_if_gate_failed(_table(failing={("presence", "rf_logloss_optimal"), ("presence", "linear_l2_missing_ind")}))


def test_no_failure_gives_no_warning():
    assert P.raise_if_gate_failed(_table()) == ""


def test_gate_table_columns_for_the_scope(inputs, small):
    cfg, d, sig = small
    metas = {}
    preds = P.run_fits(inputs, cfg, P.FitCache(d / "cache", sig), P.job_list(cfg, fs_names=("full",)), metas=metas, progress=lambda *a: None)
    gate = P.gate_table(inputs, preds, cfg, metas=metas)
    assert gate["hard_stop"].tolist() == [m in M.DECISION_MODELS for m in gate["model"]]
    assert set(gate["status"]) == {P.STATUS_OK}
    assert P.HARD_GATE_MODELS == ("lgbm_logloss_optimal", "linear_l2_missing_ind")


def test_non_reproduced_forest_rows_are_flagged_in_every_table_and_in_results_md(inputs, small, tmp_path):
    cfg, d, sig = small
    cache = P.FitCache(d / "cache", sig)
    metas = {}
    preds = P.run_fits(inputs, cfg, cache, metas=metas, progress=lambda *a: None)
    gate = P.gate_table(inputs, preds, cfg, metas=metas)
    gate.loc[gate["model"] == "rf_logloss_optimal", "passed"] = False                 # simulate a forest that did not reproduce
    cfg2 = P.Config(**{**cfg.__dict__})
    assert cfg.gate_status == {} or cfg.gate_status is not cfg2.gate_status
    P.set_gate_status(cfg2, gate)
    assert cfg2.gate_status[("presence", "rf_logloss_optimal")] == P.STATUS_NOT and cfg2.gate_status[("presence", "linear_l2_missing_ind")] == P.STATUS_OK
    per, agg = P.point_tables(inputs, preds, cfg2)
    const = P.constant_baseline(inputs, cfg2)
    deltas = P.run_bootstrap(inputs, preds, cfg2, agg, progress=lambda *a: None)
    perm = P.permutation_importance(inputs, cfg2, preds, progress=lambda *a: None)
    verdict = P.decide(deltas, inputs.plan, cfg2.models)
    out = tmp_path / "out"
    tables = {"per_seed_metrics": per, "aggregated_metrics": agg, "fit_metadata": P.fit_metadata_table(metas), "paired_differences": deltas,
              "permutation_importance": perm, "seed_statistics_check": P.seed_statistics_check(preds, agg, cfg2)}
    P.write_tables(out, tables, cfg2)
    for name in tables:
        df = pd.read_csv(out / f"{name}.csv")
        if name == "seed_statistics_check":
            assert set(df["reproduction_status"]) == {P.STATUS_OK}               # decision models only
            continue
        assert set(df[df["model"] == "rf_logloss_optimal"]["reproduction_status"]) == {P.STATUS_NOT}, name
        assert set(df[df["model"] == "linear_l2_missing_ind"]["reproduction_status"]) == {P.STATUS_OK}, name
    pf = P.predictions_frame(inputs, preds, "presence", cfg2)
    rf_cols = [c for c in pf.columns if "rf_logloss_optimal" in c]
    assert rf_cols and all(c.endswith("__NOT_REPRODUCED") for c in rf_cols)
    assert not [c for c in pf.columns if "linear" in c and "NOT_REPRODUCED" in c]
    chk = P.seed_statistics_check(preds, agg, cfg2)
    run = {"started": "now", "environment": P.environment_record(2), "determinism": None, "seed_statistic_check": chk.to_dict("records")}
    md = P.build_results_md(inputs, cfg2, run, per, agg, deltas, perm, verdict, gate, const, metas)
    assert "WARNING: the reproduction gate is not met for rf_logloss_optimal (binary_class), rf_logloss_optimal (presence)" in md
    assert md.count("rf_logloss_optimal [NOT REPRODUCED]") >= 6 and "linear_l2_missing_ind [NOT REPRODUCED]" not in md
    assert "NOT REPRODUCED (warning; forest is descriptive)" in md and "a random-forest failure is a warning (plan revision 3)" in md
    figs = P.make_plots(out, cfg2, agg, deltas, perm, const)
    assert len(figs) >= 6
    # an unflagged configuration writes no such label
    cfg3 = P.Config(**{**cfg.__dict__})
    P.set_gate_status(cfg3, gate.assign(passed=True))
    md3 = P.build_results_md(inputs, cfg3, run, per, agg, deltas, perm, verdict, gate.assign(passed=True), const, metas)
    assert "NOT REPRODUCED" not in md3.replace("NOT REPRODUCED (warning", "")


def test_status_defaults_when_the_gate_was_not_run(inputs, small, tmp_path):
    cfg, d, sig = small
    df = pd.DataFrame({"task": ["presence"], "model": ["rf_logloss_optimal"], "x": [1]})
    assert P.annotate_status(df, None) is df
    assert P.annotate_status(df, P.Config())["reproduction_status"].iloc[0] == P.STATUS_UNKNOWN
    assert P.model_label(None, "presence", "rf_logloss_optimal") == "rf_logloss_optimal"
    # a table without a task column: the model-level status (flagged if any task failed)
    cfg2 = P.Config(gate_status={("presence", "rf_logloss_optimal"): P.STATUS_OK, ("binary_class", "rf_logloss_optimal"): P.STATUS_NOT})
    assert P.annotate_status(pd.DataFrame({"model": ["rf_logloss_optimal"]}), cfg2)["reproduction_status"].iloc[0] == P.STATUS_NOT


def test_seed_statistics_check_on_real_fits_and_in_results_md(inputs, small):
    cfg, d, sig = small
    preds = P.run_fits(inputs, cfg, P.FitCache(d / "cache", sig), progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    chk = P.seed_statistics_check(preds, agg, cfg)
    assert set(chk["model"]) == {"linear_l2_missing_ind"} and len(chk) == 2             # LightGBM not run here; the forest is not a decision model
    assert chk["coincide"].all() and (chk["max_abs_stat_diff_seed42_vs_mean3"] == 0.0).all() and (chk["n_feature_sets"] == len(cfg.feature_sets)).all()
    assert (chk["n_statistic_comparisons"] == 3 * len(cfg.feature_sets)).all()
    P.assert_seed_statistics(chk)


def _fake_preds(inputs, same_seeds):
    task = "binary_class"
    va = inputs.frames[(task, "validation")]
    rng = np.random.default_rng(0)
    base = np.clip(0.3 + 0.4 * va["y"].to_numpy() + rng.normal(0, 0.1, len(va)), 0.02, 0.98)
    preds = {}
    for model in M.DECISION_MODELS:
        for sd in (cfg_seeds(model)):
            noise = 0.0 if same_seeds or sd in (None, 42) else rng.normal(0, 0.02, len(va))
            preds[(task, "full", model, sd)] = np.clip(base + noise, 0.01, 0.99)
    return task, preds


def cfg_seeds(model):
    return M.SEEDS if M.MODELS[model]["seeded"] else (None,)


def test_seed_statistics_check_detects_seed_dependence_and_stops(inputs):
    cfg = P.Config(tasks=("binary_class",), feature_sets=("full",), models=M.DECISION_MODELS)
    task, same = _fake_preds(inputs, same_seeds=True)
    per, agg = P.point_tables(inputs, same, cfg)
    chk = P.seed_statistics_check(same, agg, cfg)
    assert chk["coincide"].all() and set(chk["model"]) == set(M.DECISION_MODELS)
    P.assert_seed_statistics(chk)
    task, differ = _fake_preds(inputs, same_seeds=False)
    per, agg = P.point_tables(inputs, differ, cfg)
    chk = P.seed_statistics_check(differ, agg, cfg)
    bad = chk[~chk["coincide"]]
    assert list(bad["model"]) == ["lgbm_logloss_optimal"] and bad["max_abs_prob_diff_across_seeds"].iloc[0] > 1e-3
    with pytest.raises(P.GateFailure, match="SEED CHECK FAILED") as e:
        P.assert_seed_statistics(chk)
    assert "lgbm_logloss_optimal" in str(e.value)


def test_results_md_states_the_measured_seed_outcome(inputs, small):
    cfg, d, sig = small
    metas = {}
    preds = P.run_fits(inputs, cfg, P.FitCache(d / "cache", sig), metas=metas, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    deltas = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    perm = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    gate = P.gate_table(inputs, preds, cfg, metas=metas)
    const = P.constant_baseline(inputs, cfg)
    verdict = P.decide(deltas, inputs.plan, cfg.models)
    chk = P.seed_statistics_check(preds, agg, cfg)
    base = {"started": "now", "environment": P.environment_record(2), "determinism": None}
    md = P.build_results_md(inputs, cfg, {**base, "seed_statistic_check": chk.to_dict("records")}, per, agg, deltas, perm, verdict, gate, const, metas)
    assert "## Seed statistics check (measured)" in md and "Coincide: **True**" in md and "`lgbm_logloss_optimal`: not run in this run, so not measured." in md
    assert "coincide for the two decision models." not in md                           # the static sentence is gone
    assert "The check was not run." in P.build_results_md(inputs, cfg, base, per, agg, deltas, perm, verdict, gate, const)
    # selected C table
    assert "## Linear model: selected C per feature set" in md and "drop_group_G3_70um" in md
    sc = P.selected_c_table(metas)
    assert set(sc.columns) == {"feature_set", "presence", "binary_class"} and len(sc) == len(cfg.feature_sets) and sc[["presence", "binary_class"]].notna().all().all()
    assert sc.loc[sc.feature_set == "full", "presence"].iloc[0] == 10.0 and sc.loc[sc.feature_set == "full", "binary_class"].iloc[0] == 0.1
    fm = P.fit_metadata_table(metas)
    assert fm[fm.model == "linear_l2_missing_ind"].selected_C.notna().all()          # the selected C of every linear fit is recorded


def test_assert_code_from_accepts_the_code_dir_and_refuses_strangers(monkeypatch, tmp_path):
    for name, f in list(P.code_modules_in_use().items()):                              # modules other tests imported from upstream folders
        if f is None or not Path(f).is_relative_to(CODE.resolve()):
            monkeypatch.delitem(sys.modules, name)
    mods = P.assert_code_from(CODE)
    assert {"abl_pipeline", "abl_models", "tfc_features", "tfc_metrics"} <= set(mods)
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


def test_results_md_records_the_lightgbm_version_action(inputs, small):
    cfg, d, sig = small
    metas = {}
    preds = P.run_fits(inputs, cfg, P.FitCache(d / "cache", sig), metas=metas, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    deltas = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    perm = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    gate = P.gate_table(inputs, preds, cfg, metas=metas)
    verdict = P.decide(deltas, inputs.plan, cfg.models)
    run = {"started": "now", "environment": P.environment_record(2), "determinism": None,
           "lightgbm": {"pin": "4.6.0", "installed_before": "4.4.0", "action": "installed lightgbm==4.6.0", "installed_after": "4.6.0", "in_use": "4.6.0"}}
    md = P.build_results_md(inputs, cfg, run, per, agg, deltas, perm, verdict, gate, P.constant_baseline(inputs, cfg), metas)
    assert "LightGBM version record: round 3 used 4.6.0; installed before this run: 4.4.0; action: installed lightgbm==4.6.0" in md
