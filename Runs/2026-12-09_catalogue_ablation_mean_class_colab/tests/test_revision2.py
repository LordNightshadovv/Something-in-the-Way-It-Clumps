"""Plan revision 2 (2026-12-10): the fixes of the independent Codex audit (`Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md`), tested on SYNTHETIC data.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary
assistant (claude-opus-5-5).  One test per finding that applies to this run (1, 3, 5, 6, 7), plus the two findings that do not apply (2: no linear model; 4: the seed
check already compared per-clump predictions) pinned so that they stay that way.  Nothing here fits a model on the real data (the synthetic inputs of
`conftest.py` and the stand-in LightGBM are used; the tests that read the saved Colab tables only read CSV files).  The whole-notebook checks of revision 2
(own directory, smoke verdict name, stale directory moved aside) are in `test_notebook_and_docs.py`.
"""
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd
import pytest

import abl_boot as B
import abl_features as F
import abl_models_mc as M
import abl_pipeline_mc as P
from conftest import RUN

PLAN = json.loads((RUN / "plan.json").read_text())
LG, RF = "lgbm_regressor", "rf_regressor"
G = list(F.GROUP_NAMES)
SAVED = RUN / "outputs" / "colab_run_2026-12-09" / "unzipped"
CORRECTION = RUN / "outputs" / "colab_run_2026-12-09" / "CORRECTION_2026-12-10.md"
SMALL_SETS = ("full",) + tuple(f"drop_group_{g}" for g in F.GROUP_NAMES) + ("det70_only",)


def _cfg(**kw):
    base = dict(feature_sets=SMALL_SETS, models=M.MODEL_NAMES, n_boot=40, repeats=2, n_jobs=2)
    base.update(kw)
    return P.Config(**base)


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 1: own output directory; only this run's files are packed
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_fresh_output_directory_is_created_empty(tmp_path):
    rec = P.prepare_output_dir(tmp_path / "catalogue_mean_class_ablation_outputs")
    assert (tmp_path / "catalogue_mean_class_ablation_outputs").is_dir() and not list((tmp_path / "catalogue_mean_class_ablation_outputs").iterdir())
    assert rec["moved_aside_to"] is None and rec["started_epoch"] <= time.time()


def test_a_non_empty_output_directory_is_moved_aside_not_packed_and_not_deleted(tmp_path):
    out = tmp_path / "catalogue_mean_class_ablation_outputs"
    out.mkdir()
    (out / "verdict_presence.csv").write_text("the other notebook's verdict\n")
    (out / "reproduction_gate.csv").write_text("stale gate\n")
    rec = P.prepare_output_dir(out, stamp="T1")
    aside = tmp_path / "catalogue_mean_class_ablation_outputs.previous_T1"
    assert rec["moved_aside_to"] == str(aside) and (aside / "verdict_presence.csv").read_text().startswith("the other")      # kept, not deleted
    assert out.is_dir() and not list(out.iterdir())
    (out / "reproduction_gate.csv").write_text("fresh gate\n")                                                                  # the new run stops at its gate
    P.zip_outputs(out, tmp_path / "o.zip", not_before=rec["started_epoch"])
    with zipfile.ZipFile(tmp_path / "o.zip") as z:
        assert z.namelist() == ["reproduction_gate.csv"] and z.read("reproduction_gate.csv") == b"fresh gate\n"
    rec2 = P.prepare_output_dir(out, stamp="T1")                                                                                # the same stamp twice: no collision
    assert rec2["moved_aside_to"] == str(tmp_path / "catalogue_mean_class_ablation_outputs.previous_T1_1")


def test_the_archive_is_refused_if_it_holds_a_file_this_run_did_not_write(tmp_path):
    out = tmp_path / "o"
    rec = P.prepare_output_dir(out)
    (out / "fresh.csv").write_text("x\n")
    stale = out / "verdict_presence.csv"
    stale.write_text("stale\n")
    old = rec["started_epoch"] - 3600
    os.utime(stale, (old, old))
    with pytest.raises(P.OutputDirError, match="not written by this run"):
        P.zip_outputs(out, tmp_path / "o.zip", not_before=rec["started_epoch"])
    assert not (tmp_path / "o.zip").exists()
    os.utime(stale, None)
    P.zip_outputs(out, tmp_path / "o.zip", not_before=rec["started_epoch"])
    P.zip_outputs(out, tmp_path / "o2.zip")                                                                                     # the argument is optional
    (tmp_path / "f").write_text("x")
    with pytest.raises(P.OutputDirError, match="not a directory"):
        P.prepare_output_dir(tmp_path / "f")


def test_two_notebooks_in_one_runtime_keep_separate_archives(tmp_path):
    work = tmp_path / "content_work"
    a, b = work / "catalogue_ablation_outputs", work / "catalogue_mean_class_ablation_outputs"
    ra, rb = P.prepare_output_dir(a), P.prepare_output_dir(b)
    (a / "verdict_presence.csv").write_text("classification\n")
    (b / "verdict_mean_class.csv").write_text("regression\n")
    P.zip_outputs(a, work / "catalogue_ablation_outputs.zip", not_before=ra["started_epoch"])
    P.zip_outputs(b, work / "catalogue_mean_class_ablation_outputs.zip", not_before=rb["started_epoch"])
    assert zipfile.ZipFile(work / "catalogue_ablation_outputs.zip").namelist() == ["verdict_presence.csv"]
    assert zipfile.ZipFile(work / "catalogue_mean_class_ablation_outputs.zip").namelist() == ["verdict_mean_class.csv"]


def test_the_notebook_uses_its_own_output_directory_and_packs_only_its_own_files():
    nb = json.loads((RUN / "Catalogue_MeanClass_Ablation.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert 'OUT = WORK_DIR / "catalogue_mean_class_ablation_outputs"' in src and 'WORK_DIR / "outputs"' not in src
    assert 'WORK_DIR / "catalogue_ablation_outputs"' not in src                          # the presence notebook's directory
    assert "P.prepare_output_dir(OUT)" in src and 'not_before=OUT_RECORD["started_epoch"]' in src
    assert src.index("P.prepare_output_dir(OUT)") < src.index("OUT / \"reproduction_gate.csv\"") < src.index("P.zip_outputs(OUT, OUT_ZIP")


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 2 (does not apply: no linear model) and finding 4 (does not apply: the seed check already compared the predictions)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_this_run_has_no_linear_model_and_no_c():
    assert list(M.MODEL_NAMES) == [LG, RF] and list(PLAN["models"]) == [LG, RF]
    assert not any("linear" in m or "ridge" in m for m in PLAN["models"])
    assert "C_grid" not in json.dumps(PLAN) and "selected_C" not in json.dumps(PLAN)
    plan_md = (RUN / "PLAN.md").read_text()
    assert "no ridge, no linear model" in plan_md and "no linear model and no inner selection of a regularisation constant" in plan_md


def _exchange_case(inputs, swap):
    """Seed predictions of both models in which, for LightGBM, two clumps of EQUAL label exchange their predictions between the seeds."""
    y = inputs.frames["validation"]["y"].to_numpy(dtype=np.float64)
    i, j = 3, 11
    inputs.frames["validation"].loc[inputs.frames["validation"].index[j], "y"] = y[i]       # two validation clumps with the same label
    y = inputs.frames["validation"]["y"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(0)
    base = np.clip(y + rng.normal(0, 0.15, len(y)), 1.0, 2.0)
    preds = {}
    for model in M.MODEL_NAMES:
        for sd in (M.SEEDS if M.MODELS[model]["seeded"] else (None,)):
            p = base.copy()
            if model == RF:
                p = np.clip(p + 0.01 * (sd or 0) / 100.0, 1.0, 2.0)                      # the forest differs between seeds by design
            if swap and model == LG and sd == 17:
                p[[i, j]] = p[[j, i]]
            preds[("full", model, sd)] = p
    return preds


def test_the_seed_check_already_required_the_per_clump_predictions_to_coincide(synth_inputs):
    cfg = P.Config(feature_sets=("full",), models=M.MODEL_NAMES)
    same = _exchange_case(synth_inputs, swap=False)
    per, agg = P.point_tables(synth_inputs, same, cfg)
    chk = P.seed_statistics_check(same, agg, cfg)
    assert bool(chk[chk.model == LG].coincide.iloc[0]) and not bool(chk[chk.model == RF].coincide.iloc[0])
    P.assert_seed_statistics(chk)
    swapped = _exchange_case(synth_inputs, swap=True)
    per, agg = P.point_tables(synth_inputs, swapped, cfg)
    chk = P.seed_statistics_check(swapped, agg, cfg)
    r = chk[chk.model == LG].iloc[0]
    assert r["max_abs_stat_diff_seed42_vs_mean3"] <= 1e-12                        # the aggregate statistics cannot see the exchange ...
    assert r["max_abs_pred_diff_across_seeds"] > 1e-3 and not r["coincide"]        # ... the per-clump predictions do (so no change was needed here)
    with pytest.raises(P.GateFailure, match="SEED CHECK FAILED"):
        P.assert_seed_statistics(chk)


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 3: smoke runs
# ---------------------------------------------------------------------------------------------------------------------------------
def _verdict_table():
    return pd.DataFrame({"group": G, "feature_set": [f"drop_group_{g}" for g in G], "verdict": ["important"] + ["not_important"] * 3, "reason": ["r"] * 4})


def test_a_smoke_verdict_has_another_name_and_identifies_itself(tmp_path):
    cfg = P.smoke_config(P.config_from_plan(PLAN, 2))
    assert P.run_mode(cfg, PLAN) == "smoke" and cfg.n_boot == 50
    name = P.write_verdict(tmp_path, _verdict_table(), cfg, PLAN)
    assert name == "SMOKE_verdict_mean_class.csv" and not (tmp_path / "verdict_mean_class.csv").exists()
    df = pd.read_csv(tmp_path / name)
    assert set(df["run_mode"]) == {"smoke"} and set(df["n_boot"]) == {50}


def test_a_production_verdict_carries_run_mode_and_n_boot(tmp_path):
    cfg = P.config_from_plan(PLAN, 2)
    assert P.run_mode(cfg, PLAN) == "production"
    name = P.write_verdict(tmp_path, _verdict_table(), cfg, PLAN)
    assert name == "verdict_mean_class.csv" and not (tmp_path / "SMOKE_verdict_mean_class.csv").exists()
    df = pd.read_csv(tmp_path / name)
    assert set(df["run_mode"]) == {"production"} and set(df["n_boot"]) == {2000} and list(df["group"]) == G
    for edit in ({"n_boot": 1999}, {"repeats": 3}, {"feature_sets": cfg.feature_sets[:5]}, {"seeds": (42,)}, {"base_seed": 1}):
        assert P.run_mode(P.Config(**{**cfg.__dict__, **edit}), PLAN) == "smoke", edit


def test_the_notebook_writes_the_verdict_through_write_verdict():
    nb = json.loads((RUN / "Catalogue_MeanClass_Ablation.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "P.write_verdict(OUT, verdict, cfg, inputs.plan)" in src and '{"verdict_mean_class": verdict}' not in src


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 5: an undefined interval is not a negative verdict
# ---------------------------------------------------------------------------------------------------------------------------------
def _decision_table(overrides=None, models=(LG, RF)):
    rows = []
    for g in G:
        for m in models:
            for scheme in ("block", "component"):
                r = {"model": m, "feature_set": f"drop_group_{g}", "metric": "rmse", "aggregation": "mean3", "scheme": scheme, "delta": 0.01, "lo": 0.002, "hi": 0.02,
                     "kind": "leave_one_group_out", "n_finite": 2000, "n_boot": 2000}
                r.update((overrides or {}).get((g, m, scheme), {}))
                rows.append(r)
    return pd.DataFrame(rows)


def test_zero_finite_bootstrap_draws_give_not_evaluated_with_a_reason_never_not_important():
    undefined = {"lo": float("nan"), "hi": float("nan"), "n_finite": 0}
    v = P.decide(_decision_table({(G[0], LG, "block"): undefined}), PLAN, (LG, RF))
    row = v[v.group == G[0]].iloc[0]
    assert row["verdict"] == "not_evaluated" and "undefined bootstrap interval" in row["reason"]
    assert f"{LG} / drop_group_{G[0]}" in row["reason"] and "0 finite draws of 2000" in row["reason"]
    assert (v[v.group != G[0]]["verdict"] == "important").all()
    assert (P.decide(_decision_table(), PLAN, (LG, RF))["verdict"] == "important").all()
    d = B.paired_delta(np.full(50, np.nan), np.full(50, np.nan), 0.1, 0.0)           # the audit's reproduction: all-NaN replicates
    assert d["n_finite"] == 0 and np.isnan(d["lo"]) and np.isnan(d["hi"])


@pytest.mark.parametrize("override,needle", [
    ({"n_finite": 1999}, "only 1999 finite bootstrap draws of 2000"),
    ({"lo": 0.02, "hi": 0.002}, "reversed"),
    ({"lo": float("inf"), "hi": float("inf")}, "not finite"),
    ({"lo": 0.002, "hi": float("nan")}, "not finite"),
])
def test_other_undefined_intervals_are_also_not_evaluated(override, needle):
    v = P.decide(_decision_table({(G[1], RF, "block"): override}), PLAN, (LG, RF))
    row = v[v.group == G[1]].iloc[0]
    assert row["verdict"] == "not_evaluated" and needle in row["reason"]


def test_an_undefined_component_interval_does_not_change_the_verdict_and_missing_columns_are_an_error():
    undefined = {"lo": float("nan"), "hi": float("nan"), "n_finite": 0}
    v = P.decide(_decision_table({(G[2], LG, "component"): undefined}), PLAN, (LG, RF))                  # only the block interval enters the verdict
    assert (v["verdict"] == "important").all()
    with pytest.raises(ValueError, match="n_finite"):
        P.decide(_decision_table().drop(columns=["n_finite"]), PLAN, (LG, RF))
    v = P.decide(_decision_table({(G[0], RF, "block"): undefined}, models=(RF,)), PLAN, (RF,))            # a missing model is reported first
    assert (v["verdict"] == "not_evaluated").all() and v["reason"].str.startswith("not run").all()


def test_nan_predictions_give_not_evaluated_through_the_whole_bootstrap_if_they_get_past_the_check(fake_lightgbm, synth_inputs, sig, tmp_path):
    """Defence in depth: a NaN that bypassed `check_predictions` makes every replicate NaN; the verdict is then not_evaluated, not not_important."""
    cfg = _cfg(models=(LG, RF), feature_sets=("full",) + tuple(f"drop_group_{g}" for g in G), seeds=(42,), n_boot=30)
    preds = P.run_fits(synth_inputs, cfg, P.FitCache(tmp_path / "c", sig), progress=lambda *a: None)
    preds[("drop_group_" + G[0], LG, 42)] = np.full_like(preds[("full", LG, 42)], np.nan)
    per, agg = P.point_tables(synth_inputs, preds, cfg)
    deltas = P.run_bootstrap(synth_inputs, preds, cfg, agg, progress=lambda *a: None)
    sel = deltas[(deltas.model == LG) & (deltas.feature_set == "drop_group_" + G[0]) & (deltas.metric == "rmse") & (deltas.aggregation == "mean3")]
    assert (sel["n_finite"] == 0).all() and sel["lo"].isna().all()
    v = P.decide(deltas, {**PLAN, "decision_rule": {**PLAN["decision_rule"]}}, cfg.models)
    row = v[v.group == G[0]].iloc[0]
    assert row["verdict"] == "not_evaluated" and "0 finite draws" in row["reason"]


def test_non_finite_predictions_are_refused_at_fit_time_and_on_cache_read(fake_lightgbm, synth_inputs, sig, tmp_path, monkeypatch):
    orig = M.predict
    monkeypatch.setattr(M, "predict", lambda fitted, X: (np.where(np.arange(len(X)) == 3, np.nan, orig(fitted, X)[0]), 0))
    with pytest.raises(P.PredictionError, match="1 of .* predictions are not finite"):
        P.fit_predict(synth_inputs, "full", RF, 42, 2)
    monkeypatch.undo()
    cfg = _cfg(models=(RF,), feature_sets=("full",), seeds=(42,))
    cache = P.FitCache(tmp_path / "c", sig)
    n_val = len(synth_inputs.frames["validation"])
    bad = np.full(n_val, 1.4)
    bad[5] = np.nan
    cache.put(P.fit_key("full", RF, 42), bad, {})
    with pytest.raises(P.PredictionError, match="read from the cache"):
        P.run_fits(synth_inputs, cfg, cache, jobs=[("full", RF, 42)], progress=lambda *a: None)


@pytest.mark.parametrize("p,match", [
    (np.array([1.2, np.nan]), "not finite"), (np.array([1.2, np.inf]), "not finite"), (np.array([1.2, 2.1]), "outside"), (np.array([0.9, 1.5]), "outside"),
    (np.array([[1.2], [1.3]]), "shape"), (np.array([1.2, 1.3, 1.4]), "shape"),
])
def test_check_predictions_refuses_bad_vectors(p, match):
    with pytest.raises(P.PredictionError, match=match):
        P.check_predictions(p, "x", 2)
    assert P.check_predictions(np.array([1.0, 2.0]), "x", 2).tolist() == [1.0, 2.0]


@pytest.mark.skipif(not (SAVED / "paired_differences.csv").exists(), reason="the saved Colab tables are not present")
def test_the_saved_colab_deltas_give_the_saved_verdict_under_the_new_interval_check():
    """The new check must not change a saved result: every interval of the saved run is defined (2000 of 2000 finite draws)."""
    deltas = pd.read_csv(SAVED / "paired_differences.csv")
    saved = pd.read_csv(SAVED / "verdict_mean_class.csv")
    assert (deltas["n_finite"] == deltas["n_boot"]).all() and np.isfinite(deltas[["lo", "hi"]].to_numpy()).all()
    new = P.decide(deltas, PLAN, M.MODEL_NAMES)
    assert list(new["verdict"]) == list(saved["verdict"]) and list(new["group"]) == list(saved["group"])
    assert np.allclose(new["lgbm_block_lo"], saved["lgbm_block_lo"]) and np.allclose(new["rf_block_hi"], saved["rf_block_hi"])


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 6: permutation seeds use the plan's fixed model index
# ---------------------------------------------------------------------------------------------------------------------------------
def test_omitting_lightgbm_does_not_change_the_forests_permutation_draws(fake_lightgbm, synth_inputs, sig, tmp_path, monkeypatch):
    cfg = P.Config(feature_sets=("full",), models=M.MODEL_NAMES, n_boot=10, repeats=3, base_seed=20261209, n_jobs=2)
    preds = P.run_fits(synth_inputs, cfg, P.FitCache(tmp_path / "c", sig), progress=lambda *a: None)
    seen = []
    orig = np.random.default_rng

    def spy(seed=None):
        if isinstance(seed, (list, tuple)):
            seen.append(tuple(seed))
        return orig(seed)
    monkeypatch.setattr(np.random, "default_rng", spy)
    both = P.permutation_importance(synth_inputs, cfg, preds, progress=lambda *a: None)
    n_both = len(seen)
    rf_only = P.permutation_importance(synth_inputs, P.Config(**{**cfg.__dict__, "models": (RF,)}), preds, progress=lambda *a: None)
    assert {s[2] for s in seen[:n_both]} == {0, 1} and {s[2] for s in seen[n_both:]} == {1}        # the forest is model 1 with and without LightGBM (the old code gave 0)
    assert PLAN["permutation_importance"]["models"].index(RF) == 1
    a, b = both[both.model == RF].reset_index(drop=True), rf_only.reset_index(drop=True)
    assert len(a) == len(b) == len(F.permutation_units())
    for col in ("increase_mean", "increase_sd", "increase_min", "increase_max", "baseline_rmse"):
        assert np.allclose(a[col].fillna(-1), b[col].fillna(-1), rtol=0, atol=1e-12), col


def test_a_model_outside_the_plans_list_is_refused(synth_inputs):
    inp = synth_inputs
    inp.plan = {**inp.plan, "permutation_importance": {**inp.plan["permutation_importance"], "models": [LG]}}
    with pytest.raises(P.InputError, match="permutation-importance model list"):
        P.permutation_importance(inp, P.Config(feature_sets=("full",), models=(RF,), repeats=2), {}, progress=lambda *a: None)


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 7: Markdown tables
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def finished_md(fake_lightgbm, synth_inputs, sig, tmp_path):
    cfg = _cfg()
    inputs = synth_inputs
    metas = {}
    preds = P.run_fits(inputs, cfg, P.FitCache(tmp_path / "cache", sig), metas=metas, progress=lambda *a: None)
    per, agg = P.point_tables(inputs, preds, cfg)
    deltas = P.run_bootstrap(inputs, preds, cfg, agg, progress=lambda *a: None)
    perm = P.permutation_importance(inputs, cfg, preds, progress=lambda *a: None)
    verdict = P.decide(deltas, inputs.plan, cfg.models)
    gate = P.gate_table(inputs, preds, cfg)
    run = {"started": "now", "environment": P.environment_record(2), "determinism": {"n_jobs": 2, "repeat_bit_identical": True}}
    return P.build_results_md(inputs, cfg, run, per, agg, deltas, perm, verdict, gate, P.constant_baseline(inputs), metas)


def test_every_table_of_results_md_has_equal_cell_counts_and_the_gate_headers_have_no_bars(finished_md):
    md = finished_md
    assert P.md_table_problems(md) == []
    head = next(l for l in md.splitlines() if l.startswith("| model | RMSE seed 42"))
    assert "absolute difference" in head and "max absolute prediction difference" in head and head.count("|") == 11
    assert "|diff|" not in md and "max |pred diff|" not in md
    assert sum(1 for l in md.splitlines() if l.startswith("|---")) >= 6
    assert "Both models are tree ensembles: this run has no linear model and no inner selection of a regularisation constant" in md


def test_the_checker_detects_the_old_malformed_headers_and_md_table_escapes_bars():
    old = "| model | RMSE | |diff| | max |pred diff| | status |\n|---|---|---|---|---|\n| a | 1 | 2 | 3 | ok |\n"
    assert P.md_table_problems(old)
    df = pd.DataFrame({"a": ["x|y"], "b": [0.5]})
    lines = P.md_table(df, ["a", "b"], ["|diff| of a", "b"])
    assert lines[0] == "| \\|diff\\| of a | b |" and lines[2] == "| x\\|y | 0.5000 |"
    assert P.md_table_problems("\n".join(lines)) == []
    with pytest.raises(ValueError):
        P.md_table(df, ["a", "b"], ["only one"])


# ---------------------------------------------------------------------------------------------------------------------------------
# the revision is declared; what it must not touch
# ---------------------------------------------------------------------------------------------------------------------------------
def test_revision_2_is_declared_in_plan_md_plan_json_readme_notebook_and_code_headers():
    rev = {r["revision"]: r for r in PLAN["revisions"]}[2]
    assert rev["date"] == "2026-12-10"
    text = json.dumps(rev)
    for needle in ("catalogue_mean_class_ablation_outputs", "SMOKE_verdict_mean_class.csv", "not_evaluated", "fixed position", "vertical bars", "no linear model",
                   "not re-run and remain valid", "Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md", "findings 1, 3, 5, 6 and 7 apply"):
        assert needle in text, needle
    assert "every gate tolerance" in rev["unchanged"] and "decision rule" in rev["unchanged"]
    md = (RUN / "PLAN.md").read_text()
    for needle in ("(2) 2026-12-10", "## 13. Revision 2 (2026-12-10)", "not re-run", "No scientific setting changed", "CORRECTION_2026-12-10.md",
                   "`/content/work/catalogue_mean_class_ablation_outputs`", "Seed check: not applicable", "Wording on hyper-parameters: not applicable"):
        assert needle in md, needle
    assert "claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified" in md.split("\n")[9]
    readme = (RUN / "README.md").read_text()
    assert "(2) 2026-12-10" in readme and "Plan revision 2" in readme and "claude-opus-5-5" in readme
    first = "".join(json.loads((RUN / "Catalogue_MeanClass_Ablation.ipynb").read_text())["cells"][0]["source"])
    assert "(2) 2026-12-10" in first and "plan revision 2" in first and "claude-opus-5-5" in first and "(1) 2026-12-09" in first
    for rel in ("code/abl_pipeline_mc.py", "build_inputs.py", "tools/make_plan_json.py"):
        head = (RUN / rel).read_text()[:3500]
        assert "Revision 2 (2026-12-10" in head and "claude-sonnet-5-5 as stated in its environment" in head, rel
    gate = PLAN["reproduction_gate"]
    assert gate["tolerance_abs"] == {LG: 3e-3, RF: 3e-3} or set(gate["tolerance_abs"]) == {LG, RF}
    assert PLAN["n_feature_sets"] == 25 and PLAN["bootstrap"]["n_boot"] == 2000 and PLAN["seeds"] == [42, 17, 103]
    assert PLAN["decision_rule"]["important"] == "the block-scheme interval lies above 0 (lo > 0) for BOTH models"


def test_the_data_and_reference_members_of_the_zip_are_unchanged_by_revision_2():
    import hashlib
    z = zipfile.ZipFile(RUN / "catalogue_mean_class_ablation_inputs.zip")
    rec = json.loads(z.read("receipt.json"))["files"]
    pinned = ("data/mean_class_train.csv", "data/mean_class_validation.csv", "reference/round2_reference.json", "reference/round2_full_validation_predictions.csv")
    for name in pinned:
        assert name in rec and hashlib.sha256(z.read(name)).hexdigest() == rec[name]["sha256"]
    assert sorted(set(rec) - set(pinned)) == sorted(n for n in rec if n.startswith("code/") or n == "plan.json")


def test_the_correction_note_exists_and_leaves_the_saved_outputs_alone():
    assert CORRECTION.exists(), "outputs/colab_run_2026-12-09/CORRECTION_2026-12-10.md"
    t = CORRECTION.read_text()
    lines = t.split("\n")
    assert lines[0].startswith("# ") and lines[1] == "" and lines[2].startswith("Authoring agent/tool:")
    low = t.lower()
    for needle in ("not affected", "no linear model", "n_finite", "2000", "finding 1", "finding 5", "finding 7", "finding 6"):
        assert needle in low, needle
    saved = (SAVED / "results.md").read_text()
    assert "|diff|" in saved                                                             # the saved report itself is unchanged
