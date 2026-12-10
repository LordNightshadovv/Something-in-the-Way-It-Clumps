"""Plan revision 5 (2026-12-10): the fixes of the independent Codex audit (`Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md`), tested on SYNTHETIC data.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary
assistant (claude-opus-5-5).  One test per finding (and a few that pin what must NOT change): nothing here fits a model on the real data (the synthetic `Inputs` of
`test_pinned_cv_folds.py` are used; the one test that reads the saved Colab tables only reads CSV files).
"""
import json
import os
import sys
import time
import types

import numpy as np
import pandas as pd
import pytest

import abl_boot as B
import abl_features as F
import abl_models as M
import abl_pipeline as P
from conftest import RUN
from test_pinned_cv_folds import synthetic_inputs          # synthetic `Inputs` (both tasks, the real plan.json); no real data

PLAN = json.loads((RUN / "plan.json").read_text())
LG, LI, RF = "lgbm_logloss_optimal", "linear_l2_missing_ind", "rf_logloss_optimal"
G = list(F.GROUP_NAMES)
SAVED = RUN / "outputs" / "colab_run_2026-12-09" / "unzipped"
CORRECTION = RUN / "outputs" / "colab_run_2026-12-09" / "CORRECTION_2026-12-10.md"


# ---------------------------------------------------------------------------------------------------------------------------------
# a throw-away stand-in for LightGBM (plumbing only; it says nothing about LightGBM's numbers)
# ---------------------------------------------------------------------------------------------------------------------------------
class _FakeLGBM:
    def __init__(self, **params):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.est = HistGradientBoostingClassifier(max_iter=params["n_estimators"], learning_rate=params["learning_rate"], max_leaf_nodes=params["num_leaves"],
                                                  random_state=params["random_state"], early_stopping=False)

    def fit(self, X, y):
        self.est.fit(np.asarray(X, dtype=float), y)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(np.asarray(X))


def _fake_module():
    mod = types.ModuleType("lightgbm")
    mod.LGBMClassifier = _FakeLGBM
    mod.__version__ = "0.0-stand-in"
    return mod


@pytest.fixture()
def fake_lightgbm(monkeypatch):
    mod = _fake_module()
    monkeypatch.setitem(sys.modules, "lightgbm", mod)
    return mod


def _cfg(models=(LG, LI, RF), **kw):
    kw = {"tasks": ("binary_class",), "feature_sets": ("full", "drop_group_G1_sed_bulk"), "models": tuple(models), "n_boot": 30, "repeats": 2, "n_jobs": 1, **kw}
    return P.Config(**kw)


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 1: own output directory; only this run's files are packed
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_fresh_output_directory_is_created_empty(tmp_path):
    rec = P.prepare_output_dir(tmp_path / "catalogue_ablation_outputs")
    assert (tmp_path / "catalogue_ablation_outputs").is_dir() and not list((tmp_path / "catalogue_ablation_outputs").iterdir())
    assert rec["moved_aside_to"] is None and rec["started_epoch"] <= time.time()


def test_a_non_empty_output_directory_is_moved_aside_not_packed_and_not_deleted(tmp_path):
    out = tmp_path / "catalogue_ablation_outputs"
    out.mkdir()
    (out / "verdict_presence.csv").write_text("stale verdict of an earlier execution\n")
    (out / "reproduction_gate.csv").write_text("stale gate\n")
    rec = P.prepare_output_dir(out, stamp="T1")
    aside = tmp_path / "catalogue_ablation_outputs.previous_T1"
    assert rec["moved_aside_to"] == str(aside) and (aside / "verdict_presence.csv").read_text().startswith("stale")     # kept, not deleted
    assert out.is_dir() and not list(out.iterdir())                                                                  # the run starts from an empty directory
    (out / "reproduction_gate.csv").write_text("fresh gate\n")                                                         # the new run stops at its gate
    P.zip_outputs(out, tmp_path / "o.zip", not_before=rec["started_epoch"])
    import zipfile
    with zipfile.ZipFile(tmp_path / "o.zip") as z:
        assert z.namelist() == ["reproduction_gate.csv"] and z.read("reproduction_gate.csv") == b"fresh gate\n"       # no verdict beside the new gate CSV
    rec2 = P.prepare_output_dir(out, stamp="T1")                                                                       # same stamp twice: no collision
    assert rec2["moved_aside_to"] == str(tmp_path / "catalogue_ablation_outputs.previous_T1_1")


def test_the_archive_is_refused_if_it_holds_a_file_this_run_did_not_write(tmp_path):
    out = tmp_path / "o"
    rec = P.prepare_output_dir(out)
    (out / "fresh.csv").write_text("x\n")
    stale = out / "verdict_presence.csv"
    stale.write_text("stale\n")
    old = rec["started_epoch"] - 3600
    os.utime(stale, (old, old))                                                                                        # written an hour before this run started
    with pytest.raises(P.OutputDirError, match="not written by this run"):
        P.zip_outputs(out, tmp_path / "o.zip", not_before=rec["started_epoch"])
    assert not (tmp_path / "o.zip").exists()                                                                           # nothing was packed
    os.utime(stale, None)
    P.zip_outputs(out, tmp_path / "o.zip", not_before=rec["started_epoch"])
    P.zip_outputs(out, tmp_path / "o2.zip")                                                                            # the argument is optional
    with pytest.raises(P.OutputDirError, match="not a directory"):
        (tmp_path / "f").write_text("x")
        P.prepare_output_dir(tmp_path / "f")


def test_the_two_notebooks_do_not_share_a_default_output_directory():
    nb = json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert 'OUT = WORK_DIR / "catalogue_ablation_outputs"' in src and 'WORK_DIR / "outputs"' not in src
    assert "P.prepare_output_dir(OUT)" in src and 'not_before=OUT_RECORD["started_epoch"]' in src
    assert src.index("P.prepare_output_dir(OUT)") < src.index("P.zip_outputs(OUT, OUT_ZIP")
    assert 'WORK_DIR / "catalogue_mean_class_ablation_outputs"' not in src           # the mean-class notebook has its own directory (checked in its own suite)


def test_every_pipeline_function_the_notebook_calls_exists_and_the_new_cells_are_in_order():
    """The notebook cannot be run here on real data, so check statically that every `P.<name>` it uses is defined (a typo in a new cell would only show on Colab)."""
    import re
    nb = json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    names = sorted(set(re.findall(r"\bP\.([A-Za-z_]\w*)", src)))
    assert {"prepare_output_dir", "write_verdict", "gate_c_notes", "md_table_problems", "zip_outputs"} <= set(names)
    assert [n for n in names if not hasattr(P, n)] == []
    order = ["P.prepare_output_dir(OUT)", "P.gate_c_notes(gate)", "P.write_verdict(OUT, verdict", "P.md_table_problems(md_text)", "P.zip_outputs(OUT, OUT_ZIP"]
    pos = [src.index(o) for o in order]
    assert pos == sorted(pos), dict(zip(order, pos))


def test_two_notebooks_in_one_runtime_keep_separate_archives(tmp_path):
    work = tmp_path / "content_work"
    a = work / "catalogue_ablation_outputs"
    b = work / "catalogue_mean_class_ablation_outputs"
    ra, rb = P.prepare_output_dir(a), P.prepare_output_dir(b)
    (a / "verdict_presence.csv").write_text("classification\n")
    (b / "verdict_mean_class.csv").write_text("regression\n")
    P.zip_outputs(a, work / "catalogue_ablation_outputs.zip", not_before=ra["started_epoch"])
    P.zip_outputs(b, work / "catalogue_mean_class_ablation_outputs.zip", not_before=rb["started_epoch"])
    import zipfile
    assert zipfile.ZipFile(work / "catalogue_ablation_outputs.zip").namelist() == ["verdict_presence.csv"]
    assert zipfile.ZipFile(work / "catalogue_mean_class_ablation_outputs.zip").namelist() == ["verdict_mean_class.csv"]


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 2: what is fixed and what is re-selected; the gate report shows C and the per-clump probability difference
# ---------------------------------------------------------------------------------------------------------------------------------
def _gate(sel_pres=31.622776601683793, ref_pres=10.0, pdiff_pres=0.057275, sel_bin=0.1, ref_bin=0.1, pdiff_bin=0.001223):
    rows = []
    for task, sel, ref, pd_ in (("presence", sel_pres, ref_pres, pdiff_pres), ("binary_class", sel_bin, ref_bin, pdiff_bin)):
        for model in M.MODEL_NAMES:
            lin = model == LI
            rows.append({"task": task, "model": model, "log_loss_mean3": 0.490424, "round3_mean3": 0.490365, "abs_diff": 5.87e-05, "tolerance": 5e-4,
                         "matched_environment": False, "max_abs_prob_diff_seed42": pd_ if lin else 0.0, "selected_C": sel if lin else None,
                         "round3_selected_C": ref if lin else None, "passed": True, "hard_stop": model in P.HARD_GATE_MODELS})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Synthetic binary-class fits of the three models on two feature sets (stand-in LightGBM) and every table `build_results_md` needs."""
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "lightgbm", _fake_module())
    try:
        inp = synthetic_inputs(tmp_path_factory.mktemp("rev5"))
        inp.reference = {"tasks": {"binary_class": {LI: {"selected_C": 0.1}}}}
        cfg = _cfg()
        cache = P.FitCache(tmp_path_factory.mktemp("cache"), {"plan_sha256": inp.plan_sha256, "receipt_sha256": inp.receipt_sha256, "versions": P.versions()})
        metas = {}
        preds = P.run_fits(inp, cfg, cache, metas=metas, progress=lambda *a: None)
        per, agg = P.point_tables(inp, preds, cfg)
        deltas = P.run_bootstrap(inp, preds, cfg, agg, progress=lambda *a: None)
        perm = P.permutation_importance(inp, cfg, preds, progress=lambda *a: None)
        const = P.constant_baseline(inp, cfg)
        verdict = P.decide(deltas, inp.plan, cfg.models)
        chk = P.seed_statistics_check(preds, agg, cfg)
        run = {"started": "now", "environment": P.environment_record(1), "determinism": None, "seed_statistic_check": chk.to_dict("records")}
        md = P.build_results_md(inp, cfg, run, per, agg, deltas, perm, verdict, _gate(), const, metas)
        return types.SimpleNamespace(inp=inp, cfg=cfg, preds=preds, metas=metas, per=per, agg=agg, deltas=deltas, perm=perm, const=const, verdict=verdict,
                                     run=run, md=md)
    finally:
        mp.undo()


def test_results_md_states_what_is_fixed_and_what_is_reselected(small):
    md = small.md
    assert "Tree models (LightGBM `shallow`, random forest `leaf15`) use the fixed round-3 settings for every feature set" in md
    assert "The linear model's PROCEDURE is fixed, not its C" in md and "re-selected by 5-fold group cross-validation on the train rows only" in md
    assert "the validation rows never select C" in md and "cost of removing the features when C can readjust" in md
    assert "nor the choice of the three fixed hyper-parameter settings" not in md                      # the old, inaccurate sentence is gone
    assert "were not re-tuned per feature set" not in md
    assert "Because C is re-selected for every feature set" in md                                       # also in the selected-C section


def test_the_gate_report_shows_the_selected_c_beside_round3s_and_the_per_clump_probability_difference(small):
    md = small.md
    head = next(l for l in md.splitlines() if l.startswith("| task | model | log loss (3-seed mean)"))
    for col in ("selected C (full set)", "round-3 C", "max per-clump probability difference (seed 42)", "absolute difference"):
        assert col in head
    row = next(l for l in md.splitlines() if l.startswith("| presence | linear_l2_missing_ind"))
    assert "| 31.6228 |" in row and "| 10 |" in row and "0.057275" in row                               # selected C, round-3 C, max probability difference
    lgbm_row = next(l for l in md.splitlines() if l.startswith("| presence | lgbm_logloss_optimal"))
    assert "| n/a | n/a |" in lgbm_row                                                                     # a model without C
    note = next(l for l in md.splitlines() if l.startswith("- NOTE (presence)"))
    assert "selected C = 31.6228, round 3 selected C = 10" in note and "gate passed" in note and "0.0573" in note and "not a bit-reproduction" in note
    assert "(binary_class): the linear model's full-set fit selected the same C as round 3 (0.1)" in md


def test_gate_c_notes_cover_equal_c_failed_gate_and_tables_without_the_columns():
    assert P.gate_c_notes(_gate(sel_pres=10.0))[0].startswith("(presence): the linear model's full-set fit selected the same C as round 3 (10)")
    g = _gate()
    g.loc[(g.task == "presence") & (g.model == LI), "passed"] = False
    assert "gate failed" in P.gate_c_notes(g)[0]
    assert P.gate_c_notes(_gate().drop(columns=["selected_C", "round3_selected_C", "max_abs_prob_diff_seed42"])) == []
    assert P.gate_c_notes(pd.DataFrame({"task": ["presence"]})) == []


def test_the_notebook_text_and_the_documents_state_the_c_policy_precisely():
    nb = json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())
    md_cells = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert "Hyper-parameters are fixed at the round-3 values; nothing is re-tuned per feature set" not in md_cells
    assert "at the fixed round-3 hyper-parameters" not in md_cells
    assert "re-selected for every feature set by 5-fold group cross-validation on the train rows only" in md_cells and "never select C" in md_cells
    plan_md = (RUN / "PLAN.md").read_text()
    assert "which is true of the tree models only" in plan_md and "Its ablation Delta therefore measures the cost of removing features when C can readjust" in plan_md
    assert "hyper-parameters fixed at the round-3 values and NOT re-tuned per feature set: `lgbm" not in plan_md
    readme = (RUN / "README.md").read_text()
    assert "at the fixed round-3 hyper-parameters (no re-tuning per feature set)" not in readme
    assert "re-selected for every feature set" in readme
    assert "no_retuning_per_feature_set" not in json.dumps(PLAN) and "re-selected for every feature set" in json.dumps(PLAN["hyperparameter_policy"])
    assert "NOT fixed" in PLAN["model_hyperparameters"][LI]["C_policy"]
    assert "5-fold group cross-validation" in PLAN["model_hyperparameters"][LI]["C_selection"]


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 3: smoke runs
# ---------------------------------------------------------------------------------------------------------------------------------
def _verdict_table():
    return pd.DataFrame({"group": G, "feature_set": [f"drop_group_{g}" for g in G], "verdict": ["important"] + ["not_important"] * 3, "reason": ["r"] * 4})


def test_a_smoke_verdict_has_another_name_and_identifies_itself(tmp_path):
    cfg = P.smoke_config(P.config_from_plan(PLAN, 2))
    assert P.run_mode(cfg, PLAN) == "smoke" and cfg.n_boot == 50
    name = P.write_verdict(tmp_path, _verdict_table(), cfg, PLAN)
    assert name == "SMOKE_verdict_presence.csv" and not (tmp_path / "verdict_presence.csv").exists()
    df = pd.read_csv(tmp_path / name)
    assert set(df["run_mode"]) == {"smoke"} and set(df["n_boot"]) == {50} and (df["verdict"] == "important").sum() == 1


def test_a_production_verdict_carries_run_mode_and_n_boot(tmp_path):
    cfg = P.config_from_plan(PLAN, 2)
    assert P.run_mode(cfg, PLAN) == "production"
    name = P.write_verdict(tmp_path, _verdict_table(), cfg, PLAN)
    assert name == "verdict_presence.csv" and not (tmp_path / "SMOKE_verdict_presence.csv").exists()
    df = pd.read_csv(tmp_path / name)
    assert set(df["run_mode"]) == {"production"} and set(df["n_boot"]) == {2000} and list(df["group"]) == G
    assert P.verdict_filename("binary_class", cfg, PLAN) == "verdict_binary_class.csv"
    # any setting that differs from the plan makes it a smoke run, also with both decision models present
    for edit in ({"n_boot": 1999}, {"repeats": 3}, {"feature_sets": cfg.feature_sets[:5]}, {"tasks": ("presence",)}, {"seeds": (42,)}, {"base_seed": 1}):
        assert P.run_mode(P.Config(**{**cfg.__dict__, **edit}), PLAN) == "smoke", edit


def test_the_notebook_writes_the_verdict_through_write_verdict():
    nb = json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "P.write_verdict(OUT, verdict, cfg, inputs.plan, task=\"presence\")" in src and '{"verdict_presence": verdict}' not in src


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 4: the seed check also requires the per-clump probabilities to coincide
# ---------------------------------------------------------------------------------------------------------------------------------
def _seed_case(inp, swap):
    task = "binary_class"
    y = inp.frames[(task, "validation")]["y"].to_numpy().astype(int)
    rng = np.random.default_rng(0)
    base = np.clip(0.25 + 0.4 * y + rng.normal(0, 0.1, len(y)), 0.02, 0.98)
    preds = {}
    for model in M.DECISION_MODELS:
        for sd in (M.SEEDS if M.MODELS[model]["seeded"] else (None,)):
            p = base.copy()
            if swap and model == LG and sd == 17:
                i, j = np.flatnonzero(y == 1)[:2]                     # two positive clumps exchange their probabilities
                p[[i, j]] = p[[j, i]]
            preds[(task, "full", model, sd)] = p
    return preds


def test_exchanged_probabilities_between_equal_label_clumps_no_longer_pass_the_seed_check(tmp_path):
    inp = synthetic_inputs(tmp_path)
    cfg = P.Config(tasks=("binary_class",), feature_sets=("full",), models=M.DECISION_MODELS)
    same = _seed_case(inp, swap=False)
    per, agg = P.point_tables(inp, same, cfg)
    chk = P.seed_statistics_check(same, agg, cfg)
    assert chk["coincide"].all()
    P.assert_seed_statistics(chk)
    swapped = _seed_case(inp, swap=True)
    per, agg = P.point_tables(inp, swapped, cfg)
    chk = P.seed_statistics_check(swapped, agg, cfg)
    r = chk[chk.model == LG].iloc[0]
    assert r["max_abs_stat_diff_seed42_vs_mean3"] <= 1e-12              # the aggregate statistics cannot see the exchange (the old pass condition) ...
    assert r["max_abs_prob_diff_across_seeds"] > 1e-3 and not r["coincide"]          # ... the per-clump probabilities do
    assert chk[chk.model == LI]["coincide"].all()
    with pytest.raises(P.GateFailure, match="SEED CHECK FAILED") as e:
        P.assert_seed_statistics(chk)
    assert "per-clump probabilities across seeds differ by" in str(e.value) and LG in str(e.value)


def test_the_exchange_does_change_a_block_resampled_loss(tmp_path):
    """Why the per-clump difference matters: equal whole-sample losses, different losses per sky block, so different resampled losses."""
    inp = synthetic_inputs(tmp_path)
    y = inp.frames[("binary_class", "validation")]["y"].to_numpy().astype(int)
    a = _seed_case(inp, swap=False)[("binary_class", "full", LG, 42)]
    b = _seed_case(inp, swap=True)[("binary_class", "full", LG, 17)]
    pos = np.flatnonzero(y == 1)[:2]
    blocks = np.arange(len(y)) % 7
    blocks[pos[0]], blocks[pos[1]] = 0, 1                                                       # the two exchanged clumps lie in different blocks
    W = B.group_bootstrap_counts(blocks, 400, 1)
    la, lb = B.weighted_log_loss(y, a, W), B.weighted_log_loss(y, b, W)
    assert abs(la.mean() - lb.mean()) < 0.01 and np.max(np.abs(la - lb)) > 1e-3                 # the resampled losses differ although the sample loss is equal
    assert abs(B.weighted_log_loss(y, a, np.ones((1, len(y))))[0] - B.weighted_log_loss(y, b, np.ones((1, len(y))))[0]) < 1e-12


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 5: an undefined interval is not a negative verdict
# ---------------------------------------------------------------------------------------------------------------------------------
def _decision_table(overrides=None, models=(LG, LI)):
    rows = []
    for g in G:
        for m in models:
            for scheme in ("block", "component"):
                r = {"task": "presence", "model": m, "feature_set": f"drop_group_{g}", "metric": "log_loss", "aggregation": "mean3", "scheme": scheme,
                     "delta": 0.01, "lo": 0.002, "hi": 0.02, "kind": "leave_one_group_out", "n_finite": 2000, "n_boot": 2000}
                r.update((overrides or {}).get((g, m, scheme), {}))
                rows.append(r)
    return pd.DataFrame(rows)


def test_zero_finite_bootstrap_draws_give_not_evaluated_with_a_reason_never_not_important():
    undefined = {"lo": float("nan"), "hi": float("nan"), "n_finite": 0}
    v = P.decide(_decision_table({(G[0], LG, "block"): undefined}), PLAN, (LG, LI))
    row = v[v.group == G[0]].iloc[0]
    assert row["verdict"] == "not_evaluated" and "undefined bootstrap interval" in row["reason"]
    assert f"{LG} / drop_group_{G[0]}" in row["reason"] and "0 finite draws of 2000" in row["reason"]
    assert (v[v.group != G[0]]["verdict"] == "important").all()                       # the other groups are unaffected
    # the same table with a defined interval is "important": the old code turned the undefined one into not_important
    ok = P.decide(_decision_table(), PLAN, (LG, LI))
    assert (ok["verdict"] == "important").all()
    # the audit's reproduction: the helper returns NaN bounds and zero finite draws for all-NaN replicates
    d = B.paired_delta(np.full(50, np.nan), np.full(50, np.nan), 0.1, 0.0)
    assert d["n_finite"] == 0 and np.isnan(d["lo"]) and np.isnan(d["hi"])


@pytest.mark.parametrize("override,needle", [
    ({"n_finite": 1999}, "only 1999 finite bootstrap draws of 2000"),            # too few finite draws
    ({"lo": 0.02, "hi": 0.002}, "reversed"),
    ({"lo": float("inf"), "hi": float("inf")}, "not finite"),
    ({"lo": 0.002, "hi": float("nan")}, "not finite"),
])
def test_other_undefined_intervals_are_also_not_evaluated(override, needle):
    v = P.decide(_decision_table({(G[1], LI, "block"): override}), PLAN, (LG, LI))
    row = v[v.group == G[1]].iloc[0]
    assert row["verdict"] == "not_evaluated" and needle in row["reason"]


def test_an_undefined_component_interval_does_not_change_the_verdict_and_missing_columns_are_an_error():
    undefined = {"lo": float("nan"), "hi": float("nan"), "n_finite": 0}
    v = P.decide(_decision_table({(G[2], LG, "component"): undefined}), PLAN, (LG, LI))             # only the block interval enters the verdict
    assert (v["verdict"] == "important").all()
    with pytest.raises(ValueError, match="n_finite"):
        P.decide(_decision_table().drop(columns=["n_finite"]), PLAN, (LG, LI))
    # an undefined interval and a missing model: the missing model is reported first
    v = P.decide(_decision_table({(G[0], LI, "block"): undefined}, models=(LI,)), PLAN, (LI,))
    assert (v["verdict"] == "not_evaluated").all() and v["reason"].str.startswith("not run").all()


def test_results_md_lists_the_not_evaluated_groups_with_their_reason(small):
    assert "not_evaluated (not run:" in small.md or "not_evaluated (" in small.md           # the synthetic deltas hold no presence rows


def test_non_finite_predictions_are_refused_at_fit_time_and_on_cache_read(tmp_path, monkeypatch):
    inp = synthetic_inputs(tmp_path)
    orig = M.predict_pos
    monkeypatch.setattr(M, "predict_pos", lambda fitted, X: np.where(np.arange(len(X)) == 3, np.nan, orig(fitted, X)))
    with pytest.raises(P.PredictionError, match="1 of .* predicted probabilities are not finite"):
        P.fit_predict(inp, "binary_class", "full", LI, None, 1)
    monkeypatch.undo()
    cfg = _cfg(models=(LI,), feature_sets=("full",))
    cache = P.FitCache(tmp_path / "c", {"plan_sha256": "0" * 64, "receipt_sha256": "1" * 64, "versions": P.versions()})
    n_val = len(inp.frames[("binary_class", "validation")])
    bad = np.full(n_val, 0.3)
    bad[5] = np.nan
    cache.put(P.fit_key("binary_class", "full", LI, None), bad, {"selected_C": 1.0})
    with pytest.raises(P.PredictionError, match="read from the cache"):
        P.run_fits(inp, cfg, cache, progress=lambda *a: None)


@pytest.mark.parametrize("p,match", [
    (np.array([0.2, np.nan]), "not finite"), (np.array([0.2, np.inf]), "not finite"), (np.array([0.2, 1.2]), "outside"),
    (np.array([-0.1, 0.5]), "outside"), (np.array([[0.2], [0.3]]), "shape"), (np.array([0.2, 0.3, 0.4]), "shape"),
])
def test_check_probabilities_refuses_bad_vectors(p, match):
    with pytest.raises(P.PredictionError, match=match):
        P.check_probabilities(p, "x", 2)
    assert P.check_probabilities(np.array([0.0, 1.0]), "x", 2).tolist() == [0.0, 1.0]


@pytest.mark.skipif(not (SAVED / "paired_differences.csv").exists(), reason="the saved Colab tables are not present")
def test_the_saved_colab_deltas_give_the_saved_verdict_under_the_new_interval_check():
    """The new check must not change a saved result: every decision interval of the saved run is defined (2000 of 2000 finite draws)."""
    deltas = pd.read_csv(SAVED / "paired_differences.csv")
    saved = pd.read_csv(SAVED / "verdict_presence.csv")
    sel = deltas[(deltas.task == "presence") & (deltas.metric == "log_loss") & (deltas.aggregation == "mean3") & (deltas.kind == "leave_one_group_out")]
    assert (sel["n_finite"] == sel["n_boot"]).all() and np.isfinite(sel[["lo", "hi"]].to_numpy()).all()
    new = P.decide(deltas, PLAN, M.MODEL_NAMES)
    assert list(new["verdict"]) == list(saved["verdict"]) and list(new["group"]) == list(saved["group"])
    assert np.allclose(new["lgbm_block_lo"], saved["lgbm_block_lo"]) and np.allclose(new["linear_block_hi"], saved["linear_block_hi"])


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 6: permutation seeds use the plan's fixed model index
# ---------------------------------------------------------------------------------------------------------------------------------
def test_omitting_lightgbm_does_not_change_the_other_models_permutation_draws(fake_lightgbm, tmp_path, monkeypatch):
    inp = synthetic_inputs(tmp_path)
    seen = []
    orig = np.random.default_rng

    def spy(seed=None):
        if isinstance(seed, (list, tuple)):
            seen.append(tuple(seed))
        return orig(seed)
    monkeypatch.setattr(np.random, "default_rng", spy)
    full = P.permutation_importance(inp, _cfg(feature_sets=("full",), repeats=3), {}, progress=lambda *a: None)
    n_full = len(seen)
    no_lgbm = P.permutation_importance(inp, _cfg(models=(LI, RF), feature_sets=("full",), repeats=3), {}, progress=lambda *a: None)
    idx_full = {s[2] for s in seen[:n_full]}
    idx_no = {s[2] for s in seen[n_full:]}
    assert idx_full == {0, 1, 2} and idx_no == {1, 2}                                   # linear 1 and forest 2 in both runs (the old code gave 0 and 1)
    assert [PLAN["permutation_importance"]["models"].index(m) for m in (LG, LI, RF)] == [0, 1, 2]
    for m in (LI, RF):
        a = full[full.model == m].reset_index(drop=True)
        b = no_lgbm[no_lgbm.model == m].reset_index(drop=True)
        assert len(a) == len(b) == len(F.permutation_units()) and np.array_equal(a["increase_mean"], b["increase_mean"]), m
        assert np.array_equal(a["increase_sd"].fillna(-1), b["increase_sd"].fillna(-1)) and np.array_equal(a["baseline_log_loss"], b["baseline_log_loss"])


def test_a_model_outside_the_plans_list_is_refused(tmp_path):
    inp = synthetic_inputs(tmp_path)
    inp.plan = {**inp.plan, "permutation_importance": {**inp.plan["permutation_importance"], "models": [LG, RF]}}
    with pytest.raises(P.InputError, match="permutation-importance model list"):
        P.permutation_importance(inp, _cfg(models=(LI,), feature_sets=("full",)), {}, progress=lambda *a: None)


# ---------------------------------------------------------------------------------------------------------------------------------
# finding 7: Markdown tables
# ---------------------------------------------------------------------------------------------------------------------------------
def test_every_table_of_results_md_has_equal_cell_counts_and_the_gate_headers_have_no_bars(small):
    assert P.md_table_problems(small.md) == []
    assert "|diff|" not in small.md and "absolute difference" in small.md
    n_tables = sum(1 for l in small.md.splitlines() if l.startswith("|---"))
    assert n_tables >= 6


def test_the_checker_detects_the_old_malformed_header_and_md_table_escapes_bars():
    old = "| task | log loss | |diff| | status |\n|---|---|---|---|\n| a | 1 | 2 | ok |\n"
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
def test_revision_5_is_declared_in_plan_md_plan_json_readme_notebook_and_code_headers():
    rev = {r["revision"]: r for r in PLAN["revisions"]}[5]
    assert rev["date"] == "2026-12-10"
    text = json.dumps(rev)
    for needle in ("catalogue_ablation_outputs", "SMOKE_verdict_presence.csv", "per-clump probabilities", "not_evaluated", "fixed position", "vertical bars",
                   "31.62", "0.0573", "not re-run and remain valid", "Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md"):
        assert needle in text, needle
    assert "every gate tolerance" in rev["unchanged"] and "decision rule" in rev["unchanged"]
    md = (RUN / "PLAN.md").read_text()
    for needle in ("(5) 2026-12-10", "## 12. Revision 5 (2026-12-10)", "31.62", "0.0573", "not re-run", "No scientific setting changed", "CORRECTION_2026-12-10.md",
                   "`/content/work/catalogue_ablation_outputs`"):
        assert needle in md, needle
    assert "claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified" in md.split("\n")[9]
    readme = (RUN / "README.md").read_text()
    assert "(4) 2026-12-10" in readme.split("\n")[9] and "Plan revision 5" in readme and "claude-opus-5-5" in readme.split("\n")[9]
    first = json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())["cells"][0]["source"]
    first = "".join(first).split("\n")[9]
    assert "(4) 2026-12-10" in first and "plan revision 5" in first and "claude-opus-5-5" in first and "(3) 2026-12-09" in first
    for rel in ("code/abl_pipeline.py", "code/abl_models.py", "build_inputs.py", "tools/make_plan_json.py"):
        head = (RUN / rel).read_text()[:4000]
        assert "Revision 5 (2026-12-10" in head and "claude-sonnet-5-5 as stated in its environment" in head, rel
    # what revision 5 must not touch
    gate = PLAN["reproduction_gate"]
    assert gate["tolerance_abs"] == {"lgbm_logloss_optimal": 1e-3, "linear_l2_missing_ind": 5e-4, "rf_logloss_optimal": 3e-3}
    assert gate["tolerance_abs_matched_environment"] == {"lgbm_logloss_optimal": 1e-6, "linear_l2_missing_ind": 1e-4, "rf_logloss_optimal": 1e-6}
    assert PLAN["n_feature_sets"] == 25 and PLAN["bootstrap"]["n_boot"] == 2000 and PLAN["seeds"] == [42, 17, 103] and PLAN["cv_folds"]["pinned"] is True
    assert PLAN["decision_rule"]["important"] == "the block-scheme interval lies above 0 (lo > 0) for BOTH models"
    assert PLAN["model_hyperparameters"][LI]["C_grid"] == "logspace(-3, 2, 11)"


def test_the_input_data_of_the_zip_are_the_ones_of_revision_4():
    """The data, the pinned folds and the references did not change (the zip differs only in plan.json, receipt.json and the two code files)."""
    import hashlib
    import zipfile
    z = zipfile.ZipFile(RUN / "catalogue_ablation_inputs.zip")
    rec = json.loads(z.read("receipt.json"))["files"]
    pinned = {"data/presence_train.csv": None, "data/presence_validation.csv": None, "data/binary_class_train.csv": None, "data/binary_class_validation.csv": None,
              "data/presence_train_cv_folds.csv": None, "data/binary_class_train_cv_folds.csv": None, "reference/round3_reference.json": None,
              "reference/round3_full_validation_predictions.csv": None}
    for name in pinned:
        assert name in rec and hashlib.sha256(z.read(name)).hexdigest() == rec[name]["sha256"]
    assert sorted(set(rec) - set(pinned)) == sorted(n for n in rec if n.startswith("code/") or n == "plan.json")


def test_the_correction_note_exists_and_leaves_the_saved_outputs_alone():
    assert CORRECTION.exists(), "outputs/colab_run_2026-12-09/CORRECTION_2026-12-10.md"
    t = CORRECTION.read_text()
    lines = t.split("\n")
    assert lines[0].startswith("# ") and lines[1] == "" and lines[2].startswith("Authoring agent/tool:")
    for needle in ("31.62", "0.1", "0.0573", "fixed hyper-parameter", "Hyper-parameters are fixed", "re-selected", "smoke", "not affected"):
        assert needle in t, needle
    saved = (SAVED / "results.md").read_text()
    assert "Hyper-parameters are the round-3 values and were not re-tuned per feature set" in saved        # the saved report itself is unchanged
