"""Pre-registration: plan.json carries the SHA-256 of PLAN.md, the zip carries plan.json's SHA-256, the code agrees with plan.json."""
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import abl_boot as B
import abl_features as F
import abl_models as M
import abl_pipeline as P
import build_inputs as BI
from conftest import RUN, ROOT, HAVE_REPO

PLAN = json.loads((RUN / "plan.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_plan_json_records_the_hash_of_plan_md():
    assert PLAN["plan_md_sha256"] == sha(RUN / "PLAN.md")
    assert PLAN["written_before_any_real_fit"] is True and [r["revision"] for r in PLAN["revisions"]] == [2, 3, 4, 5]


def test_build_refuses_when_plan_md_was_changed_after_plan_json(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    shutil.copy(RUN / "plan.json", d / "plan.json")
    (d / "PLAN.md").write_text((RUN / "PLAN.md").read_text() + "\nA late edit.\n")
    with pytest.raises(SystemExit, match="pre-registered plan was changed"):
        BI.verify_plan(d)
    shutil.copy(RUN / "PLAN.md", d / "PLAN.md")
    assert BI.verify_plan(d)["plan_version"] == "1.0"


def test_zip_carries_plan_json_and_its_hash(built, extracted):
    zip_path, receipt = built
    assert receipt["plan_json_sha256"] == sha(RUN / "plan.json") == sha(extracted / "plan.json")
    assert receipt["plan_md_sha256"] == sha(RUN / "PLAN.md")


def test_load_inputs_refuses_an_edited_plan_json(extracted, tmp_path):
    d = tmp_path / "x"
    shutil.copytree(extracted, d)
    plan = json.loads((d / "plan.json").read_text())
    plan["bootstrap"]["n_boot"] = 1000
    (d / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    with pytest.raises(P.InputError, match="plan.json"):
        P.load_inputs(d)
    rec = json.loads((d / "receipt.json").read_text())                     # even a receipt edited to agree is caught by the file hash entry
    rec["plan_json_sha256"] = sha(d / "plan.json")
    (d / "receipt.json").write_text(json.dumps(rec))
    with pytest.raises(P.InputError):
        P.load_inputs(d)


def test_plan_agrees_with_the_code():
    assert set(PLAN["feature_sets"]) == set(F.FEATURE_SET_NAMES) and PLAN["n_feature_sets"] == 25
    for n, s in PLAN["feature_sets"].items():
        assert tuple(s["columns"]) == F.FEATURE_SETS[n]["columns"] and s["kind"] == F.FEATURE_SETS[n]["kind"]
    assert PLAN["groups"] == {g: list(c) for g, c in F.GROUPS.items()}
    assert tuple(PLAN["models"]) == tuple(sorted(M.MODEL_NAMES)) == M.MODEL_NAMES
    assert PLAN["seeds"] == list(M.SEEDS) and PLAN["main_seed"] == 42
    hp = PLAN["model_hyperparameters"]["lgbm_logloss_optimal"]
    code = M.lightgbm_params(42, 3)
    for k in ("learning_rate", "n_estimators", "num_leaves", "min_child_samples", "objective", "device_type", "deterministic", "force_col_wise", "verbosity"):
        assert hp[k] == code[k], k
    assert PLAN["model_hyperparameters"]["rf_logloss_optimal"]["min_samples_leaf"] == M.RF_LEAF15["min_samples_leaf"]
    assert PLAN["model_hyperparameters"]["rf_logloss_optimal"]["n_estimators"] == M.RF_N_ESTIMATORS
    cfg = P.config_from_plan(PLAN, n_jobs=3)
    assert cfg.n_boot == 2000 and cfg.repeats == 20 and cfg.base_seed == 20261209 and not cfg.is_smoke(PLAN)
    assert cfg.feature_sets[0] == "full" and len(cfg.feature_sets) == 25 and cfg.models == M.MODEL_NAMES
    bs = PLAN["bootstrap"]
    assert bs["n_boot"] == 2000 and bs["schemes"]["block"]["block_deg"] == B.BLOCK_DEG == 0.5 and tuple(bs["schemes"]) == B.SCHEMES
    assert bs["schemes"]["block"]["role"] == "primary" and bs["schemes"]["component"]["role"] == "secondary"
    assert PLAN["permutation_importance"]["repeats"] == 20
    assert PLAN["compute"]["lightgbm_device_type"] == "cpu" and PLAN["compute"]["lightgbm_deterministic"] is True
    gate = PLAN["reproduction_gate"]
    assert set(gate["tolerance_abs"]) == set(M.MODEL_NAMES) == set(gate["tolerance_abs_matched_environment"])
    assert gate["tolerance_abs_matched_environment"]["linear_l2_missing_ind"] == 1e-4


def test_decision_rule_in_the_plan_is_the_one_the_user_specified():
    r = PLAN["decision_rule"]
    assert r["task"] == "presence" and r["partition"] == "validation" and r["metric"] == "log_loss"
    assert r["models"] == ["lgbm_logloss_optimal", "linear_l2_missing_ind"] == list(M.DECISION_MODELS)
    assert r["primary_scheme"] == "block" and r["block_deg"] == 0.5 and r["level"] == 0.95
    assert r["candidates"] == [f"drop_group_{g}" for g in F.GROUP_NAMES]
    assert r["secondary_scheme"].startswith("component") and "not in the verdict" in r["secondary_scheme"]
    assert "binary_class" in " ".join(r["descriptive_only"]) and "permutation" in " ".join(r["descriptive_only"])
    md = (RUN / "PLAN.md").read_text()
    for needle in ("BOTH", "sky-block", "component-cluster", "descriptive only"):
        assert needle in md


@pytest.mark.skipif(not HAVE_REPO, reason="upstream results not present")
def test_plan_reference_values_equal_round3_aggregated_metrics():
    agg = pd.read_csv(ROOT / BI.RESULTS_REL)
    b = agg[(agg["sample"] == "B") & (agg.feature_set == "full") & (agg.p1_mode == "none")]
    for task, per_model in PLAN["reproduction_gate"]["reference"].items():
        for model, ref in per_model.items():
            for aggregation in ("seed42", "mean3"):
                r = b[(b.task == task) & (b.comparator == ref["round3_comparator_row"]) & (b.aggregation == aggregation)]
                assert len(r) == 1 and abs(r.log_loss.iloc[0] - ref[f"log_loss_{aggregation}"]) < 1e-12
    # the six numbers of the brief, to four decimals
    p, c = PLAN["reproduction_gate"]["reference"]["presence"], PLAN["reproduction_gate"]["reference"]["binary_class"]
    assert [round(p["lgbm_logloss_optimal"]["log_loss_mean3"], 4), round(p["linear_l2_missing_ind"]["log_loss_mean3"], 4),
            round(p["rf_logloss_optimal"]["log_loss_mean3"], 4)] == [0.4890, 0.4904, 0.4903]
    assert [round(c["lgbm_logloss_optimal"]["log_loss_mean3"], 4), round(c["linear_l2_missing_ind"]["log_loss_mean3"], 4),
            round(c["rf_logloss_optimal"]["log_loss_mean3"], 4)] == [0.5615, 0.5628, 0.5656]


def test_notebook_verifies_the_plan_hash_and_records_it():
    src = "\n".join("".join(c["source"]) for c in json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())["cells"] if c["cell_type"] == "code")
    assert "P.load_inputs(INPUT_DIR)" in src and 'RUN["plan_sha256"]' in src and "inputs.plan_sha256" in src
    assert "plan.json sha256 recorded in run_record.json" in src


# ---------------------------------------------------------------------------------------------------------------------------------
# revision 3 and the consistency checks of build_inputs.py (plan.json vs the code, plan.json vs PLAN.md)
# ---------------------------------------------------------------------------------------------------------------------------------
import copy


def test_plan_json_agrees_with_the_code_and_with_plan_md():
    assert BI.plan_vs_code_problems(PLAN) == []
    assert BI.plan_vs_markdown_problems(PLAN, (RUN / "PLAN.md").read_text()) == []
    BI.check_plan_consistency(PLAN, (RUN / "PLAN.md").read_text())


@pytest.mark.parametrize("edit,expected", [
    (lambda p: p["seeds"].__setitem__(0, 7), "seeds"),
    (lambda p: p["groups"]["G3_70um"].append("mass"), "groups"),
    (lambda p: p["decision_rule"]["models"].reverse(), "decision models"),
    (lambda p: p["bootstrap"].__setitem__("n_boot", 1000), "bootstrap replicates"),
    (lambda p: p["bootstrap"].__setitem__("base_seed", 1), "base seed"),
    (lambda p: p["bootstrap"]["schemes"]["block"].__setitem__("block_deg", 1.0), "sky block size"),
    (lambda p: p["permutation_importance"].__setitem__("repeats", 5), "permutation repeats"),
    (lambda p: p["model_hyperparameters"]["lgbm_logloss_optimal"].__setitem__("num_leaves", 15), "num_leaves"),
    (lambda p: p["model_hyperparameters"]["rf_logloss_optimal"].__setitem__("min_samples_leaf", 5), "min_samples_leaf"),
    (lambda p: p["feature_sets"]["det70_only"]["columns"].append("mass"), "det70_only"),
    (lambda p: p["reproduction_gate"].__setitem__("hard_stop_models", ["lgbm_logloss_optimal"]), "hard-stop"),
    (lambda p: p["compute"].__setitem__("lightgbm_device_type", "cuda"), "LightGBM device"),
])
def test_a_plan_value_that_differs_from_the_code_is_reported(edit, expected):
    p = copy.deepcopy(PLAN)
    edit(p)
    problems = BI.plan_vs_code_problems(p)
    assert problems and any(expected in x for x in problems), problems


@pytest.mark.parametrize("old,new", [
    ("lgbm 1e-3, linear 5e-4, rf 3e-3", "lgbm 2e-3, linear 5e-4, rf 3e-3"),
    ("the tolerance is 1e-6 for the forest and LightGBM and 1e-4 for the linear model", "the tolerance is 1e-5 for the forest and LightGBM and 1e-4 for the linear model"),
    ("2,000 replicates", "1,000 replicates"),
    ("Seeds 42, 17, 103", "Seeds 1, 2, 3"),
    ("`lgbm_logloss_optimal` or `linear_l2_missing_ind`", "`lgbm_logloss_optimal`"),
    ("lightgbm==4.6.0", "lightgbm==4.5.0"),
    ("0.490365", "0.490366"),
])
def test_a_number_edited_in_plan_md_is_reported(old, new):
    md = (RUN / "PLAN.md").read_text()
    assert old in md
    problems = BI.plan_vs_markdown_problems(PLAN, md.replace(old, new))
    assert problems, old


def test_build_refuses_when_plan_md_disagrees_with_plan_json_even_with_a_matching_hash(tmp_path):
    """plan.json carries the hash of the edited PLAN.md (so the hash check passes) but quotes other numbers."""
    d = tmp_path / "run"
    d.mkdir()
    md = (RUN / "PLAN.md").read_text().replace("lgbm 1e-3, linear 5e-4, rf 3e-3", "lgbm 2e-3, linear 5e-4, rf 3e-3")
    (d / "PLAN.md").write_text(md)
    plan = copy.deepcopy(PLAN)
    plan["plan_md_sha256"] = hashlib.sha256(md.encode()).hexdigest()
    (d / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    assert BI.verify_plan(d)                                                 # the hash check alone passes
    with pytest.raises(SystemExit, match="disagree"):
        BI.check_plan_consistency(BI.verify_plan(d), md)


def test_revision_3_is_declared_in_plan_md_and_plan_json_with_its_disclosure():
    rev = {r["revision"]: r for r in PLAN["revisions"]}[3]
    text = json.dumps(rev)
    for needle in ("hard-stops only for the decision models", "lightgbm==4.6.0", "seed-42 and 3-seed-mean", "pins the expected SHA-256",
                   "environment robustness", "Mac local check", "LightGBM results have never been computed", "gate-scope change was not motivated"):
        assert needle in text, needle
    assert "decision rule" in rev["unchanged"] and "gate tolerances" in rev["unchanged"]
    md = (RUN / "PLAN.md").read_text()
    for needle in ("(3) 2026-12-09", "already produced complete linear and random-forest ablation", "LightGBM results have never been computed",
                   "environment robustness", "not motivated by any observed result", "does not stop the run", "not reproduced in this environment"):
        assert needle in md, needle
    # what revision 3 must not touch
    old = json.loads((RUN / "plan.json").read_text())
    assert old["reproduction_gate"]["tolerance_abs"] == {"lgbm_logloss_optimal": 1e-3, "linear_l2_missing_ind": 5e-4, "rf_logloss_optimal": 3e-3}
    assert old["reproduction_gate"]["tolerance_abs_matched_environment"] == {"lgbm_logloss_optimal": 1e-6, "linear_l2_missing_ind": 1e-4, "rf_logloss_optimal": 1e-6}
    assert old["n_feature_sets"] == 25 and old["bootstrap"]["n_boot"] == 2000 and old["decision_rule"]["models"] == list(M.DECISION_MODELS)
