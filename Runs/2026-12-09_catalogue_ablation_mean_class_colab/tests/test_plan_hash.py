"""Pre-registration: plan.json carries the SHA-256 of PLAN.md, the zip carries plan.json's SHA-256, the code agrees with plan.json and PLAN.md."""
import copy
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import abl_boot as B
import abl_features as F
import abl_models_mc as M
import abl_pipeline_mc as P
import build_inputs as BI
from conftest import RUN, ROOT, HAVE_REPO

PLAN = json.loads((RUN / "plan.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_plan_json_records_the_hash_of_plan_md():
    assert PLAN["plan_md_sha256"] == sha(RUN / "PLAN.md")
    assert PLAN["written_before_any_real_fit"] is True and [r["revision"] for r in PLAN["revisions"]] == [1, 2]


def test_build_refuses_when_plan_md_was_changed_after_plan_json(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    shutil.copy(RUN / "plan.json", d / "plan.json")
    (d / "PLAN.md").write_text((RUN / "PLAN.md").read_text() + "\nA late edit.\n")
    with pytest.raises(SystemExit, match="pre-registered plan was changed"):
        BI.verify_plan(d)
    shutil.copy(RUN / "PLAN.md", d / "PLAN.md")
    assert BI.verify_plan(d)["plan_version"] == "1.0"


def test_make_plan_json_refuses_to_overwrite_an_existing_plan():
    src = (RUN / "tools" / "make_plan_json.py").read_text()
    assert "refus" in src.lower() and "exists" in src


def test_zip_carries_plan_json_and_its_hash(built, extracted):
    zip_path, receipt = built
    assert receipt["plan_json_sha256"] == sha(RUN / "plan.json") == sha(extracted / "plan.json")
    assert receipt["plan_md_sha256"] == sha(RUN / "PLAN.md")


def test_load_inputs_refuses_an_edited_plan_json(synth_dir, tmp_path):
    d = tmp_path / "x"
    shutil.copytree(synth_dir, d)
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
    assert set(PLAN["models"]) == set(M.MODEL_NAMES) and PLAN["seeds"] == list(M.SEEDS) and PLAN["main_seed"] == 42
    hp = PLAN["model_hyperparameters"]["lgbm_regressor"]
    code = M.lightgbm_params(42, 3)
    for k in ("learning_rate", "n_estimators", "num_leaves", "min_child_samples", "objective", "device_type", "deterministic", "force_col_wise", "verbosity"):
        assert hp[k] == code[k], k
    assert hp["objective"] == "regression" and hp["num_leaves"] == 7 and hp["min_child_samples"] == 50 and hp["n_estimators"] == 100 and hp["learning_rate"] == 0.03
    assert PLAN["model_hyperparameters"]["rf_regressor"]["min_samples_leaf"] == M.RF_LEAF15["min_samples_leaf"] == 15
    assert PLAN["model_hyperparameters"]["rf_regressor"]["n_estimators"] == M.RF_N_ESTIMATORS == 100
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
    assert gate["tolerance_abs"] == {"lgbm_regressor": 3e-3, "rf_regressor": 4e-3}
    assert gate["tolerance_abs_matched_environment"] == {"lgbm_regressor": 3e-3, "rf_regressor": 1e-6}
    assert gate["hard_stop_models"] == list(M.MODEL_NAMES) and gate["warn_only_models"] == []


def test_decision_rule_in_the_plan_is_the_one_the_supervisor_specified():
    r = PLAN["decision_rule"]
    assert r["task"] == "mean_class" and r["partition"] == "validation" and r["metric"] == "rmse"
    assert r["models"] == ["lgbm_regressor", "rf_regressor"] == list(M.DECISION_MODELS)
    assert r["primary_scheme"] == "block" and r["block_deg"] == 0.5 and r["level"] == 0.95 and r["statistic"].startswith("mean3")
    assert r["candidates"] == [f"drop_group_{g}" for g in F.GROUP_NAMES]
    assert r["secondary_scheme"].startswith("component") and "not in the verdict" in r["secondary_scheme"]
    assert "important" in r and "removal_improves" in r and "not_evaluated" in r and "BOTH" in r["important"] and "BOTH" in r["removal_improves"]
    assert "permutation" in " ".join(r["descriptive_only"]) and "leave-one-feature-out" in r["descriptive_only"]
    md = (RUN / "PLAN.md").read_text()
    for needle in ("BOTH", "sky-block", "removal_improves", "not_evaluated", "descriptive"):
        assert needle in md, needle


@pytest.mark.skipif(not HAVE_REPO, reason="upstream results not present")
def test_plan_reference_values_equal_round2_results_and_saved_predictions():
    res = pd.read_csv(ROOT / BI.RESULTS_REL)
    r = res[(res["sample"] == "B") & (res.task == "mean_class") & (res.group == "headline_shared_train")]
    for model, method in (("lgbm_regressor", "cat_lgbm"), ("rf_regressor", "cat_rf")):
        row = r[r.method == method].set_index("metric")["value"]
        assert set(row.index) == {"rmse", "mae"}
        ref = PLAN["reproduction_gate"]["reference"][model]
        assert abs(row["rmse"] - ref["rmse"]) < 1e-6 and abs(row["mae"] - ref["mae"]) < 1e-6          # the published table has 6 decimals
        d = pd.read_csv(ROOT / BI.PRED_REL[model], float_precision="round_trip")
        e = d["predicted"].to_numpy() - d["y"].to_numpy()
        assert np.sqrt(np.mean(e ** 2)) == ref["rmse"] and np.mean(np.abs(e)) == ref["mae"] and len(d) == ref["n"] == 436
        assert BI.sha256_file(ROOT / BI.PRED_REL[model]) == ref["source_sha256"]
    assert [round(PLAN["reproduction_gate"]["reference"][m]["rmse"], 4) for m in M.MODEL_NAMES] == [0.4186, 0.4209]


def test_notebook_verifies_the_plan_hash_and_records_it():
    from conftest import RUN as R
    nb = json.loads((R / "Catalogue_MeanClass_Ablation.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "P.load_inputs(INPUT_DIR)" in src and '"plan_sha256": inputs.plan_sha256' in src and "inputs.plan_sha256" in src
    assert "plan.json sha256 recorded in run_record.json" in src


# ---------------------------------------------------------------------------------------------------------------------------------
# consistency checks of build_inputs.py (plan.json vs the code, plan.json vs PLAN.md)
# ---------------------------------------------------------------------------------------------------------------------------------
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
    (lambda p: p["model_hyperparameters"]["lgbm_regressor"].__setitem__("num_leaves", 15), "num_leaves"),
    (lambda p: p["model_hyperparameters"]["rf_regressor"].__setitem__("min_samples_leaf", 5), "min_samples_leaf"),
    (lambda p: p["feature_sets"]["det70_only"]["columns"].append("mass"), "det70_only"),
    (lambda p: p["reproduction_gate"].__setitem__("hard_stop_models", ["lgbm_regressor"]), "hard-stop"),
    (lambda p: p["compute"].__setitem__("lightgbm_device_type", "cuda"), "LightGBM device"),
    (lambda p: p["decision_rule"].__setitem__("metric", "mae"), "decision metric"),
    (lambda p: p["scope"].__setitem__("tasks", ["presence"]), "scope tasks"),
])
def test_a_plan_value_that_differs_from_the_code_is_reported(edit, expected):
    p = copy.deepcopy(PLAN)
    edit(p)
    problems = BI.plan_vs_code_problems(p)
    assert problems and any(expected in x for x in problems), problems


@pytest.mark.parametrize("old,new", [
    ("`lgbm_regressor` 3e-3 in every environment", "`lgbm_regressor` 2e-3 in every environment"),
    ("`rf_regressor` 1e-6 when the library versions equal round 2's", "`rf_regressor` 1e-5 when the library versions equal round 2's"),
    ("4e-3 otherwise", "5e-3 otherwise"),
    ("2,000 replicates", "1,000 replicates"),
    ("Seeds 42, 17, 103", "Seeds 1, 2, 3"),
    ("lightgbm==4.6.0", "lightgbm==4.5.0"),
    ("0.418622", "0.418623"),
    ("0.451832", "0.451833"),
    ("## 4. Feature sets (25)", "## 4. Feature sets (26)"),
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
    md = (RUN / "PLAN.md").read_text().replace("`lgbm_regressor` 3e-3 in every environment", "`lgbm_regressor` 2e-3 in every environment")
    (d / "PLAN.md").write_text(md)
    plan = copy.deepcopy(PLAN)
    plan["plan_md_sha256"] = hashlib.sha256(md.encode()).hexdigest()
    (d / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    assert BI.verify_plan(d)                                                 # the hash check alone passes
    with pytest.raises(SystemExit, match="disagree"):
        BI.check_plan_consistency(BI.verify_plan(d), md)


def test_plan_md_states_the_status_of_the_evidence_and_the_tolerance_evidence():
    md = (RUN / "PLAN.md").read_text()
    for needle in ("post-test", "1 December 2026", "CUDA", "round-2 LightGBM", "1.35e-3", "2.8e-3", "No CPU fit of the mean-class regressor is on record"):
        assert needle in md, needle
