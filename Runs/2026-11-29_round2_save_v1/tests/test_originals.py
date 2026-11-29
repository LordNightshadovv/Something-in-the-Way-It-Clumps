"""The save-run mirrors the round-2 code: pinned hashes, identical fit functions (syntax trees), identical preprocessing."""
import ast
import json
import textwrap
from pathlib import Path

import numpy as np
import pytest

import r2s_common as C
from conftest import REPO, needs_repo
import synth

CR = REPO / "Runs/2026-11-27_catalogue_rerun_shared_v1"
PR = REPO / "Runs/2026-11-27_image_probe_v1"


def _func(path: Path, name: str):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise KeyError(name)


@needs_repo
@pytest.mark.parametrize("name", sorted(C.PINNED_CODE))
def test_pinned_code_hashes_match_the_repository_files(name):
    assert C.sha256_file(C.find_original(name)) == C.PINNED_CODE[name]
    assert C.sha256_file(REPO / C.ORIGINAL_LOCATIONS[name][0]) == C.PINNED_CODE[name]


@needs_repo
def test_pinned_inputs_equal_the_round2_provenance_and_the_files():
    prov = json.loads((CR / "outputs/provenance.json").read_text())["pt10_files_sha256"]
    for name, h in C.PINNED_CATALOGUE_INPUTS.items():
        assert prov[f"inputs/{name}"] == h, name
        assert C.sha256_file(CR / "outputs/pt10_inputs" / name) == h, name
    for name, h in C.PINNED_PROBE_EXPORT.items():
        if name.endswith(".csv"):
            assert C.sha256_file(PR / "outputs/export_meta" / name) == h, name
        assert any(line.split()[0] == h and line.split()[1] == name for line in (PR / "outputs/export_sha256_mac.txt").read_text().splitlines()), name
    feats = json.loads((PR / "outputs/provenance.json").read_text())["features"]
    for name, h in C.PINNED_FEATURES.items():
        assert feats[name]["sha256"] == h, name


@needs_repo
def test_fit_one_and_predict_are_the_round2_functions(cat_mod):
    """02_catalogue_fit.py cannot be imported (it runs on import), so compare the syntax trees of the two functions."""
    orig = CR / "scripts/02_catalogue_fit.py"
    for name in ("fit_one", "predict"):
        mine = _func(Path(cat_mod.__file__), name)
        theirs = _func(orig, name)
        assert ast.dump(mine) == ast.dump(theirs), name
    # the module-level constants they use
    ns = {}
    tree = ast.parse(orig.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("FEATURES", "TASK_TO_CAT", "TASKS"):
            exec(compile(ast.Module([node], []), "orig", "exec"), ns)
    assert ns["FEATURES"] == cat_mod.FEATURES and ns["TASK_TO_CAT"] == cat_mod.TASK_TO_CAT and tuple(ns["TASKS"]) == cat_mod.TASKS


@needs_repo
def test_subsetting_matches_the_round2_script_text():
    """The cohort selection lines of 02_catalogue_fit.py (membership filter, reset_index) appear in subset() unchanged."""
    src = (CR / "scripts/02_catalogue_fit.py").read_text()
    mine = (Path(__file__).resolve().parents[1] / "scripts/01_catalogue_save.py").read_text()
    for frag in ('m_tr = set(members[(members["sample"] == s) & (members.task == task) & (members.partition == "train")].clump_id)',
                 'm_va = set(members[(members["sample"] == s) & (members.task == task) & (members.partition == "validation")].clump_id)',
                 'tr = tr_all[tr_all.clump_id.isin(m_tr)].reset_index(drop=True)',
                 'va = va_all[va_all.clump_id.isin(m_va)].reset_index(drop=True)'):
        assert frag in src and frag in mine, frag


def _calls(path: Path, func_name: str, call_name: str):
    f = _func(path, func_name)
    return [n for n in ast.walk(f) if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == call_name]


@needs_repo
def test_probe_estimators_are_constructed_as_in_round2(probe_mod):
    """LogisticRegression / Ridge keyword arguments of the save-run's fit_model equal those of 03_probe_refit.fit_predict and fit_probe.fit_predict."""
    mine_path = Path(probe_mod.__file__)
    refs = [(CR / "scripts/03_probe_refit.py", "fit_predict"), (PR / "scripts/fit_probe.py", "fit_predict")]
    for call in ("LogisticRegression", "Ridge"):
        mine = _calls(mine_path, "fit_model", call)
        assert len(mine) == 1
        for path, fn in refs:
            theirs = _calls(path, fn, call)
            assert len(theirs) == 1, (path, call)
            kw_m = {k.arg: ast.unparse(k.value) for k in mine[0].keywords}
            kw_t = {k.arg: ast.unparse(k.value) for k in theirs[0].keywords}
            # fit_probe.py passes max_iter / tol as arguments named max_iter / tol; 03 uses the constants MAX_ITER / TOL
            norm = lambda d: {k: {"max_iter": "MAX_ITER", "tol": "TOL"}.get(v, v) for k, v in d.items()}
            assert norm(kw_m) == norm(kw_t), (path.name, call, kw_m, kw_t)
    assert (probe_mod.MAX_ITER, probe_mod.TOL) == (1000, 1e-4)
    src03 = (CR / "scripts/03_probe_refit.py").read_text()
    assert "MAX_ITER, TOL = 1000, 1e-4" in src03


@needs_repo
def test_preprocess_catalogue_equals_the_round2_function(probe_mod):
    """Execute the ORIGINAL preprocess_catalogue (extracted from 03_probe_refit.py) and compare."""
    PL = probe_mod.PL
    ns = {"np": np, "PL": PL, "FEATURES": probe_mod.FEATURES, "SCALE_COLUMNS": probe_mod.SCALE_COLUMNS}
    tree = ast.parse((CR / "scripts/03_probe_refit.py").read_text())
    node = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "preprocess_catalogue"][0]
    exec(compile(ast.Module([node], []), "orig", "exec"), ns)
    rng = np.random.default_rng(0)
    A, B = rng.lognormal(size=(40, 14)) * 5, rng.lognormal(size=(15, 14)) * 5
    A[rng.random(A.shape) < 0.1] = np.nan
    B[rng.random(B.shape) < 0.1] = np.inf
    o_tr, o_va = ns["preprocess_catalogue"](A, B)
    m_tr, m_va, med = probe_mod.preprocess_catalogue(A, B)
    assert np.array_equal(o_tr, m_tr) and np.array_equal(o_va, m_va)
    assert med.shape == (14,) and np.isfinite(med).all()


@needs_repo
def test_train_stats_equal_probe_lib_standardize(probe_mod):
    PL = probe_mod.PL
    rng = np.random.default_rng(1)
    F = rng.normal(size=(60, 7)).astype(np.float32)
    F[:, 3] = 2.0                                           # zero-variance column
    G = rng.normal(size=(20, 7)).astype(np.float32)
    mu, sd = probe_mod.train_stats(F)
    Xtr, Xva = PL.standardize(F, G)
    assert np.array_equal(Xtr, (F.astype(np.float64) - mu) / sd) and np.array_equal(Xva, (G.astype(np.float64) - mu) / sd)


@needs_repo
def test_cfg_label_and_selection_rule_equal_the_probe_aggregate(probe_mod):
    import importlib.util
    spec = importlib.util.spec_from_file_location("probe_aggregate_for_test", str(PR / "scripts/aggregate.py"))
    agg = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(PR / "scripts"))
    try:
        spec.loader.exec_module(agg)
    finally:
        sys.path.remove(str(PR / "scripts"))
    for sample in ("A", "B"):
        for net, fs, vals in [("brightness", "brightness", ("none",)), ("brightness_allsub", "brightness", ("none",)),
                              ("resnet18", "field", ("none", "validity")), ("resnet18", "field_target", ("none", "validity")),
                              ("convnext_tiny", "field", ("none", "validity")), ("convnext_tiny", "field_target", ("none", "validity"))]:
            for v in vals:
                if sample == "A" and v == "validity":
                    continue
                r = {"sample": sample, "net": net, "feature_set": fs, "validity": v}
                assert probe_mod.cfg_label(r) == agg.cfg_label(r)


@needs_repo
def test_selected_configs_of_the_real_probe_run_are_reproduced_from_the_fit_jsons(probe_mod):
    """The save-run's selection rule applied to the 48 saved v1 fit jsons gives the penalty indices of selected_configs.csv."""
    import pandas as pd
    sel = pd.read_csv(PR / "outputs/selected_configs.csv")
    cfg = {(r["sample"], r["task"], r["config"]): int(r["penalty_index"]) for _, r in sel.iterrows()}
    n = 0
    for jp in sorted((PR / "outputs/fits").glob("*.json")):
        m = json.loads(jp.read_text())
        assert probe_mod.selection_from_fit(m, m["task"]) == cfg[(m["sample"], m["task"], probe_mod.cfg_label(m))], jp.name
        n += 1
    assert n == 48


@needs_repo
def test_real_alias_map_covers_the_18_refit_probe_own_entries(probe_mod):
    """alias_name() maps the v1 fits onto exactly the 18 `refit_probe_own` probe_preds of the catalogue re-run."""
    got = set()
    for jp in sorted((PR / "outputs/fits").glob("*.json")):
        a = probe_mod.alias_name(json.loads(jp.read_text()))
        if a:
            got.add(a)
    have = {p.stem for p in (CR / "outputs/probe_preds").glob("refit_probe_own__*.npz")}
    assert got == have and len(got) == 18
