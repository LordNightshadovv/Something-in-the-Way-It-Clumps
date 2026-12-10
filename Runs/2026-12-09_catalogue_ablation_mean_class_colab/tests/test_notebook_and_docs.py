"""The notebook's structure, CPU-only statement, cell order, pins, stale-module purge; its end-to-end plumbing on a SYNTHETIC zip; the local runner's guard;
authorship blocks; documentation claims that can be checked mechanically."""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile

import pandas as pd
import pytest

from conftest import RUN, CODE

NB_PATH = RUN / "Catalogue_MeanClass_Ablation.ipynb"
NB = json.loads(NB_PATH.read_text())
CELLS = NB["cells"]
FIELDS = ["Authoring agent/tool:", "Model / reasoning effort:", "Date:", "Source chat/session:", "Contributors and roles:", "Independence:",
          "Attribution evidence:", "Revision history:"]
RUNNER = RUN / "run_notebook_local.py"
EXPECTED_ZIP = RUN / "catalogue_mean_class_ablation_inputs.zip"


def src(c):
    return "".join(c["source"])


def code_cells():
    return [src(c) for c in CELLS if c["cell_type"] == "code"]


SETUP = src(CELLS[3])


def _const(name):
    m = re.search(rf'^{name} = "([0-9a-f]{{64}}|[0-9.]+)"', SETUP, re.M)
    assert m, name
    return m.group(1)


def test_notebook_is_valid_nbformat_and_all_code_cells_parse():
    import nbformat
    nb = nbformat.read(NB_PATH, as_version=4)
    nbformat.validate(nb)
    for i, s in enumerate(code_cells()):
        ast.parse(s)                                                     # plain Python: no magics, no shell escapes
        assert not re.search(r"^\s*[!%]", s, re.M), f"cell {i} uses a magic or shell escape"
    assert NB["metadata"]["colab"]["name"] == "Catalogue_MeanClass_Ablation.ipynb"
    assert all(not c.get("outputs") for c in CELLS if c["cell_type"] == "code"), "the shipped notebook must carry no outputs"


def check_block(lines):
    assert lines[0].startswith("# ") and lines[1] == ""
    block = lines[2:10]
    assert [b.split(":")[0] + ":" for b in block] == FIELDS
    assert "claude-sonnet-5-5" in block[1] and "xhigh" in block[1] and "not verified" in block[1]
    assert block[2] == "Date: 2026-12-09."
    assert "claude-opus-5-5" in block[4] and block[5].startswith("Independence: NOT independent")


def test_first_cell_has_the_authorship_block_immediately_below_the_title():
    assert CELLS[0]["cell_type"] == "markdown"
    check_block(src(CELLS[0]).split("\n"))


@pytest.mark.parametrize("name", ["PLAN.md", "README.md"])
def test_markdown_files_have_the_authorship_block_immediately_below_the_title(name):
    p = RUN / name
    assert p.exists(), name
    check_block(p.read_text().split("\n"))


def test_first_cell_states_the_status_of_the_evidence_and_the_scope():
    t = src(CELLS[0])
    assert "Status of the evidence" in t and "1 December 2026" in t and "post-test" in t and "validation-only" in t
    assert "lgbm_regressor" in t and "rf_regressor" in t and "25 feature sets" in t and "2,199" in t and "436" in t


def test_cell_order_follows_the_brief():
    code = code_cells()
    joined = "\n#CELL#\n".join(code)

    def pos(needle):
        i = joined.find(needle)
        assert i >= 0, needle
        return i
    order = ["_ver(p)", "files.upload()", "drive.mount", "layer 1 passed", "P.load_inputs(INPUT_DIR)", "P.compat_smoke", 'fs_names=("full",)',
             "P.raise_if_gate_failed(gate)", "P.job_list(cfg), preds", "P.point_tables", "P.run_bootstrap", "P.permutation_importance", "P.decide",
             "P.make_plots", "P.zip_outputs", "files.download"]
    positions = [pos(n) for n in order]
    assert positions == sorted(positions), dict(zip(order, positions))


def test_notebook_supports_upload_and_drive_and_path():
    s = "\n".join(code_cells())
    for needle in ('ZIP_SOURCE == "upload"', 'ZIP_SOURCE == "drive"', 'ZIP_SOURCE == "path"', "files.upload()", "drive.mount", "DRIVE_ZIP_PATH"):
        assert needle in s
    assert 'IN_COLAB = "google.colab" in sys.modules' in s                # google.colab is only touched inside Colab branches


def test_only_pip_install_is_lightgbm_and_conditional():
    s = "\n".join(code_cells())
    assert s.count('"-m", "pip"') == 1 and s.count('"install"') == 1 and '"-m", "pip", "install", "-q", f"lightgbm=={LGBM_PIN}"' in s
    assert 'IN_COLAB and _ver("lightgbm") != LGBM_PIN' in s
    assert _const("LGBM_PIN") == "4.6.0"


def test_cpu_only_statement_cpu_count_and_n_jobs():
    md = "\n".join(src(c) for c in CELLS if c["cell_type"] == "markdown")
    assert "CPU only: the GPU is not used" in md and "not bit-reproducible" in md and "GPU runtime" in md and "fitted on CUDA" in md
    s = "\n".join(code_cells())
    assert "N_JOBS = M.cpu_count()" in s and 'print("CPU count (usable):"' in s and "cfg = P.config_from_plan(inputs.plan, N_JOBS, models)" in s
    assert not re.search(r"device\s*=\s*['\"](cuda|gpu)", s, re.I) and not re.search(r"device_type\s*=\s*['\"](cuda|gpu)", s, re.I)
    assert "torch" not in s and "tensorflow" not in s
    assert "n_jobs" in (CODE / "abl_pipeline_mc.py").read_text()


def test_gate_runs_before_any_ablation_fit_and_stops_the_run():
    s = "\n".join(code_cells())
    assert s.index("P.raise_if_gate_failed(gate)") < s.index("P.job_list(cfg), preds")
    assert "lightgbm_determinism_check" in s and "REPRODUCTION GATE PASSED" in s
    assert s.index("P.lightgbm_determinism_check") < s.index("P.raise_if_gate_failed(gate)")


def test_seed_statistics_assertion_runs_before_the_bootstrap_and_feeds_results_md():
    s = "\n".join(code_cells())
    assert s.index("P.seed_statistics_check(preds, agg, cfg)") < s.index("P.assert_seed_statistics(seedchk)") < s.index("P.run_bootstrap")
    assert 'RUN["seed_statistic_check"]' in s and "P.build_results_md(inputs, cfg, RUN, per, agg, deltas, perm, verdict, gate, const, metas)" in s


def test_every_pipeline_name_the_notebook_uses_exists():
    import abl_pipeline_mc as P, abl_models_mc as M, abl_features as F, abl_boot as B, abl_metrics_mc as R
    mods = {"P": P, "M": M, "F": F, "B": B, "R": R}
    s = "\n".join(code_cells())
    used = set(re.findall(r"\b([PMFBR])\.([A-Za-z_][A-Za-z0-9_]*)", s))
    assert len(used) > 20
    for alias, name in sorted(used):
        assert hasattr(mods[alias], name), f"{alias}.{name} used in the notebook does not exist"


def test_pinned_hashes_are_constants_of_the_first_code_cell_and_match_the_zip_in_this_directory():
    first_code = next(src(c) for c in CELLS if c["cell_type"] == "code")
    assert first_code == SETUP and "EXPECTED_RECEIPT_SHA256" in first_code and "EXPECTED_PLAN_JSON_SHA256" in first_code
    with zipfile.ZipFile(EXPECTED_ZIP) as z:
        assert _const("EXPECTED_RECEIPT_SHA256") == hashlib.sha256(z.read("receipt.json")).hexdigest()
        assert _const("EXPECTED_PLAN_JSON_SHA256") == hashlib.sha256(z.read("plan.json")).hexdigest()
        receipt = json.loads(z.read("receipt.json"))
        assert receipt["files"]["plan.json"]["sha256"] == _const("EXPECTED_PLAN_JSON_SHA256") == receipt["plan_json_sha256"]
    assert _const("EXPECTED_PLAN_JSON_SHA256") == hashlib.sha256((RUN / "plan.json").read_bytes()).hexdigest()
    plan = json.loads((RUN / "plan.json").read_text())
    assert plan["plan_md_sha256"] == hashlib.sha256((RUN / "PLAN.md").read_bytes()).hexdigest()
    assert plan["reproduction_gate"]["matched_environment"]["lgbm_regressor"]["lightgbm"] == _const("LGBM_PIN")


def test_the_freshly_built_zip_is_the_one_the_notebook_pins(built_zip):
    """If code/, plan.json or PLAN.md changed after the zip and the notebook were generated, this fails: rebuild the zip, then regenerate the notebook."""
    with zipfile.ZipFile(built_zip) as z:
        assert hashlib.sha256(z.read("receipt.json")).hexdigest() == _const("EXPECTED_RECEIPT_SHA256")
        assert hashlib.sha256(z.read("plan.json")).hexdigest() == _const("EXPECTED_PLAN_JSON_SHA256")
    assert EXPECTED_ZIP.read_bytes() == built_zip.read_bytes()


def test_the_shipped_notebook_is_what_make_notebook_generates_from_the_shipped_zip():
    sys.path.insert(0, str(RUN / "tools"))
    try:
        import make_notebook
        import nbformat
        fresh = make_notebook.build_notebook(EXPECTED_ZIP, NB_PATH.name)
    finally:
        sys.path.remove(str(RUN / "tools"))
    assert NB_PATH.read_text() == nbformat.writes(fresh) + "\n"


def test_the_notebook_purges_and_asserts_before_using_the_code():
    s = "\n".join(code_cells())
    purge = s.index('del sys.modules[_name]')
    assert s.index('n.startswith(("abl_", "tfc_"))') < purge < s.index("import abl_pipeline_mc as P")
    assert '"maruccia_model_frozen", "_abl_frozen_model"' in s
    assert s.index("import abl_pipeline_mc as P") < s.index("is_relative_to(CODE_DIR)") < s.index("P.assert_code_from(CODE_DIR)") < s.index("P.load_inputs(INPUT_DIR)")
    assert s.count("P.assert_code_from(CODE_DIR)") == 2                 # again after the first fit imported the frozen model
    assert "pinned hashes differ after extraction" in s
    assert s.index("LGBM_RECORD = ") < s.index("import abl_pipeline_mc as P")        # the pin is decided before anything imports LightGBM


def test_lightgbm_version_handling_is_recorded_and_restart_is_requested():
    s = "\n".join(code_cells())
    for needle in ("pip install failed", "RESTART THE RUNTIME", "LGBM_RECORD", '"lightgbm": {**LGBM_RECORD', "imported_before_install"):
        assert needle in s, needle


def test_no_mention_of_a_dropped_analysis_or_a_foreign_model_anywhere():
    banned = re.compile(r"spatial[\s_-]*(cv|cross|fold)|out[\s-]of[\s-]fold|longitude[\s-]contiguous|fold assignment|train-only spatial|\bridge\b|linear_l2|logloss_optimal", re.I)
    texts = {"notebook": json.dumps(NB), "PLAN.md": (RUN / "PLAN.md").read_text(), "plan.json": (RUN / "plan.json").read_text(), "README.md": (RUN / "README.md").read_text()}
    for name, t in texts.items():
        m = banned.search(t)
        if m and name in ("PLAN.md", "README.md"):                       # the docs may say "no ridge / no linear model" when stating the scope
            ctx = t[max(0, m.start() - 80): m.end() + 80].lower()
            assert re.search(r"\bno\b|not|never|without|sibling", ctx), f"{name}: {ctx!r}"
        elif m:
            raise AssertionError(f"{name} mentions {m.group(0)!r}")


# ---------------------------------------------------------------------------------------------------------------------------------
# running the verification cells on the real zip (no fit: --max-cell stops before the first fitting cell) and the guards of the local runner
# ---------------------------------------------------------------------------------------------------------------------------------
def first_fit_cell():
    for i, c in enumerate(CELLS):
        if c["cell_type"] == "code" and "P.compat_smoke(" in src(c):
            return i
    raise AssertionError("no fitting cell")


def _run(zip_path, work, args, extra_env=None, script=None):
    env = {**os.environ, "ABL_INPUT_ZIP": str(zip_path), "ABL_WORKDIR": str(work), "PYTHONDONTWRITEBYTECODE": "1", **(extra_env or {})}
    for k in ("ABL_SMOKE", "ABL_ALLOW_NO_LGBM"):
        if k not in (extra_env or {}):
            env.pop(k, None)
    out = work.parent / "executed.ipynb"
    cmd = [sys.executable, "-B", "-c", script] if script else [sys.executable, "-B", str(RUNNER), "--out", str(out), *args]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900, cwd=str(RUN))


def test_the_runner_refuses_to_fit_on_the_real_zip(tmp_path):
    for args in ([], ["--max-cell", str(first_fit_cell())], ["--max-cell", "40"]):
        r = _run(EXPECTED_ZIP, tmp_path / "w", args)
        assert r.returncode == 2 and "REFUSING" in r.stderr, (args, r.stdout[-300:], r.stderr[-300:])
    assert not (tmp_path / "w" / "cache").exists() and not (tmp_path / "w" / "catalogue_mean_class_ablation_outputs").exists()


def test_a_different_zip_is_refused_and_both_hashes_are_printed(built_zip, tmp_path):
    for member, edit in (("plan.json", lambda b: b.replace(b'"n_boot": 2000', b'"n_boot": 1999')), ("receipt.json", lambda b: b.replace(b'"sample": "B"', b'"sample": "C"'))):
        bad = tmp_path / f"bad_{member}.zip"
        with zipfile.ZipFile(built_zip) as zin, zipfile.ZipFile(bad, "w") as zout:
            for n in zin.namelist():
                data = zin.read(n)
                if n == member:
                    assert edit(data) != data
                    data = edit(data)
                zout.writestr(n, data)
        r = _run(bad, tmp_path / f"work_{member}", ["--max-cell", "6"])
        text = r.stdout + r.stderr
        assert r.returncode != 0, text[-600:]
        assert "the input zip is not the one this notebook was generated for" in text
        assert _const("EXPECTED_RECEIPT_SHA256") in text and _const("EXPECTED_PLAN_JSON_SHA256") in text            # expected hashes printed
        with zipfile.ZipFile(bad) as z:                                                                                # and the found ones
            assert hashlib.sha256(z.read(member)).hexdigest() in text


def test_the_matching_zip_passes_layer_1_and_2(built_zip, tmp_path):
    r = _run(built_zip, tmp_path / "work", ["--max-cell", "6"])
    text = r.stdout + r.stderr
    assert r.returncode == 0, text[-1500:]
    assert "pinned hashes match" in text and "layer 1 passed" in text and "layer 2 passed" in text
    assert "validation clumps 436 in 44 0.5-degree sky blocks and 428 components" in text and "train clumps 2199" in text
    assert "mean_class/train" in text and "rows   2199" in text and "partitions present: ['train', 'validation']" in text


def test_stale_modules_are_purged_and_the_code_comes_from_the_extracted_zip(built_zip, tmp_path):
    script = f"""
import sys, types, json
sys.dont_write_bytecode = True
sys.path.insert(0, {str(RUN)!r})
for name in ("abl_models_mc", "abl_pipeline_mc", "abl_boot", "abl_features", "abl_metrics_mc", "tfc_features", "maruccia_model_frozen", "_abl_frozen_model"):
    m = types.ModuleType(name)
    m.__file__ = "/nonexistent/stale/" + name + ".py"
    sys.modules[name] = m
sys.path.insert(0, "/nonexistent/stale")
import run_notebook_local as R
try:
    R.main(["--out", {str(tmp_path / 'executed.ipynb')!r}, "--max-cell", "6"])
except SystemExit as e:
    print("EXIT", e.code)
mods = {{n: getattr(sys.modules[n], "__file__", None) for n in sorted(sys.modules) if n.startswith(("abl_", "tfc_")) or n in ("maruccia_model_frozen", "_abl_frozen_model")}}
print("MODS", json.dumps(mods))
"""
    r = _run(built_zip, tmp_path / "work", [], script=script)
    text = r.stdout + r.stderr
    assert "EXIT 0" in text, text[-1500:]
    mods = json.loads(next(l for l in text.splitlines() if l.startswith("MODS "))[5:])
    code_dir = str((tmp_path / "work" / "inputs" / "code").resolve())
    assert {"abl_models_mc", "abl_pipeline_mc", "abl_boot", "abl_features", "abl_metrics_mc", "tfc_features"} <= set(mods)
    assert all(f is not None and f.startswith(code_dir) for f in mods.values()), mods
    assert "/nonexistent/stale" not in text.split("MODS ")[1]


# ---------------------------------------------------------------------------------------------------------------------------------
# the whole notebook on a SYNTHETIC zip (invented rows; stand-in LightGBM): plumbing only, no number is a result
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_notebook_run(tmp_path_factory, plan_template):
    sys.path.insert(0, str(RUN / "tools"))
    import make_notebook
    import nbformat
    import standin_lightgbm as S
    import synth
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "lightgbm", S.make_module())
    try:
        d = tmp_path_factory.mktemp("synthnb")
        inputs_dir = synth.synthetic_inputs_dir(d / "inputs", plan_template)
        z = synth.zip_dir(inputs_dir, d / "synthetic_inputs.zip")
    finally:
        mp.undo()
        sys.path.remove(str(RUN / "tools"))
    nb = make_notebook.build_notebook(z)
    nbp = d / "nb.ipynb"
    nbp.write_text(nbformat.writes(nb))
    out = {}
    for label, env in (("full", {}), ("smoke", {"ABL_SMOKE": "1"}), ("smoke_stale", {"ABL_SMOKE": "1"})):
        work = d / f"work_{label}"
        if label == "smoke_stale":                                  # a runtime in which an earlier execution (e.g. the other notebook's) left files in the output directory
            stale = work / "catalogue_mean_class_ablation_outputs"
            stale.mkdir(parents=True)
            (stale / "verdict_mean_class.csv").write_text("group,verdict\nG1_sed_bulk,important\n")
            (stale / "reproduction_gate.csv").write_text("stale gate of an earlier execution\n")
            os.utime(stale / "verdict_mean_class.csv", (1.0e9, 1.0e9))
        e = {**os.environ, "ABL_INPUT_ZIP": str(z), "ABL_WORKDIR": str(work), "PYTHONDONTWRITEBYTECODE": "1", **env}
        for k in ("ABL_SMOKE",):
            if k not in env:
                e.pop(k, None)
        r = subprocess.run([sys.executable, "-B", str(RUNNER), "--notebook", str(nbp), "--out", str(d / f"executed_{label}.ipynb"), "--standin-lightgbm"],
                           env=e, capture_output=True, text=True, timeout=1500, cwd=str(RUN))
        out[label] = {"returncode": r.returncode, "text": r.stdout + r.stderr, "work": work, "executed": d / f"executed_{label}.ipynb", "zip": z}
    return out


def test_the_notebook_runs_end_to_end_on_a_synthetic_zip(synthetic_notebook_run):
    r = synthetic_notebook_run["full"]
    assert r["returncode"] == 0, r["text"][-2500:]
    text = r["text"]
    for needle in ("pinned hashes match", "layer 1 passed", "layer 2 passed", "compatibility check passed", "REPRODUCTION GATE PASSED", "25 feature sets", "as pre-registered",
                   "[ablation fits 144/144]", "bootstrap block", "bootstrap component", "permutation lgbm_regressor", "permutation rf_regressor"):
        assert needle in text, needle
    work = r["work"]
    outs = sorted(p.name for p in (work / "catalogue_mean_class_ablation_outputs").iterdir())
    for name in ("results.md", "run_record.json", "plan.json", "receipt.json", "per_seed_metrics.csv", "aggregated_metrics.csv", "paired_differences.csv",
                 "permutation_importance.csv", "reproduction_gate.csv", "verdict_mean_class.csv", "constant_baseline.csv", "fit_metadata.csv", "seed_statistics_check.csv",
                 "validation_predictions.csv", "fig1_leave_one_group_out_mean_class.png", "fig5_rmse_levels_mean_class.png"):
        assert name in outs, name
    with zipfile.ZipFile(work / "catalogue_mean_class_ablation_outputs.zip") as z:
        assert set(z.namelist()) == set(outs)
    rec = json.loads((work / "catalogue_mean_class_ablation_outputs" / "run_record.json").read_text())
    with zipfile.ZipFile(r["zip"]) as z:
        want = hashlib.sha256(z.read("plan.json")).hexdigest()
    assert rec["plan_sha256"] == want and rec["smoke"] is False and rec["models_run"] == ["lgbm_regressor", "rf_regressor"] and rec["lightgbm_missing"] is False
    assert rec["n_boot"] == 2000 and rec["repeats"] == 20 and len(rec["gate"]) == 2 and all(g["passed"] for g in rec["gate"])
    assert rec["determinism"]["repeat_bit_identical"] is True and rec["environment"]["lightgbm_device_type"] == "cpu"
    assert [v["group"] for v in rec["verdict"]] == ["G1_sed_bulk", "G2_luminosity", "G3_70um", "G4_cold_dust"]
    md = (work / "catalogue_mean_class_ablation_outputs" / "results.md").read_text()
    assert "SMOKE RUN" not in md and "INCOMPLETE RUN" not in md and "Pre-registered verdict" in md
    # plan revision 2: the production verdict identifies itself; the Markdown tables are well formed; the run's own directory is recorded
    ver = pd.read_csv(work / "catalogue_mean_class_ablation_outputs" / "verdict_mean_class.csv")
    assert set(ver["run_mode"]) == {"production"} and set(ver["n_boot"]) == {2000} and not (work / "outputs").exists()
    assert rec["output_dir"]["moved_aside_to"] is None and rec["verdict_file"] == "verdict_mean_class.csv"
    assert "|diff|" not in md and "absolute difference" in md and "WARNING: Markdown tables" not in text
    import abl_pipeline_mc
    assert abl_pipeline_mc.md_table_problems(md) == []


def test_the_synthetic_notebook_run_caches_every_fit(synthetic_notebook_run):
    r = synthetic_notebook_run["full"]
    cache = next((r["work"] / "cache").iterdir())
    n = len(list(cache.glob("*.npz")))
    assert n == 25 * 2 * 3 and "144 fits (144 new, 0 from cache)" in r["text"]


def test_the_synthetic_smoke_run_is_flagged_everywhere(synthetic_notebook_run):
    r = synthetic_notebook_run["smoke"]
    assert r["returncode"] == 0, r["text"][-2500:]
    assert "SMOKE RUN" in r["text"]
    md = (r["work"] / "catalogue_mean_class_ablation_outputs" / "results.md").read_text()
    assert "SMOKE RUN" in md
    rec = json.loads((r["work"] / "catalogue_mean_class_ablation_outputs" / "run_record.json").read_text())
    assert rec["smoke"] is True and rec["n_boot"] == 50
    assert "_smoke" in rec["cache_dir"]                                   # a smoke cache never mixes with the real one
    # plan revision 2: a smoke verdict never carries the production name, and says what it is
    outs = sorted(p.name for p in (r["work"] / "catalogue_mean_class_ablation_outputs").iterdir())
    assert "SMOKE_verdict_mean_class.csv" in outs and "verdict_mean_class.csv" not in outs and rec["verdict_file"] == "SMOKE_verdict_mean_class.csv"
    ver = pd.read_csv(r["work"] / "catalogue_mean_class_ablation_outputs" / "SMOKE_verdict_mean_class.csv")
    assert set(ver["run_mode"]) == {"smoke"} and set(ver["n_boot"]) == {50}


def test_a_stale_output_directory_is_moved_aside_and_never_packed(synthetic_notebook_run):
    """Plan revision 2 (audit finding 1): files left in the output directory by an earlier execution in the same runtime are not in this run's archive."""
    r = synthetic_notebook_run["smoke_stale"]
    assert r["returncode"] == 0, r["text"][-2500:]
    work = r["work"]
    assert "was not empty" in r["text"] and "NOT part of this run's archive" in r["text"]
    aside = sorted(p for p in work.iterdir() if p.name.startswith("catalogue_mean_class_ablation_outputs.previous_"))
    assert len(aside) == 1 and (aside[0] / "reproduction_gate.csv").read_text().startswith("stale gate")      # kept, not deleted
    outs = sorted(p.name for p in (work / "catalogue_mean_class_ablation_outputs").iterdir())
    assert "SMOKE_verdict_mean_class.csv" in outs and "verdict_mean_class.csv" not in outs
    with zipfile.ZipFile(work / "catalogue_mean_class_ablation_outputs.zip") as z:
        assert set(z.namelist()) == set(outs)
        assert b"stale gate" not in z.read("reproduction_gate.csv")
    rec = json.loads((work / "catalogue_mean_class_ablation_outputs" / "run_record.json").read_text())
    assert rec["output_dir"]["moved_aside_to"] == str(aside[0])


def test_the_synthetic_run_never_touched_the_real_inputs(synthetic_notebook_run):
    """The synthetic notebook run reads its own invented zip only: none of its clump ids is a real one."""
    import pandas as pd
    import conftest
    if not conftest.REAL_IDS:
        pytest.skip("real ids not available")
    r = synthetic_notebook_run["full"]
    pf = pd.read_csv(r["work"] / "catalogue_mean_class_ablation_outputs" / "validation_predictions.csv", usecols=["clump_id"], dtype=str)
    assert not (set(pf.clump_id) & conftest.REAL_IDS)


def test_the_hashes_quoted_in_the_readme_are_those_of_the_files():
    readme = (RUN / "README.md").read_text()
    with zipfile.ZipFile(EXPECTED_ZIP) as z:
        quoted = {"zip": hashlib.sha256(EXPECTED_ZIP.read_bytes()).hexdigest(), "receipt": hashlib.sha256(z.read("receipt.json")).hexdigest(),
                  "plan.json": hashlib.sha256((RUN / "plan.json").read_bytes()).hexdigest(), "PLAN.md": hashlib.sha256((RUN / "PLAN.md").read_bytes()).hexdigest(),
                  "notebook": hashlib.sha256(NB_PATH.read_bytes()).hexdigest()}
    for what, h in quoted.items():
        assert f"`{h}`" in readme, f"README does not quote the current SHA-256 of the {what}"


def test_readme_states_the_status_of_the_evidence_and_the_limits():
    t = (RUN / "README.md").read_text()
    for needle in ("## Status of the evidence", "1 December 2026", "post-test", "No ablation result has been computed before the Colab run", "CUDA",
                   "No LightGBM fit of any kind on real data", "3e-3", "extrapolation", "outputs/tests.log", "0.42089696598713516"):
        assert needle in t, needle
