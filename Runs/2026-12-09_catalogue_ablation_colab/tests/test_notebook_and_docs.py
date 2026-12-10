"""The notebook's structure, CPU-only statement and cell order; authorship blocks; no mention of a dropped analysis."""
import ast
import json
import re

import pytest

from conftest import RUN

NB = json.loads((RUN / "Catalogue_Ablation.ipynb").read_text())
CELLS = NB["cells"]
FIELDS = ["Authoring agent/tool:", "Model / reasoning effort:", "Date:", "Source chat/session:", "Contributors and roles:", "Independence:",
          "Attribution evidence:", "Revision history:"]


def src(c):
    return "".join(c["source"])


def code_cells():
    return [src(c) for c in CELLS if c["cell_type"] == "code"]


def test_notebook_is_valid_nbformat_and_all_code_cells_parse():
    import nbformat
    nb = nbformat.read(RUN / "Catalogue_Ablation.ipynb", as_version=4)
    nbformat.validate(nb)
    for i, s in enumerate(code_cells()):
        ast.parse(s)                                                     # plain Python: no magics, no shell escapes
        assert not re.search(r"^\s*[!%]", s, re.M), f"cell {i} uses a magic or shell escape"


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


def test_cpu_only_statement_cpu_count_and_n_jobs():
    md = "\n".join(src(c) for c in CELLS if c["cell_type"] == "markdown")
    assert "CPU only: the GPU is not used" in md and "not bit-reproducible" in md and "GPU runtime" in md
    s = "\n".join(code_cells())
    assert "N_JOBS = M.cpu_count()" in s and 'print("CPU count (usable):"' in s and "cfg = P.config_from_plan(inputs.plan, N_JOBS, models)" in s
    assert not re.search(r"device\s*=\s*['\"](cuda|gpu)", s, re.I) and not re.search(r"device_type\s*=\s*['\"](cuda|gpu)", s, re.I)
    assert "torch" not in s and "tensorflow" not in s
    assert 'n_jobs": int(n_jobs)' in (RUN / "code" / "abl_pipeline.py").read_text() or "n_jobs" in (RUN / "code" / "abl_pipeline.py").read_text()


def test_gate_runs_before_any_ablation_fit_and_stops_the_run():
    s = "\n".join(code_cells())
    assert s.index("P.raise_if_gate_failed(gate)") < s.index("P.job_list(cfg), preds")
    assert "lightgbm_determinism_check" in s and "REPRODUCTION GATE PASSED" in s


def test_no_mention_of_a_dropped_analysis_anywhere():
    banned = re.compile(r"spatial[\s_-]*(cv|cross|fold)|out[\s-]of[\s-]fold|longitude[\s-]contiguous|fold assignment|regime|train-only spatial", re.I)
    texts = {"notebook": json.dumps(NB), "PLAN.md": (RUN / "PLAN.md").read_text(), "plan.json": (RUN / "plan.json").read_text(),
             "README.md": (RUN / "README.md").read_text()}
    for name, t in texts.items():
        assert not banned.search(t), f"{name} mentions a dropped analysis: {banned.search(t).group(0)!r}"


def test_the_scope_is_stated_consistently():
    for name in ("PLAN.md", "README.md"):
        t = (RUN / name).read_text()
        assert "sample B" in t and "v3.2" in t and "25" in t
    assert "26" in (RUN / "README.md").read_text()                      # the brief's miscount is flagged


# ---------------------------------------------------------------------------------------------------------------------------------
# plan revision 3: pinned hashes, stale-module purge, LightGBM pin, gate scope, seed-statistics assertion
# ---------------------------------------------------------------------------------------------------------------------------------
import hashlib
import os
import subprocess
import sys
import zipfile

SETUP = src(CELLS[3])
RUNNER = RUN / "run_notebook_local.py"
EXPECTED_ZIP = RUN / "catalogue_ablation_inputs.zip"


def _const(name):
    m = re.search(rf'^{name} = "([0-9a-f]{{64}}|[0-9.]+)"', SETUP, re.M)
    assert m, name
    return m.group(1)


def test_pinned_hashes_are_constants_of_the_first_code_cell_and_match_the_zip_in_this_directory():
    first_code = next(src(c) for c in CELLS if c["cell_type"] == "code")
    assert first_code == SETUP and "EXPECTED_RECEIPT_SHA256" in first_code and "EXPECTED_PLAN_JSON_SHA256" in first_code
    with zipfile.ZipFile(EXPECTED_ZIP) as z:
        assert _const("EXPECTED_RECEIPT_SHA256") == hashlib.sha256(z.read("receipt.json")).hexdigest()
        assert _const("EXPECTED_PLAN_JSON_SHA256") == hashlib.sha256(z.read("plan.json")).hexdigest()
    assert _const("EXPECTED_PLAN_JSON_SHA256") == hashlib.sha256((RUN / "plan.json").read_bytes()).hexdigest()


def test_the_freshly_built_zip_is_the_one_the_notebook_pins(built_zip):
    """If code/, plan.json or PLAN.md changed after the zip and the notebook were generated, this fails: rebuild the zip, then regenerate the notebook."""
    with zipfile.ZipFile(built_zip) as z:
        assert hashlib.sha256(z.read("receipt.json")).hexdigest() == _const("EXPECTED_RECEIPT_SHA256")
        assert hashlib.sha256(z.read("plan.json")).hexdigest() == _const("EXPECTED_PLAN_JSON_SHA256")
    assert EXPECTED_ZIP.read_bytes() == built_zip.read_bytes()


def test_lightgbm_pin_equals_the_plans_round3_version():
    import json as _json
    plan = _json.loads((RUN / "plan.json").read_text())
    assert _const("LGBM_PIN") == plan["reproduction_gate"]["matched_environment"]["lgbm_logloss_optimal"]["lightgbm"] == "4.6.0"
    s = "\n".join(code_cells())
    assert "pip install failed" in s and "UNMATCHED" in s and "RESTART THE RUNTIME" in s and "LGBM_RECORD" in s
    assert 'RUN["lightgbm"]' in s or '"lightgbm": {**LGBM_RECORD' in s
    # the install is decided before anything imports LightGBM (the pipeline imports it lazily, at the first LightGBM fit)
    assert s.index("LGBM_RECORD = ") < s.index("import abl_pipeline as P")


def _run_notebook(zip_path, work, max_cell, extra_env=None, script=None):
    env = {**os.environ, "ABL_INPUT_ZIP": str(zip_path), "ABL_WORKDIR": str(work), "ABL_ALLOW_NO_LGBM": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("ABL_SMOKE", None)
    out = work.parent / "executed.ipynb"
    cmd = [sys.executable, "-B", "-c", script] if script else [sys.executable, "-B", str(RUNNER), "--out", str(out), "--max-cell", str(max_cell)]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300, cwd=str(RUN))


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
        r = _run_notebook(bad, tmp_path / f"work_{member}", 6)
        text = r.stdout + r.stderr
        assert r.returncode != 0, text[-600:]
        assert "the input zip is not the one this notebook was generated for" in text
        assert _const("EXPECTED_RECEIPT_SHA256") in text and _const("EXPECTED_PLAN_JSON_SHA256") in text            # expected hashes printed
        with zipfile.ZipFile(bad) as z:                                                                                # and the found ones
            assert hashlib.sha256(z.read(member)).hexdigest() in text


def test_the_matching_zip_passes_layer_1_and_2(built_zip, tmp_path):
    r = _run_notebook(built_zip, tmp_path / "work", 6)
    text = r.stdout + r.stderr
    assert r.returncode == 0, text[-1500:]
    assert "pinned hashes match" in text and "layer 1 passed" in text and "layer 2 passed" in text


def test_stale_modules_are_purged_and_the_code_comes_from_the_extracted_zip(built_zip, tmp_path):
    script = f"""
import sys, types, json
sys.dont_write_bytecode = True
sys.path.insert(0, {str(RUN)!r})
for name in ("abl_models", "abl_pipeline", "abl_boot", "tfc_features", "tfc_metrics", "maruccia_model_frozen", "_abl_frozen_model"):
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
    r = _run_notebook(built_zip, tmp_path / "work", None, script=script)
    text = r.stdout + r.stderr
    assert "EXIT 0" in text, text[-1500:]
    import json as _json
    mods = _json.loads(next(l for l in text.splitlines() if l.startswith("MODS "))[5:])
    code_dir = str((tmp_path / "work" / "inputs" / "code").resolve())
    assert {"abl_models", "abl_pipeline", "abl_boot", "tfc_features", "tfc_metrics"} <= set(mods)
    assert all(f is not None and f.startswith(code_dir) for f in mods.values()), mods
    assert "/nonexistent/stale" not in text.split("MODS ")[1]


def test_the_notebook_purges_and_asserts_before_using_the_code():
    s = "\n".join(code_cells())
    purge = s.index('del sys.modules[_name]')
    assert s.index('n.startswith(("abl_", "tfc_"))') < purge < s.index("import abl_pipeline as P")
    assert '"maruccia_model_frozen", "_abl_frozen_model"' in s
    assert s.index("import abl_pipeline as P") < s.index("is_relative_to(CODE_DIR)") < s.index("P.assert_code_from(CODE_DIR)") < s.index("P.load_inputs(INPUT_DIR)")
    assert s.count("P.assert_code_from(CODE_DIR)") == 2                 # again after the first fit imported the frozen model
    assert "pinned hashes differ after extraction" in s


def test_gate_scope_and_flags_in_the_notebook():
    s = "\n".join(code_cells())
    assert s.index("P.set_gate_status(cfg, gate)") < s.index("P.raise_if_gate_failed(gate)") < s.index("P.job_list(cfg), preds")
    assert "warn = P.raise_if_gate_failed(gate)" in s and 'RUN["gate_warning"]' in s
    calls = re.findall(r"P\.write_tables\(OUT, (?:\{.*?\}), cfg\)", s, re.S)
    assert s.count("P.write_tables(") == 4 and len(calls) == 3, (len(calls), s.count("P.write_tables("))       # every table is written with the gate status ... (the verdict via write_verdict, revision 5)
    assert "P.predictions_frame(inputs, preds, task, cfg)" in s                                                # ... the wide prediction tables through their column names
    md = "\n".join(src(c) for c in CELLS if c["cell_type"] == "markdown")
    assert "A random-forest failure is a loud warning" in md and "not reproduced in this environment" in md


def test_seed_statistics_assertion_runs_before_the_bootstrap_and_feeds_results_md():
    s = "\n".join(code_cells())
    assert s.index("P.seed_statistics_check(preds, agg, cfg)") < s.index("P.assert_seed_statistics(seedchk)") < s.index("P.run_bootstrap")
    assert 'RUN["seed_statistic_check"]' in s and "P.build_results_md(inputs, cfg, RUN, per, agg, deltas, perm, verdict, gate, const, metas)" in s
    assert "seed_statistics_check" in s and "linear_selected_C" in s


def test_notebook_revision_history_declares_the_second_revision():
    first = src(CELLS[0])
    assert "(2) 2026-12-09" in first and "plan revision 3" in first and first.split("\n")[9].startswith("Revision history: (1) 2026-12-09")
