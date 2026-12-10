#!/usr/bin/env python3
"""Generate `Catalogue_MeanClass_Ablation.ipynb` (the Colab notebook), pinned to the SHA-256 of `receipt.json` and `plan.json` of one input zip.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.

Usage:  python3 tools/make_notebook.py [--zip catalogue_mean_class_ablation_inputs.zip] [--out Catalogue_MeanClass_Ablation.ipynb]
The tests call `build_notebook(zip_path)` with a SYNTHETIC zip to run the notebook top to bottom on invented rows (never on the real zip).
Regenerate the notebook whenever the zip is rebuilt: the pins change with every change of code/, plan.json or PLAN.md.
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import nbformat as nbf

RUN = Path(__file__).resolve().parent.parent
NB_NAME = "Catalogue_MeanClass_Ablation.ipynb"

AUTHORSHIP = """\
# Catalogue feature ablation, round-2 mean-class models (sample B): Colab notebook

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-12-09.
Source chat/session: unknown (the parent session identifier was not given to the subagent).
Contributors and roles: Claude Sonnet subagent wrote this notebook, the code it runs, the tests, `PLAN.md`, `plan.json` and `README.md`. Supervisor: Claude Code primary assistant (claude-opus-5-5), who wrote the task brief (scope, models, feature sets, decision rule, CPU-only rule). The design and most modules are reused from the finished sibling run `Runs/2026-12-09_catalogue_ablation_colab/` (same author line; copied, not edited).
Independence: NOT independent. Plan, code, tests and notebook come from one agent; the supervisor has not yet reviewed them.
Attribution evidence: current session and spawn brief; write records of this session.
Revision history: (1) 2026-12-09, Claude Sonnet subagent, first version; written before any ablation fit was run (see `PLAN.md`, section 12). (2) 2026-12-10, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), revision made after both Colab runs of 2026-12-09 had completed, in response to the independent Codex audit of 2026-12-10 (`Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md`), matching plan revision 2 in `PLAN.md` section 13: own output directory with only this run's files packed, smoke verdicts under another name with `run_mode` and `n_boot` columns, undefined intervals give `not_evaluated`, fixed permutation model index, escaped Markdown tables. No scientific setting changed (both models are tree ensembles: this run has no linear model); the saved Colab results are not re-run and remain valid.

Validation-only ablation of the 14 catalogue features at the FROZEN round-2 hyper-parameters, for the two round-2 catalogue mean-class models (`lgbm_regressor`, `rf_regressor`; sample B, cell D, buffer 0): 25 feature sets, target = mean YSO class in [1, 2], metric = RMSE of the clipped predictions. Fit on the frozen train rows (2,199), score the frozen validation rows (436). The decision rule was pre-registered in `PLAN.md` / `plan.json` before any fit; this notebook verifies `plan.json` against the input receipt and records its SHA-256 in the outputs.

**Status of the evidence.** The round-2 and round-3 test partitions were scored on 1 December 2026 (the round-2 mean-class test RMSE is already known), so this is post-test, validation-only explanatory work on the round-2 models. No ablation result existed before this notebook runs on Colab.

**How to run.** Upload `catalogue_mean_class_ablation_inputs.zip` (built by `build_inputs.py`) when asked, or put it on Google Drive and set `ZIP_SOURCE = "drive"` in the first code cell. Then *Runtime > Run all*. A CPU runtime is enough. Fits are cached one by one (`work/cache`), so a stopped run resumes where it stopped (set `KEEP_CACHE_ON_DRIVE = True` to keep the cache across sessions). Outputs are written to their own directory `work/catalogue_mean_class_ablation_outputs`, created empty for every execution (a non-empty one from an earlier execution is moved aside, never packed). The only install is `lightgbm==4.6.0` (the round-2 version) on Colab when another version is present; the notebook pins the SHA-256 of the input zip's `receipt.json` and `plan.json` and refuses a different zip.
"""

CPU_ONLY = """\
## CPU only: the GPU is not used

If you select a GPU runtime (L4, A100, ...) it is ignored. LightGBM is fitted with deterministic CPU parameters (`device_type='cpu'`, `deterministic=True`, `force_col_wise=True`, a fixed `n_jobs`), never with CUDA / GPU, because round 3 found the CUDA build of LightGBM not bit-reproducible (up to 0.124 in a probability across identical seed-42 fits). **The round-2 LightGBM mean-class model itself was fitted on CUDA**, so its CPU refit here reproduces round 2 only approximately; the reproduction gate uses the evidence-based tolerance of `PLAN.md` section 6 (3e-3 in validation RMSE). The data are small (2,199 x 14), so a GPU would not help either. `n_jobs` is set from the CPU count of the runtime and recorded; with `deterministic=True` the thread count does not change the LightGBM result (the notebook checks this for the full set). The random forest uses the same `n_jobs`.
"""

SETUP = '''
import os, sys, platform, json, time, re, zipfile, hashlib, shutil, warnings, importlib
from pathlib import Path
from importlib.metadata import version as _v, PackageNotFoundError

# ----------------------- pinned inputs: this notebook runs only on the zip it was generated for -----------------------
EXPECTED_RECEIPT_SHA256 = "@@EXP_RECEIPT@@"      # sha256 of receipt.json inside catalogue_mean_class_ablation_inputs.zip
EXPECTED_PLAN_JSON_SHA256 = "@@EXP_PLAN@@"      # sha256 of plan.json inside the zip (the pre-registered plan)
LGBM_PIN = "4.6.0"                            # the round-2 LightGBM version (PLAN.md, section 10)

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=FutureWarning)           # scikit-learn deprecation notices
IN_COLAB = "google.colab" in sys.modules

# ----------------------------- options (edit here) -----------------------------
ZIP_SOURCE = "upload"          # "upload": browser file picker | "drive": mount Google Drive and read DRIVE_ZIP_PATH | "path": INPUT_ZIP_PATH on disk
DRIVE_ZIP_PATH = "/content/drive/MyDrive/catalogue_mean_class_ablation_inputs.zip"
INPUT_ZIP_PATH = "catalogue_mean_class_ablation_inputs.zip"
WORK_DIR = Path("/content/work") if IN_COLAB else Path("work")
KEEP_CACHE_ON_DRIVE = False    # True: keep the per-fit cache in Google Drive so that a new session can resume
DRIVE_WORK_DIR = Path("/content/drive/MyDrive/catalogue_mean_class_ablation_work")
# environment overrides (used for local checks and tests; not needed on Colab)
if os.environ.get("ABL_INPUT_ZIP"):
    ZIP_SOURCE, INPUT_ZIP_PATH = "path", os.environ["ABL_INPUT_ZIP"]
if os.environ.get("ABL_WORKDIR"):
    WORK_DIR = Path(os.environ["ABL_WORKDIR"])
SMOKE = os.environ.get("ABL_SMOKE") == "1"                           # plumbing test only: a much smaller run, flagged in every output
ALLOW_NO_LGBM = os.environ.get("ABL_ALLOW_NO_LGBM") == "1"           # local check without LightGBM: the verdict becomes not_evaluated
# --------------------------------------------------------------------------------
WORK_DIR = WORK_DIR.resolve()
WORK_DIR.mkdir(parents=True, exist_ok=True)

def _ver(p):
    try:
        return _v(p)
    except PackageNotFoundError:
        return None

# LightGBM: the round-2 version, installed before LightGBM is first imported in this session (the version record then matches round 2).
LGBM_RECORD = {"round2": "4.6.0 (CUDA build; this run is CPU only)", "pin": LGBM_PIN, "installed_before": _ver("lightgbm"), "action": "none"}
if IN_COLAB and _ver("lightgbm") != LGBM_PIN:
    import subprocess
    LGBM_RECORD["imported_before_install"] = "lightgbm" in sys.modules
    print(f"LightGBM {_ver('lightgbm') or 'not installed'}; installing lightgbm=={LGBM_PIN} (the round-2 version; the only pip install of this notebook).")
    _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"lightgbm=={LGBM_PIN}"], capture_output=True, text=True)
    importlib.invalidate_caches()
    if _r.returncode != 0:
        LGBM_RECORD["action"] = "pip install failed; continuing with the installed version (the LightGBM gate tolerance does not depend on the version)"
        print("pip install failed:", (_r.stderr or _r.stdout)[-600:])
        print(f"CONTINUING with LightGBM {_ver('lightgbm') or 'MISSING'}; the verdict is not_evaluated if LightGBM is missing.")
    else:
        LGBM_RECORD["action"] = f"installed lightgbm=={LGBM_PIN}"
        if LGBM_RECORD["imported_before_install"]:
            LGBM_RECORD["action"] += "; LightGBM was already imported in this session"
            print("!" * 100)
            print("LightGBM was already imported in this session, so the previous version stays in memory.")
            print("RESTART THE RUNTIME (Runtime > Restart session) and run all again so that lightgbm==" + LGBM_PIN + " is the version used.")
            print("!" * 100)
LGBM_RECORD["installed_after"] = _ver("lightgbm")

print("python", platform.python_version(), "|", platform.platform())
print("CPU count (usable):", len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
for p in ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "matplotlib", "joblib", "threadpoolctl"):
    print(f"  {p:14s} {_ver(p)}")
print("round-2 versions: scikit-learn 1.3.0, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, LightGBM 4.6.0 (CUDA build) (different versions are expected on Colab; the reproduction gate below decides)")
print("work directory:", WORK_DIR)
'''

GET_ZIP = '''
if ZIP_SOURCE == "upload":
    if not IN_COLAB:
        raise RuntimeError('ZIP_SOURCE = "upload" needs Colab; set ZIP_SOURCE = "path" and INPUT_ZIP_PATH, or "drive".')
    from google.colab import files
    uploaded = files.upload()                                        # choose catalogue_mean_class_ablation_inputs.zip
    zips = [n for n in uploaded if n.lower().endswith(".zip")]
    if len(zips) != 1:
        raise RuntimeError(f"upload exactly one .zip file (got {list(uploaded)})")
    ZIP_PATH = Path(zips[0]).resolve()
elif ZIP_SOURCE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    ZIP_PATH = Path(DRIVE_ZIP_PATH)
elif ZIP_SOURCE == "path":
    ZIP_PATH = Path(INPUT_ZIP_PATH).resolve()
else:
    raise ValueError(ZIP_SOURCE)
if not ZIP_PATH.exists():
    raise FileNotFoundError(f"input zip not found: {ZIP_PATH}")
h = hashlib.sha256()
with open(ZIP_PATH, "rb") as f:
    for block in iter(lambda: f.read(1 << 22), b""):
        h.update(block)
ZIP_SHA256 = h.hexdigest()
print("input zip:", ZIP_PATH, ZIP_PATH.stat().st_size, "bytes, sha256", ZIP_SHA256)
'''

VERIFY = '''
# Layer 1, before anything is extracted or imported: only the allowed member names (train / validation data, plan, reference, code),
# and every member must match receipt.json.
ALLOWED = re.compile(r"^(receipt\\.json|plan\\.json|data/mean_class_(train|validation)\\.csv|"
                     r"reference/round2_reference\\.json|reference/round2_full_validation_predictions\\.csv|code/[A-Za-z0-9_]+\\.py)$")
INPUT_DIR = WORK_DIR / "inputs"
with zipfile.ZipFile(ZIP_PATH) as z:
    names = z.namelist()
    bad = [n for n in names if not ALLOWED.match(n)]
    if bad:
        raise RuntimeError(f"the zip holds members that are not allowed inputs: {bad}")
    if "receipt.json" not in names or "plan.json" not in names:
        raise RuntimeError("the zip lacks receipt.json or plan.json")
    got_receipt, got_plan = hashlib.sha256(z.read("receipt.json")).hexdigest(), hashlib.sha256(z.read("plan.json")).hexdigest()
    if got_receipt != EXPECTED_RECEIPT_SHA256 or got_plan != EXPECTED_PLAN_JSON_SHA256:
        raise RuntimeError("the input zip is not the one this notebook was generated for.\\n"
                           f"  receipt.json sha256  expected {EXPECTED_RECEIPT_SHA256}\\n                       found    {got_receipt}\\n"
                           f"  plan.json sha256     expected {EXPECTED_PLAN_JSON_SHA256}\\n                       found    {got_plan}\\n"
                           "Use the catalogue_mean_class_ablation_inputs.zip that belongs to this notebook (or regenerate the notebook for the new zip).")
    print("pinned hashes match: receipt.json", got_receipt[:16], "| plan.json", got_plan[:16])
    receipt0 = json.loads(z.read("receipt.json"))
    listed, have = set(receipt0["files"]), set(names) - {"receipt.json"}
    if listed != have:
        raise RuntimeError(f"zip members differ from receipt.json: missing {sorted(listed - have)}, extra {sorted(have - listed)}")
    for n in sorted(have):
        b = z.read(n)
        if hashlib.sha256(b).hexdigest() != receipt0["files"][n]["sha256"] or len(b) != receipt0["files"][n]["bytes"]:
            raise RuntimeError(f"{n}: SHA-256 / size differs from receipt.json")
    if INPUT_DIR.exists():
        shutil.rmtree(INPUT_DIR)
    z.extractall(INPUT_DIR)
print("layer 1 passed:", len(have), "members match receipt.json")

# Layer 2: import the (now hash-verified) code and check the content: partitions, counts, columns, positions, plan hash.
CODE_DIR = (INPUT_DIR / "code").resolve()
for _name in [n for n in list(sys.modules) if n.startswith(("abl_", "tfc_")) or n in ("maruccia_model_frozen", "_abl_frozen_model")]:
    del sys.modules[_name]                                           # stale copies from an earlier session must not be reused
sys.path[:] = [x for x in sys.path if x != str(CODE_DIR)]
sys.path.insert(0, str(CODE_DIR))
importlib.invalidate_caches()
import numpy as np, pandas as pd
import abl_pipeline_mc as P, abl_models_mc as M, abl_features as F, abl_boot as B, abl_metrics_mc as R
for _m in (P, M, F, B, R):
    assert Path(_m.__file__).resolve().is_relative_to(CODE_DIR), f"{_m.__name__} was imported from {_m.__file__}, not from {CODE_DIR}"
CODE_MODULES = P.assert_code_from(CODE_DIR)                          # every abl_* / tfc_* / maruccia module imported so far is from CODE_DIR
P.verify_zip_members(ZIP_PATH)
inputs = P.load_inputs(INPUT_DIR)
assert inputs.receipt_sha256 == EXPECTED_RECEIPT_SHA256 and inputs.plan_sha256 == EXPECTED_PLAN_JSON_SHA256, "pinned hashes differ after extraction"
print("layer 2 passed. plan.json sha256", inputs.plan_sha256)
print("receipt.json sha256", inputs.receipt_sha256, "| partitions present:", inputs.receipt["partitions_present"], "(train and validation rows only)")
for k, v in inputs.receipt["cohort"].items():
    print(f"  {k:26s} rows {v['rows']:6d}  components {v['components']:5d}  positions found {v['positions_found']}/{v['rows']}")
GROUPS_RECORD = P.group_record(inputs)
print("validation clumps", GROUPS_RECORD["n_validation"], "in", GROUPS_RECORD["n_blocks"], "0.5-degree sky blocks and", GROUPS_RECORD["n_components"], "components; train clumps", GROUPS_RECORD["n_train"],
      "(few resampling units: wide bootstrap intervals are expected)")
assert F.N_FEATURE_SETS == len(inputs.plan["feature_sets"]) == 25
'''

CONFIG = '''
N_JOBS = M.cpu_count()
LGBM_OK = P.lightgbm_available()
if not LGBM_OK and not ALLOW_NO_LGBM:
    raise RuntimeError("LightGBM is not importable in this runtime. Install it (pip install lightgbm) and restart; the pre-registered verdict needs it.")
models = tuple(m for m in M.MODEL_NAMES if LGBM_OK or M.MODELS[m]["family"] != "lightgbm")
cfg = P.config_from_plan(inputs.plan, N_JOBS, models)
if SMOKE:
    cfg = P.smoke_config(cfg)
IS_SMOKE = cfg.is_smoke(inputs.plan)
print(f"n_jobs = {N_JOBS} (usable CPUs); LightGBM {'available' if LGBM_OK else 'MISSING: verdict will be not_evaluated'}; models {cfg.models}")
print(f"{len(cfg.feature_sets)} feature sets, seeds {cfg.seeds}, {cfg.n_boot} bootstrap replicates, {cfg.repeats} permutation repeats", "| SMOKE RUN" if IS_SMOKE else "| as pre-registered")
print("LightGBM parameters (CPU only):", M.lightgbm_params(M.MAIN_SEED, N_JOBS))
P.compat_smoke(inputs, cfg)

CACHE_ROOT = (DRIVE_WORK_DIR if KEEP_CACHE_ON_DRIVE else WORK_DIR) / "cache"
if KEEP_CACHE_ON_DRIVE and not Path("/content/drive").exists():
    from google.colab import drive
    drive.mount("/content/drive")
cache_dir = CACHE_ROOT / f"{inputs.plan_sha256[:12]}_{inputs.receipt_sha256[:12]}{'_smoke' if IS_SMOKE else ''}"
cache = P.FitCache(cache_dir, {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()})
OUT = WORK_DIR / "catalogue_mean_class_ablation_outputs"            # this notebook's own output directory (the presence notebook has another)
OUT_RECORD = P.prepare_output_dir(OUT)                               # created empty for this execution; a non-empty one from an earlier execution is moved aside, never packed
RUN = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "environment": P.environment_record(N_JOBS), "input_zip_sha256": ZIP_SHA256,
       "plan_sha256": inputs.plan_sha256, "plan_md_sha256": inputs.receipt["plan_md_sha256"], "receipt_sha256": inputs.receipt_sha256,
       "code_sha256": inputs.code_sha256, "expected_receipt_sha256": EXPECTED_RECEIPT_SHA256, "expected_plan_json_sha256": EXPECTED_PLAN_JSON_SHA256,
       "code_modules": CODE_MODULES, "lightgbm": {**LGBM_RECORD, "in_use": P.versions()["lightgbm"]}, "models_run": list(cfg.models), "lightgbm_missing": not LGBM_OK,
       "smoke": IS_SMOKE, "output_dir": OUT_RECORD, "n_boot": cfg.n_boot, "repeats": cfg.repeats, "groups": GROUPS_RECORD, "cache_dir": str(cache_dir), "timings_s": {}}
T0 = time.time()
print("cache:", cache_dir)
'''

GATE = '''
preds, metas = {}, {}
t = time.time()
P.run_fits(inputs, cfg, cache, P.job_list(cfg, fs_names=("full",)), preds, metas=metas, label="full-set fits")
RUN["code_modules"] = P.assert_code_from(CODE_DIR)                   # again, now that the frozen model module has been imported by the first fit
gate = P.gate_table(inputs, preds, cfg)
RUN["timings_s"]["gate_fits"] = round(time.time() - t, 1)
gate.to_csv(OUT / "reproduction_gate.csv", index=False, float_format="%.10g")
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40)
print(gate[["model", "rmse_seed42", "round2_rmse", "abs_diff", "tolerance", "matched_environment", "rmse_mean3", "max_abs_pred_diff", "pred_correlation", "passed", "status"]].to_string(index=False))
RUN["gate"] = gate.to_dict("records")
if "lgbm_regressor" in cfg.models:
    RUN["determinism"] = P.lightgbm_determinism_check(inputs, cfg)
warn = P.raise_if_gate_failed(gate)                                  # stops the run if either decision model does not reproduce round 2
RUN["gate_warning"] = warn or None
print("\\nREPRODUCTION GATE PASSED for", ", ".join(cfg.models), "(full feature set, seed 42, validation RMSE of the clipped predictions)")
'''

FITS = '''
t = time.time()
P.run_fits(inputs, cfg, cache, P.job_list(cfg), preds, metas=metas, label="ablation fits")
RUN["timings_s"]["fits"] = round(time.time() - t, 1)
RUN["cache_hits"], RUN["cache_misses"] = cache.hits, cache.misses
per, agg = P.point_tables(inputs, preds, cfg)
const = P.constant_baseline(inputs)
seedchk = P.seed_statistics_check(preds, agg, cfg)                   # seed-42 vs 3-seed-mean statistics, all feature sets
RUN["seed_statistic_check"] = seedchk.to_dict("records")
P.write_tables(OUT, {"per_seed_metrics": per, "aggregated_metrics": agg, "constant_baseline": const, "fit_metadata": P.fit_metadata_table(metas),
                     "seed_statistics_check": seedchk, "validation_predictions": P.predictions_frame(inputs, preds)})
print(seedchk.to_string(index=False))
P.assert_seed_statistics(seedchk)                                    # stops the run if the CPU LightGBM is seed-dependent (round 2: it is not)
print(agg[(agg.feature_set == "full") & (agg.aggregation == "mean3")][["model", "n", "rmse", "mae", "r2_vs_constant"]].to_string(index=False))
print(const.to_string(index=False))
'''

BOOT = '''
t = time.time()
deltas = P.run_bootstrap(inputs, preds, cfg, agg)
RUN["timings_s"]["bootstrap"] = round(time.time() - t, 1)
P.write_tables(OUT, {"paired_differences": deltas})
print(len(deltas), "difference rows;", cfg.n_boot, "replicates")
'''

PERM = '''
t = time.time()
perm = P.permutation_importance(inputs, cfg, preds)
RUN["timings_s"]["permutation"] = round(time.time() - t, 1)
P.write_tables(OUT, {"permutation_importance": perm})
'''

VERDICT = '''
verdict = P.decide(deltas, inputs.plan, cfg.models)
VERDICT_FILE = P.write_verdict(OUT, verdict, cfg, inputs.plan)       # SMOKE_verdict_mean_class.csv for a smoke run; run_mode and n_boot columns
RUN["verdict_file"] = VERDICT_FILE
RUN["verdict"] = verdict[["group", "verdict", "reason"]].to_dict("records")
RUN["timings_s"]["total"] = round(time.time() - T0, 1)
RUN["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
md_text = P.build_results_md(inputs, cfg, RUN, per, agg, deltas, perm, verdict, gate, const, metas)
(OUT / "results.md").write_text(md_text)
_bad_tables = P.md_table_problems(md_text)
if _bad_tables:
    print("WARNING: Markdown tables of results.md with unequal cell counts:", _bad_tables)
from IPython.display import Markdown, display, Image
display(Markdown(md_text))
'''

PLOTS = '''
figs = P.make_plots(OUT, cfg, agg, deltas, perm, const)
for f in figs:
    print(f)
    display(Image(filename=str(OUT / f)))
'''

PACK = '''
(OUT / "run_record.json").write_text(json.dumps(RUN, indent=1, default=str) + "\\n")
(OUT / "plan.json").write_text((INPUT_DIR / "plan.json").read_text())
(OUT / "receipt.json").write_text((INPUT_DIR / "receipt.json").read_text())
OUT_ZIP = WORK_DIR / "catalogue_mean_class_ablation_outputs.zip"
if OUT_ZIP.exists():
    OUT_ZIP.unlink()
sha = P.zip_outputs(OUT, OUT_ZIP, not_before=OUT_RECORD["started_epoch"])      # only files this run wrote; a stale file refuses the archive
print("outputs:", sorted(p.name for p in OUT.iterdir()))
print("zip:", OUT_ZIP, OUT_ZIP.stat().st_size, "bytes, sha256", sha)
print("plan.json sha256 recorded in run_record.json:", RUN["plan_sha256"])
if IN_COLAB:
    from google.colab import files
    files.download(str(OUT_ZIP))
'''


def pins(zip_path) -> tuple:
    with zipfile.ZipFile(zip_path) as z:                                   # the notebook is generated for exactly this zip
        return hashlib.sha256(z.read("receipt.json")).hexdigest(), hashlib.sha256(z.read("plan.json")).hexdigest()


def build_notebook(zip_path, name: str = NB_NAME):
    exp_receipt, exp_plan = pins(zip_path)
    nb = nbf.v4.new_notebook()
    cells = []

    def md(t):
        cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))

    def code(t):
        cells.append(nbf.v4.new_code_cell(t.replace("@@EXP_RECEIPT@@", exp_receipt).replace("@@EXP_PLAN@@", exp_plan).strip("\n")))

    md(AUTHORSHIP)
    md(CPU_ONLY)
    md("## 1. Setup and version record")
    code(SETUP)
    md("## 2. Get the input zip and verify it (receipt, plan hash, train / validation rows only)")
    code(GET_ZIP)
    code(VERIFY)
    md("## 3. Configuration, CPU settings, early compatibility check")
    code(CONFIG)
    md("""
## 4. Reproduction gate

The `full` set (seed 42) must reproduce the round-2 validation RMSE of sample B for BOTH models before any ablation number is used (tolerances and their justification: `PLAN.md`, section 6; the round-2 LightGBM was a CUDA fit, so its tolerance is the evidence-based 3e-3). If either model fails, or the CPU determinism check fails, this cell stops the run with a message: nothing below is computed.
""")
    code(GATE)
    md("""
## 5. Ablation fits (25 feature sets x 2 models x 3 seeds)

Hyper-parameters are fixed at the round-2 values; nothing is re-tuned per feature set. Predictions are clipped to [1, 2]. Each fit is cached on disk, so a stopped run resumes here.
""")
    code(FITS)
    md("""
## 6. Paired bootstrap of the differences

Feature set minus `full`, same rows, same model, same resampling weights; 2,000 replicates; 0.5 degree sky blocks (primary) and `component` clusters (secondary); RMSE (primary), MAE and R^2 against the constant; seed-42 and 3-seed-mean statistics.
""")
    code(BOOT)
    md("## 7. Grouped permutation importance (descriptive)")
    code(PERM)
    md("## 8. Pre-registered verdict and results summary")
    code(VERDICT)
    md("## 9. Plots")
    code(PLOTS)
    md("## 10. Run record and download")
    code(PACK)
    for i, c in enumerate(cells):                                          # deterministic cell ids: the notebook is byte-reproducible
        c["id"] = hashlib.sha256(f"{i}:{c['cell_type']}:{c['source']}".encode()).hexdigest()[:8]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                      "colab": {"name": name, "provenance": []}}
    nbf.validate(nb)
    return nb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=RUN / "catalogue_mean_class_ablation_inputs.zip")
    ap.add_argument("--out", type=Path, default=RUN / NB_NAME)
    a = ap.parse_args(argv)
    nb = build_notebook(a.zip, a.out.name)
    a.out.write_text(nbf.writes(nb) + "\n")
    print("wrote", a.out, len(nb["cells"]), "cells; pinned receipt", pins(a.zip)[0][:16], "plan", pins(a.zip)[1][:16])


if __name__ == "__main__":
    main()
