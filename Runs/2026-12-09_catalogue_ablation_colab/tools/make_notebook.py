import json, sys, hashlib, zipfile
from pathlib import Path
import nbformat as nbf

RUN = Path("/Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Runs/2026-12-09_catalogue_ablation_colab")
ZIP = RUN / "catalogue_ablation_inputs.zip"
with zipfile.ZipFile(ZIP) as _z:                                   # the notebook is generated for exactly this zip
    EXP_RECEIPT = hashlib.sha256(_z.read("receipt.json")).hexdigest()
    EXP_PLAN = hashlib.sha256(_z.read("plan.json")).hexdigest()
nb = nbf.v4.new_notebook()
C = []
def md(t): C.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def code(t): C.append(nbf.v4.new_code_cell(t.replace("@@EXP_RECEIPT@@", EXP_RECEIPT).replace("@@EXP_PLAN@@", EXP_PLAN).strip("\n")))

md('''
# Catalogue feature ablation (sample B, v3.2 labels): Colab notebook

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-12-09.
Source chat/session: unknown (the parent session identifier was not given to the subagent).
Contributors and roles: Claude Sonnet subagent wrote this notebook, the code it runs, the tests, `PLAN.md`, `plan.json` and `README.md`. Supervisor: Claude Code primary assistant (claude-opus-5-5), who wrote the task brief and relayed the user's later scope change. The user fixed the scope (sample B, cell D, buffer 0, label version v3.2, the models, the feature sets, the decision rule).
Independence: NOT independent. Plan, code, tests and notebook come from one agent; the supervisor has not yet reviewed them.
Attribution evidence: current session and spawn brief; write records of this session.
Revision history: (1) 2026-12-09, Claude Sonnet subagent, first version. (2) 2026-12-09, Claude Sonnet subagent, revision after an independent verification, matching plan revision 3 in `PLAN.md` (gate scope, LightGBM pin, pinned hashes, stale-module purge, seed-statistics assertion). (3) 2026-12-09, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), revision after the first Colab run stopped at the reproduction gate, matching plan revision 4 in `PLAN.md` (the linear model's inner-CV folds are pinned to the round-3 split: `data/{presence,binary_class}_train_cv_folds.csv` in the input zip, allowed by the member list below; a linear gate failure names the selected and the round-3 C). (4) 2026-12-10, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), revision made after both Colab runs of 2026-12-09 had completed, in response to the independent Codex audit of 2026-12-10 (`Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md`), matching plan revision 5 in `PLAN.md` section 12: own output directory with only this run's files packed, precise wording on the linear model's C, gate report with the selected C and the per-clump probability difference, smoke verdicts under another name, seed check on per-clump probabilities, undefined intervals give `not_evaluated`, fixed permutation model index, escaped Markdown tables. No scientific setting changed; the saved Colab results are not re-run and remain valid.

Validation-only ablation of the 14 catalogue features: the tree models (LightGBM, random forest) use fixed round-3 settings; the linear model has a fixed PROCEDURE, its C being re-selected for every feature set by 5-fold group cross-validation on the train rows only (pinned round-3 folds; the validation rows never select C), so its differences measure the cost of removing features when C can readjust. 25 feature sets, three models (`lgbm_logloss_optimal`, `linear_l2_missing_ind`, `rf_logloss_optimal`), presence (primary) and binary class (descriptive). Fit on the frozen train rows, score the frozen validation rows. The decision rule was pre-registered in `PLAN.md` / `plan.json` before any fit; this notebook verifies `plan.json` against the input receipt and records its SHA-256 in the outputs.

**How to run.** Upload `catalogue_ablation_inputs.zip` (built by `build_inputs.py`) when asked, or put it on Google Drive and set `ZIP_SOURCE = "drive"` in the first code cell. Then *Runtime > Run all*. A CPU runtime is enough. Fits are cached one by one (`work/cache`), so a stopped run resumes where it stopped (set `KEEP_CACHE_ON_DRIVE = True` to keep the cache across sessions). Outputs are written to their own directory `work/catalogue_ablation_outputs`, created empty for every execution (a non-empty one from an earlier execution is moved aside, never packed). The only install is `lightgbm==4.6.0` (the round-3 version) on Colab when another version is present; the notebook pins the SHA-256 of the input zip's `receipt.json` and `plan.json` and refuses a different zip.
''')

md('''
## CPU only: the GPU is not used

If you select a GPU runtime (L4, A100, ...) it is ignored. LightGBM is fitted with the round-3 deterministic CPU parameters (`device_type='cpu'`, `deterministic=True`, `force_col_wise=True`, a fixed `n_jobs`), never with CUDA / GPU, because round 3 found the CUDA build of LightGBM not bit-reproducible (up to 0.124 in a probability across identical seed-42 fits). The data are small (10,302 x 14), so a GPU would not help either. `n_jobs` is set from the CPU count of the runtime and recorded; with `deterministic=True` the thread count does not change the LightGBM result (the notebook checks this for the full set). The random forest uses the same `n_jobs`; the linear model is the one place where the thread count matters numerically (BLAS), so its fit runs with BLAS pinned to 2 threads (see `PLAN.md`, section 8).
''')

md('## 1. Setup and version record')
code('''
import os, sys, platform, json, time, re, zipfile, hashlib, shutil, warnings, importlib
from pathlib import Path
from importlib.metadata import version as _v, PackageNotFoundError

# ----------------------- pinned inputs: this notebook runs only on the zip it was generated for -----------------------
EXPECTED_RECEIPT_SHA256 = "@@EXP_RECEIPT@@"      # sha256 of receipt.json inside catalogue_ablation_inputs.zip
EXPECTED_PLAN_JSON_SHA256 = "@@EXP_PLAN@@"      # sha256 of plan.json inside the zip (the pre-registered plan)
LGBM_PIN = "4.6.0"                            # the round-3 LightGBM version (PLAN.md, section 8)

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=FutureWarning)           # scikit-learn deprecation notices of the vendored round-3 code
IN_COLAB = "google.colab" in sys.modules

# ----------------------------- options (edit here) -----------------------------
ZIP_SOURCE = "upload"          # "upload": browser file picker | "drive": mount Google Drive and read DRIVE_ZIP_PATH | "path": INPUT_ZIP_PATH on disk
DRIVE_ZIP_PATH = "/content/drive/MyDrive/catalogue_ablation_inputs.zip"
INPUT_ZIP_PATH = "catalogue_ablation_inputs.zip"
WORK_DIR = Path("/content/work") if IN_COLAB else Path("work")
KEEP_CACHE_ON_DRIVE = False    # True: keep the per-fit cache in Google Drive so that a new session can resume
DRIVE_WORK_DIR = Path("/content/drive/MyDrive/catalogue_ablation_work")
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

# LightGBM: the round-3 version, installed before LightGBM is first imported in this session (the matched-environment tolerance needs it).
LGBM_RECORD = {"pin": LGBM_PIN, "installed_before": _ver("lightgbm"), "action": "none"}
if IN_COLAB and _ver("lightgbm") != LGBM_PIN:
    import subprocess
    LGBM_RECORD["imported_before_install"] = "lightgbm" in sys.modules
    print(f"LightGBM {_ver('lightgbm') or 'not installed'}; installing lightgbm=={LGBM_PIN} (the round-3 version, so that the matched-environment tolerance can apply; the only pip install of this notebook).")
    _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"lightgbm=={LGBM_PIN}"], capture_output=True, text=True)
    importlib.invalidate_caches()
    if _r.returncode != 0:
        LGBM_RECORD["action"] = "pip install failed; continuing with the installed version and the UNMATCHED tolerance"
        print("pip install failed:", (_r.stderr or _r.stdout)[-600:])
        print(f"CONTINUING with LightGBM {_ver('lightgbm') or 'MISSING'} and the unmatched reproduction tolerance (1e-3); the verdict is then not_evaluated if LightGBM is missing.")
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
print("round-3 versions: scikit-learn 1.3.0, numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, LightGBM 4.6.0 (different versions are expected on Colab; the reproduction gate below decides)")
print("work directory:", WORK_DIR)
''')

md('## 2. Get the input zip and verify it (receipt, plan hash, train / validation rows only)')
code('''
if ZIP_SOURCE == "upload":
    if not IN_COLAB:
        raise RuntimeError('ZIP_SOURCE = "upload" needs Colab; set ZIP_SOURCE = "path" and INPUT_ZIP_PATH, or "drive".')
    from google.colab import files
    uploaded = files.upload()                                        # choose catalogue_ablation_inputs.zip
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
''')
code('''
# Layer 1, before anything is extracted or imported: only the allowed member names (train / validation data, the pinned inner-CV fold files, plan, reference, code),
# and every member must match receipt.json.
ALLOWED = re.compile(r"^(receipt\\.json|plan\\.json|data/(presence|binary_class)_(train|validation)\\.csv|"
                     r"data/(presence|binary_class)_train_cv_folds\\.csv|"
                     r"reference/round3_reference\\.json|reference/round3_full_validation_predictions\\.csv|code/[A-Za-z0-9_]+\\.py)$")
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
                           "Use the catalogue_ablation_inputs.zip that belongs to this notebook (or regenerate the notebook for the new zip).")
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
import abl_pipeline as P, abl_models as M, abl_features as F, abl_boot as B
for _m in (P, M, F, B):
    assert Path(_m.__file__).resolve().is_relative_to(CODE_DIR), f"{_m.__name__} was imported from {_m.__file__}, not from {CODE_DIR}"
CODE_MODULES = P.assert_code_from(CODE_DIR)                          # every abl_* / tfc_* / maruccia module imported so far is from CODE_DIR
P.verify_zip_members(ZIP_PATH)
inputs = P.load_inputs(INPUT_DIR)
assert inputs.receipt_sha256 == EXPECTED_RECEIPT_SHA256 and inputs.plan_sha256 == EXPECTED_PLAN_JSON_SHA256, "pinned hashes differ after extraction"
print("layer 2 passed. plan.json sha256", inputs.plan_sha256)
print("pinned inner-CV folds of the linear model (plan revision 4):", {t: f"{len(v)} train rows, folds {sorted(v['cv_fold'].unique())}" for t, v in inputs.cv_folds.items()},
      "| made with", inputs.receipt["cv_folds"]["computed_with"])
print("receipt.json sha256", inputs.receipt_sha256, "| partitions present:", inputs.receipt["partitions_present"], "(train and validation rows only)")
for k, v in inputs.receipt["cohort"].items():
    print(f"  {k:26s} rows {v['rows']:6d}  positives {v['positives']:5d}  components {v['components']:5d}  positions found {v['positions_found']}/{v['rows']}")
assert F.N_FEATURE_SETS == len(inputs.plan["feature_sets"]) == 25
''')

md('## 3. Configuration, CPU settings, early compatibility check')
code('''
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
print(f"{len(cfg.feature_sets)} feature sets, tasks {cfg.tasks}, seeds {cfg.seeds}, {cfg.n_boot} bootstrap replicates, {cfg.repeats} permutation repeats", "| SMOKE RUN" if IS_SMOKE else "| as pre-registered")
print("LightGBM parameters (CPU only):", M.lightgbm_params(M.MAIN_SEED, N_JOBS))
P.compat_smoke(inputs, cfg)
CV_FOLDS_RECORD = P.cv_folds_record(inputs)            # diagnostic only: does this runtime's GroupKFold equal the pinned folds? (the fits use the pinned folds either way)
print("GroupKFold(5) of this runtime vs the pinned folds:", {t: {k: v for k, v in r.items() if k != "pinned_fold_rows"} for t, r in CV_FOLDS_RECORD["this_environment_groupkfold_vs_pinned"].items()})

CACHE_ROOT = (DRIVE_WORK_DIR if KEEP_CACHE_ON_DRIVE else WORK_DIR) / "cache"
if KEEP_CACHE_ON_DRIVE and not Path("/content/drive").exists():
    from google.colab import drive
    drive.mount("/content/drive")
cache_dir = CACHE_ROOT / f"{inputs.plan_sha256[:12]}_{inputs.receipt_sha256[:12]}{'_smoke' if IS_SMOKE else ''}"
cache = P.FitCache(cache_dir, {"plan_sha256": inputs.plan_sha256, "receipt_sha256": inputs.receipt_sha256, "versions": P.versions()})
OUT = WORK_DIR / "catalogue_ablation_outputs"                       # this notebook's own output directory (the mean-class notebook has another)
OUT_RECORD = P.prepare_output_dir(OUT)                               # created empty for this execution; a non-empty one from an earlier execution is moved aside, never packed
RUN = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "environment": P.environment_record(N_JOBS), "input_zip_sha256": ZIP_SHA256,
       "plan_sha256": inputs.plan_sha256, "plan_md_sha256": inputs.receipt["plan_md_sha256"], "receipt_sha256": inputs.receipt_sha256,
       "code_sha256": inputs.code_sha256, "expected_receipt_sha256": EXPECTED_RECEIPT_SHA256, "expected_plan_json_sha256": EXPECTED_PLAN_JSON_SHA256,
       "code_modules": CODE_MODULES, "cv_folds": CV_FOLDS_RECORD, "lightgbm": {**LGBM_RECORD, "in_use": P.versions()["lightgbm"]}, "models_run": list(cfg.models), "lightgbm_missing": not LGBM_OK, "smoke": IS_SMOKE, "output_dir": OUT_RECORD,
       "n_boot": cfg.n_boot, "repeats": cfg.repeats, "cache_dir": str(cache_dir), "timings_s": {}}
T0 = time.time()
print("cache:", cache_dir)
''')

md('''
## 4. Reproduction gate

The `full` set must reproduce the round-3 validation log loss of sample B before any ablation number is used (tolerances and their justification: `PLAN.md`, section 4). If a decision model (`lgbm_logloss_optimal`, `linear_l2_missing_ind`) does not, or the CPU determinism check fails, this cell stops the run with a message. A random-forest failure is a loud warning instead (plan revision 3): the forest's rows are then flagged "not reproduced in this environment" in every table and in `results.md`. The gate statistic is the aggregate validation log loss; the table also reports (not gated, plan revision 5) the C selected for the full set next to round 3's C and the largest per-clump probability difference from the saved round-3 prediction.
''')
code('''
preds, metas = {}, {}
t = time.time()
P.run_fits(inputs, cfg, cache, P.job_list(cfg, fs_names=("full",)), preds, metas=metas, label="full-set fits")
RUN["code_modules"] = P.assert_code_from(CODE_DIR)                   # again, now that the frozen model module has been imported by the first fit
gate = P.gate_table(inputs, preds, cfg, metas=metas)
P.set_gate_status(cfg, gate)                                         # flags every non-reproduced (task, model) in all tables
RUN["timings_s"]["gate_fits"] = round(time.time() - t, 1)
gate.to_csv(OUT / "reproduction_gate.csv", index=False, float_format="%.10g")
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40)
print(gate[["task", "model", "log_loss_mean3", "round3_mean3", "abs_diff", "tolerance", "matched_environment", "max_abs_prob_diff_seed42", "selected_C", "round3_selected_C", "passed", "status"]].to_string(index=False))
RUN["gate"] = gate.to_dict("records")
for _note in P.gate_c_notes(gate):                                   # the selected full-set C next to round 3's C, and the per-clump probability difference (reported, not gated)
    print(_note)
if LGBM_OK:
    RUN["determinism"] = P.lightgbm_determinism_check(inputs, cfg)
warn = P.raise_if_gate_failed(gate)                                  # stops the run only for a decision model; a forest failure returns a warning
RUN["gate_warning"] = warn or None
decision_run = [m for m in cfg.models if m in M.DECISION_MODELS]
print("\\nREPRODUCTION GATE PASSED for the decision models:", ", ".join(decision_run) or "none run", "(full feature set, both tasks)")
if warn:
    print("The random forest did NOT reproduce round 3 in this environment: its rows are flagged 'not reproduced in this environment' everywhere.")
''')

md('''
## 5. Ablation fits (25 feature sets x 3 models x seeds, both tasks)

Tree models (LightGBM, random forest): fixed round-3 settings, nothing re-tuned per feature set. Linear model: fixed procedure, but C is re-selected for every feature set by 5-fold group cross-validation on the train rows only (pinned round-3 folds, grid 1e-3 to 1e2; the validation rows never select C), so its Delta is the cost of removing features when C can readjust. Each fit is cached on disk, so a stopped run resumes here.
''')
code('''
t = time.time()
P.run_fits(inputs, cfg, cache, P.job_list(cfg), preds, metas=metas, label="ablation fits")
RUN["timings_s"]["fits"] = round(time.time() - t, 1)
RUN["cache_hits"], RUN["cache_misses"] = cache.hits, cache.misses
per, agg = P.point_tables(inputs, preds, cfg)
const = P.constant_baseline(inputs, cfg)
seedchk = P.seed_statistics_check(preds, agg, cfg)                   # seed-42 vs 3-seed-mean statistics of the decision models, all feature sets
RUN["seed_statistic_check"] = seedchk.to_dict("records")
P.write_tables(OUT, {"per_seed_metrics": per, "aggregated_metrics": agg, "constant_baseline": const, "fit_metadata": P.fit_metadata_table(metas),
                     "seed_statistics_check": seedchk, "linear_selected_C": P.selected_c_table(metas)}, cfg)
for task in cfg.tasks:
    P.write_tables(OUT, {f"validation_predictions_{task}": P.predictions_frame(inputs, preds, task, cfg)})
print(seedchk.to_string(index=False))
P.assert_seed_statistics(seedchk)                                    # stops the run if a decision model's seed-42 and 3-seed-mean statistics differ
print(agg[(agg.feature_set == "full") & (agg.aggregation == "mean3")][["task", "model", "log_loss", "average_precision", "roc_auc", "accuracy"]].to_string(index=False))
print(const.to_string(index=False))
''')

md('''
## 6. Paired bootstrap of the differences

Feature set minus `full`, same rows, same model, same resampling weights; 2,000 replicates; 0.5 degree sky blocks (primary) and `component` clusters (secondary); log loss, average precision, ROC AUC; seed-42 and 3-seed-mean statistics.
''')
code('''
t = time.time()
deltas = P.run_bootstrap(inputs, preds, cfg, agg)
RUN["timings_s"]["bootstrap"] = round(time.time() - t, 1)
P.write_tables(OUT, {"paired_differences": deltas}, cfg)
print(len(deltas), "difference rows;", cfg.n_boot, "replicates")
''')

md('## 7. Grouped permutation importance (descriptive)')
code('''
t = time.time()
perm = P.permutation_importance(inputs, cfg, preds)
RUN["timings_s"]["permutation"] = round(time.time() - t, 1)
P.write_tables(OUT, {"permutation_importance": perm}, cfg)
''')

md('## 8. Pre-registered verdict and results summary')
code('''
verdict = P.decide(deltas, inputs.plan, cfg.models)
VERDICT_FILE = P.write_verdict(OUT, verdict, cfg, inputs.plan, task="presence")   # SMOKE_verdict_presence.csv for a smoke run; run_mode and n_boot columns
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
''')

md('## 9. Plots')
code('''
figs = P.make_plots(OUT, cfg, agg, deltas, perm, const)
for f in figs:
    print(f)
    display(Image(filename=str(OUT / f)))
''')

md('## 10. Run record and download')
code('''
(OUT / "run_record.json").write_text(json.dumps(RUN, indent=1, default=str) + "\\n")
(OUT / "plan.json").write_text((INPUT_DIR / "plan.json").read_text())
(OUT / "receipt.json").write_text((INPUT_DIR / "receipt.json").read_text())
OUT_ZIP = WORK_DIR / "catalogue_ablation_outputs.zip"
if OUT_ZIP.exists():
    OUT_ZIP.unlink()
sha = P.zip_outputs(OUT, OUT_ZIP, not_before=OUT_RECORD["started_epoch"])      # only files this run wrote; a stale file refuses the archive
print("outputs:", sorted(p.name for p in OUT.iterdir()))
print("zip:", OUT_ZIP, OUT_ZIP.stat().st_size, "bytes, sha256", sha)
print("plan.json sha256 recorded in run_record.json:", RUN["plan_sha256"])
if IN_COLAB:
    from google.colab import files
    files.download(str(OUT_ZIP))
''')

nb["cells"] = C
for _i, _c in enumerate(C):
    _c["id"] = f"cell-{_i:02d}"            # nbformat draws random cell ids; fixed ids make the notebook byte-reproducible (revision 4)
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"name": "Catalogue_Ablation.ipynb", "provenance": []}}
out = RUN / "Catalogue_Ablation.ipynb"
nbf.validate(nb)
out.write_text(nbf.writes(nb) + "\n")
print("wrote", out, len(C), "cells")
