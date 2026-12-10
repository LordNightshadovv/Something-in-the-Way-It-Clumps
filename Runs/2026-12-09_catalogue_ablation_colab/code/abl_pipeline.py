#!/usr/bin/env python3
"""Pipeline of the catalogue feature ablation: input verification, fits with a per-fit cache, reproduction gate, point metrics,
paired bootstrap, grouped permutation importance, the pre-registered verdict, tables and plots.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.
Revision 4 (2026-12-09): the linear model's inner-CV folds are pinned to the round-3 split: `load_inputs` loads and validates
`data/{task}_train_cv_folds.csv`, every linear fit looks its folds up by `clump_id`, a linear gate failure names the selected and the round-3 C (Claude
Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the Claude Code primary assistant,
claude-opus-5-5).
Revision 5 (2026-12-10; Claude Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the
Claude Code primary assistant, claude-opus-5-5), in response to the independent Codex audit `Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md`;
no scientific setting changed: `prepare_output_dir` / `zip_outputs(not_before=...)` (own, fresh output directory; only this run's files are packed),
the gate report shows the selected C next to round 3's and the largest per-clump probability difference, `write_verdict` (smoke verdicts under a distinct
name, `run_mode` and `n_boot` columns), the seed check also requires the per-clump probabilities of the seeds to coincide, `decide` returns `not_evaluated`
for an undefined interval, `check_probabilities` (finite probabilities at fit time and on cache read), the permutation seed uses the plan's fixed model
index, markdown tables escape vertical bars, and the notes of `results.md` state precisely what is fixed (tree settings) and what is a fixed procedure
(the linear model's C selection).

Everything is validation-only (fit on the train rows of the zip, score the validation rows) and CPU-only.  The notebook
`Catalogue_Ablation.ipynb` calls these functions stage by stage; `tests/` exercise them on the real inputs (round-3 reproduction) and on
synthetic data.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import time
import zipfile
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import abl_boot as B
import abl_features as F
import abl_linear as AL
import abl_models as M
from tfc_features import BASE_FEATURES, assert_no_forbidden
from tfc_metrics import log_loss, score_binary

TASKS = ("presence", "binary_class")
PARTITIONS = ("train", "validation")
DATA_COLUMNS = ("clump_id", "partition", "y", "component") + tuple(BASE_FEATURES) + ("pmw_glon_deg", "pmw_glat_deg")
# a name that carries the held-out marker as a whole token (e.g. `x_<marker>.csv`, `<marker>_buffer_0arcmin.csv`)
_HELD = "te" + "st"
HELD_OUT_NAME = re.compile(rf"(^|[_\-./])({_HELD}|frozen_{_HELD})([_\-./]|$)", re.IGNORECASE)
ALLOWED_ZIP_NAMES = re.compile(r"^(receipt\.json|plan\.json|data/(presence|binary_class)_(train|validation)\.csv|"
                               r"data/(presence|binary_class)_train_cv_folds\.csv|"
                               r"reference/round3_reference\.json|reference/round3_full_validation_predictions\.csv|code/[A-Za-z0-9_]+\.py)$")
CV_FOLD_N_SPLITS = AL.N_SPLITS
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "matplotlib", "joblib", "threadpoolctl")


class InputError(RuntimeError):
    """The input zip is not what the receipt says (or holds something it must not hold)."""


class GateFailure(RuntimeError):
    """The full feature set does not reproduce the round-3 validation log loss."""


class OutputDirError(RuntimeError):
    """The output directory (or the archive made from it) holds something this run did not write (plan revision 5)."""


class PredictionError(RuntimeError):
    """A fit, or a fit read back from the cache, gave predictions that are not finite probabilities (plan revision 5)."""


def check_probabilities(p, what: str, n_expected: Optional[int] = None) -> np.ndarray:
    """Plan revision 5.  Refuse predictions that are not a finite vector of probabilities in [0, 1] (of the expected length): a NaN would silently
    turn a bootstrap interval into NaN.  Called when a fit is made and when a fit is read back from the cache."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 1 or (n_expected is not None and arr.shape[0] != n_expected):
        raise PredictionError(f"{what}: predictions have shape {arr.shape}, expected ({n_expected},)")
    bad = ~np.isfinite(arr)
    if bad.any():
        raise PredictionError(f"{what}: {int(bad.sum())} of {arr.size} predicted probabilities are not finite")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise PredictionError(f"{what}: predicted probabilities outside [0, 1] (min {arr.min()!r}, max {arr.max()!r})")
    return arr


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            out[pkg] = _pkg_version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    live = sys.modules.get("lightgbm")
    if live is not None and getattr(live, "__version__", None):
        out["lightgbm"] = str(live.__version__)      # the module actually in use (it can differ from the installed metadata after a pip install in a running session)
    return out


def code_modules_in_use() -> Dict[str, Optional[str]]:
    """{module name: resolved file} of every module this run's code is made of that is currently imported."""
    out = {}
    for name, mod in list(sys.modules.items()):
        if name.startswith(("abl_", "tfc_")) or name in ("maruccia_model_frozen", "_abl_frozen_model"):
            f = getattr(mod, "__file__", None)
            out[name] = str(Path(f).resolve()) if f else None
    return dict(sorted(out.items()))


def assert_code_from(code_dir) -> Dict[str, Optional[str]]:
    """Every imported `abl_*`, `tfc_*`, `maruccia_model_frozen` and `_abl_frozen_model` module must come from `code_dir` (the hash-verified,
    extracted code of the input zip); a stale copy left in `sys.modules` by an earlier session fails here.  Returns the module -> file map."""
    code_dir = Path(code_dir).resolve()
    mods = code_modules_in_use()
    bad = {n: f for n, f in mods.items() if f is None or not Path(f).is_relative_to(code_dir)}
    if bad:
        raise InputError(f"modules imported from outside {code_dir}: {bad}.  Restart the runtime (Runtime > Restart session) and run again.")
    return mods


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except Exception:
        return False


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# =================================================================================================================================
# inputs
# =================================================================================================================================
@dataclass
class Inputs:
    root: Path
    plan: dict
    receipt: dict
    reference: dict
    ref_preds: pd.DataFrame
    frames: Dict[Tuple[str, str], pd.DataFrame]
    plan_sha256: str
    receipt_sha256: str
    code_sha256: Dict[str, str] = field(default_factory=dict)
    cv_folds: Dict[str, pd.DataFrame] = field(default_factory=dict)       # task -> table (clump_id, cv_fold) of the pinned inner-CV folds of the train rows

    def split(self, task: str):
        return self.frames[(task, "train")], self.frames[(task, "validation")]

    def folds_for(self, task: str, rows: pd.DataFrame) -> np.ndarray:
        """Pinned inner-CV fold id of each train row in `rows` (a train frame or a subset of it), looked up by `clump_id`.  Raises if a row has no
        pinned fold or if the task has none; GroupKFold is never recomputed."""
        if task not in self.cv_folds:
            raise InputError(f"no pinned CV folds were loaded for {task}")
        return AL.folds_by_clump(self.cv_folds[task], rows["clump_id"].to_numpy())


def verify_zip_members(zip_path) -> dict:
    """Shallow check of a zip (before anything is extracted or imported): only allowed member names, none with the held-out marker,
    every member's SHA-256 and size equal to receipt.json, no member missing or extra.  Returns the receipt."""
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for n in names:
            if HELD_OUT_NAME.search(n) or not ALLOWED_ZIP_NAMES.match(n):
                raise InputError(f"zip member {n!r} is not an allowed input (only train / validation data, plan, reference, code)")
        if "receipt.json" not in names:
            raise InputError("the zip has no receipt.json")
        receipt = json.loads(z.read("receipt.json"))
        listed = set(receipt["files"])
        have = set(names) - {"receipt.json"}
        if listed != have:
            raise InputError(f"zip members differ from the receipt: missing {sorted(listed - have)}, extra {sorted(have - listed)}")
        for n in sorted(have):
            b = z.read(n)
            if sha256_bytes(b) != receipt["files"][n]["sha256"] or len(b) != receipt["files"][n]["bytes"]:
                raise InputError(f"{n}: SHA-256 / size differs from receipt.json")
    return receipt


def load_cv_folds(d: Path, receipt: dict, frames: dict) -> Dict[str, pd.DataFrame]:
    """Load and validate the pinned inner-CV folds of the linear model (plan revision 4): `data/{task}_train_cv_folds.csv` (columns `clump_id`,
    `cv_fold`).  Each file must list every train clump of its task exactly once and nothing else, use exactly the folds 0 .. 4, keep every `component`
    entirely inside one fold, and agree with the receipt's `cv_folds` section (SHA-256, rows).  Whether `GroupKFold` of THIS environment would give the same
    folds is not a condition (it is the thing that differs between environments); `cv_folds_record` reports it."""
    out = {}
    sect = receipt.get("cv_folds")
    if not isinstance(sect, dict) or set(sect.get("tasks", {})) != set(TASKS):
        raise InputError("receipt.json has no `cv_folds` section for both tasks")
    for task in TASKS:
        name = f"data/{task}_train_cv_folds.csv"
        path = d / name
        if not path.exists() or name not in receipt["files"]:
            raise InputError(f"{name} is missing from the inputs (it pins the linear model's inner-CV folds, plan revision 4)")
        try:
            df = pd.read_csv(path, dtype={"clump_id": str, "cv_fold": np.int64})
        except ValueError as e:
            raise InputError(f"{name}: cannot read clump_id / integer cv_fold: {e}") from e
        if tuple(df.columns) != AL.FOLD_FILE_COLUMNS:
            raise InputError(f"{name}: columns {list(df.columns)} differ from the expected {list(AL.FOLD_FILE_COLUMNS)}")
        tr = frames[(task, "train")]
        if df["clump_id"].duplicated().any():
            raise InputError(f"{name}: duplicate clump_id")
        if len(df) != len(tr) or set(df["clump_id"]) != set(tr["clump_id"]):
            raise InputError(f"{name}: {len(df)} rows; it must list each of the {len(tr)} train clumps of {task} exactly once and no other clump")
        if sorted(set(df["cv_fold"])) != list(range(CV_FOLD_N_SPLITS)):
            raise InputError(f"{name}: fold ids {sorted(set(df['cv_fold']))}, expected exactly {list(range(CV_FOLD_N_SPLITS))}")
        try:
            AL.validate_fold_ids(AL.folds_by_clump(df, tr["clump_id"].to_numpy()), CV_FOLD_N_SPLITS, groups=tr["component"].to_numpy())
        except ValueError as e:
            raise InputError(f"{name}: {e}") from e
        rec = sect["tasks"][task]
        if rec.get("sha256") != receipt["files"][name]["sha256"] or rec.get("rows") != len(df):
            raise InputError(f"{name}: the receipt's cv_folds section disagrees with the file")
        out[task] = df
    return out


def cv_folds_record(inputs: "Inputs") -> dict:
    """Diagnostic for the run record (never a gate): does `GroupKFold(5)` of THIS environment, called as `tfc_linear.fit_linear` calls it on the train rows,
    reproduce the pinned folds?  The linear fits use the pinned folds either way.  Also records how the folds were made (receipt)."""
    rec = {"pinned": True, "n_splits": CV_FOLD_N_SPLITS, "made_with": inputs.receipt["cv_folds"].get("computed_with"),
           "this_environment_groupkfold_vs_pinned": {}}
    for task in TASKS:
        tr = inputs.frames[(task, "train")]
        pinned = inputs.folds_for(task, tr)
        here = AL.groupkfold_fold_ids(F.build_frame(tr, "full"), tr["y"].to_numpy().astype(int), tr["component"].to_numpy(), CV_FOLD_N_SPLITS)
        same_ids = bool(np.array_equal(pinned, here))
        pairs = pd.crosstab(pinned, here)
        same_partition = bool(((pairs > 0).sum(axis=0) == 1).all() and ((pairs > 0).sum(axis=1) == 1).all())     # the same folds up to relabelling
        rec["this_environment_groupkfold_vs_pinned"][task] = {
            "identical_fold_ids": same_ids, "same_partition_up_to_relabelling": same_partition,
            "rows_in_a_different_fold": int((pinned != here).sum()), "pinned_fold_rows": [int((pinned == f).sum()) for f in range(CV_FOLD_N_SPLITS)]}
    return rec


def load_inputs(inputs_dir) -> Inputs:
    """Deep check of an EXTRACTED zip directory and load it: hashes of every file, plan hash, train / validation rows only, cohort counts,
    columns, positions, no forbidden predictor column."""
    d = Path(inputs_dir)
    receipt = json.loads((d / "receipt.json").read_text())
    for name, rec in receipt["files"].items():
        p = d / name
        if not p.exists():
            raise InputError(f"{name} missing")
        if sha256_file(p) != rec["sha256"]:
            raise InputError(f"{name}: SHA-256 differs from receipt.json")
    plan_sha = sha256_file(d / "plan.json")
    if plan_sha != receipt["plan_json_sha256"]:
        raise InputError("plan.json differs from the hash in receipt.json")
    plan = json.loads((d / "plan.json").read_text())
    if receipt.get("partitions_present") != list(PARTITIONS):
        raise InputError(f"receipt partitions {receipt.get('partitions_present')} != {list(PARTITIONS)}")
    if receipt["label_version"] != "v3.2" or receipt["sample"] != "B":
        raise InputError("the inputs are not sample B / label version v3.2")
    code_sha = {}
    for name, rec in receipt["vendored_code"].items():
        code_sha[name] = sha256_file(d / name)
        if code_sha[name] != rec["sha256"]:
            raise InputError(f"vendored {name} differs from the receipt")
    frames = {}
    for task in TASKS:
        for part in PARTITIONS:
            path = d / "data" / f"{task}_{part}.csv"
            if HELD_OUT_NAME.search(path.name):
                raise InputError(f"refusing {path.name}")
            df = pd.read_csv(path, dtype={"clump_id": str, "component": str}, float_precision="round_trip")
            if tuple(df.columns) != DATA_COLUMNS:
                raise InputError(f"{path.name}: columns {list(df.columns)} differ from the expected {list(DATA_COLUMNS)}")
            assert_no_forbidden(df.columns, path.name)
            if set(df["partition"]) != {part}:
                raise InputError(f"{path.name}: partition values {sorted(set(df['partition']))}, expected only {part!r}")
            want = plan["scope"]["cohort_rows"][task][part]
            if len(df) != want or receipt["cohort"][f"{task}/{part}"]["rows"] != want:
                raise InputError(f"{path.name}: {len(df)} rows, the plan says {want}")
            if not set(df["y"].unique()) <= {0, 1}:
                raise InputError(f"{path.name}: labels other than 0 / 1")
            if df["clump_id"].duplicated().any():
                raise InputError(f"{path.name}: duplicate clump_id")
            if not np.isfinite(df[["pmw_glon_deg", "pmw_glat_deg"]].to_numpy()).all():
                raise InputError(f"{path.name}: a clump has no (finite) position")
            frames[(task, part)] = df
    for task in TASKS:
        tr, va = frames[(task, "train")], frames[(task, "validation")]
        if set(tr["clump_id"]) & set(va["clump_id"]) or set(tr["component"]) & set(va["component"]):
            raise InputError(f"{task}: train and validation share a clump or a component")
    cv_folds = load_cv_folds(d, receipt, frames)
    reference = json.loads((d / "reference" / "round3_reference.json").read_text())
    ref_preds = pd.read_csv(d / "reference" / "round3_full_validation_predictions.csv", dtype={"clump_id": str}, float_precision="round_trip")
    return Inputs(root=d, plan=plan, receipt=receipt, reference=reference, ref_preds=ref_preds, frames=frames,
                  plan_sha256=plan_sha, receipt_sha256=sha256_file(d / "receipt.json"), code_sha256=code_sha, cv_folds=cv_folds)


# =================================================================================================================================
# configuration
# =================================================================================================================================
@dataclass
class Config:
    """The plan's values; a smaller `feature_sets` / `n_boot` / `repeats` is a SMOKE run (flagged in every output)."""
    tasks: Tuple[str, ...] = TASKS
    feature_sets: Tuple[str, ...] = F.FEATURE_SET_NAMES
    models: Tuple[str, ...] = M.MODEL_NAMES
    seeds: Tuple[int, ...] = M.SEEDS
    n_boot: int = 2000
    repeats: int = 20
    base_seed: int = 20261209
    n_jobs: int = 1
    gate_status: dict = field(default_factory=dict)      # {(task, model): STATUS_*}, set from the reproduction gate (see `set_gate_status`)

    def is_smoke(self, plan: dict) -> bool:
        """True if any setting differs from the plan (feature sets, tasks, seeds; replicates, repeats, base seed).  A missing model is
        not a smoke setting: it is reported as an incomplete run (`missing_models`)."""
        return (set(self.feature_sets) != set(plan["feature_sets"]) or self.n_boot != plan["bootstrap"]["n_boot"]
                or self.repeats != plan["permutation_importance"]["repeats"] or set(self.tasks) != set(plan["scope"]["tasks"])
                or tuple(self.seeds) != tuple(plan["seeds"]) or self.base_seed != plan["bootstrap"]["base_seed"])

    def missing_models(self, plan: dict) -> list:
        return [m for m in plan["models"] if m not in self.models]


def config_from_plan(plan: dict, n_jobs: int, models: Optional[Sequence[str]] = None) -> Config:
    """The plan's settings, in the code's canonical order (`full` first, so the reproduction gate can run before everything else)."""
    fsets = tuple(n for n in F.FEATURE_SET_NAMES if n in plan["feature_sets"])
    if set(fsets) != set(plan["feature_sets"]):
        raise InputError("plan.json names feature sets this code does not define")
    allowed = [m for m in M.MODEL_NAMES if m in plan["models"]]
    return Config(tasks=tuple(t for t in TASKS if t in plan["scope"]["tasks"]), feature_sets=fsets,
                  models=tuple(m for m in (models or allowed)), seeds=tuple(plan["seeds"]), n_boot=int(plan["bootstrap"]["n_boot"]),
                  repeats=int(plan["permutation_importance"]["repeats"]), base_seed=int(plan["bootstrap"]["base_seed"]), n_jobs=int(n_jobs))


# =================================================================================================================================
# fits and the per-fit cache
# =================================================================================================================================
def fit_key(task: str, fs: str, model: str, seed) -> str:
    return f"{task}__{fs}__{model}__{'NA' if seed is None else int(seed)}"


class FitCache:
    """One .npz per fit (validation probabilities + a json metadata string) so that a stopped run resumes.  The directory name carries
    the plan and receipt hashes; a cache written under other library versions is refused (set `allow_env_change` to override)."""

    def __init__(self, directory, signature: dict, allow_env_change: bool = False):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.signature = signature
        self.hits = 0
        self.misses = 0
        sig_path = self.dir / "signature.json"
        if sig_path.exists():
            old = json.loads(sig_path.read_text())
            for k in ("plan_sha256", "receipt_sha256"):
                if old.get(k) != signature.get(k):
                    raise InputError(f"cache {self.dir} belongs to another {k}; use an empty cache directory")
            if old.get("versions") != signature.get("versions") and not allow_env_change:
                raise InputError(f"cache {self.dir} was written under other library versions ({old.get('versions')}); "
                                 "use an empty cache directory (or set allow_env_change=True)")
        else:
            sig_path.write_text(json.dumps(signature, indent=1, sort_keys=True) + "\n")

    def path(self, key: str) -> Path:
        return self.dir / f"{key}.npz"

    def get(self, key: str):
        p = self.path(key)
        if not p.exists():
            self.misses += 1
            return None
        z = np.load(p, allow_pickle=False)
        self.hits += 1
        return z["p"].astype(np.float64), json.loads(str(z["meta"]))

    def put(self, key: str, p: np.ndarray, meta: dict) -> None:
        tmp = self.dir / f"{key}.tmp.npz"
        np.savez(tmp, p=np.asarray(p, dtype=np.float64), meta=np.array(json.dumps(meta, sort_keys=True, default=str)))
        tmp.replace(self.path(key))


def fit_predict(inputs: Inputs, task: str, fs: str, model: str, seed, n_jobs: int):
    """Fit one (feature set, model, seed) on the train rows and return (validation probabilities of class 1, metadata)."""
    tr, va = inputs.split(task)
    Xtr, Xva = F.build_frame(tr, fs), F.build_frame(va, fs)
    t0 = time.time()
    folds = inputs.folds_for(task, tr) if M.MODELS[model]["family"] == "logistic_l2" else None      # pinned inner-CV folds (plan revision 4)
    fitted, meta = M.fit_model(model, Xtr, tr["y"].to_numpy().astype(int), tr["component"].to_numpy(), seed, n_jobs, folds=folds)
    p = M.predict_pos(fitted, Xva)
    check_probabilities(p, fit_key(task, fs, model, seed), len(va))                 # plan revision 5: finite probabilities, before anything is cached
    meta = {**meta, "task": task, "feature_set": fs, "model": model, "n_train": int(len(tr)), "n_val": int(len(va)),
            "columns": list(Xtr.columns), "seconds": round(time.time() - t0, 3), "n_jobs": int(n_jobs)}
    return p, meta


def job_list(cfg: Config, tasks=None, fs_names=None, models=None) -> list:
    jobs = []
    for task in (tasks or cfg.tasks):
        for fs in (fs_names or cfg.feature_sets):
            for model in (models or cfg.models):
                for seed in (cfg.seeds if M.MODELS[model]["seeded"] else (None,)):
                    jobs.append((task, fs, model, seed))
    return jobs


def run_fits(inputs: Inputs, cfg: Config, cache: FitCache, jobs: Optional[list] = None, preds: Optional[dict] = None,
             progress=log, label: str = "fits", metas: Optional[dict] = None) -> dict:
    """Run (or load from the cache) every job; returns {(task, fs, model, seed): probabilities}.  `preds` (and `metas`, the fit metadata
    by the same key) are extended in place."""
    preds = {} if preds is None else preds
    metas = {} if metas is None else metas
    jobs = job_list(cfg) if jobs is None else jobs
    todo = [j for j in jobs if j not in preds]
    t_start, n_new, secs_new = time.time(), 0, 0.0
    for i, (task, fs, model, seed) in enumerate(todo, 1):
        key = fit_key(task, fs, model, seed)
        hit = cache.get(key)
        t0 = time.time()
        if hit is not None:
            p, meta = hit
            check_probabilities(p, f"{key} (read from the cache)", len(inputs.frames[(task, "validation")]))
            tag = "cached"
        else:
            p, meta = fit_predict(inputs, task, fs, model, seed, cfg.n_jobs)
            cache.put(key, p, meta)
            tag = f"{time.time() - t0:6.1f}s"
            n_new += 1
            secs_new += time.time() - t0
        preds[(task, fs, model, seed)] = p
        metas[(task, fs, model, seed)] = meta
        if i == 1 or i % 10 == 0 or i == len(todo) or tag != "cached":
            eta = ""
            if n_new:
                eta = f" eta {secs_new / n_new * (len(todo) - i) / 60:4.1f} min"
            extra = f" C={meta['selected_C']:g}" if "selected_C" in meta else ""
            progress(f"[{label} {i}/{len(todo)}] {key} {tag}{extra}{eta}")
    progress(f"{label}: {len(todo)} fits ({n_new} new, {len(todo) - n_new} from cache) in {(time.time() - t_start) / 60:.1f} min")
    return preds


# =================================================================================================================================
# reproduction gate
# =================================================================================================================================
STATUS_OK = "reproduced"
STATUS_NOT = "not reproduced in this environment"
STATUS_UNKNOWN = "reproduction gate not run"
HARD_GATE_MODELS = M.DECISION_MODELS            # plan revision 3: only a failure for these models stops the run


def matched_environment(model: str, plan: dict, vers: dict) -> bool:
    want = plan["reproduction_gate"]["matched_environment"][model]
    return all(vers.get(k) == v for k, v in want.items())


def gate_table(inputs: Inputs, preds: dict, cfg: Config, vers: Optional[dict] = None, metas: Optional[dict] = None) -> pd.DataFrame:
    """Compare the full-set validation log loss of every model run with the round-3 reference of plan.json."""
    vers = vers or versions()
    g = inputs.plan["reproduction_gate"]
    rows = []
    for task in cfg.tasks:
        va = inputs.frames[(task, "validation")]
        y = va["y"].to_numpy().astype(int)
        ref_p = inputs.ref_preds[inputs.ref_preds["task"] == task]
        ref_p = ref_p.dropna(axis=1, how="all")
        if not np.array_equal(ref_p["clump_id"].to_numpy(), va["clump_id"].to_numpy()):
            raise InputError("round-3 reference predictions are not aligned with the validation rows")
        for model in cfg.models:
            seeds = cfg.seeds if M.MODELS[model]["seeded"] else (None,)
            vals = {s: score_binary(y, preds[(task, "full", model, s)]) for s in seeds}
            mean3 = float(np.mean([v["log_loss"] for v in vals.values()]))
            seed42 = vals[seeds[0]]["log_loss"]
            ref = g["reference"][task][model]
            matched = matched_environment(model, inputs.plan, vers)
            tol = g["tolerance_abs_matched_environment"][model] if matched else g["tolerance_abs"][model]
            diff = mean3 - ref["log_loss_mean3"]
            col = f"{model}__s{seeds[0]}" if seeds[0] is not None else f"{model}__seedless"
            pdiff = float(np.max(np.abs(preds[(task, "full", model, seeds[0])] - ref_p[col].to_numpy()))) if col in ref_p.columns else float("nan")
            ref_c = inputs.reference["tasks"][task][model].get("selected_C")
            rows.append({"task": task, "model": model, "log_loss_mean3": mean3, "round3_mean3": ref["log_loss_mean3"], "diff": diff,
                         "abs_diff": abs(diff), "tolerance": tol, "matched_environment": matched,
                         "log_loss_seed42": seed42, "round3_seed42": ref["log_loss_seed42"], "diff_seed42": seed42 - ref["log_loss_seed42"],
                         "max_abs_prob_diff_seed42": pdiff,
                         "average_precision": float(np.mean([v["average_precision"] for v in vals.values()])),
                         "roc_auc": float(np.mean([v["roc_auc"] for v in vals.values()])),
                         "selected_C": ((metas or {}).get((task, "full", model, None), {}).get("selected_C") if model == "linear_l2_missing_ind" else None),
                         "round3_selected_C": ref_c, "passed": bool(abs(diff) <= tol), "hard_stop": model in HARD_GATE_MODELS})
    out = pd.DataFrame(rows)
    out["status"] = np.where(out["passed"], STATUS_OK, np.where(out["hard_stop"], "FAILED: stops the run", STATUS_NOT))
    return out


def _gate_line(r) -> str:
    """One line of a gate failure message; for the linear model it also names the selected C and round 3's C (plan revision 4)."""
    line = (f"  {r.task}/{r.model}: full-set validation log loss {r.log_loss_mean3:.6f} vs round 3 {r.round3_mean3:.6f} "
            f"(|diff| {r.abs_diff:.2e} > tolerance {r.tolerance:.0e}{', matched environment' if r.matched_environment else ''})")
    sel, ref = getattr(r, "selected_C", None), getattr(r, "round3_selected_C", None)
    if sel is not None and pd.notna(sel):
        line += f"; selected C {float(sel):g} vs round-3 C {float(ref):g}" if ref is not None and pd.notna(ref) else f"; selected C {float(sel):g}"
    return line


def raise_if_gate_failed(table: pd.DataFrame) -> str:
    """Plan revision 3.  A gate failure of a decision model (`lgbm_logloss_optimal`, `linear_l2_missing_ind`; either task) stops the run.  A
    failure of the random forest does not: it returns (and prints) a loud warning text, and the forest's rows are flagged
    "not reproduced in this environment" by `set_gate_status`.  Returns the warning text ("" if there is none)."""
    hard_mask = table["model"].isin(HARD_GATE_MODELS)
    bad = table[(~table["passed"]) & hard_mask]
    if len(bad):
        lines = [_gate_line(r) for r in bad.itertuples()]
        raise GateFailure("REPRODUCTION GATE FAILED: the full feature set does not reproduce the round-3 validation log loss of a decision model.\n"
                          + "\n".join(lines) + "\nNo ablation result is produced. Check library versions (see the version record), "
                          "the input zip and the notebook; do not interpret anything below this cell.")
    soft = table[(~table["passed"]) & ~hard_mask]
    if not len(soft):
        return ""
    lines = [_gate_line(r) for r in soft.itertuples()]
    text = ("!" * 100 + "\nWARNING: THE REPRODUCTION GATE IS NOT MET FOR THE RANDOM FOREST (descriptive model; the run continues).\n"
            + "\n".join(lines) + f"\nEvery random-forest row of every table, figure and results.md is flagged '{STATUS_NOT}'.\n"
            "The pre-registered verdict uses only lgbm_logloss_optimal and linear_l2_missing_ind, which did reproduce.\n" + "!" * 100)
    print(text, flush=True)
    return text


def set_gate_status(cfg: Config, gate: pd.DataFrame) -> Config:
    """Record, per (task, model), whether the full set reproduced round 3 (`cfg.gate_status`); used to flag rows everywhere."""
    cfg.gate_status = {(r.task, r.model): (STATUS_OK if r.passed else STATUS_NOT) for r in gate.itertuples()}
    return cfg


def status_of(cfg: Optional[Config], task: str, model: str) -> str:
    return (cfg.gate_status if cfg is not None else {}).get((task, model), STATUS_UNKNOWN)


def model_label(cfg: Optional[Config], task: str, model: str, suffix: str = " [NOT REPRODUCED]") -> str:
    return model + (suffix if status_of(cfg, task, model) == STATUS_NOT else "")


def annotate_status(df: pd.DataFrame, cfg: Optional[Config]) -> pd.DataFrame:
    """Add the column `reproduction_status` to a table that has a `model` column (per (task, model) if it also has a `task` column)."""
    if cfg is None or "model" not in df.columns or "reproduction_status" in df.columns:
        return df
    gs = cfg.gate_status
    if "task" in df.columns:
        st = [gs.get((t, m), STATUS_UNKNOWN) for t, m in zip(df["task"], df["model"])]
    else:
        def per_model(m):
            vals = [v for (t, mm), v in gs.items() if mm == m]
            return STATUS_UNKNOWN if not vals else (STATUS_NOT if STATUS_NOT in vals else STATUS_OK)
        st = [per_model(m) for m in df["model"]]
    out = df.copy()
    out["reproduction_status"] = st
    return out


SEED_CHECK_METRICS = ("log_loss", "average_precision", "roc_auc")


def seed_statistics_check(preds: dict, agg: pd.DataFrame, cfg: Config, tol: float = 1e-12) -> pd.DataFrame:
    """The plan's promise: for the two decision models the seed-42 and the 3-seed-mean statistics coincide (LightGBM has no bagging, the linear
    model has no seed).  Measured over every feature set and both tasks: the largest difference between the seed-42 and the 3-seed-mean value of
    log loss, average precision and ROC AUC, and between the probability vectors of the seeds.  Plan revision 5: `coincide` requires BOTH the aggregate
    statistics and the per-clump probabilities of the seeds to agree within `tol` (equal aggregate statistics alone can hide probabilities exchanged between
    clumps, which would change a block-resampled loss)."""
    rows = []
    for task in cfg.tasks:
        for model in M.DECISION_MODELS:
            if model not in cfg.models:
                continue
            seeds = cfg.seeds if M.MODELS[model]["seeded"] else (None,)
            pdiff, nfs = 0.0, 0
            for fs in cfg.feature_sets:
                base = preds.get((task, fs, model, seeds[0]))
                if base is None:
                    continue
                nfs += 1
                for sd in seeds[1:]:
                    pdiff = max(pdiff, float(np.max(np.abs(preds[(task, fs, model, sd)] - base))))
            a = agg[(agg["task"] == task) & (agg["model"] == model)]
            sdiff, ncmp = 0.0, 0
            for metric in SEED_CHECK_METRICS:
                s42 = a[a["aggregation"] == "seed42"].set_index("feature_set")[metric]
                m3 = a[a["aggregation"] == "mean3"].set_index("feature_set")[metric]
                common = s42.index.intersection(m3.index)
                ncmp += len(common)
                if len(common):
                    sdiff = max(sdiff, float(np.abs(s42[common] - m3[common]).max()))
            rows.append({"task": task, "model": model, "n_feature_sets": nfs, "n_seeds": len(seeds), "n_statistic_comparisons": ncmp,
                         "max_abs_prob_diff_across_seeds": pdiff, "max_abs_stat_diff_seed42_vs_mean3": sdiff, "tolerance": tol,
                         "coincide": bool(sdiff <= tol and pdiff <= tol and ncmp > 0)})
    return pd.DataFrame(rows)


def assert_seed_statistics(check: pd.DataFrame) -> None:
    bad = check[~check["coincide"]]
    if len(bad):
        lines = [f"  {r.task}/{r.model}: seed-42 and 3-seed-mean statistics differ by {r.max_abs_stat_diff_seed42_vs_mean3:.3e}; "
                 f"per-clump probabilities across seeds differ by {r.max_abs_prob_diff_across_seeds:.3e} (tolerance {r.tolerance:.0e} for both)"
                 for r in bad.itertuples()]
        raise GateFailure("SEED CHECK FAILED: the plan states that the seeds coincide for the two decision models (same statistics and same per-clump "
                          "probabilities), but they do not in this environment.\n" + "\n".join(lines) + "\nA seed-dependent LightGBM would contradict round 3 "
                          "(no bagging, deterministic CPU); look at the version record before interpreting anything.")


def selected_c_table(metas: dict) -> pd.DataFrame:
    """The C chosen by the linear model's inner 5-fold group cross-validation, for every linear fit (rows: feature set; columns: task)."""
    rows = [{"task": t, "feature_set": fs, "selected_C": m.get("selected_C")} for (t, fs, model, sd), m in metas.items()
            if model == "linear_l2_missing_ind"]
    if not rows:
        return pd.DataFrame(columns=["feature_set"])
    d = pd.DataFrame(rows)
    return d.pivot_table(index="feature_set", columns="task", values="selected_C", sort=False).reset_index()


def lightgbm_determinism_check(inputs: Inputs, cfg: Config, progress=log) -> dict:
    """Two identical full-set LightGBM fits (seed 42, both tasks) must be bit-identical (the CPU repeat check); the fit is also repeated with
    4 threads (round 3's n_jobs) and compared, which is recorded (with deterministic=True the thread count should not matter)."""
    out = {"n_jobs": cfg.n_jobs, "repeat_bit_identical": True, "repeat_max_abs_diff": 0.0, "tasks": {}}
    for task in cfg.tasks:
        p1, m1 = fit_predict(inputs, task, "full", "lgbm_logloss_optimal", M.MAIN_SEED, cfg.n_jobs)
        p2, _ = fit_predict(inputs, task, "full", "lgbm_logloss_optimal", M.MAIN_SEED, cfg.n_jobs)
        rec = {"repeat_bit_identical": bool(np.array_equal(p1, p2)), "repeat_max_abs_diff": float(np.max(np.abs(p1 - p2)))}
        if cfg.n_jobs != 4:
            p4, _ = fit_predict(inputs, task, "full", "lgbm_logloss_optimal", M.MAIN_SEED, 4)
            rec.update(vs_4_threads_bit_identical=bool(np.array_equal(p1, p4)), vs_4_threads_max_abs_diff=float(np.max(np.abs(p1 - p4))))
        out["tasks"][task] = rec
        out["parameters"] = m1["parameters"]
    out["repeat_bit_identical"] = all(r["repeat_bit_identical"] for r in out["tasks"].values())
    out["repeat_max_abs_diff"] = max(r["repeat_max_abs_diff"] for r in out["tasks"].values())
    if cfg.n_jobs != 4:
        out["vs_4_threads_bit_identical"] = all(r["vs_4_threads_bit_identical"] for r in out["tasks"].values())
        out["vs_4_threads_max_abs_diff"] = max(r["vs_4_threads_max_abs_diff"] for r in out["tasks"].values())
    progress(f"LightGBM determinism: repeat bit-identical = {out['repeat_bit_identical']} (n_jobs {cfg.n_jobs}, tasks {', '.join(cfg.tasks)})"
             + (f"; vs 4 threads bit-identical = {out['vs_4_threads_bit_identical']} (max diff {out['vs_4_threads_max_abs_diff']:.2e})" if "vs_4_threads_bit_identical" in out else ""))
    if not out["repeat_bit_identical"]:
        raise GateFailure("CPU DETERMINISM CHECK FAILED: two identical full-set LightGBM fits differ (max abs probability difference "
                          f"{out['repeat_max_abs_diff']:.3e}). deterministic=True / force_col_wise=True did not give reproducible fits on this runtime.")
    return out


# =================================================================================================================================
# point metrics
# =================================================================================================================================
POINT_METRICS = ("log_loss", "average_precision", "roc_auc", "brier", "accuracy", "macro_f1", "class1_recall", "mean_prediction")


def point_tables(inputs: Inputs, preds: dict, cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(per-seed metrics, aggregated: seed42 and mean3 with the sd over seeds) for every (task, feature set, model)."""
    per = []
    for (task, fs, model, seed), p in preds.items():
        va = inputs.frames[(task, "validation")]
        m = score_binary(va["y"].to_numpy().astype(int), p)
        per.append({"task": task, "feature_set": fs, "kind": F.FEATURE_SETS[fs]["kind"], "model": model, "seed": seed,
                    "n_features": len(F.FEATURE_SETS[fs]["columns"]), **{k: m[k] for k in ("n",) + POINT_METRICS}})
    per = pd.DataFrame(per)
    agg = []
    for (task, fs, model), g in per.groupby(["task", "feature_set", "model"], sort=False):
        g = g.sort_values("seed", na_position="last")
        first = g.iloc[0]
        base = {"task": task, "feature_set": fs, "kind": first["kind"], "model": model, "n_features": first["n_features"], "n": first["n"], "n_seeds": len(g)}
        s42 = g[g["seed"] == M.MAIN_SEED] if g["seed"].notna().any() else g
        agg.append({**base, "aggregation": "seed42", **{k: float(s42[k].iloc[0]) for k in POINT_METRICS}, **{f"sd_{k}": float("nan") for k in POINT_METRICS}})
        agg.append({**base, "aggregation": "mean3", **{k: float(g[k].mean()) for k in POINT_METRICS},
                    **{f"sd_{k}": (float(g[k].std(ddof=1)) if len(g) > 1 else 0.0) for k in POINT_METRICS}})
    return per, pd.DataFrame(agg)


def constant_baseline(inputs: Inputs, cfg: Config) -> pd.DataFrame:
    rows = []
    for task in cfg.tasks:
        tr, va = inputs.split(task)
        rate = float(tr["y"].mean())
        rows.append({"task": task, "train_base_rate": rate, "validation_base_rate": float(va["y"].mean()),
                     "log_loss": log_loss(va["y"].to_numpy(), np.full(len(va), rate))})
    return pd.DataFrame(rows)


# =================================================================================================================================
# paired bootstrap
# =================================================================================================================================
def task_groups(inputs: Inputs, task: str) -> dict:
    va = inputs.frames[(task, "validation")]
    return {"block": B.sky_blocks(va["pmw_glon_deg"].to_numpy(), va["pmw_glat_deg"].to_numpy(), B.BLOCK_DEG, B.BLOCK_DEG),
            "component": va["component"].to_numpy()}


def run_bootstrap(inputs: Inputs, preds: dict, cfg: Config, agg: pd.DataFrame, progress=log) -> pd.DataFrame:
    """Paired bootstrap of Delta (feature set - full) for every model and feature set, both schemes, seed42 and mean3 statistics."""
    out = []
    idx = {(r.task, r.feature_set, r.model, r.aggregation): r for r in agg.itertuples()}
    for ti, task in enumerate(cfg.tasks):
        va = inputs.frames[(task, "validation")]
        y = va["y"].to_numpy().astype(int)
        groups = task_groups(inputs, task)
        task_index = TASKS.index(task)
        for scheme in B.SCHEMES:
            seed = B.bootstrap_seed(cfg.base_seed, task_index, scheme)
            W = B.make_weights(scheme, groups["block"], groups["component"], cfg.n_boot, seed)
            n_groups = int(len(np.unique(groups[scheme])))
            t0 = time.time()
            cache: Dict[str, dict] = {}

            def draws_of(p):
                k = hashlib.sha1(np.ascontiguousarray(p).tobytes()).hexdigest()
                if k not in cache:
                    cache[k] = B.draw_metrics(y, p, W)
                return cache[k]

            def stat(model, fs, aggregation, metric):
                seeds = cfg.seeds if M.MODELS[model]["seeded"] else (None,)
                use = (seeds[0],) if aggregation == "seed42" else seeds
                return np.mean([draws_of(preds[(task, fs, model, s)])[metric] for s in use], axis=0)

            for model in cfg.models:
                full_draws = {(a, m): stat(model, "full", a, m) for a in ("seed42", "mean3") for m in B.METRICS}
                for fs in cfg.feature_sets:
                    if fs == "full":
                        continue
                    for aggregation in ("seed42", "mean3"):
                        for metric in B.METRICS:
                            d = B.paired_delta(stat(model, fs, aggregation, metric), full_draws[(aggregation, metric)],
                                               idx[(task, fs, model, aggregation)]._asdict()[metric],
                                               idx[(task, "full", model, aggregation)]._asdict()[metric])
                            out.append({"task": task, "scheme": scheme, "model": model, "feature_set": fs, "kind": F.FEATURE_SETS[fs]["kind"],
                                        "aggregation": aggregation, "metric": metric,
                                        "value_set": idx[(task, fs, model, aggregation)]._asdict()[metric],
                                        "value_full": idx[(task, "full", model, aggregation)]._asdict()[metric],
                                        **d, "excludes_zero": bool(d["lo"] > 0 or d["hi"] < 0) if np.isfinite(d["lo"]) else False,
                                        "n_boot": cfg.n_boot, "n_groups": n_groups, "bootstrap_seed": seed})
            progress(f"bootstrap {task}/{scheme}: {n_groups} groups, {cfg.n_boot} replicates, {len(cache)} distinct prediction vectors, "
                     f"{time.time() - t0:.0f}s")
    return pd.DataFrame(out)


# =================================================================================================================================
# grouped permutation importance
# =================================================================================================================================
def permutation_importance(inputs: Inputs, cfg: Config, preds: dict, progress=log) -> pd.DataFrame:
    """Grouped permutation importance of the full models (seed 42) on the validation rows; increase in log loss."""
    rows = []
    units = F.permutation_units()
    plan_models = list(inputs.plan["permutation_importance"]["models"])      # plan revision 5: the model index is the position in the plan's FULL model list
    for task in cfg.tasks:
        tr, va = inputs.split(task)
        y = va["y"].to_numpy().astype(int)
        Xtr, Xva = F.build_frame(tr, "full"), F.build_frame(va, "full")
        for model in cfg.models:
            if model not in plan_models:
                raise InputError(f"{model} is not in the plan's permutation-importance model list {plan_models}")
            mi = plan_models.index(model)                              # fixed: omitting a model (e.g. LightGBM) does not shift the others' draws
            seed = M.MAIN_SEED if M.MODELS[model]["seeded"] else None
            folds = inputs.folds_for(task, tr) if M.MODELS[model]["family"] == "logistic_l2" else None     # all train rows: the pinned folds as in the fits
            fitted, _ = M.fit_model(model, Xtr, tr["y"].to_numpy().astype(int), tr["component"].to_numpy(), seed, cfg.n_jobs, folds=folds)
            p0 = M.predict_pos(fitted, Xva)
            base = log_loss(y, p0)
            cached = preds.get((task, "full", model, seed))
            refit_diff = float(np.max(np.abs(p0 - cached))) if cached is not None else float("nan")
            for ui, (unit, kind, cols) in enumerate(units):
                rng = np.random.default_rng([cfg.base_seed, TASKS.index(task), mi, ui])
                incs = []
                for _ in range(cfg.repeats):
                    perm = rng.permutation(len(Xva))
                    Xp = Xva.copy()
                    Xp[list(cols)] = Xva[list(cols)].to_numpy()[perm]          # one row permutation for every column of the unit
                    incs.append(log_loss(y, M.predict_pos(fitted, Xp)) - base)
                incs = np.asarray(incs)
                rows.append({"task": task, "model": model, "unit": unit, "unit_kind": kind, "n_columns": len(cols), "baseline_log_loss": base,
                             "increase_mean": float(incs.mean()), "increase_sd": float(incs.std(ddof=1)) if len(incs) > 1 else float("nan"),
                             "increase_min": float(incs.min()), "increase_max": float(incs.max()), "repeats": int(cfg.repeats),
                             "refit_vs_cached_max_abs_prob_diff": refit_diff})
            progress(f"permutation {task}/{model}: {len(units)} units x {cfg.repeats} repeats (baseline {base:.4f}, refit vs cache max |dp| {refit_diff:.1e})")
    return pd.DataFrame(rows)


# =================================================================================================================================
# the pre-registered verdict
# =================================================================================================================================
def interval_problem(row) -> str:
    """Plan revision 5.  "" if the paired-bootstrap interval of a decision row is defined and usable; otherwise the reason it is not: non-finite or
    reversed bounds, or fewer finite bootstrap draws than replicates (for log loss every replicate is finite unless a prediction is not)."""
    for c in ("lo", "hi", "n_finite", "n_boot"):
        if c not in row.index:
            raise ValueError(f"decision rule: the difference table has no column {c!r}; the interval cannot be checked")
    lo, hi, nf, nb = row["lo"], row["hi"], row["n_finite"], row["n_boot"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"interval bounds not finite (lo {lo}, hi {hi}; {nf} finite draws of {nb})"
    if lo > hi:
        return f"interval bounds reversed (lo {lo} > hi {hi})"
    if nf != nb:
        return f"only {nf} finite bootstrap draws of {nb}"
    return ""


def decide(deltas: pd.DataFrame, plan: dict, models_run: Sequence[str]) -> pd.DataFrame:
    """Verdict per feature group from the leave-one-group-out rows of the presence task (3-seed-mean log-loss statistic, block scheme).  Plan revision 5:
    a decision model whose block interval is undefined (see `interval_problem`) gives `not_evaluated` with the reason, never a negative verdict."""
    rule = plan["decision_rule"]
    rows = []
    for fs in rule["candidates"]:
        group = fs.replace("drop_group_", "")
        row = {"group": group, "feature_set": fs, "features": ", ".join(F.GROUPS[group])}
        flags_pos, flags_neg, missing, undefined = [], [], [], []
        for model in rule["models"]:
            if model not in models_run:
                missing.append(model)
                continue
            sel = deltas[(deltas.task == rule["task"]) & (deltas.model == model) & (deltas.feature_set == fs) & (deltas.metric == rule["metric"])
                         & (deltas.aggregation == "mean3")]
            b = sel[sel.scheme == "block"]
            c = sel[sel.scheme == "component"]
            if len(b) == 0 and len(c) == 0:
                missing.append(f"{model} / {fs} not run")
                continue
            if len(b) != 1 or len(c) != 1:
                raise ValueError(f"decision rule: expected one block and one component row for {model}/{fs}, got {len(b)}/{len(c)}")
            b, c = b.iloc[0], c.iloc[0]
            tag = "lgbm" if model.startswith("lgbm") else "linear"
            row.update({f"{tag}_delta": b["delta"], f"{tag}_block_lo": b["lo"], f"{tag}_block_hi": b["hi"],
                        f"{tag}_component_lo": c["lo"], f"{tag}_component_hi": c["hi"]})
            flags_pos.append(bool(b["lo"] > 0))
            flags_neg.append(bool(b["hi"] < 0))
            bad = interval_problem(b)
            if bad:
                undefined.append(f"{model} / {fs}: {bad}")
        if missing:
            verdict, why = "not_evaluated", f"not run: {', '.join(missing)}"
        elif undefined:
            verdict, why = "not_evaluated", f"undefined bootstrap interval: {'; '.join(undefined)}"
        elif all(flags_pos):
            verdict, why = "important", "block interval above 0 for both models"
        elif all(flags_neg):
            verdict, why = "removal_improves", "block interval below 0 for both models"
        else:
            verdict, why = "not_important", "block interval contains 0 for at least one model, or the signs differ"
        row.update({"verdict": verdict, "reason": why})
        rows.append(row)
    return pd.DataFrame(rows)


# =================================================================================================================================
# tables, markdown, plots
# =================================================================================================================================
def fmt(v, d=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{d}f}"


def md_cell(x) -> str:
    """A table cell with the vertical bar escaped (plan revision 5: an unescaped bar in a header split it into two cells)."""
    return str(x).replace("|", "\\|").replace("\n", " ")


def md_table(df: pd.DataFrame, cols: Sequence[str], headers: Optional[Sequence[str]] = None, d: int = 4) -> List[str]:
    headers = list(headers) if headers is not None else list(cols)
    if len(headers) != len(cols):
        raise ValueError(f"{len(headers)} headers for {len(cols)} columns")
    lines = ["| " + " | ".join(md_cell(h) for h in headers) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in df.itertuples(index=False):
        rd = r._asdict()
        lines.append("| " + " | ".join(md_cell(fmt(rd[c], d) if isinstance(rd[c], (float, np.floating)) else rd[c]) for c in cols) + " |")
    return lines


def md_table_problems(text: str) -> List[str]:
    """Markdown tables of `text` whose header, delimiter and body rows do not all have the same number of cells (unescaped vertical bars only)."""
    import re as _re
    problems, block = [], []

    def close():
        if block:
            counts = [len(_re.split(r"(?<!\\)\|", ln.strip())) - 2 for ln in block]
            if len(set(counts)) != 1:
                problems.append(f"table starting with {block[0][:60]!r}: cell counts per row {sorted(set(counts))}")
        block.clear()
    for ln in text.split("\n"):
        if ln.lstrip().startswith("|"):
            block.append(ln)
        else:
            close()
    close()
    return problems


def fmt_c(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{float(v):g}"


def gate_c_notes(gate: pd.DataFrame) -> List[str]:
    """Plan revision 5: one sentence per task for the linear model: the C selected for the full set against round 3's C, and the largest per-clump
    probability difference from the saved round-3 prediction.  A different C is called out even when the aggregate log-loss gate passed."""
    out = []
    if "model" not in gate.columns:
        return out
    for r in gate[gate["model"] == "linear_l2_missing_ind"].itertuples():
        sel, ref = getattr(r, "selected_C", None), getattr(r, "round3_selected_C", None)
        try:
            sel, ref = float(sel), float(ref)
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(sel) and np.isfinite(ref)):
            continue
        pdiff = getattr(r, "max_abs_prob_diff_seed42", float("nan"))
        if not np.isclose(sel, ref, rtol=1e-9, atol=0):
            out.append(f"NOTE ({r.task}): the linear model's full-set fit selected C = {sel:g}, round 3 selected C = {ref:g}. The aggregate log-loss gate "
                       f"{'passed' if r.passed else 'failed'} (absolute difference {r.abs_diff:.2e}, tolerance {r.tolerance:.0e}), but the largest per-clump probability "
                       f"difference from round 3 is {fmt(pdiff, 4)}: this run's linear fit is not a bit-reproduction of round 3's, and the linear ablation contrasts use "
                       "C re-selected for every feature set (see the Notes).")
        else:
            out.append(f"({r.task}): the linear model's full-set fit selected the same C as round 3 ({ref:g}); largest per-clump probability difference {fmt(pdiff, 4)}.")
    return out


def ci(row, d=4) -> str:
    return f"{fmt(row['delta'], d)} [{fmt(row['lo'], d)}, {fmt(row['hi'], d)}]"


def delta_wide(deltas: pd.DataFrame, task: str, kinds: Sequence[str], metric: str = "log_loss", aggregation: str = "mean3", scheme: str = "block",
               models: Sequence[str] = M.MODEL_NAMES) -> pd.DataFrame:
    sel = deltas[(deltas.task == task) & (deltas.metric == metric) & (deltas.aggregation == aggregation) & (deltas.scheme == scheme) & (deltas.kind.isin(kinds))]
    rows = []
    for fs in dict.fromkeys(sel["feature_set"]):
        r = {"feature_set": fs}
        for m in models:
            q = sel[(sel.feature_set == fs) & (sel.model == m)]
            r[m] = ci(q.iloc[0]) if len(q) else "n/a"
        rows.append(r)
    return pd.DataFrame(rows)


def write_tables(out_dir: Path, tables: Dict[str, pd.DataFrame], cfg: Optional[Config] = None) -> List[str]:
    """Write each table as CSV.  With `cfg` (carrying the reproduction-gate status) every table with a `model` column gets a
    `reproduction_status` column ("reproduced" / "not reproduced in this environment")."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for name, df in tables.items():
        path = out_dir / f"{name}.csv"
        annotate_status(df, cfg).to_csv(path, index=False, float_format="%.10g")
        names.append(path.name)
    return names


def build_results_md(inputs: Inputs, cfg: Config, run: dict, per: pd.DataFrame, agg: pd.DataFrame, deltas: pd.DataFrame, perm: pd.DataFrame,
                     verdict: pd.DataFrame, gate: pd.DataFrame, const: pd.DataFrame, metas: Optional[dict] = None) -> str:
    plan = inputs.plan
    smoke = cfg.is_smoke(plan)
    L = ["# Catalogue feature ablation: results (validation only)", ""]
    if smoke:
        L += ["**SMOKE RUN: settings differ from plan.json (fewer feature sets / replicates / tasks). Not for interpretation.**", ""]
    if cfg.missing_models(plan):
        L += [f"**INCOMPLETE RUN: not run: {', '.join(cfg.missing_models(plan))}. The pre-registered verdict needs both decision models and is `not_evaluated`.**", ""]
    flagged = sorted((t, m) for (t, m), st in cfg.gate_status.items() if st == STATUS_NOT)
    if flagged:
        L += [f"**WARNING: the reproduction gate is not met for {', '.join(f'{m} ({t})' for t, m in flagged)}. Its rows are flagged "
              f"'{STATUS_NOT}' in every table below and in the CSV files (column `reproduction_status`). Only the decision models "
              "(lgbm_logloss_optimal, linear_l2_missing_ind) can stop a run; the random forest is descriptive only and no verdict uses it.**", ""]
    L += [f"Sample B, cell D, buffer 0, label version v3.2; fit on the train rows, scored on the validation rows. Plan: `plan.json` sha256 `{inputs.plan_sha256}`; "
          f"inputs receipt sha256 `{inputs.receipt_sha256}`.",
          f"Run: {run['started']}; CPU only, {run['environment']['cpu_count']} CPUs, n_jobs {cfg.n_jobs}; "
          f"scikit-learn {run['environment']['versions']['scikit-learn']}, LightGBM {run['environment']['versions']['lightgbm']}, "
          f"numpy {run['environment']['versions']['numpy']}, pandas {run['environment']['versions']['pandas']}.", ""]
    lg = run.get("lightgbm")
    if lg:
        L += [f"LightGBM version record: round 3 used {lg.get('pin')}; installed before this run: {lg.get('installed_before')}; action: {lg.get('action')}; "
              f"installed after: {lg.get('installed_after')}; in use: {lg.get('in_use')}.", ""]
    L += ["## Reproduction gate (full set vs round 3)", ""]
    g = gate.copy()
    g["status"] = np.where(g["passed"], "pass", np.where(g["model"].isin(HARD_GATE_MODELS), "FAIL (stops the run)", "NOT REPRODUCED (warning; forest is descriptive)"))
    for col in ("selected_C", "round3_selected_C", "max_abs_prob_diff_seed42"):
        if col not in g.columns:
            g[col] = np.nan
    g["selected_C"] = [fmt_c(v) for v in g["selected_C"]]
    g["round3_selected_C"] = [fmt_c(v) for v in g["round3_selected_C"]]
    L += ["The run stops only if a decision model (lgbm_logloss_optimal, linear_l2_missing_ind) fails the gate; a random-forest failure is a warning (plan revision 3). "
          "The gate statistic is the aggregate validation log loss. Plan revision 5 adds two reported (not gated) columns: for the linear model the C selected for the full "
          "set next to round 3's C, and for every model the largest per-clump probability difference from the saved round-3 prediction (seed 42).", ""]
    L += md_table(g, ["task", "model", "log_loss_mean3", "round3_mean3", "abs_diff", "tolerance", "matched_environment", "selected_C", "round3_selected_C",
                      "max_abs_prob_diff_seed42", "status"],
                  ["task", "model", "log loss (3-seed mean)", "round 3", "absolute difference", "tolerance", "same library versions", "selected C (full set)",
                   "round-3 C", "max per-clump probability difference (seed 42)", "status"], d=6) + [""]
    notes = gate_c_notes(gate)
    if notes:
        L += [f"- {n}" for n in notes] + [""]
    if run.get("determinism"):
        det = run["determinism"]
        L += [f"CPU determinism (two identical full-set LightGBM fits, seed 42, tasks {', '.join(det.get('tasks', {}))}, n_jobs {det['n_jobs']}): bit-identical = {det['repeat_bit_identical']}."
              + (f" Against 4 threads (round 3): bit-identical = {det['vs_4_threads_bit_identical']}, max |dp| {det['vs_4_threads_max_abs_diff']:.2e}." if "vs_4_threads_bit_identical" in det else ""), ""]
    L += ["## Seed statistics check (measured)", ""]
    chk = run.get("seed_statistic_check")
    if chk:
        for r in chk:
            L += [f"- `{r['model']}` ({r['task']}): over {r['n_feature_sets']} feature sets and {r['n_statistic_comparisons']} comparisons, the seed-42 and 3-seed-mean "
                  f"statistics (log loss, average precision, ROC AUC) differ by at most {r['max_abs_stat_diff_seed42_vs_mean3']:.2e}; the per-clump probability vectors of the "
                  f"{r['n_seeds']} seed(s) differ by at most {r['max_abs_prob_diff_across_seeds']:.2e} (tolerance {r['tolerance']:.0e} for both). Coincide: **{r['coincide']}** "
                  "(plan revision 5: both the statistics and the per-clump probabilities must agree)."]
        not_run = [m for m in M.DECISION_MODELS if m not in cfg.models]
        if not_run:
            L += [f"- {', '.join('`' + m + '`' for m in not_run)}: not run in this run, so not measured."]
        L += [""]
    else:
        L += ["The check was not run.", ""]
    if metas:
        sc = selected_c_table(metas)
        if len(sc):
            L += ["## Linear model: selected C per feature set", "",
                  "C chosen by the inner 5-fold group cross-validation on the train rows of each fit (round 3, full set: "
                  + ", ".join(f"{t} {inputs.reference['tasks'][t]['linear_l2_missing_ind'].get('selected_C')}" for t in cfg.tasks) + "). "
                  "The folds are the round-3 `GroupKFold` split, pinned in the input zip and looked up by clump_id (plan revision 4), so a different "
                  "scikit-learn / numpy version or CPU cannot change them (also in `fit_metadata.csv`). The C of a feature set is chosen by this inner cross-validation on "
                  "the train rows only; the validation rows never select C. Because C is re-selected for every feature set, the linear model's Delta measures the cost of "
                  "removing the features when C can readjust, not the effect of removing them at a fixed C (plan revision 5).", ""]
            L += md_table(sc, list(sc.columns), d=6) + [""]
    L += ["## Pre-registered verdict (presence, validation)", "",
          "Rule: a group is *important* only if the 0.5 degree sky-block paired-bootstrap 95% interval of Delta log loss (leave-that-group-out minus full) "
          "lies above 0 for BOTH `lgbm_logloss_optimal` and `linear_l2_missing_ind`; it is *removal_improves* if it lies below 0 for both; otherwise *not_important*. "
          "The component-cluster interval is secondary and does not enter the verdict. Delta > 0: removing the group hurts.", ""]
    v = verdict.copy()
    for tag in ("lgbm", "linear"):
        if f"{tag}_delta" in v.columns:
            v[f"{tag}_block"] = [f"{fmt(d_, 4)} [{fmt(a, 4)}, {fmt(b, 4)}]" for d_, a, b in zip(v[f"{tag}_delta"], v[f"{tag}_block_lo"], v[f"{tag}_block_hi"])]
            v[f"{tag}_comp"] = [f"[{fmt(a, 4)}, {fmt(b, 4)}]" for a, b in zip(v[f"{tag}_component_lo"], v[f"{tag}_component_hi"])]
    cols = [c for c in ("group", "features", "lgbm_block", "lgbm_comp", "linear_block", "linear_comp", "verdict") if c in v.columns]
    L += md_table(v, cols, [c.replace("_block", " delta [block 95%]").replace("_comp", " [component 95%]") for c in cols]) + [""]
    n_imp = int((verdict["verdict"] == "important").sum())
    L += [f"Groups called important: {n_imp} of {len(verdict)} ({', '.join(verdict[verdict.verdict == 'important'].group) or 'none'}).", ""]
    for r in verdict[verdict["verdict"] == "not_evaluated"].itertuples():
        L += [f"- {r.group}: not_evaluated ({r.reason})"]
    if (verdict["verdict"] == "not_evaluated").any():
        L += [""]

    def section(title, kinds, task="presence", note=None, metric="log_loss", scheme="block"):
        out = [f"## {title}", ""]
        if note:
            out += [note, ""]
        w = delta_wide(deltas, task, kinds, metric=metric, scheme=scheme)
        if len(w):
            out += md_table(w, ["feature_set"] + list(M.MODEL_NAMES), ["feature_set"] + [model_label(cfg, task, m) for m in M.MODEL_NAMES]) + [""]
        return out

    full = agg[(agg.feature_set == "full") & (agg.aggregation == "mean3")]
    L += ["## Full-set validation metrics (3-seed mean)", ""]
    full = full.sort_values(["task", "model"]).copy()
    full["model"] = [model_label(cfg, t, m) for t, m in zip(full["task"], full["model"])]
    L += md_table(full, ["task", "model", "n", "log_loss", "average_precision", "roc_auc", "brier", "accuracy", "macro_f1"]) + [""]
    L += md_table(const, ["task", "train_base_rate", "validation_base_rate", "log_loss"], ["task", "train base rate", "validation base rate", "constant-predictor log loss"]) + [""]
    L += section("Leave-one-group-out, all models (presence; descriptive for the random forest)", ["leave_one_group_out"],
                 note="Delta log loss (feature set minus full), 3-seed mean, with the 0.5 degree sky-block 95% interval.")
    L += section("Leave-one-group-out, component-cluster intervals (presence; secondary scheme)", ["leave_one_group_out"], scheme="component",
                 note="The same differences with the `component`-cluster bootstrap 95% interval (secondary; not in the verdict).")
    L += section("Leave-one-group-out: Delta average precision (presence; descriptive)", ["leave_one_group_out"], metric="average_precision",
                 note="Delta average precision (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; negative: worse without the group.")
    L += section("Leave-one-group-out: Delta ROC AUC (presence; descriptive)", ["leave_one_group_out"], metric="roc_auc",
                 note="Delta ROC AUC (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; negative: worse without the group.")
    L += section("Group-only sets (presence; descriptive)", ["group_only"], note="Delta log loss vs full; positive: worse than the full set.")
    L += section("70 micron controls (presence; descriptive)", ["control_70um"],
                 note="`det70_only`: a single 0/1 detection flag. `full_minus_G3_plus_det70`: the G3 values replaced by that flag. Delta log loss vs full.")
    L += section("Leave-one-feature-out (presence; descriptive)", ["leave_one_feature_out"])
    L += ["## Grouped permutation importance (descriptive)", "",
          f"Increase in validation log loss when a unit is permuted (rows jointly within a group), mean over {cfg.repeats} repeats, full models, seed 42.", ""]
    for task in cfg.tasks:
        pv = perm[perm.task == task].pivot_table(index=["unit", "unit_kind"], columns="model", values="increase_mean", sort=False).reset_index()
        mcols = [m for m in M.MODEL_NAMES if m in pv.columns]
        L += [f"### {task}", ""] + md_table(pv, ["unit", "unit_kind"] + mcols, ["unit", "unit_kind"] + [model_label(cfg, task, m) for m in mcols]) + [""]
    if "binary_class" in cfg.tasks:
        L += ["## Binary class (descriptive only)", ""]
        L += section("Leave-one-group-out, binary class", ["leave_one_group_out"], task="binary_class")[2:]
        L += section("Group-only and 70 micron controls, binary class", ["group_only", "control_70um"], task="binary_class")[2:]
    L += ["## Notes", "",
          "- The intervals reflect the finite validation sample (resampling sky blocks or components); they do not include the variability of the training set, nor the choice of the fixed tree settings or of the linear model's C-selection procedure.",
          "- Tree models (LightGBM `shallow`, random forest `leaf15`) use the fixed round-3 settings for every feature set; nothing is re-tuned, and a set with fewer columns may be disadvantaged by that. "
          "The linear model's PROCEDURE is fixed, not its C: for every feature set C is re-selected by 5-fold group cross-validation on the train rows only (pinned round-3 folds, grid 1e-3 to 1e2); "
          "the validation rows never select C. Its Delta therefore measures the cost of removing the features when C can readjust. A contrast at a fixed C would be a separately specified comparison.",
          "- Whether the seed-42 and 3-seed-mean statistics coincide for the two decision models is measured above (section 'Seed statistics check').",
          "- Leave-one-feature-out, permutation importance, group-only sets, controls, the random forest and every binary-class number are descriptive only.",
          "- Permuting a single flux column breaks its strong correlation with the neighbouring bands (and with the colours built from them); a linear model that relies on those correlations can therefore show a very large permutation increase for one band although the information is shared. Read the permutation tables together with the group-level and leave-one-out tables.", ""]
    return "\n".join(L) + "\n"


OKABE = {"lgbm_logloss_optimal": "#0072B2", "linear_l2_missing_ind": "#D55E00", "rf_logloss_optimal": "#009E73"}
LABEL = {"lgbm_logloss_optimal": "LightGBM (shallow)", "linear_l2_missing_ind": "linear L2 + indicators", "rf_logloss_optimal": "random forest (leaf15)"}


def make_plots(out_dir: Path, cfg: Config, agg: pd.DataFrame, deltas: pd.DataFrame, perm: pd.DataFrame, const: pd.DataFrame) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    models = [m for m in M.MODEL_NAMES if m in cfg.models]

    def lab(m, task):
        return LABEL[m] + (" [NOT REPRODUCED]" if status_of(cfg, task, m) == STATUS_NOT else "")

    def forest(kinds, fname, title, task="presence", figh=None, order=None):
        sel = deltas[(deltas.task == task) & (deltas.metric == "log_loss") & (deltas.aggregation == "mean3") & (deltas.kind.isin(kinds))]
        if not len(sel):
            return
        fsets = list(dict.fromkeys(sel["feature_set"]))
        if order == "delta":
            ref = sel[(sel.model == models[0]) & (sel.scheme == "block")].set_index("feature_set")["delta"]
            fsets = sorted(fsets, key=lambda f: ref.get(f, 0.0))
        fig, ax = plt.subplots(figsize=(8.5, figh or (1.1 + 0.55 * len(fsets))))
        for j, m in enumerate(models):
            off = (j - (len(models) - 1) / 2) * 0.22
            for scheme, alpha, lw in (("component", 0.35, 5), ("block", 1.0, 2)):
                s = sel[(sel.model == m) & (sel.scheme == scheme)].set_index("feature_set")
                y = np.arange(len(fsets)) + off
                d = np.array([s.loc[f, "delta"] if f in s.index else np.nan for f in fsets])
                lo = np.array([s.loc[f, "lo"] if f in s.index else np.nan for f in fsets])
                hi = np.array([s.loc[f, "hi"] if f in s.index else np.nan for f in fsets])
                ax.hlines(y, lo, hi, color=OKABE[m], alpha=alpha, lw=lw)
                if scheme == "block":
                    ax.plot(d, y, "o", color=OKABE[m], label=lab(m, task), ms=5)
        ax.axvline(0, color="0.3", lw=1)
        ax.set_yticks(np.arange(len(fsets)))
        ax.set_yticklabels(fsets, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Delta validation log loss (feature set minus full); > 0: worse without these features")
        ax.set_title(title + "\n(dot: difference; thin line: 0.5 degree sky-block 95% interval; thick pale line: component 95% interval)", fontsize=9)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=130)
        plt.close(fig)
        names.append(fname)

    forest(("leave_one_group_out",), "fig1_leave_one_group_out_presence.png", "Presence: leave one feature group out (3-seed mean)")
    forest(("leave_one_feature_out",), "fig2_leave_one_feature_out_presence.png", "Presence: leave one feature out (descriptive)", order="delta")
    forest(("group_only", "control_70um"), "fig3_group_only_and_70um_controls_presence.png", "Presence: group-only sets and 70 micron controls (descriptive)")
    forest(("leave_one_group_out", "group_only", "control_70um"), "fig3b_groups_and_70um_controls_binary_class.png",
           "Binary class: groups and 70 micron controls (descriptive)", task="binary_class") if "binary_class" in cfg.tasks else None

    for task in cfg.tasks:
        pt = perm[perm.task == task]
        if not len(pt):
            continue
        units = list(dict.fromkeys(pt["unit"]))
        fig, ax = plt.subplots(figsize=(8.5, 1.1 + 0.3 * len(units)))
        for j, m in enumerate(models):
            s = pt[pt.model == m].set_index("unit")
            y = np.arange(len(units)) + (j - (len(models) - 1) / 2) * 0.25
            ax.barh(y, [s.loc[u, "increase_mean"] if u in s.index else np.nan for u in units], height=0.22, color=OKABE[m], label=lab(m, task),
                    xerr=[s.loc[u, "increase_sd"] if u in s.index else 0 for u in units], ecolor="0.3", error_kw={"lw": 0.7})
        ax.set_yticks(np.arange(len(units)))
        ax.set_yticklabels([("[group] " if u in F.GROUP_NAMES else "") + u for u in units], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(f"increase in validation log loss when permuted ({cfg.repeats} repeats, mean +- sd)")
        ax.set_title(f"{task}: grouped permutation importance of the full models (descriptive)", fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fname = f"fig4_permutation_importance_{task}.png"
        fig.savefig(out_dir / fname, dpi=130)
        plt.close(fig)
        names.append(fname)

    # validation log loss of the feature sets (levels, not differences) with the constant predictor
    for task in cfg.tasks:
        a = agg[(agg.task == task) & (agg.aggregation == "mean3") & (agg.kind.isin(["full", "leave_one_group_out", "group_only", "control_70um"]))]
        if not len(a):
            continue
        order = list(dict.fromkeys(a["feature_set"]))
        fig, ax = plt.subplots(figsize=(8.5, 1.1 + 0.4 * len(order)))
        for j, m in enumerate(models):
            s = a[a.model == m].set_index("feature_set")
            ax.plot([s.loc[f, "log_loss"] if f in s.index else np.nan for f in order], np.arange(len(order)) + (j - 1) * 0.12, "o", color=OKABE[m], label=lab(m, task), ms=5)
        c = float(const[const.task == task]["log_loss"].iloc[0])
        ax.axvline(c, color="0.4", ls="--", lw=1)
        ax.text(c, -0.7, " constant (train base rate)", fontsize=7, color="0.3", va="bottom")
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("validation log loss (3-seed mean); lower is better")
        ax.set_title(f"{task}: validation log loss of the group sets", fontsize=10)
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fname = f"fig5_log_loss_levels_{task}.png"
        fig.savefig(out_dir / fname, dpi=130)
        plt.close(fig)
        names.append(fname)
    return names


# =================================================================================================================================
# environment record and packaging
# =================================================================================================================================
def gpu_note() -> str:
    """What `nvidia-smi` reports, if present.  The GPU is only recorded, never used."""
    import shutil
    import subprocess
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "no NVIDIA GPU visible (nvidia-smi not found)"
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        return (out.stdout.strip() or out.stderr.strip() or "nvidia-smi returned nothing") + " (present but NOT used: this run is CPU only)"
    except Exception as e:                                   # pragma: no cover
        return f"nvidia-smi failed: {e}"


def environment_record(n_jobs: int) -> dict:
    import os
    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": M.cpu_count(), "os_cpu_count": os.cpu_count(), "n_jobs": int(n_jobs), "versions": versions(),
            "gpu": gpu_note(), "lightgbm_device_type": "cpu"}


def prepare_output_dir(out_dir, stamp: Optional[str] = None) -> dict:
    """Plan revision 5.  Make `out_dir` a fresh, EMPTY directory that only this execution writes to.  A non-empty directory (left by an earlier execution
    in the same runtime, e.g. one that stopped at the gate) is not packed and not deleted: it is renamed to `<name>.previous_<stamp>` next to it.
    Returns a record for run_record.json (`started_epoch` is the time after which every packed file must have been written)."""
    out_dir = Path(out_dir)
    rec = {"dir": str(out_dir), "moved_aside_to": None}
    if out_dir.exists() and not out_dir.is_dir():
        raise OutputDirError(f"{out_dir} exists and is not a directory")
    if out_dir.exists() and any(out_dir.iterdir()):
        stamp = stamp or time.strftime("%Y%m%dT%H%M%S")
        aside, k = out_dir.with_name(f"{out_dir.name}.previous_{stamp}"), 1
        while aside.exists():
            aside = out_dir.with_name(f"{out_dir.name}.previous_{stamp}_{k}")
            k += 1
        out_dir.rename(aside)
        rec["moved_aside_to"] = str(aside)
        print(f"NOTE: {out_dir} was not empty (an earlier execution wrote there); it was moved to {aside} and is NOT part of this run's archive.", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec["started_epoch"] = time.time()
    return rec


def zip_outputs(out_dir, zip_path, not_before: Optional[float] = None) -> str:
    """Zip every file of `out_dir` (relative names, sorted) into `zip_path`, which must lie outside `out_dir`; returns its SHA-256.  With `not_before`
    (the `started_epoch` of `prepare_output_dir`) a file last modified earlier than that (minus 5 s for coarse file-system clocks) was not written by this
    run and the archive is refused (plan revision 5)."""
    out_dir, zip_path = Path(out_dir).resolve(), Path(zip_path).resolve()
    if out_dir in zip_path.parents:
        raise ValueError("the zip must be written outside the directory it packs")
    files = [p for p in sorted(out_dir.rglob("*")) if p.is_file()]
    if not_before is not None:
        stale = [p.relative_to(out_dir).as_posix() for p in files if p.stat().st_mtime < float(not_before) - 5.0]
        if stale:
            raise OutputDirError(f"{len(stale)} file(s) in {out_dir} were not written by this run (older than its start): {stale[:5]}; nothing was packed")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(out_dir).as_posix())
    return sha256_file(zip_path)


# =================================================================================================================================
# early compatibility check and smoke configuration
# =================================================================================================================================
def compat_smoke(inputs: Inputs, cfg: Config, progress=log) -> None:
    """Fit every model family once on a few hundred train rows (not cached, not reported) so that an incompatible library version fails
    in seconds with a clear message instead of in the middle of the run."""
    tr, va = inputs.split("presence")
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(tr), size=min(900, len(tr)), replace=False))
    sub = tr.iloc[pick]
    for model in cfg.models:
        try:
            Xs, Xv = F.build_frame(sub, "full"), F.build_frame(va, "full")
            # a row subset: the linear model gets the pinned folds of THESE rows, looked up by clump_id (no GroupKFold; all 5 folds must occur in the subset)
            folds = inputs.folds_for("presence", sub) if M.MODELS[model]["family"] == "logistic_l2" else None
            fitted, _ = M.fit_model(model, Xs, sub["y"].to_numpy().astype(int), sub["component"].to_numpy(), M.MAIN_SEED, cfg.n_jobs, folds=folds)
            p = M.predict_pos(fitted, Xv)
            if p.shape != (len(va),) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                raise RuntimeError("probabilities are not finite numbers in [0, 1]")
        except Exception as e:
            raise RuntimeError(f"COMPATIBILITY CHECK FAILED for {model} with library versions {versions()}: {type(e).__name__}: {e}") from e
    progress(f"compatibility check passed for {', '.join(cfg.models)}")


SMOKE_FEATURE_SETS = ("full",) + tuple(f"drop_group_{g}" for g in F.GROUP_NAMES) + ("only_group_G3_70um", "det70_only", "drop_feat_mass")


def smoke_config(cfg: Config) -> Config:
    """A much smaller configuration for plumbing tests; every output of such a run says SMOKE."""
    return Config(tasks=cfg.tasks, feature_sets=tuple(f for f in SMOKE_FEATURE_SETS if f in F.FEATURE_SETS), models=cfg.models, seeds=cfg.seeds,
                  n_boot=50, repeats=2, base_seed=cfg.base_seed, n_jobs=cfg.n_jobs)


def predictions_frame(inputs: Inputs, preds: dict, task: str, cfg: Optional[Config] = None) -> pd.DataFrame:
    """All validation probabilities of a task in one wide table (one column per fit); the columns of a model that did not reproduce round 3
    in this environment (see `set_gate_status`) carry the suffix `__NOT_REPRODUCED`."""
    va = inputs.frames[(task, "validation")]
    cols = {"clump_id": va["clump_id"].to_numpy(), "y": va["y"].to_numpy()}
    for (t, fs, model, seed), p in sorted(preds.items(), key=lambda kv: str(kv[0])):
        if t == task:
            cols[fit_key(t, fs, model, seed)[len(task) + 2:] + ("__NOT_REPRODUCED" if status_of(cfg, t, model) == STATUS_NOT else "")] = p
    return pd.DataFrame(cols)


def run_mode(cfg: Config, plan: dict) -> str:
    """"smoke" if any setting differs from the plan (fewer feature sets / replicates / repeats / tasks / seeds), else "production"."""
    return "smoke" if cfg.is_smoke(plan) else "production"


def verdict_filename(task: str, cfg: Config, plan: dict) -> str:
    """Plan revision 5: a smoke run's verdict never carries the production name."""
    return f"{'SMOKE_' if run_mode(cfg, plan) == 'smoke' else ''}verdict_{task}.csv"


def verdict_export(verdict: pd.DataFrame, cfg: Config, plan: dict) -> pd.DataFrame:
    """The decision table with the columns that identify the run: `run_mode` (production / smoke) and `n_boot` (bootstrap replicates actually used)."""
    out = verdict.copy()
    out["run_mode"] = run_mode(cfg, plan)
    out["n_boot"] = int(cfg.n_boot)
    return out


def write_verdict(out_dir: Path, verdict: pd.DataFrame, cfg: Config, plan: dict, task: str = "presence") -> str:
    """Write the verdict CSV (`verdict_<task>.csv`, or `SMOKE_verdict_<task>.csv` for a smoke run) with `run_mode` and `n_boot`; returns the file name."""
    name = verdict_filename(task, cfg, plan)
    out_dir.mkdir(parents=True, exist_ok=True)
    verdict_export(verdict, cfg, plan).to_csv(out_dir / name, index=False, float_format="%.10g")
    return name


def fit_metadata_table(metas: dict) -> pd.DataFrame:
    rows = []
    for (task, fs, model, seed), m in metas.items():
        rows.append({"task": task, "feature_set": fs, "model": model, "seed": seed, "n_train": m.get("n_train"), "n_features": len(m.get("columns", [])),
                     "selected_C": m.get("selected_C"), "indicator_columns": ",".join(m.get("indicator_columns", []) or []),
                     "seconds": m.get("seconds"), "n_jobs": m.get("n_jobs")})
    return pd.DataFrame(rows)
