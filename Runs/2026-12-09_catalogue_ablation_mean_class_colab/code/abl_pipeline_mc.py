#!/usr/bin/env python3
"""Pipeline of the mean-class catalogue feature ablation: input verification, fits with a per-fit cache, reproduction gate, point metrics,
paired bootstrap, grouped permutation importance, the pre-registered verdict, tables and plots.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5), 2026-12-09; see README.md.
Revision 2 (2026-12-10; Claude Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort requested xhigh, not verified; supervised by the
Claude Code primary assistant, claude-opus-5-5), in response to the independent Codex audit `Reviews/2026-12-10_codex_catalogue_ablation_code_audit.md`;
no scientific setting changed: `prepare_output_dir` / `zip_outputs(not_before=...)` (own, fresh output directory; only this run's files are packed),
`write_verdict` (smoke verdicts under a distinct name, `run_mode` and `n_boot` columns), `decide` returns `not_evaluated` for an undefined interval,
`check_predictions` (finite predictions in [1, 2] at fit time and on cache read), the permutation seed uses the plan's fixed model index, and markdown
tables escape vertical bars (the gate headers no longer contain `|`).  The seed check already required the per-clump predictions of the seeds to coincide.  Structure and many functions follow `abl_pipeline.py` of the sibling
run `Runs/2026-12-09_catalogue_ablation_colab/` (presence / binary class); here there is one task (mean class, regression), two models (the round-2
LightGBM and random-forest regressors) and the RMSE as primary metric.

Everything is validation-only (fit on the train rows of the zip, score the validation rows) and CPU-only.  The notebook
`Catalogue_MeanClass_Ablation.ipynb` calls these functions stage by stage; `tests/` exercise them on synthetic data (and, for the full-set random
forest only, on the real inputs).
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
import abl_metrics_mc as R
import abl_models_mc as M
from tfc_features import BASE_FEATURES, assert_no_forbidden

TASK = "mean_class"
PARTITIONS = ("train", "validation")
DATA_COLUMNS = ("clump_id", "partition", "y", "component") + tuple(BASE_FEATURES) + ("pmw_glon_deg", "pmw_glat_deg")
REF_PRED_COLUMNS = {"lgbm_regressor": "lgbm_regressor__round2_cuda", "rf_regressor": "rf_regressor__round2"}
# a name that carries the held-out marker as a whole token (e.g. `x_<marker>.csv`, `<marker>_buffer_0arcmin.csv`)
_HELD = "te" + "st"
HELD_OUT_NAME = re.compile(rf"(^|[_\-./])({_HELD}|frozen_{_HELD})([_\-./]|$)", re.IGNORECASE)
ALLOWED_ZIP_NAMES = re.compile(r"^(receipt\.json|plan\.json|data/mean_class_(train|validation)\.csv|"
                               r"reference/round2_reference\.json|reference/round2_full_validation_predictions\.csv|code/[A-Za-z0-9_]+\.py)$")
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "matplotlib", "joblib", "threadpoolctl")


class InputError(RuntimeError):
    """The input zip is not what the receipt says (or holds something it must not hold)."""


class GateFailure(RuntimeError):
    """The full feature set does not reproduce the round-2 validation RMSE (or a determinism / seed check failed)."""


class OutputDirError(RuntimeError):
    """The output directory (or the archive made from it) holds something this run did not write (plan revision 2)."""


class PredictionError(RuntimeError):
    """A fit, or a fit read back from the cache, gave predictions that are not finite numbers in [1, 2] (plan revision 2)."""


def check_predictions(p, what: str, n_expected: Optional[int] = None) -> np.ndarray:
    """Plan revision 2.  Refuse predictions that are not a finite vector in [1, 2] (of the expected length): a NaN would silently turn a bootstrap
    interval into NaN.  Called when a fit is made and when a fit is read back from the cache."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 1 or (n_expected is not None and arr.shape[0] != n_expected):
        raise PredictionError(f"{what}: predictions have shape {arr.shape}, expected ({n_expected},)")
    bad = ~np.isfinite(arr)
    if bad.any():
        raise PredictionError(f"{what}: {int(bad.sum())} of {arr.size} predictions are not finite")
    if arr.min() < 1.0 or arr.max() > 2.0:
        raise PredictionError(f"{what}: predictions outside [1, 2] (min {arr.min()!r}, max {arr.max()!r})")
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
    frames: Dict[str, pd.DataFrame]
    plan_sha256: str
    receipt_sha256: str
    code_sha256: Dict[str, str] = field(default_factory=dict)

    def split(self):
        return self.frames["train"], self.frames["validation"]

    @property
    def train_mean(self) -> float:
        return float(self.frames["train"]["y"].mean())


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


def load_inputs(inputs_dir) -> Inputs:
    """Deep check of an EXTRACTED zip directory and load it: hashes of every file, plan hash, train / validation rows only, cohort counts,
    columns, labels in [1, 2], positions, no forbidden predictor column, reference predictions aligned with the validation rows."""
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
    if receipt["sample"] != "B" or receipt["cell"] != "D" or receipt["buffer_arcmin"] != 0 or receipt["task"] != TASK:
        raise InputError("the inputs are not sample B / cell D / buffer 0 / mean class")
    code_sha = {}
    for name, rec in receipt["vendored_code"].items():
        code_sha[name] = sha256_file(d / name)
        if code_sha[name] != rec["sha256"]:
            raise InputError(f"vendored {name} differs from the receipt")
    frames = {}
    for part in PARTITIONS:
        path = d / "data" / f"{TASK}_{part}.csv"
        if HELD_OUT_NAME.search(path.name):
            raise InputError(f"refusing {path.name}")
        df = pd.read_csv(path, dtype={"clump_id": str, "component": str}, float_precision="round_trip")
        if tuple(df.columns) != DATA_COLUMNS:
            raise InputError(f"{path.name}: columns {list(df.columns)} differ from the expected {list(DATA_COLUMNS)}")
        assert_no_forbidden(df.columns, path.name)
        if set(df["partition"]) != {part}:
            raise InputError(f"{path.name}: partition values {sorted(set(df['partition']))}, expected only {part!r}")
        want = plan["scope"]["cohort_rows"][TASK][part]
        if len(df) != want or receipt["cohort"][f"{TASK}/{part}"]["rows"] != want:
            raise InputError(f"{path.name}: {len(df)} rows, the plan says {want}")
        y = df["y"].to_numpy(dtype=np.float64)
        if not (np.isfinite(y).all() and (y >= 1.0).all() and (y <= 2.0).all()):
            raise InputError(f"{path.name}: labels are not finite values in [1, 2]")
        if df["clump_id"].duplicated().any():
            raise InputError(f"{path.name}: duplicate clump_id")
        if not np.isfinite(df[["pmw_glon_deg", "pmw_glat_deg"]].to_numpy()).all():
            raise InputError(f"{path.name}: a clump has no (finite) position")
        frames[part] = df
    tr, va = frames["train"], frames["validation"]
    if set(tr["clump_id"]) & set(va["clump_id"]) or set(tr["component"]) & set(va["component"]):
        raise InputError("train and validation share a clump or a component")
    want_mean = plan["scope"]["cohort_checks"]["train_mean_y"]
    if abs(float(tr["y"].mean()) - want_mean) > 1e-12:
        raise InputError(f"train mean of y is {tr['y'].mean()!r}, the plan says {want_mean!r}")
    reference = json.loads((d / "reference" / "round2_reference.json").read_text())
    ref_preds = pd.read_csv(d / "reference" / "round2_full_validation_predictions.csv", dtype={"clump_id": str}, float_precision="round_trip")
    if not np.array_equal(ref_preds["clump_id"].to_numpy(), va["clump_id"].to_numpy()) or not np.array_equal(ref_preds["y"].to_numpy(), va["y"].to_numpy()):
        raise InputError("round-2 reference predictions are not aligned with the validation rows")
    for col in REF_PRED_COLUMNS.values():
        if col not in ref_preds.columns:
            raise InputError(f"round-2 reference predictions lack the column {col}")
    return Inputs(root=d, plan=plan, receipt=receipt, reference=reference, ref_preds=ref_preds, frames=frames,
                  plan_sha256=plan_sha, receipt_sha256=sha256_file(d / "receipt.json"), code_sha256=code_sha)


# =================================================================================================================================
# configuration
# =================================================================================================================================
@dataclass
class Config:
    """The plan's values; a smaller `feature_sets` / `n_boot` / `repeats` is a SMOKE run (flagged in every output)."""
    feature_sets: Tuple[str, ...] = F.FEATURE_SET_NAMES
    models: Tuple[str, ...] = M.MODEL_NAMES
    seeds: Tuple[int, ...] = M.SEEDS
    n_boot: int = 2000
    repeats: int = 20
    base_seed: int = 20261209
    n_jobs: int = 1

    def is_smoke(self, plan: dict) -> bool:
        """True if any setting differs from the plan (feature sets; seeds; replicates, repeats, base seed).  A missing model is not a smoke
        setting: it is reported as an incomplete run (`missing_models`)."""
        return (set(self.feature_sets) != set(plan["feature_sets"]) or self.n_boot != plan["bootstrap"]["n_boot"]
                or self.repeats != plan["permutation_importance"]["repeats"] or tuple(self.seeds) != tuple(plan["seeds"])
                or self.base_seed != plan["bootstrap"]["base_seed"])

    def missing_models(self, plan: dict) -> list:
        return [m for m in plan["models"] if m not in self.models]


def config_from_plan(plan: dict, n_jobs: int, models: Optional[Sequence[str]] = None) -> Config:
    """The plan's settings, in the code's canonical order (`full` first, so the reproduction gate can run before everything else)."""
    fsets = tuple(n for n in F.FEATURE_SET_NAMES if n in plan["feature_sets"])
    if set(fsets) != set(plan["feature_sets"]):
        raise InputError("plan.json names feature sets this code does not define")
    allowed = [m for m in M.MODEL_NAMES if m in plan["models"]]
    return Config(feature_sets=fsets, models=tuple(m for m in (models or allowed)), seeds=tuple(plan["seeds"]),
                  n_boot=int(plan["bootstrap"]["n_boot"]), repeats=int(plan["permutation_importance"]["repeats"]),
                  base_seed=int(plan["bootstrap"]["base_seed"]), n_jobs=int(n_jobs))


# =================================================================================================================================
# fits and the per-fit cache
# =================================================================================================================================
def fit_key(fs: str, model: str, seed) -> str:
    return f"{fs}__{model}__{'NA' if seed is None else int(seed)}"


class FitCache:
    """One .npz per fit (validation predictions + a json metadata string) so that a stopped run resumes.  The directory name carries the plan and
    receipt hashes; a cache written under other library versions is refused (set `allow_env_change` to override)."""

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


def fit_predict(inputs: Inputs, fs: str, model: str, seed, n_jobs: int):
    """Fit one (feature set, model, seed) on the train rows and return (validation predictions clipped to [1, 2], metadata)."""
    tr, va = inputs.split()
    Xtr, Xva = F.build_frame(tr, fs), F.build_frame(va, fs)
    t0 = time.time()
    fitted, meta = M.fit_model(model, Xtr, tr["y"].to_numpy(), tr["component"].to_numpy(), seed, n_jobs)
    p, n_clipped = M.predict(fitted, Xva)
    check_predictions(p, fit_key(fs, model, seed), len(va))                          # plan revision 2: finite numbers in [1, 2], before anything is cached
    meta = {**meta, "feature_set": fs, "model": model, "n_train": int(len(tr)), "n_val": int(len(va)), "n_clipped": n_clipped,
            "columns": list(Xtr.columns), "seconds": round(time.time() - t0, 3), "n_jobs": int(n_jobs)}
    return p, meta


def job_list(cfg: Config, fs_names=None, models=None) -> list:
    jobs = []
    for fs in (fs_names or cfg.feature_sets):
        for model in (models or cfg.models):
            for seed in (cfg.seeds if M.MODELS[model]["seeded"] else (None,)):
                jobs.append((fs, model, seed))
    return jobs


def run_fits(inputs: Inputs, cfg: Config, cache: FitCache, jobs: Optional[list] = None, preds: Optional[dict] = None,
             progress=log, label: str = "fits", metas: Optional[dict] = None) -> dict:
    """Run (or load from the cache) every job; returns {(feature set, model, seed): predictions}.  `preds` (and `metas`, the fit metadata by the
    same key) are extended in place."""
    preds = {} if preds is None else preds
    metas = {} if metas is None else metas
    jobs = job_list(cfg) if jobs is None else jobs
    todo = [j for j in jobs if j not in preds]
    t_start, n_new, secs_new = time.time(), 0, 0.0
    for i, (fs, model, seed) in enumerate(todo, 1):
        key = fit_key(fs, model, seed)
        hit = cache.get(key)
        t0 = time.time()
        if hit is not None:
            p, meta = hit
            check_predictions(p, f"{key} (read from the cache)", len(inputs.frames["validation"]))
            tag = "cached"
        else:
            p, meta = fit_predict(inputs, fs, model, seed, cfg.n_jobs)
            cache.put(key, p, meta)
            tag = f"{time.time() - t0:6.1f}s"
            n_new += 1
            secs_new += time.time() - t0
        preds[(fs, model, seed)] = p
        metas[(fs, model, seed)] = meta
        if i == 1 or i % 10 == 0 or i == len(todo) or tag != "cached":
            eta = f" eta {secs_new / n_new * (len(todo) - i) / 60:4.1f} min" if n_new else ""
            progress(f"[{label} {i}/{len(todo)}] {key} {tag}{eta}")
    progress(f"{label}: {len(todo)} fits ({n_new} new, {len(todo) - n_new} from cache) in {(time.time() - t_start) / 60:.1f} min")
    return preds


# =================================================================================================================================
# reproduction gate
# =================================================================================================================================
STATUS_OK = "reproduced"
STATUS_FAIL = "FAILED: stops the run"
HARD_GATE_MODELS = M.DECISION_MODELS            # a failure of any of these models stops the run (both models are decision models)


def matched_environment(model: str, plan: dict, vers: dict) -> bool:
    want = plan["reproduction_gate"]["matched_environment"][model]
    return all(vers.get(k) == v for k, v in want.items())


def gate_table(inputs: Inputs, preds: dict, cfg: Config, vers: Optional[dict] = None) -> pd.DataFrame:
    """Compare the full-set validation RMSE (seed 42) of every model run with the round-2 reference of plan.json; the 3-seed mean and the
    prediction-level differences against the saved round-2 predictions are reported, not gated."""
    vers = vers or versions()
    g = inputs.plan["reproduction_gate"]
    va = inputs.frames["validation"]
    y = va["y"].to_numpy(dtype=np.float64)
    c = inputs.train_mean
    rows = []
    for model in cfg.models:
        seeds = cfg.seeds if M.MODELS[model]["seeded"] else (None,)
        vals = {s: R.score_regression(y, preds[("full", model, s)], c) for s in seeds}
        s42 = vals[M.MAIN_SEED]
        mean3 = float(np.mean([v["rmse"] for v in vals.values()]))
        ref = g["reference"][model]
        matched = matched_environment(model, inputs.plan, vers)
        tol = g["tolerance_abs_matched_environment"][model] if matched else g["tolerance_abs"][model]
        diff = s42["rmse"] - ref["rmse"]
        p42 = preds[("full", model, M.MAIN_SEED)]
        rp = inputs.ref_preds[REF_PRED_COLUMNS[model]].to_numpy(dtype=np.float64)
        corr = float(np.corrcoef(p42, rp)[0, 1]) if np.std(p42) > 0 and np.std(rp) > 0 else float("nan")
        rows.append({"model": model, "rmse_seed42": s42["rmse"], "round2_rmse": ref["rmse"], "diff": diff, "abs_diff": abs(diff), "tolerance": tol,
                     "matched_environment": matched, "rmse_mean3": mean3, "mae_seed42": s42["mae"], "round2_mae": ref["mae"],
                     "max_abs_pred_diff": float(np.max(np.abs(p42 - rp))), "mean_abs_pred_diff": float(np.mean(np.abs(p42 - rp))),
                     "pred_correlation": corr, "passed": bool(abs(diff) <= tol), "hard_stop": model in HARD_GATE_MODELS})
    out = pd.DataFrame(rows)
    out["status"] = np.where(out["passed"], STATUS_OK, np.where(out["hard_stop"], STATUS_FAIL, "not reproduced (warning)"))
    return out


def raise_if_gate_failed(table: pd.DataFrame) -> str:
    """A gate failure of a decision model stops the run.  A failure of a model that is not in `HARD_GATE_MODELS` (none exists in this run) would
    return, and print, a loud warning instead.  Returns the warning text ("" if there is none)."""
    hard_mask = table["model"].isin(HARD_GATE_MODELS)
    bad = table[(~table["passed"]) & hard_mask]
    if len(bad):
        lines = [f"  {r.model}: full-set validation RMSE {r.rmse_seed42:.6f} (seed 42) vs round 2 {r.round2_rmse:.6f} "
                 f"(|diff| {r.abs_diff:.2e} > tolerance {r.tolerance:.0e}{', matched environment' if r.matched_environment else ''})"
                 for r in bad.itertuples()]
        raise GateFailure("REPRODUCTION GATE FAILED: the full feature set does not reproduce the round-2 validation RMSE of a decision model.\n"
                          + "\n".join(lines) + "\nNo ablation result is produced. Check the library versions (see the version record), the input zip and "
                          "the notebook; do not interpret anything below this cell.")
    soft = table[(~table["passed"]) & ~hard_mask]
    if not len(soft):
        return ""
    lines = [f"  {r.model}: full-set validation RMSE {r.rmse_seed42:.6f} vs round 2 {r.round2_rmse:.6f} (|diff| {r.abs_diff:.2e} > tolerance {r.tolerance:.0e})"
             for r in soft.itertuples()]
    text = "!" * 100 + "\nWARNING: THE REPRODUCTION GATE IS NOT MET FOR A DESCRIPTIVE MODEL (the run continues).\n" + "\n".join(lines) + "\n" + "!" * 100
    print(text, flush=True)
    return text


SEED_CHECK_METRICS = ("rmse", "mae", "r2_vs_constant")
EXPECTED_TO_COINCIDE = {"lgbm_regressor": True, "rf_regressor": False}      # LightGBM has no bagging; the forest is seeded by design


def seed_statistics_check(preds: dict, agg: pd.DataFrame, cfg: Config, tol: float = 1e-12) -> pd.DataFrame:
    """Measured, over every feature set: the largest difference between the prediction vectors of the three seeds and between the
    seed-42 and the 3-seed-mean value of RMSE, MAE and R^2.  For LightGBM (CPU, deterministic, no bagging) the plan expects them to coincide and the
    run stops if they do not; for the forest the seeds differ by design and the numbers are only recorded."""
    rows = []
    for model in cfg.models:
        seeds = cfg.seeds if M.MODELS[model]["seeded"] else (None,)
        pdiff, nfs = 0.0, 0
        for fs in cfg.feature_sets:
            base = preds.get((fs, model, seeds[0]))
            if base is None:
                continue
            nfs += 1
            for sd in seeds[1:]:
                pdiff = max(pdiff, float(np.max(np.abs(preds[(fs, model, sd)] - base))))
        a = agg[agg["model"] == model]
        sdiff, ncmp = 0.0, 0
        for metric in SEED_CHECK_METRICS:
            s42 = a[a["aggregation"] == "seed42"].set_index("feature_set")[metric]
            m3 = a[a["aggregation"] == "mean3"].set_index("feature_set")[metric]
            common = s42.index.intersection(m3.index)
            ncmp += len(common)
            if len(common):
                sdiff = max(sdiff, float(np.abs(s42[common] - m3[common]).max()))
        rows.append({"model": model, "n_feature_sets": nfs, "n_seeds": len(seeds), "n_statistic_comparisons": ncmp,
                     "max_abs_pred_diff_across_seeds": pdiff, "max_abs_stat_diff_seed42_vs_mean3": sdiff, "tolerance": tol,
                     "expected_to_coincide": EXPECTED_TO_COINCIDE[model], "coincide": bool(sdiff <= tol and pdiff <= tol and ncmp > 0)})
    return pd.DataFrame(rows)


def assert_seed_statistics(check: pd.DataFrame) -> None:
    bad = check[check["expected_to_coincide"] & ~check["coincide"]]
    if len(bad):
        lines = [f"  {r.model}: seed-42 and 3-seed-mean statistics differ by {r.max_abs_stat_diff_seed42_vs_mean3:.3e} "
                 f"(predictions across seeds differ by {r.max_abs_pred_diff_across_seeds:.3e})" for r in bad.itertuples()]
        raise GateFailure("SEED CHECK FAILED: the plan states that the three seeds of the CPU LightGBM regressor give one model, "
                          "but they do not in this environment.\n" + "\n".join(lines) + "\nA seed-dependent LightGBM would contradict round 2 "
                          "(no bagging; its three seeds agree to 6e-11); look at the version record before interpreting anything.")


def lightgbm_determinism_check(inputs: Inputs, cfg: Config, progress=log) -> dict:
    """Two identical full-set LightGBM fits (seed 42) must be bit-identical (the CPU repeat check); the fit is also repeated with 4 threads and
    compared, which is recorded (with deterministic=True the thread count should not matter)."""
    p1, m1 = fit_predict(inputs, "full", "lgbm_regressor", M.MAIN_SEED, cfg.n_jobs)
    p2, _ = fit_predict(inputs, "full", "lgbm_regressor", M.MAIN_SEED, cfg.n_jobs)
    out = {"n_jobs": cfg.n_jobs, "repeat_bit_identical": bool(np.array_equal(p1, p2)), "repeat_max_abs_diff": float(np.max(np.abs(p1 - p2))),
           "parameters": m1["parameters"]}
    if cfg.n_jobs != 4:
        p4, _ = fit_predict(inputs, "full", "lgbm_regressor", M.MAIN_SEED, 4)
        out.update(vs_4_threads_bit_identical=bool(np.array_equal(p1, p4)), vs_4_threads_max_abs_diff=float(np.max(np.abs(p1 - p4))))
    progress(f"LightGBM determinism: repeat bit-identical = {out['repeat_bit_identical']} (n_jobs {cfg.n_jobs})"
             + (f"; vs 4 threads bit-identical = {out['vs_4_threads_bit_identical']} (max diff {out['vs_4_threads_max_abs_diff']:.2e})"
                if "vs_4_threads_bit_identical" in out else ""))
    if not out["repeat_bit_identical"]:
        raise GateFailure("CPU DETERMINISM CHECK FAILED: two identical full-set LightGBM fits differ (max abs prediction difference "
                          f"{out['repeat_max_abs_diff']:.3e}). deterministic=True / force_col_wise=True did not give reproducible fits on this runtime.")
    return out


# =================================================================================================================================
# point metrics
# =================================================================================================================================
def point_tables(inputs: Inputs, preds: dict, cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(per-seed metrics, aggregated: seed42 and mean3 with the sd over seeds) for every (feature set, model)."""
    va = inputs.frames["validation"]
    y = va["y"].to_numpy(dtype=np.float64)
    c = inputs.train_mean
    per = []
    for (fs, model, seed), p in preds.items():
        m = R.score_regression(y, p, c)
        per.append({"feature_set": fs, "kind": F.FEATURE_SETS[fs]["kind"], "model": model, "seed": seed,
                    "n_features": len(F.FEATURE_SETS[fs]["columns"]), **{k: m[k] for k in ("n",) + R.POINT_METRICS}})
    per = pd.DataFrame(per)
    agg = []
    for (fs, model), g in per.groupby(["feature_set", "model"], sort=False):
        g = g.sort_values("seed", na_position="last")
        first = g.iloc[0]
        base = {"feature_set": fs, "kind": first["kind"], "model": model, "n_features": first["n_features"], "n": first["n"], "n_seeds": len(g)}
        s42 = g[g["seed"] == M.MAIN_SEED] if g["seed"].notna().any() else g
        agg.append({**base, "aggregation": "seed42", **{k: float(s42[k].iloc[0]) for k in R.POINT_METRICS}, **{f"sd_{k}": float("nan") for k in R.POINT_METRICS}})
        agg.append({**base, "aggregation": "mean3", **{k: float(g[k].mean()) for k in R.POINT_METRICS},
                    **{f"sd_{k}": (float(g[k].std(ddof=1)) if len(g) > 1 else 0.0) for k in R.POINT_METRICS}})
    return per, pd.DataFrame(agg)


def constant_baseline(inputs: Inputs) -> pd.DataFrame:
    """The constant predictor (train mean of y) on the validation rows."""
    tr, va = inputs.split()
    c = float(tr["y"].mean())
    s = R.constant_scores(va["y"].to_numpy(), c)
    return pd.DataFrame([{"train_mean": c, "validation_mean": float(va["y"].mean()), "validation_sd": float(va["y"].std(ddof=0)),
                          "rmse": s["rmse"], "mae": s["mae"], "n_validation": int(len(va))}])


# =================================================================================================================================
# paired bootstrap
# =================================================================================================================================
def validation_groups(inputs: Inputs) -> dict:
    va = inputs.frames["validation"]
    return {"block": B.sky_blocks(va["pmw_glon_deg"].to_numpy(), va["pmw_glat_deg"].to_numpy(), B.BLOCK_DEG, B.BLOCK_DEG),
            "component": va["component"].to_numpy()}


def run_bootstrap(inputs: Inputs, preds: dict, cfg: Config, agg: pd.DataFrame, progress=log) -> pd.DataFrame:
    """Paired bootstrap of Delta (feature set - full) for every model and feature set, both schemes, seed42 and mean3 statistics, RMSE (primary),
    MAE and R^2 against the constant."""
    out = []
    idx = {(r.feature_set, r.model, r.aggregation): r for r in agg.itertuples()}
    va = inputs.frames["validation"]
    y = va["y"].to_numpy(dtype=np.float64)
    c = inputs.train_mean
    groups = validation_groups(inputs)
    for scheme in B.SCHEMES:
        seed = B.bootstrap_seed(cfg.base_seed, 0, scheme)
        W = B.make_weights(scheme, groups["block"], groups["component"], cfg.n_boot, seed)
        n_groups = int(len(np.unique(groups[scheme])))
        t0 = time.time()
        cache: Dict[str, dict] = {}

        def draws_of(p):
            k = hashlib.sha1(np.ascontiguousarray(p).tobytes()).hexdigest()
            if k not in cache:
                cache[k] = R.draw_metrics(y, p, c, W)
            return cache[k]

        def stat(model, fs, aggregation, metric):
            seeds = cfg.seeds if M.MODELS[model]["seeded"] else (None,)
            use = (seeds[0],) if aggregation == "seed42" else seeds
            return np.mean([draws_of(preds[(fs, model, s)])[metric] for s in use], axis=0)

        for model in cfg.models:
            full_draws = {(a, m): stat(model, "full", a, m) for a in ("seed42", "mean3") for m in R.METRICS}
            for fs in cfg.feature_sets:
                if fs == "full":
                    continue
                for aggregation in ("seed42", "mean3"):
                    for metric in R.METRICS:
                        r_set, r_full = idx[(fs, model, aggregation)]._asdict(), idx[("full", model, aggregation)]._asdict()
                        d = B.paired_delta(stat(model, fs, aggregation, metric), full_draws[(aggregation, metric)], r_set[metric], r_full[metric])
                        out.append({"scheme": scheme, "model": model, "feature_set": fs, "kind": F.FEATURE_SETS[fs]["kind"], "aggregation": aggregation,
                                    "metric": metric, "value_set": r_set[metric], "value_full": r_full[metric], **d,
                                    "excludes_zero": bool(d["lo"] > 0 or d["hi"] < 0) if np.isfinite(d["lo"]) else False,
                                    "n_boot": cfg.n_boot, "n_groups": n_groups, "bootstrap_seed": seed})
        progress(f"bootstrap {scheme}: {n_groups} groups, {cfg.n_boot} replicates, {len(cache)} distinct prediction vectors, {time.time() - t0:.0f}s")
    return pd.DataFrame(out)


# =================================================================================================================================
# grouped permutation importance
# =================================================================================================================================
def permutation_importance(inputs: Inputs, cfg: Config, preds: dict, progress=log) -> pd.DataFrame:
    """Grouped permutation importance of the full models (seed 42) on the validation rows; increase in RMSE."""
    rows = []
    units = F.permutation_units()
    tr, va = inputs.split()
    y = va["y"].to_numpy(dtype=np.float64)
    Xtr, Xva = F.build_frame(tr, "full"), F.build_frame(va, "full")
    plan_models = list(inputs.plan["permutation_importance"]["models"])      # plan revision 2: the model index is the position in the plan's FULL model list
    for model in cfg.models:
        if model not in plan_models:
            raise InputError(f"{model} is not in the plan's permutation-importance model list {plan_models}")
        mi = plan_models.index(model)                                      # fixed: omitting a model does not shift the other's draws
        seed = M.MAIN_SEED
        fitted, _ = M.fit_model(model, Xtr, tr["y"].to_numpy(), tr["component"].to_numpy(), seed, cfg.n_jobs)
        p0, _ = M.predict(fitted, Xva)
        base = R.rmse(y, p0)
        cached = preds.get(("full", model, seed))
        refit_diff = float(np.max(np.abs(p0 - cached))) if cached is not None else float("nan")
        for ui, (unit, kind, cols) in enumerate(units):
            rng = np.random.default_rng([cfg.base_seed, 0, mi, ui])
            incs = []
            for _ in range(cfg.repeats):
                perm = rng.permutation(len(Xva))
                Xp = Xva.copy()
                Xp[list(cols)] = Xva[list(cols)].to_numpy()[perm]          # one row permutation for every column of the unit
                incs.append(R.rmse(y, M.predict(fitted, Xp)[0]) - base)
            incs = np.asarray(incs)
            rows.append({"model": model, "unit": unit, "unit_kind": kind, "n_columns": len(cols), "baseline_rmse": base,
                         "increase_mean": float(incs.mean()), "increase_sd": float(incs.std(ddof=1)) if len(incs) > 1 else float("nan"),
                         "increase_min": float(incs.min()), "increase_max": float(incs.max()), "repeats": int(cfg.repeats),
                         "refit_vs_cached_max_abs_pred_diff": refit_diff})
        progress(f"permutation {model}: {len(units)} units x {cfg.repeats} repeats (baseline RMSE {base:.4f}, refit vs cache max |dp| {refit_diff:.1e})")
    return pd.DataFrame(rows)


# =================================================================================================================================
# the pre-registered verdict
# =================================================================================================================================
TAG = {"lgbm_regressor": "lgbm", "rf_regressor": "rf"}


def interval_problem(row) -> str:
    """Plan revision 2.  "" if the paired-bootstrap interval of a decision row is defined and usable; otherwise the reason it is not: non-finite or
    reversed bounds, or fewer finite bootstrap draws than replicates (every RMSE replicate is finite unless a prediction is not)."""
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
    """Verdict per feature group from the leave-one-group-out rows (3-seed-mean RMSE statistic, block scheme).  Plan revision 2: a decision model
    whose block interval is undefined (see `interval_problem`) gives `not_evaluated` with the reason, never a negative verdict."""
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
            sel = deltas[(deltas.model == model) & (deltas.feature_set == fs) & (deltas.metric == rule["metric"]) & (deltas.aggregation == "mean3")]
            b = sel[sel.scheme == "block"]
            c = sel[sel.scheme == "component"]
            if len(b) == 0 and len(c) == 0:
                missing.append(f"{model} / {fs} not run")
                continue
            if len(b) != 1 or len(c) != 1:
                raise ValueError(f"decision rule: expected one block and one component row for {model}/{fs}, got {len(b)}/{len(c)}")
            b, c = b.iloc[0], c.iloc[0]
            tag = TAG[model]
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
    """A table cell with the vertical bar escaped (plan revision 2: an unescaped bar in a header split it into two cells)."""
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
    problems, block = [], []

    def close():
        if block:
            counts = [len(re.split(r"(?<!\\)\|", ln.strip())) - 2 for ln in block]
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


def ci(row, d=4) -> str:
    return f"{fmt(row['delta'], d)} [{fmt(row['lo'], d)}, {fmt(row['hi'], d)}]"


def delta_wide(deltas: pd.DataFrame, kinds: Sequence[str], metric: str = "rmse", aggregation: str = "mean3", scheme: str = "block",
               models: Sequence[str] = M.MODEL_NAMES) -> pd.DataFrame:
    sel = deltas[(deltas.metric == metric) & (deltas.aggregation == aggregation) & (deltas.scheme == scheme) & (deltas.kind.isin(kinds))]
    rows = []
    for fs in dict.fromkeys(sel["feature_set"]):
        r = {"feature_set": fs}
        for m in models:
            q = sel[(sel.feature_set == fs) & (sel.model == m)]
            r[m] = ci(q.iloc[0]) if len(q) else "n/a"
        rows.append(r)
    return pd.DataFrame(rows)


def write_tables(out_dir: Path, tables: Dict[str, pd.DataFrame]) -> List[str]:
    """Write each table as CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for name, df in tables.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False, float_format="%.10g")
        names.append(path.name)
    return names


def build_results_md(inputs: Inputs, cfg: Config, run: dict, per: pd.DataFrame, agg: pd.DataFrame, deltas: pd.DataFrame, perm: pd.DataFrame,
                     verdict: pd.DataFrame, gate: pd.DataFrame, const: pd.DataFrame, metas: Optional[dict] = None) -> str:
    plan = inputs.plan
    smoke = cfg.is_smoke(plan)
    L = ["# Catalogue feature ablation, round-2 mean-class models: results (validation only)", ""]
    if smoke:
        L += ["**SMOKE RUN: settings differ from plan.json (fewer feature sets / replicates / seeds). Not for interpretation.**", ""]
    if cfg.missing_models(plan):
        L += [f"**INCOMPLETE RUN: not run: {', '.join(cfg.missing_models(plan))}. The pre-registered verdict needs both decision models and is `not_evaluated`.**", ""]
    L += ["Sample B, cell D, buffer 0, mean class (round-2 inputs); fit on the train rows, scored on the validation rows; predictions clipped to [1, 2]. "
          f"Plan: `plan.json` sha256 `{inputs.plan_sha256}`; inputs receipt sha256 `{inputs.receipt_sha256}`.",
          f"Run: {run['started']}; CPU only, {run['environment']['cpu_count']} CPUs, n_jobs {cfg.n_jobs}; "
          f"scikit-learn {run['environment']['versions']['scikit-learn']}, LightGBM {run['environment']['versions']['lightgbm']}, "
          f"numpy {run['environment']['versions']['numpy']}, pandas {run['environment']['versions']['pandas']}.", ""]
    lg = run.get("lightgbm")
    if lg:
        L += [f"LightGBM version record: round 2 used {lg.get('round2')}; pin {lg.get('pin')}; installed before this run: {lg.get('installed_before')}; "
              f"action: {lg.get('action')}; installed after: {lg.get('installed_after')}; in use: {lg.get('in_use')}.", ""]
    grp = run.get("groups")
    if grp:
        L += [f"Validation clumps: {grp['n_validation']} in {grp['n_blocks']} sky blocks of 0.5 x 0.5 degrees (primary resampling unit) and "
              f"{grp['n_components']} components (secondary); train clumps {grp['n_train']}. Few resampling units mean wide intervals.", ""]
    L += ["## Reproduction gate (full set, seed 42, vs round 2)", "",
          "Statistic: validation RMSE of the clipped predictions. The run stops if either decision model fails (both are decision models). "
          "The LightGBM reference was fitted on CUDA in round 2; this run is CPU only, so its tolerance is the evidence-based 3e-3 of `PLAN.md` section 6.", ""]
    g = gate.copy()
    g["status"] = np.where(g["passed"], "pass", "FAIL (stops the run)")
    L += md_table(g, ["model", "rmse_seed42", "round2_rmse", "abs_diff", "tolerance", "matched_environment", "rmse_mean3", "max_abs_pred_diff", "pred_correlation", "status"],
                  ["model", "RMSE seed 42", "round 2", "absolute difference", "tolerance", "same library versions", "RMSE 3-seed mean", "max absolute prediction difference", "corr. with round-2 pred.", "status"], d=6) + [""]
    if run.get("determinism"):
        det = run["determinism"]
        L += [f"CPU determinism (two identical full-set LightGBM fits, seed 42, n_jobs {det['n_jobs']}): bit-identical = {det['repeat_bit_identical']}."
              + (f" Against 4 threads: bit-identical = {det['vs_4_threads_bit_identical']}, max |dp| {det['vs_4_threads_max_abs_diff']:.2e}." if "vs_4_threads_bit_identical" in det else ""), ""]
    L += ["## Seed statistics check (measured)", ""]
    chk = run.get("seed_statistic_check")
    if chk:
        for r in chk:
            L += [f"- `{r['model']}`: over {r['n_feature_sets']} feature sets, the predictions of the {r['n_seeds']} seeds differ by at most {r['max_abs_pred_diff_across_seeds']:.2e}; "
                  f"the seed-42 and 3-seed-mean statistics (RMSE, MAE, R^2) differ by at most {r['max_abs_stat_diff_seed42_vs_mean3']:.2e}. "
                  f"Coincide: **{r['coincide']}** (expected for LightGBM: {r['expected_to_coincide']}; the forest is seeded by design)."]
        L += [""]
    else:
        L += ["The check was not run.", ""]
    L += ["## Pre-registered verdict (validation)", "",
          "Rule: a group is *important* only if the 0.5 degree sky-block paired-bootstrap 95% interval of Delta RMSE (leave-that-group-out minus full) lies above 0 "
          "for BOTH `lgbm_regressor` and `rf_regressor` (3-seed-mean statistic); it is *removal_improves* if it lies below 0 for both; otherwise *not_important* "
          "(with few validation clumps this means *not detected*). The component-cluster interval is secondary and does not enter the verdict. Delta > 0: removing the group hurts.", ""]
    v = verdict.copy()
    for tag in ("lgbm", "rf"):
        if f"{tag}_delta" in v.columns:
            v[f"{tag}_block"] = [f"{fmt(d_, 4)} [{fmt(a, 4)}, {fmt(b, 4)}]" for d_, a, b in zip(v[f"{tag}_delta"], v[f"{tag}_block_lo"], v[f"{tag}_block_hi"])]
            v[f"{tag}_comp"] = [f"[{fmt(a, 4)}, {fmt(b, 4)}]" for a, b in zip(v[f"{tag}_component_lo"], v[f"{tag}_component_hi"])]
    cols = [c for c in ("group", "features", "lgbm_block", "lgbm_comp", "rf_block", "rf_comp", "verdict") if c in v.columns]
    L += md_table(v, cols, [c.replace("_block", " delta [block 95%]").replace("_comp", " [component 95%]") for c in cols]) + [""]
    n_imp = int((verdict["verdict"] == "important").sum())
    L += [f"Groups called important: {n_imp} of {len(verdict)} ({', '.join(verdict[verdict.verdict == 'important'].group) or 'none'}).", ""]
    for r in verdict[verdict["verdict"] == "not_evaluated"].itertuples():
        L += [f"- {r.group}: not_evaluated ({r.reason})"]
    if (verdict["verdict"] == "not_evaluated").any():
        L += [""]

    def section(title, kinds, note=None, metric="rmse", scheme="block"):
        out = [f"## {title}", ""]
        if note:
            out += [note, ""]
        w = delta_wide(deltas, kinds, metric=metric, scheme=scheme)
        if len(w):
            out += md_table(w, ["feature_set"] + list(M.MODEL_NAMES)) + [""]
        return out

    full = agg[(agg.feature_set == "full") & (agg.aggregation == "mean3")].sort_values("model")
    L += ["## Full-set validation metrics (3-seed mean) and the constant baseline", ""]
    L += md_table(full, ["model", "n", "rmse", "mae", "r2_vs_constant", "bias", "mean_prediction"]) + [""]
    L += md_table(const, ["n_validation", "train_mean", "validation_mean", "rmse", "mae"],
                  ["validation clumps", "train mean (the constant)", "validation mean", "constant RMSE", "constant MAE"]) + [""]
    L += section("Leave-one-group-out, both models (descriptive table behind the verdict)", ["leave_one_group_out"],
                 note="Delta RMSE (feature set minus full), 3-seed mean, with the 0.5 degree sky-block 95% interval.")
    L += section("Leave-one-group-out, component-cluster intervals (secondary scheme)", ["leave_one_group_out"], scheme="component",
                 note="The same differences with the `component`-cluster bootstrap 95% interval (secondary; not in the verdict).")
    L += section("Leave-one-group-out: Delta MAE (descriptive)", ["leave_one_group_out"], metric="mae",
                 note="Delta MAE (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; positive: worse without the group.")
    L += section("Leave-one-group-out: Delta R^2 against the constant (descriptive)", ["leave_one_group_out"], metric="r2_vs_constant",
                 note="Delta R^2 (feature set minus full), 3-seed mean, 0.5 degree sky-block 95% interval; negative: worse without the group.")
    L += section("Group-only sets (descriptive)", ["group_only"], note="Delta RMSE vs full; positive: worse than the full set.")
    L += section("70 micron controls (descriptive)", ["control_70um"],
                 note="`det70_only`: a single 0/1 detection flag. `full_minus_G3_plus_det70`: the G3 values replaced by that flag. Delta RMSE vs full.")
    L += section("Leave-one-feature-out (descriptive)", ["leave_one_feature_out"])
    L += ["## Grouped permutation importance (descriptive)", "",
          f"Increase in validation RMSE when a unit is permuted (rows jointly within a group), mean over {cfg.repeats} repeats, full models, seed 42.", ""]
    pv = perm.pivot_table(index=["unit", "unit_kind"], columns="model", values="increase_mean", sort=False).reset_index()
    mcols = [m for m in M.MODEL_NAMES if m in pv.columns]
    L += md_table(pv, ["unit", "unit_kind"] + mcols) + [""]
    L += ["## Notes", "",
          "- The intervals reflect the finite validation sample (resampling sky blocks or components); they do not include the variability of the training set, nor the choice of the fixed hyper-parameters.",
          "- Hyper-parameters are the frozen round-2 values and were not re-tuned per feature set; a set with fewer columns may be disadvantaged by that. Both models are tree ensembles: this run has no linear model and no inner selection of a regularisation constant (plan revision 2).",
          "- The round-2 LightGBM was fitted on CUDA; this run refits it on the CPU (deterministic), so the full-set reproduction is approximate within the plan's tolerance.",
          "- Leave-one-feature-out, permutation importance, group-only sets, the controls and the secondary metrics are descriptive only.",
          "- Permuting a single flux column breaks its strong correlation with the neighbouring bands (and with the colours built from them); read the permutation tables together with the group-level and leave-one-out tables.", ""]
    return "\n".join(L) + "\n"


OKABE = {"lgbm_regressor": "#0072B2", "rf_regressor": "#009E73"}
LABEL = {"lgbm_regressor": "LightGBM regressor (shallow, CPU)", "rf_regressor": "random forest regressor (leaf15)"}


def make_plots(out_dir: Path, cfg: Config, agg: pd.DataFrame, deltas: pd.DataFrame, perm: pd.DataFrame, const: pd.DataFrame) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    models = [m for m in M.MODEL_NAMES if m in cfg.models]

    def forest(kinds, fname, title, order=None):
        sel = deltas[(deltas.metric == "rmse") & (deltas.aggregation == "mean3") & (deltas.kind.isin(kinds))]
        if not len(sel):
            return
        fsets = list(dict.fromkeys(sel["feature_set"]))
        if order == "delta":
            ref = sel[(sel.model == models[0]) & (sel.scheme == "block")].set_index("feature_set")["delta"]
            fsets = sorted(fsets, key=lambda f: ref.get(f, 0.0))
        fig, ax = plt.subplots(figsize=(8.5, 1.1 + 0.55 * len(fsets)))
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
                    ax.plot(d, y, "o", color=OKABE[m], label=LABEL[m], ms=5)
        ax.axvline(0, color="0.3", lw=1)
        ax.set_yticks(np.arange(len(fsets)))
        ax.set_yticklabels(fsets, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Delta validation RMSE (feature set minus full); > 0: worse without these features")
        ax.set_title(title + "\n(dot: difference; thin line: 0.5 degree sky-block 95% interval; thick pale line: component 95% interval)", fontsize=9)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=130)
        plt.close(fig)
        names.append(fname)

    forest(("leave_one_group_out",), "fig1_leave_one_group_out_mean_class.png", "Mean class: leave one feature group out (3-seed mean)")
    forest(("leave_one_feature_out",), "fig2_leave_one_feature_out_mean_class.png", "Mean class: leave one feature out (descriptive)", order="delta")
    forest(("group_only", "control_70um"), "fig3_group_only_and_70um_controls_mean_class.png", "Mean class: group-only sets and 70 micron controls (descriptive)")

    if len(perm):
        units = list(dict.fromkeys(perm["unit"]))
        fig, ax = plt.subplots(figsize=(8.5, 1.1 + 0.3 * len(units)))
        for j, m in enumerate(models):
            s = perm[perm.model == m].set_index("unit")
            y = np.arange(len(units)) + (j - (len(models) - 1) / 2) * 0.3
            ax.barh(y, [s.loc[u, "increase_mean"] if u in s.index else np.nan for u in units], height=0.27, color=OKABE[m], label=LABEL[m],
                    xerr=[s.loc[u, "increase_sd"] if u in s.index else 0 for u in units], ecolor="0.3", error_kw={"lw": 0.7})
        ax.set_yticks(np.arange(len(units)))
        ax.set_yticklabels([("[group] " if u in F.GROUP_NAMES else "") + u for u in units], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(f"increase in validation RMSE when permuted ({cfg.repeats} repeats, mean +- sd)")
        ax.set_title("Mean class: grouped permutation importance of the full models (descriptive)", fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig4_permutation_importance_mean_class.png", dpi=130)
        plt.close(fig)
        names.append("fig4_permutation_importance_mean_class.png")

    a = agg[(agg.aggregation == "mean3") & (agg.kind.isin(["full", "leave_one_group_out", "group_only", "control_70um"]))]
    if len(a):
        order = list(dict.fromkeys(a["feature_set"]))
        fig, ax = plt.subplots(figsize=(8.5, 1.1 + 0.4 * len(order)))
        for j, m in enumerate(models):
            s = a[a.model == m].set_index("feature_set")
            ax.plot([s.loc[f, "rmse"] if f in s.index else np.nan for f in order], np.arange(len(order)) + (j - (len(models) - 1) / 2) * 0.18, "o",
                    color=OKABE[m], label=LABEL[m], ms=5)
        cr = float(const["rmse"].iloc[0])
        ax.axvline(cr, color="0.4", ls="--", lw=1)
        ax.text(cr, -0.7, " constant (train mean)", fontsize=7, color="0.3", va="bottom")
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("validation RMSE (3-seed mean); lower is better")
        ax.set_title("Mean class: validation RMSE of the group sets", fontsize=10)
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(out_dir / "fig5_rmse_levels_mean_class.png", dpi=130)
        plt.close(fig)
        names.append("fig5_rmse_levels_mean_class.png")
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


def group_record(inputs: Inputs) -> dict:
    """Number of clumps and of resampling units of the bootstrap (recorded in run_record.json and printed in results.md)."""
    g = validation_groups(inputs)
    tr, va = inputs.split()
    return {"n_train": int(len(tr)), "n_validation": int(len(va)), "n_blocks": int(len(np.unique(g["block"]))), "n_components": int(len(np.unique(g["component"])))}


def prepare_output_dir(out_dir, stamp: Optional[str] = None) -> dict:
    """Plan revision 2.  Make `out_dir` a fresh, EMPTY directory that only this execution writes to.  A non-empty directory (left by an earlier execution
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
    run and the archive is refused (plan revision 2)."""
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
    """Fit every model once on a few hundred train rows (not cached, not reported) so that an incompatible library version fails in seconds with
    a clear message instead of in the middle of the run."""
    tr, va = inputs.split()
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(tr), size=min(600, len(tr)), replace=False))
    sub = tr.iloc[pick]
    for model in cfg.models:
        try:
            Xs, Xv = F.build_frame(sub, "full"), F.build_frame(va, "full")
            fitted, _ = M.fit_model(model, Xs, sub["y"].to_numpy(), sub["component"].to_numpy(), M.MAIN_SEED, cfg.n_jobs)
            p, _ = M.predict(fitted, Xv)
            if p.shape != (len(va),) or not np.isfinite(p).all() or p.min() < 1.0 or p.max() > 2.0:
                raise RuntimeError("predictions are not finite numbers in [1, 2]")
        except Exception as e:
            raise RuntimeError(f"COMPATIBILITY CHECK FAILED for {model} with library versions {versions()}: {type(e).__name__}: {e}") from e
    progress(f"compatibility check passed for {', '.join(cfg.models)}")


SMOKE_FEATURE_SETS = ("full",) + tuple(f"drop_group_{g}" for g in F.GROUP_NAMES) + ("only_group_G3_70um", "det70_only", "drop_feat_mass")


def smoke_config(cfg: Config) -> Config:
    """A much smaller configuration for plumbing tests; every output of such a run says SMOKE."""
    return Config(feature_sets=tuple(f for f in SMOKE_FEATURE_SETS if f in F.FEATURE_SETS), models=cfg.models, seeds=cfg.seeds, n_boot=50, repeats=2,
                  base_seed=cfg.base_seed, n_jobs=cfg.n_jobs)


def run_mode(cfg: Config, plan: dict) -> str:
    """"smoke" if any setting differs from the plan (fewer feature sets / replicates / repeats / seeds), else "production"."""
    return "smoke" if cfg.is_smoke(plan) else "production"


def verdict_filename(cfg: Config, plan: dict) -> str:
    """Plan revision 2: a smoke run's verdict never carries the production name."""
    return f"{'SMOKE_' if run_mode(cfg, plan) == 'smoke' else ''}verdict_mean_class.csv"


def verdict_export(verdict: pd.DataFrame, cfg: Config, plan: dict) -> pd.DataFrame:
    """The decision table with the columns that identify the run: `run_mode` (production / smoke) and `n_boot` (bootstrap replicates actually used)."""
    out = verdict.copy()
    out["run_mode"] = run_mode(cfg, plan)
    out["n_boot"] = int(cfg.n_boot)
    return out


def write_verdict(out_dir: Path, verdict: pd.DataFrame, cfg: Config, plan: dict) -> str:
    """Write the verdict CSV (`verdict_mean_class.csv`, or `SMOKE_verdict_mean_class.csv` for a smoke run) with `run_mode` and `n_boot`; returns the file name."""
    name = verdict_filename(cfg, plan)
    out_dir.mkdir(parents=True, exist_ok=True)
    verdict_export(verdict, cfg, plan).to_csv(out_dir / name, index=False, float_format="%.10g")
    return name


def predictions_frame(inputs: Inputs, preds: dict) -> pd.DataFrame:
    """All validation predictions in one wide table (one column per fit)."""
    va = inputs.frames["validation"]
    cols = {"clump_id": va["clump_id"].to_numpy(), "y": va["y"].to_numpy()}
    for (fs, model, seed), p in sorted(preds.items(), key=lambda kv: str(kv[0])):
        cols[fit_key(fs, model, seed)] = p
    return pd.DataFrame(cols)


def fit_metadata_table(metas: dict) -> pd.DataFrame:
    rows = []
    for (fs, model, seed), m in metas.items():
        rows.append({"feature_set": fs, "model": model, "seed": seed, "n_train": m.get("n_train"), "n_features": len(m.get("columns", [])),
                     "n_clipped": m.get("n_clipped"), "seconds": m.get("seconds"), "n_jobs": m.get("n_jobs")})
    return pd.DataFrame(rows)
