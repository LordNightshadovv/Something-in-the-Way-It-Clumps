#!/usr/bin/env python3
"""Saving (and reloading) every fitted model of the comparison, round 3.

What is written per fit, next to the prediction file of the same stem (`tfc_compare.pred_stem`):

  LightGBM       `<stem>.lgbm.txt`  native text (`booster.save_model`), `<stem>.joblib` (the fitted object: z-score transform +
                 estimator), `<stem>.json` (sidecar).
  random forest  `<stem>.joblib` (the frozen `FittedMaruccia`: z-score transform + median imputer + forest), `<stem>.json`.
  linear (L2)    `<stem>.npz` (coef, intercept, classes, C, penalty, preprocessing medians / centres / scales, feature names;
                 loads with `allow_pickle=False`, no pickle anywhere), `<stem>.json`.

The sidecar holds the configuration, seed, `label_version` and its receipt, the number of training rows, SHA-256 of the inputs
(bundle files, membership), of the code and of every model file, the z-score parameters of the tree models (so the native text
file is usable without unpickling anything) and the versions of the libraries.  `manifest.csv` (written / refreshed by every
invocation and by `scripts/06_model_manifest.py`) lists every file of the model directory with SHA-256 and size.

Pickle warning (as in `Models/README.md`): a `.joblib` file executes code when loaded.  `load_tree` therefore refuses a file
whose SHA-256 is not the one recorded in the manifest / sidecar next to it.

Where models go.  A real run writes to `Models/round3_post_antigravity/catalogue/<run-id>/` of the repository (or, on a machine
without the repository such as pt10, to the same relative path below the run directory, to be copied back with rsync).  A
`--smoke` run, or any run whose prediction directory is not the default one, writes next to its predictions instead, and a smoke
run REFUSES any directory named `Models`.  The held-out partition is not mentioned anywhere in this module.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import tfc_common as C

MODELS_REL = Path("Models") / "round3_post_antigravity" / "catalogue"
SCHEMA = 1


class ModelDirError(RuntimeError):
    pass


# ---- where -----------------------------------------------------------------------------------------------------------------
def is_models_path(path) -> bool:
    """True if any component of the (resolved) path is named `Models` (case-insensitive: the Mac file system is)."""
    return any(part.lower() == "models" for part in Path(path).resolve().parts)


def default_run_id(label_version) -> str:
    return f"{C.RUN.name}__label_{str(label_version).replace('.', '_')}"


def resolve_models_dir(explicit, *, smoke: bool, out_dir, out_dir_is_default: bool, run_id: str) -> Path:
    """The directory of the models of this invocation.  Smoke mode never lands in a `Models` directory."""
    if explicit is not None:
        d = Path(explicit)
    elif smoke or not out_dir_is_default:
        d = Path(out_dir) / "saved_models"
    elif (C.ROOT / "Models").is_dir():
        d = C.ROOT / MODELS_REL / run_id
    else:                                   # a machine without the repository (pt10): same relative path below the run directory
        d = C.RUN / MODELS_REL / run_id
    if smoke and is_models_path(d):
        raise ModelDirError(f"a smoke run must not write below a 'Models' directory: {d}")
    return d


# ---- writing ----------------------------------------------------------------------------------------------------------------
def _write(path: Path, writer, overwrite: bool) -> str:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    writer(tmp)
    tmp.replace(path)
    return C.sha256_file(path)


def transform_params(model) -> dict:
    """z-score parameters of a tree model's frozen `TrainingTransform` (JSON-exact floats)."""
    t = model.transform
    return {"usable_features": list(t.usable_features), "mean": [float(x) for x in t.scaler.mean_],
            "scale": [float(x) for x in t.scaler.scale_], "features_used_by_estimator": list(t.features_),
            "dropped_constant_features": list(t.dropped_features)}


def apply_transform_params(params: dict, X: pd.DataFrame) -> pd.DataFrame:
    """The z-score transform of a saved tree model from its sidecar's `transform` block: (x - mean) / scale on the usable
    columns, then the columns the estimator uses (what `TrainingTransform.transform` does).  Lets the native LightGBM text file
    be used without unpickling anything: `lightgbm.Booster(model_file=...).predict(apply_transform_params(...))`."""
    cols = list(params["usable_features"])
    vals = X[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    z = (vals.to_numpy() - np.asarray(params["mean"], dtype=np.float64)) / np.asarray(params["scale"], dtype=np.float64)
    return pd.DataFrame(z, columns=cols, index=X.index)[list(params["features_used_by_estimator"])]


def save_tree(model, meta: dict, dest, stem: str, *, family: str, overwrite: bool = False) -> dict:
    """Save a LightGBM or random-forest fit; returns {file name: sha256}."""
    import joblib
    dest = Path(dest)
    files = {}
    if family == "lightgbm":
        files[f"{stem}.lgbm.txt"] = _write(dest / f"{stem}.lgbm.txt", lambda p: model.estimator.booster_.save_model(str(p)), overwrite)
    elif family != "random_forest":
        raise ValueError(family)
    files[f"{stem}.joblib"] = _write(dest / f"{stem}.joblib", lambda p: joblib.dump(model, str(p)), overwrite)
    meta = {**meta, "transform": transform_params(model)}
    return {"files": files, "meta": meta}


def linear_arrays(model) -> dict:
    """Everything needed to predict with a fitted `tfc_linear.LinearFitted`, as plain arrays (no pickle)."""
    pre, clf = model.pre, model.clf
    has_std = bool(getattr(pre, "standardize_indicators", False) and len(pre.indicator_cols_))
    return {
        "coef": np.asarray(clf.coef_, dtype=np.float64), "intercept": np.asarray(clf.intercept_, dtype=np.float64),
        "classes": np.asarray(clf.classes_, dtype=np.int64), "C": np.asarray(float(model.c)),
        "penalty": np.asarray("l2"), "solver": np.asarray(str(clf.solver)),
        "columns": np.asarray(pre.columns_, dtype="U40"), "log_columns": np.asarray(pre.log_cols_, dtype="U40"),
        "indicator_columns": np.asarray(pre.indicator_cols_, dtype="U40"),
        "feature_names_out": np.asarray(pre.feature_names_out_, dtype="U48"),
        "median": pre.median_.to_numpy(np.float64), "center": pre.center_.to_numpy(np.float64),
        "scale": pre.scale_.to_numpy(np.float64),
        "add_indicators": np.asarray(bool(pre.add_indicators)), "standardize_indicators": np.asarray(has_std),
        "ind_center": pre.ind_center_.to_numpy(np.float64) if has_std else np.zeros(0),
        "ind_scale": pre.ind_scale_.to_numpy(np.float64) if has_std else np.zeros(0),
    }


def save_linear(model, meta: dict, dest, stem: str, *, overwrite: bool = False) -> dict:
    dest = Path(dest)
    arrays = linear_arrays(model)
    sha = _write(dest / f"{stem}.npz", lambda p: _savez(p, arrays), overwrite)
    return {"files": {f"{stem}.npz": sha}, "meta": meta}


def _savez(path: Path, arrays: dict) -> None:
    with open(path, "wb") as f:                       # np.savez would append '.npz' to a '.part' name
        np.savez(f, **arrays)


def write_sidecar(dest, stem: str, saved: dict, *, label_version: str, label_receipt: dict, inputs_sha256: dict,
                  code_sha256: dict, versions: dict, run_id: str, smoke: bool, overwrite: bool = False) -> str:
    """`<stem>.json`: the configuration and the provenance of the saved files."""
    body = {"schema": SCHEMA, "run_id": run_id, "stem": stem, "smoke": bool(smoke), "label_version": label_version,
            "label_receipt": label_receipt, "inputs_sha256": inputs_sha256, "code_sha256": code_sha256, "versions": versions,
            "model_files_sha256": saved["files"], **saved["meta"]}
    return _write(Path(dest) / f"{stem}.json", lambda p: C.write_json(p, body), overwrite)


# ---- manifest -----------------------------------------------------------------------------------------------------------------
def _kind(name: str) -> str:
    if name.endswith(".lgbm.txt"):
        return "lightgbm_native_text"
    return {".joblib": "joblib_pickle", ".npz": "npz_arrays", ".json": "sidecar_json"}.get(Path(name).suffix, "other")


def write_manifest(dest, name: str = "manifest.csv") -> Path:
    """(Re)write `manifest.csv`: SHA-256 and size of every file below `dest` (the manifest itself excluded)."""
    dest = Path(dest)
    rows = []
    for p in sorted(dest.rglob("*")):
        if not p.is_file() or p.name == name or p.name.endswith(".part") or p.name == ".DS_Store":
            continue
        rel = p.relative_to(dest).as_posix()
        stem = rel.split("/")[-1]
        for suf in (".lgbm.txt", ".joblib", ".npz", ".json"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        rows.append({"path": rel, "sha256": C.sha256_file(p), "bytes": p.stat().st_size, "kind": _kind(rel), "stem": stem})
    out = dest / name
    tmp = dest / (name + ".part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "sha256", "bytes", "kind", "stem"])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    return out


def read_manifest(dest, name: str = "manifest.csv") -> dict:
    d = pd.read_csv(Path(dest) / name, dtype=str)
    return dict(zip(d["path"], d["sha256"]))


# ---- reading ------------------------------------------------------------------------------------------------------------------
def _verify(path: Path, expected) -> None:
    if expected is None:
        return
    got = C.sha256_file(path)
    if got != expected:
        raise ModelDirError(f"{path}: sha256 {got} is not the recorded {expected}; refusing to load it")


def load_tree(joblib_path, expected_sha256=None):
    """Unpickle a saved tree model after checking its SHA-256 (pass the hash from `manifest.csv` / the sidecar).  The frozen
    `model.py` is imported first: the pickle refers to its classes."""
    import joblib
    path = Path(joblib_path)
    _verify(path, expected_sha256)
    C.load_frozen("model")
    return joblib.load(str(path))


class SavedLinear:
    """A saved linear model, predicting with numpy / the preprocessing class only (arrays loaded with allow_pickle=False)."""

    def __init__(self, path):
        from scipy.special import expit
        from tfc_preprocess import MissingnessPreprocessor
        self._expit = expit
        with np.load(str(path), allow_pickle=False) as z:
            self.a = {k: z[k] for k in z.files}
        a = self.a
        pre = MissingnessPreprocessor(log_columns=tuple(str(c) for c in a["log_columns"]), add_indicators=bool(a["add_indicators"]),
                                      standardize_indicators=bool(a["standardize_indicators"]))
        cols = [str(c) for c in a["columns"]]
        pre.columns_ = cols
        pre.log_cols_ = [str(c) for c in a["log_columns"]]
        pre.indicator_cols_ = [str(c) for c in a["indicator_columns"]]
        pre.median_ = pd.Series(a["median"], index=cols)
        pre.center_ = pd.Series(a["center"], index=cols)
        pre.scale_ = pd.Series(a["scale"], index=cols)
        if bool(a["standardize_indicators"]):
            pre.ind_center_ = pd.Series(a["ind_center"], index=pre.indicator_cols_)
            pre.ind_scale_ = pd.Series(a["ind_scale"], index=pre.indicator_cols_)
        self.pre = pre
        self.coef, self.intercept, self.c = a["coef"], a["intercept"], float(a["C"])

    def decision_function(self, X):
        return (self.pre.transform(X).to_numpy() @ self.coef.T + self.intercept).ravel()      # scikit-learn's expression

    def predict_proba(self, X):
        p = self._expit(self.decision_function(X))
        return np.vstack([1 - p, p]).T

    def predict(self, X):
        return self.a["classes"][(self.decision_function(X) > 0).astype(int)]                 # scikit-learn's rule for two classes


def load_linear(npz_path, expected_sha256=None) -> SavedLinear:
    path = Path(npz_path)
    _verify(path, expected_sha256)
    return SavedLinear(path)
