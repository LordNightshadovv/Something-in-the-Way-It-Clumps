#!/usr/bin/env python3
"""Stage 2 of the round-2 save-run (Mac or pt10; numpy + scikit-learn only): refit the round-2 linear image probes with their
SELECTED penalties and SAVE coefficients, intercepts and the feature standardisation of every fit.

Three groups, 90 models (the registry rows of round 2 that have weights; constants have none)
  v1      48  image probe v1 (`Runs/2026-11-27_image_probe_v1`): every configuration (sample, network / control, feature set, validity,
              task) refit on the probe's own training clumps at the penalty selected in v1 (smallest validation main metric, ties to the
              stronger penalty).  These are also the `refit_probe_own` fits of the catalogue re-run (18 registry rows alias 18 of them).
  shared  18  the catalogue re-run's `refit_shared` fits (`03_probe_refit.py`): ResNet-18 / ConvNeXt-Tiny field + target and the
              brightness-only control, refit on the SHARED-train clumps with the probe's selected penalty (sample B: the "(no validity)"
              configuration), per sample and task.
  combo   24  the catalogue re-run's exploratory linear combinations (catalogue block + brightness / ResNet-18 / ConvNeXt-Tiny, and the
              catalogue block alone), at the penalty that run selected on the shared-VALIDATION clumps (the saved ``selected_index``).

Same fit as round 2 (`fit_probe.py`, `03_probe_refit.py`): features standardised with the TRAINING rows' mean and population std
(`probe_lib.standardize`), logistic regression (lbfgs, tol 1e-4, max_iter 1000, no class weights) for presence / binary class, ridge for the
mean class, penalty mapped to scikit-learn's parameter by `probe_lib.sk_param` for the number of training clumps of the fit.

Saved per model (``--out``/<group>/<id>.npz + .json): npz keys (numeric only, no pickles): coef (p,), intercept (), mu (p,), sd (p,), penalty (),
sk_param (), penalty_index (), n_train (), n_iter (), is_logistic (), val_pred (n_val,) and, for the combos, cat_median (14,).  Prediction:
x_std = (x - mu) / sd;  logistic: p = 1 / (1 + exp(-(x_std @ coef + intercept)));  ridge: x_std @ coef + intercept.  The json sidecar holds the
feature-set id, penalty, n_train, the SHA-256 of the clump lists and feature files, and the comparison with the saved round-2 predictions.

Verification: each refit's validation predictions are compared with the saved round-2 predictions (they must agree to 1e-9; the round-2 probe
refits agreed with the probe's saved predictions exactly), and a prediction recomputed from the SAVED arrays alone must equal scikit-learn's.

Train and validation clumps only (the index files hold no test clump; every input path passes the 'test' guard).
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")          # the Mac CPU limit of the earlier runs: 2 threads (run with `nice -n 10`)

import argparse
import json
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge

import r2s_common as C

PL = None                                    # the probe's helpers (hash-checked), set by load_probe_lib()
SAMPLES = ("B", "A")
TASKS = ("presence", "binary_class", "mean_class")
NETS = ("resnet18", "convnext_tiny")
MAX_ITER, TOL = 1000, 1e-4                   # fit_probe.py / 03_probe_refit.py
FEATURES = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass", "f70_1kpc", "f160_1kpc",
            "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_70_250", "color_250_350"]
SCALE_COLUMNS = FEATURES[:12]
GROUPS = ("v1", "shared", "combo")
COMBOS = ("combo_catalogue_only", "combo_catalogue+brightness", "combo_catalogue+resnet18", "combo_catalogue+convnext_tiny")
CONFIG_NAMES = {   # (sample, kind) -> name in selected_configs.csv (03_probe_refit.py)
    ("B", "resnet18"): "resnet18 field+target (no validity)", ("B", "convnext_tiny"): "convnext_tiny field+target (no validity)",
    ("B", "brightness"): "brightness-only",
    ("A", "resnet18"): "resnet18 field+target", ("A", "convnext_tiny"): "convnext_tiny field+target",
    ("A", "brightness"): "brightness-only",
}
READING = ("primary reading (declared before any round-2 result): objective = mean loss + (lambda / 2) * ||w||^2, intercept not penalised; "
           "logistic C = 1 / (n_train * lambda), ridge alpha = n_train * lambda (probe_lib.sk_param)")


def load_probe_lib(extra_dirs=()):
    global PL
    PL = C.probe_lib(extra_dirs)
    return PL


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------------------------------------
# the fit (mirrors fit_probe.fit_predict / 03_probe_refit.fit_predict; keeps the fitted estimator)
# ----------------------------------------------------------------------------------------------------------------------------
def fit_model(kind, param, Xtr, ytr):
    """Returns (estimator, n_iter, converged, seconds).  The estimator construction is the round-2 one (a test compares the syntax trees)."""
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        if kind == "clf":
            m = LogisticRegression(C=param, penalty="l2", solver="lbfgs", max_iter=MAX_ITER, tol=TOL, fit_intercept=True)
            m.fit(Xtr, ytr.astype(int))
            n_iter = int(m.n_iter_[0])
            conv = not any(issubclass(w.category, ConvergenceWarning) for w in wl)
        else:
            m = Ridge(alpha=param, fit_intercept=True)
            m.fit(Xtr, ytr)
            n_iter, conv = 0, True
    return m, n_iter, conv, time.time() - t0


ROUND2_PROBE_STACK = {"numpy": "1.26.4", "scikit-learn": "1.5.2", "scipy": "1.14.1"}     # Runs/2026-11-27_image_probe_v1/outputs/environment.json


def round2_stack() -> bool:
    """True if this interpreter has the numpy / scikit-learn / scipy of the round-2 probe fits (pt10, ~/astro-probe-20261127/venv)."""
    from importlib.metadata import version
    return all(version(k) == v for k, v in ROUND2_PROBE_STACK.items())


def train_stats(Ftr):
    """Mean and population std of the training rows exactly as `probe_lib.standardize` computes them (zero std -> 1)."""
    mu = Ftr.mean(axis=0, dtype=np.float64)
    sd = Ftr.std(axis=0, dtype=np.float64)
    sd = np.where(sd > 0, sd, 1.0)
    return mu, sd


def predict_from_arrays(arrays: dict, F: np.ndarray) -> np.ndarray:
    """Prediction from the SAVED arrays alone (no scikit-learn): the recipe in the module docstring."""
    X = (np.asarray(F, dtype=np.float64) - arrays["mu"]) / arrays["sd"]
    s = X @ arrays["coef"] + float(arrays["intercept"])
    if int(arrays["is_logistic"]) == 1:
        return 1.0 / (1.0 + np.exp(-s))
    return s


def preprocess_catalogue(Ctr, Cva):
    """03_probe_refit.preprocess_catalogue plus the training median (needed to score new clumps); a test checks equality."""
    out = []
    for A in (Ctr, Cva):
        A = A.copy()
        A[~np.isfinite(A)] = np.nan                 # the frozen model also maps +-inf to missing
        for j, c in enumerate(FEATURES):
            if c in SCALE_COLUMNS:
                A[:, j] = PL.signed_log(A[:, j])
        out.append(A)
    med = np.nanmedian(out[0], axis=0)
    for A in out:
        bad = np.isnan(A)
        A[bad] = np.broadcast_to(med, A.shape)[bad]
    return out[0], out[1], med


def fit_and_save(*, model_id, group, out_dir, task, Ftr, ytr, Fva, yva, lam, lam_idx, ref_val_pred, meta, overwrite,
                 cat_median=None, extra_refs=()):
    """Fit one probe at penalty lam, save npz + json, verify; returns the sidecar record."""
    out_dir = Path(out_dir)
    stem = model_id
    npz_path, js_path = out_dir / f"{stem}.npz", out_dir / f"{stem}.json"
    C.refuse_overwrite([npz_path, js_path], overwrite)
    kind = PL.TASK_KIND[task]
    mu, sd = train_stats(Ftr)
    Xtr, Xva = PL.standardize(Ftr, Fva)
    p = PL.sk_param(kind, lam, len(ytr))
    m, n_iter, conv, sec = fit_model(kind, p, Xtr, ytr)
    pv = m.predict_proba(Xva)[:, 1] if kind == "clf" else m.predict(Xva)
    arrays = {"coef": np.asarray(m.coef_, dtype=np.float64).reshape(-1), "intercept": np.asarray(float(np.ravel(m.intercept_)[0])),
              "mu": mu, "sd": sd, "penalty": np.asarray(float(lam)), "sk_param": np.asarray(float(p)),
              "penalty_index": np.asarray(int(lam_idx)), "n_train": np.asarray(int(len(ytr))), "n_iter": np.asarray(int(n_iter)),
              "is_logistic": np.asarray(1 if kind == "clf" else 0), "val_pred": pv}
    if cat_median is not None:
        arrays["cat_median"] = np.asarray(cat_median, dtype=np.float64)
    C.save_npz_nopickle(npz_path, **arrays)
    # verification 1: the saved arrays alone reproduce scikit-learn's own prediction
    back = C.load_npz_nopickle(npz_path)
    d_self = float(np.max(np.abs(predict_from_arrays(back, Fva) - pv)))
    # verification 2: against the saved round-2 predictions
    policy = "exact" if round2_stack() else "reported"          # on another scikit-learn / scipy the lbfgs path differs (see README)
    ver = C.compare_arrays(pv, ref_val_pred, policy)
    refs = {}
    for name, arr in extra_refs:
        refs[name] = C.compare_arrays(pv, arr, policy)
    ver_status = "MISMATCH" if any(r["status"] == "MISMATCH" for r in [ver, *refs.values()]) or d_self > 1e-9 else (
        "reported" if policy == "reported" else "ok")
    rec = {"model_id": model_id, "round": "2", "group": group, "task": task, "kind": "logistic" if kind == "clf" else "ridge",
           "status": "validation_only", "labels_version": "v3.1", "penalty": float(lam), "penalty_index": int(lam_idx),
           "sk_param": float(p), "reading": READING, "n_train": int(len(ytr)), "n_validation": int(len(yva)),
           "n_features": int(Ftr.shape[1]), "n_iter": int(n_iter), "converged": bool(conv),
           "standardisation": "mu / sd = mean and population std (ddof 0) of the training rows; sd == 0 -> 1; x_std = (x - mu) / sd",
           "prediction_recipe": ("logistic: 1 / (1 + exp(-(x_std @ coef + intercept))); ridge: x_std @ coef + intercept"
                                 + ("; combo models: x = [catalogue block, feature block] where the catalogue block is the 14 frozen base "
                                    "features, non-finite -> NaN, signed log1p on the first 12 columns, NaN -> cat_median" if cat_median is not None else "")),
           "npz": {"name": npz_path.name, "sha256": C.sha256_file(npz_path), "bytes": npz_path.stat().st_size,
                   "keys": sorted(arrays)},
           "verification_vs_round2": {**ver, "status": ver_status, "extra_references": refs,
                                     "saved_arrays_vs_sklearn_max_abs_diff": d_self},
           "fit_seconds": round(sec, 2), "sklearn": __import__("sklearn").__version__, "numpy": np.__version__,
           **meta}
    C.write_json(js_path, rec)
    return rec


# ----------------------------------------------------------------------------------------------------------------------------
# data of one sample
# ----------------------------------------------------------------------------------------------------------------------------
class Sample:
    def __init__(self, sample, meta_dir: Path, export_dir: Path, features_dir: Path, hashes: dict, check_pins: bool = True):
        self.sample, self.features_dir, self.hashes, self.check_pins = sample, Path(features_dir), hashes, check_pins
        ix = C.read_input_csv(Path(meta_dir) / f"{sample}_index.csv", dtype={"clump_id": str})
        lab = C.read_input_csv(Path(meta_dir) / f"{sample}_labels.csv", dtype={"clump_id": str})
        assert np.array_equal(ix.clump_id.to_numpy(), lab.clump_id.to_numpy())
        assert set(ix.partition.unique()) == {"train", "validation"}, set(ix.partition.unique())     # no test clump in the export
        self.ix, self.lab = ix, lab
        self.row_of = {c: i for i, c in enumerate(ix.clump_id)}
        self.is_tr = (ix.partition == "train").to_numpy()
        self.is_va = (ix.partition == "validation").to_numpy()
        self.bright = {"brightness": np.load(Path(export_dir) / f"{sample}_brightness.npy", allow_pickle=False),
                       "brightness_allsub": np.load(Path(export_dir) / f"{sample}_brightness_allsub.npy", allow_pickle=False)}
        self.validity = (np.load(Path(export_dir) / "B_validity.npy", allow_pickle=False) if sample == "B" else None)
        self._nets = {}
        for k, fn in [("brightness", f"{sample}_brightness.npy"), ("brightness_allsub", f"{sample}_brightness_allsub.npy")]:
            hashes[fn] = C.sha256_file(Path(export_dir) / fn)
        if sample == "B":
            hashes["B_validity.npy"] = C.sha256_file(Path(export_dir) / "B_validity.npy")

    def net(self, net):
        if net not in self._nets:
            fld = np.load(self.features_dir / f"{self.sample}_{net}_field.npy", allow_pickle=False, mmap_mode="r")
            tgt = np.load(self.features_dir / f"{self.sample}_{net}_target.npy", allow_pickle=False, mmap_mode="r")
            for part, a in (("field", fld), ("target", tgt)):
                fn = f"{self.sample}_{net}_{part}.npy"
                if fn not in self.hashes:
                    self.hashes[fn] = C.sha256_file(self.features_dir / fn)
                    if self.check_pins and self.hashes[fn] != C.PINNED_FEATURES[fn]:
                        raise ValueError(f"{fn}: SHA-256 {self.hashes[fn][:16]}... differs from the pinned {C.PINNED_FEATURES[fn][:16]}...")
            n = fld.shape[0]
            assert n == len(self.ix) and tgt.shape[0] == n
            self._nets[net] = (fld, tgt)
        return self._nets[net]

    def feature_block(self, net, feature_set, validity="none"):
        """Features of an (net / control, feature_set, validity) configuration, as fit_probe.py builds them (all clumps)."""
        if net in ("brightness", "brightness_allsub"):
            return np.asarray(self.bright[net])
        fld, tgt = self.net(net)
        n = fld.shape[0]
        F0 = np.asarray(fld).reshape(n, -1) if feature_set == "field" else np.concatenate(
            [np.asarray(fld).reshape(n, -1), np.asarray(tgt).reshape(n, -1)], axis=1)
        if validity == "validity":
            F0 = np.concatenate([F0, self.validity[:, None]], axis=1)
        return F0

    def eligible(self, task):
        return self.lab[f"eligible_{task}"].to_numpy(bool) & self.lab[task].notna().to_numpy()

    def own_rows(self, task):
        elig = self.eligible(task)
        return np.flatnonzero(self.is_tr & elig), np.flatnonzero(self.is_va & elig)

    def y(self, task):
        return self.lab[task].to_numpy(float)

    def feature_files(self, net):
        if net in ("brightness", "brightness_allsub"):
            return [f"{self.sample}_{net}.npy"]
        return [f"{self.sample}_{net}_field.npy", f"{self.sample}_{net}_target.npy"]


def ids_hash(sample: Sample, rows) -> str:
    return C.sha256_text_list(sample.ix.clump_id.to_numpy()[rows])


def selection_from_fit(fit_json: dict, task: str):
    """The probe's rule (aggregate.py): smallest validation main metric, ties -> the stronger (later) penalty."""
    main = PL.TASK_MAIN_METRIC[task]
    vals = np.array([g["val"][main] for g in fit_json["grid"]])
    return int(np.flatnonzero(vals == vals.min())[-1])


def cfg_label(meta: dict) -> str:
    """aggregate.cfg_label of the probe run (the names used in selected_configs.csv)."""
    if meta["net"] in ("brightness", "brightness_allsub"):
        return {"brightness": "brightness-only",
                "brightness_allsub": "brightness-only (variant: background removed in all bands)"}[meta["net"]]
    fs = {"field": "field", "field_target": "field+target"}[meta["feature_set"]]
    s = f"{meta['net']} {fs}"
    if meta["sample"] == "B":
        s += " +validity" if meta["validity"] == "validity" else " (no validity)"
    return s


def alias_name(meta: dict) -> str | None:
    """The `refit_probe_own` entry of the catalogue re-run that equals this v1 fit (None if there is none)."""
    if meta["feature_set"] == "field_target" and meta["validity"] == "none" and meta["net"] in NETS:
        return f"refit_probe_own__{meta['sample']}__{meta['task']}__{meta['net']}"
    if meta["net"] == "brightness":
        return f"refit_probe_own__{meta['sample']}__{meta['task']}__brightness"
    return None


# ----------------------------------------------------------------------------------------------------------------------------
# the three groups
# ----------------------------------------------------------------------------------------------------------------------------
def run_v1(S: Sample, a, sel_cfg, out_root, records):
    fits_dir = Path(a.fits_dir)
    for jp in sorted(fits_dir.glob(f"{S.sample}__*.json")):
        meta = json.loads(jp.read_text())
        if meta["task"] not in a.tasks or meta["reading"] != "primary":
            continue
        key = meta["key"]
        if a.only and not any(s in key for s in a.only):
            continue
        task = meta["task"]
        idx = selection_from_fit(meta, task)
        lab_name = cfg_label(meta)
        row = sel_cfg[(S.sample, task, lab_name)]
        assert int(row.penalty_index) == idx, (key, idx, int(row.penalty_index))
        lam = float(PL.PENALTY_GRID[idx])
        assert abs(lam / float(row.penalty) - 1) < 1e-6
        tr, va = S.own_rows(task)
        assert len(tr) == meta["n_train"] and len(va) == meta["n_val"], (key, len(tr), meta["n_train"])
        F = S.feature_block(meta["net"], meta["feature_set"], meta["validity"])
        ref = np.load(fits_dir / f"{key}.npz", allow_pickle=False)["val_pred"][idx]
        extra = []
        alias = alias_name(meta)
        if alias and a.ref_probe_preds and (Path(a.ref_probe_preds) / f"{alias}.npz").is_file():
            extra.append((alias, np.load(Path(a.ref_probe_preds) / f"{alias}.npz", allow_pickle=False)["val_pred"]))
        y = S.y(task)
        rec = fit_and_save(model_id=key, group="v1", out_dir=Path(out_root) / "v1_selected", task=task, Ftr=F[tr], ytr=y[tr],
                           Fva=F[va], yva=y[va], lam=lam, lam_idx=idx, ref_val_pred=ref, overwrite=a.overwrite, extra_refs=extra,
                           meta={"sample": S.sample, "net": meta["net"], "feature_set": meta["feature_set"], "validity": meta["validity"],
                                 "feature_set_id": key.rsplit("__", 1)[0], "config_label": lab_name,
                                 "training_rows": "probe's own train rows (partition train, eligible for the task, label not null)",
                                 "train_clump_ids_sha256": ids_hash(S, tr), "validation_clump_ids_sha256": ids_hash(S, va),
                                 "feature_files": S.feature_files(meta["net"]), "also_registered_as": [alias] if alias else [],
                                 "source_fit": f"Runs/2026-11-27_image_probe_v1/outputs/fits/{key}.json"})
        records.append(rec)
        report(rec)


def shared_ids(members, sample, task):
    sh_tr = members[(members["sample"] == sample) & (members.task == task) & (members.partition == "train")].clump_id.tolist()
    sh_va = members[(members["sample"] == sample) & (members.task == task) & (members.partition == "validation")].clump_id.tolist()
    return sh_tr, sh_va


def sel_lambda(sel_cfg, sample, task, kind):
    r = sel_cfg[(sample, task, CONFIG_NAMES[(sample, kind)])]
    lam = float(PL.PENALTY_GRID[int(r.penalty_index)])
    assert abs(lam / float(r.penalty) - 1) < 1e-6
    return lam, int(r.penalty_index)


def block_for(S: Sample, kind):
    if kind == "brightness":
        return np.asarray(S.bright["brightness"])
    return S.feature_block(kind, "field_target", "none")


def run_shared_and_combo(S: Sample, a, sel_cfg, members, out_root, records, groups):
    for task in a.tasks:
        sh_tr, sh_va = shared_ids(members, S.sample, task)
        r_tr = np.array([S.row_of[c] for c in sh_tr])
        r_va = np.array([S.row_of[c] for c in sh_va])
        elig = S.eligible(task)
        assert elig[r_tr].all() and elig[r_va].all() and S.is_tr[r_tr].all() and S.is_va[r_va].all()
        y_all = S.y(task)
        y_tr, y_va = y_all[r_tr], y_all[r_va]
        for part, ids, yy in (("train", sh_tr, y_tr), ("validation", sh_va, y_va)):
            cb = C.read_input_csv(Path(a.cat_inputs) / f"catalogue_{task}_{part}.csv", dtype={"clump_id": str},
                                  float_precision="round_trip", usecols=["clump_id", "y"]).set_index("clump_id").y
            assert np.array_equal(cb.loc[ids].to_numpy(float), yy)          # labels agree with the catalogue bundle's
        common = {"sample": S.sample, "train_clump_ids_sha256": C.sha256_text_list(sh_tr), "validation_clump_ids_sha256": C.sha256_text_list(sh_va),
                  "training_rows": "shared-train clumps of the task (catalogue-eligible AND image-eligible), membership.csv"}
        if "shared" in groups:
            for k in ("resnet18", "convnext_tiny", "brightness"):
                mid = f"refit_shared__{S.sample}__{task}__{k}"
                if a.only and not any(s in mid for s in a.only):
                    continue
                lam, idx = sel_lambda(sel_cfg, S.sample, task, k)
                F = block_for(S, k)
                ref = np.load(Path(a.ref_probe_preds) / f"{mid}.npz", allow_pickle=False)["val_pred"]
                rec = fit_and_save(model_id=mid, group="shared", out_dir=Path(out_root) / "catrerun_refit_shared", task=task, Ftr=F[r_tr],
                                   ytr=y_tr, Fva=F[r_va], yva=y_va, lam=lam, lam_idx=idx, ref_val_pred=ref, overwrite=a.overwrite,
                                   meta={**common, "net": k, "feature_set": "brightness" if k == "brightness" else "field_target",
                                         "validity": "none", "feature_set_id": f"{S.sample}__{k}__" + ("brightness" if k == "brightness" else "field_target"),
                                         "config_label": CONFIG_NAMES[(S.sample, k)], "feature_files": S.feature_files("brightness" if k == "brightness" else k)})
                records.append(rec)
                report(rec)
        if "combo" in groups:
            Cdf_tr = C.read_input_csv(Path(a.cat_inputs) / f"catalogue_{task}_train.csv", dtype={"clump_id": str}, float_precision="round_trip").set_index("clump_id")
            Cdf_va = C.read_input_csv(Path(a.cat_inputs) / f"catalogue_{task}_validation.csv", dtype={"clump_id": str}, float_precision="round_trip").set_index("clump_id")
            Ctr = Cdf_tr.loc[sh_tr, FEATURES].to_numpy(float)
            Cva = Cdf_va.loc[sh_va, FEATURES].to_numpy(float)
            Ptr, Pva, med = preprocess_catalogue(Ctr, Cva)
            parts = {"combo_catalogue_only": [], "combo_catalogue+brightness": ["brightness"],
                     "combo_catalogue+resnet18": ["resnet18"], "combo_catalogue+convnext_tiny": ["convnext_tiny"]}
            for name in COMBOS:
                mid = f"{name}__{S.sample}__{task}"
                if a.only and not any(s in mid for s in a.only):
                    continue
                ref_npz = np.load(Path(a.ref_probe_preds) / f"{mid}.npz", allow_pickle=False)
                idx = int(ref_npz["selected_index"])
                lam = float(PL.PENALTY_GRID[idx])
                blocks = [block_for(S, k) for k in parts[name]]
                Ftr = np.hstack([Ptr] + [b[r_tr] for b in blocks])
                Fva = np.hstack([Pva] + [b[r_va] for b in blocks])
                rec = fit_and_save(model_id=mid, group="combo", out_dir=Path(out_root) / "catrerun_combos", task=task, Ftr=Ftr, ytr=y_tr,
                                   Fva=Fva, yva=y_va, lam=lam, lam_idx=idx, ref_val_pred=ref_npz["val_pred"], overwrite=a.overwrite,
                                   cat_median=med,
                                   meta={**common, "net": "+".join(["catalogue"] + parts[name]), "feature_set": name, "validity": "none",
                                         "feature_set_id": f"{S.sample}__{name}", "exploratory": True,
                                         "config_label": name + " (penalty selected on the SHARED-VALIDATION clumps by the catalogue re-run: exploratory, optimistic)",
                                         "catalogue_columns": FEATURES, "feature_files": [f for k in parts[name] for f in S.feature_files(k)]})
                records.append(rec)
                report(rec)


def report(rec):
    v = rec["verification_vs_round2"]
    log(f"{rec['group']:6s} {rec['model_id'][:70]:70s} n_tr={rec['n_train']:6d} p={rec['n_features']:5d} lam={rec['penalty']:.3g} "
        f"it={rec['n_iter']:4d} conv={rec['converged']} {rec['fit_seconds']:5.1f}s  max|diff| vs round 2 = {v['max_abs_diff']:.2e} "
        f"self {v['saved_arrays_vs_sklearn_max_abs_diff']:.1e}  {v['status']}" + ("  <-- CHECK FAILED" if v["status"] == "MISMATCH" else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pr = C.ROOT / "Runs" / "2026-11-27_image_probe_v1" / "outputs"
    cr = C.ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1" / "outputs"
    ap.add_argument("--export-dir", required=True, help="directory with {A,B}_brightness.npy, {A,B}_brightness_allsub.npy, B_validity.npy "
                                                       "(not in git: on pt10 ~/astro-probe-20261127/export); SHA-256 are checked")
    ap.add_argument("--meta-dir", default=str(pr / "export_meta"), help="{A,B}_index.csv and {A,B}_labels.csv of the probe export")
    ap.add_argument("--features-dir", default=str(pr / "features"), help="CNN features {S}_{net}_{field,target}.npy")
    ap.add_argument("--fits-dir", default=str(pr / "fits"), help="image probe v1 fits (json + npz with val_pred)")
    ap.add_argument("--selected-configs", default=str(pr / "selected_configs.csv"))
    ap.add_argument("--cat-inputs", default=str(cr / "pt10_inputs"), help="catalogue_{task}_{train,validation}.csv and membership.csv")
    ap.add_argument("--ref-probe-preds", default=str(cr / "probe_preds"), help="probe_preds of the catalogue re-run (saved round-2 predictions)")
    ap.add_argument("--orig-dir", default=None, help="directory with copies of probe_lib.py / cr_common.py when the repository is not available")
    ap.add_argument("--out", default=str(C.DEFAULT_PROBE_DIR), required=not C.IN_REPO,
                    help="default in the repository: Models/round2_shared_clumps_2026-11-27/image_probe_v1 (required on pt10)")
    ap.add_argument("--manifest", default=str(C.RUN / "outputs" / "probe_manifest.json"))
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), choices=GROUPS)
    ap.add_argument("--samples", nargs="+", default=list(SAMPLES), choices=SAMPLES)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    ap.add_argument("--only", nargs="+", default=None, help="only models whose id contains one of these strings (smoke runs)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-input-pins", action="store_true", help="TEST ONLY: do not check the SHA-256 of the inputs (synthetic data)")
    a = ap.parse_args(argv)

    extra_dirs = [Path(a.orig_dir)] if a.orig_dir else []
    load_probe_lib(extra_dirs)
    crc = C.cr_common(extra_dirs)
    assert tuple(crc.PARTITIONS) == ("train", "validation")
    export = Path(a.export_dir)
    pins = {}
    if not a.skip_input_pins:
        pins.update(C.verify_pinned(export, C.PINNED_PROBE_EXPORT, required=[f for f in C.PINNED_PROBE_EXPORT if f.endswith(".npy") and
                                                                              (f.startswith(tuple(a.samples)) or f == "B_validity.npy")]))
        pins.update(C.verify_pinned(Path(a.meta_dir), C.PINNED_PROBE_EXPORT, required=[f"{s}_{k}.csv" for s in a.samples for k in ("index", "labels")]))
        need = ["membership.csv"] + [f"catalogue_{t}_{p}.csv" for t in a.tasks for p in crc.PARTITIONS]
        pins.update(C.verify_pinned(Path(a.cat_inputs), C.PINNED_CATALOGUE_INPUTS, required=need))
    sel = pd.read_csv(C.refuse_test_path(a.selected_configs))
    sel_cfg = {(r["sample"], r["task"], r["config"]): r for _, r in sel.iterrows()}
    members = C.read_input_csv(Path(a.cat_inputs) / "membership.csv", dtype={"clump_id": str})
    C.check_membership_partitions(members)
    env = C.capture_env()
    log("env:", {k: env.get(k) for k in ("python", "numpy", "pandas", "scikit-learn", "scipy", "joblib")}, "threads:", os.environ.get("OMP_NUM_THREADS"))

    records, hashes = [], {}
    t0 = time.time()
    for sample in a.samples:
        S = Sample(sample, a.meta_dir, export, a.features_dir, hashes, check_pins=not a.skip_input_pins)
        if "v1" in a.groups:
            run_v1(S, a, sel_cfg, a.out, records)
        if "shared" in a.groups or "combo" in a.groups:
            run_shared_and_combo(S, a, sel_cfg, members, a.out, records, a.groups)
        del S
    bad = [r["model_id"] for r in records if r["verification_vs_round2"]["status"] == "MISMATCH"]
    manifest = {
        "run": C.RUN_NAME, "stage": "probe_save", "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "labels_version": "v3.1",
        "test_partition_opened": False, "partitions_used": list(crc.PARTITIONS), "n_models": len(records),
        "any_check_failed": bool(bad), "failed": bad, "environment": env,
        "stack_matches_round2_probe_environment": round2_stack(), "round2_probe_stack": ROUND2_PROBE_STACK, "inputs_sha256": pins, "feature_files_sha256": hashes,
        "code_sha256": {"02_probe_save.py": C.sha256_file(Path(__file__)), "r2s_common.py": C.sha256_file(HERE / "r2s_common.py"),
                        "probe_lib.py": C.PINNED_CODE["probe_lib.py"], "cr_common.py": C.PINNED_CODE["cr_common.py"]},
        "max_abs_diff_vs_round2_overall": max((r["verification_vs_round2"]["max_abs_diff"] for r in records), default=None),
        "models": {r["model_id"]: {"group": r["group"], "file": r["npz"], "verification_status": r["verification_vs_round2"]["status"],
                                   "max_abs_diff_vs_round2": r["verification_vs_round2"]["max_abs_diff"], "n_train": r["n_train"],
                                   "penalty": r["penalty"], "also_registered_as": r.get("also_registered_as", [])}
                   for r in records},
    }
    C.write_json(a.manifest, manifest)
    log(f"{len(records)} probe models saved to {a.out} in {time.time() - t0:.0f}s; max |diff| vs round 2 = "
        f"{manifest['max_abs_diff_vs_round2_overall']}; manifest {a.manifest}")
    if bad:
        log("CHECK FAILED for:", bad)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
