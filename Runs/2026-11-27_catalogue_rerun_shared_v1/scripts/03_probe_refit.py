#!/usr/bin/env python3
"""Stage 3 (pt10; interpreter layered on the probe's: Python 3.10, scikit-learn 1.5.2): refit of the image probe's
selected configurations, the brightness-only control and the constant on the SHARED-train clumps, scored on the
SHARED-validation clumps; the pipeline check against the probe's saved validation predictions; the exploratory
combinations.  Validation only; the export holds no test clump.

Refits (the comparison, `refit_shared`): ResNet-18 and ConvNeXt-Tiny field + target (sample B: the "(no validity)"
configuration, the plan's main one; sample A), the brightness-only control, the constant.  Penalty = the probe's selected
penalty strength lambda of that configuration (`selected_configs.csv`), mapped to scikit-learn's parameter with the probe's
rule for the number of training clumps of THIS fit (`probe_lib.sk_param`: logistic C = 1 / (n_train * lambda), ridge
alpha = n_train * lambda).  Same classifier settings as `fit_probe.py` (lbfgs, tol 1e-4, max_iter 1000; ridge; intercept not
penalised; features standardised with the training rows' mean and std; no class weights).

Pipeline check (`refit_probe_own`, NOT part of the comparison): the same fit on the probe's own training clumps predicting the
probe's own validation clumps must reproduce the saved validation predictions of the selected penalty.

Exploratory combinations (`combo_*`, EXPLORATORY): catalogue features (14 frozen base features; 12 positive-scale columns
sign-preserving log1p transformed, the two colours untouched; shared-train median imputation) joined with the brightness-only
features or the image-probe features (field + target); the penalty is chosen on SHARED-VALIDATION over the same 13-value grid
(so the score is optimistic).  `combo_catalogue_only` is the same linear model on the catalogue block alone (reference).
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge

import probe_lib as PL                       # the probe's helpers, unchanged (hash checked by the aggregator)   # noqa: E402

IN = WORK / "inputs"
PROBE = IN / "probe"
OUT = WORK / "outputs" / "probe_preds"
OUT.mkdir(parents=True, exist_ok=True)
SAMPLES = ("B", "A")
TASKS = PL.TASKS
NETS = ("resnet18", "convnext_tiny")
JOBS = int(os.environ.get("CR_JOBS", "8"))
MAX_ITER, TOL = 1000, 1e-4
FEATURES = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass", "f70_1kpc", "f160_1kpc",
            "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_70_250", "color_250_350"]
SCALE_COLUMNS = FEATURES[:12]
TASK_TO_CAT = {"presence": "presence", "binary_class": "classification", "mean_class": "regression"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_predict(kind, param, Xtr, ytr, Xva):
    """The probe's fit (fit_probe.fit_predict): returns (val prediction, n_iter, converged, seconds)."""
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        if kind == "clf":
            m = LogisticRegression(C=param, penalty="l2", solver="lbfgs", max_iter=MAX_ITER, tol=TOL, fit_intercept=True)
            m.fit(Xtr, ytr.astype(int))
            pv = m.predict_proba(Xva)[:, 1]
            n_iter = int(m.n_iter_[0])
            conv = not any(issubclass(w.category, ConvergenceWarning) for w in wl)
        else:
            m = Ridge(alpha=param, fit_intercept=True)
            m.fit(Xtr, ytr)
            pv = m.predict(Xva)
            n_iter, conv = 0, True
    return pv, n_iter, conv, time.time() - t0


def fit_selected(task, lam, Ftr, ytr, Fva):
    kind = PL.TASK_KIND[task]
    Xtr, Xva = PL.standardize(Ftr, Fva)
    p = PL.sk_param(kind, lam, len(ytr))
    pv, n_it, conv, sec = fit_predict(kind, p, Xtr, ytr, Xva)
    return pv, {"penalty": float(lam), "sk_param": float(p), "n_iter": n_it, "converged": bool(conv),
                "n_train": int(len(ytr)), "n_features": int(Xtr.shape[1]), "fit_seconds": round(sec, 2)}


def fit_grid(task, Ftr, ytr, Fva, yva):
    """13 fits (probe grid) in parallel; returns predictions (13, n_val), per-fit info."""
    kind = PL.TASK_KIND[task]
    Xtr, Xva = PL.standardize(Ftr, Fva)
    params = [PL.sk_param(kind, lam, len(ytr)) for lam in PL.PENALTY_GRID]
    res = Parallel(n_jobs=JOBS, backend="loky", max_nbytes="1M")(
        delayed(fit_predict)(kind, p, Xtr, ytr, Xva) for p in params)
    main = PL.TASK_MAIN_METRIC[task]
    grid, preds = [], []
    for lam, p, (pv, n_it, conv, sec) in zip(PL.PENALTY_GRID, params, res):
        grid.append({"penalty": float(lam), "sk_param": float(p), "val": PL.all_metrics(task, yva, pv),
                     "n_iter": n_it, "converged": bool(conv), "fit_seconds": round(sec, 2)})
        preds.append(pv)
    # selection: smallest validation main metric; ties -> stronger penalty (the larger lambda)
    vals = np.array([g["val"][main] for g in grid])
    best = int(max(np.flatnonzero(vals == vals.min())))
    return np.array(preds), grid, best


# ----------------------------------------------------------------------------------------------------------------
env = {"captured": time.strftime("%Y-%m-%d %H:%M:%S %z"), "python": sys.version, "executable": sys.executable,
       "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
       "scikit-learn": version("scikit-learn"), "scipy": version("scipy"), "joblib": version("joblib"),
       "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "jobs": JOBS,
       "probe_environment_for_comparison": {"python": "3.10.15", "numpy": "1.26.4", "scikit-learn": "1.5.2",
                                            "scipy": "1.14.1", "pandas": "2.2.3", "joblib": "1.4.2"}}
(WORK / "outputs" / "env_probe_refit.json").write_text(json.dumps(env, indent=1) + "\n")
log("env:", {k: env[k] for k in ("python", "numpy", "pandas", "scikit-learn", "scipy", "joblib")})

members = pd.read_csv(IN / "membership.csv", dtype={"clump_id": str})
sel = pd.read_csv(PROBE / "selected_configs.csv")
CONFIG_NAMES = {   # (sample, kind) -> name in selected_configs.csv
    ("B", "resnet18"): "resnet18 field+target (no validity)", ("B", "convnext_tiny"): "convnext_tiny field+target (no validity)",
    ("B", "brightness"): "brightness-only",
    ("A", "resnet18"): "resnet18 field+target", ("A", "convnext_tiny"): "convnext_tiny field+target",
    ("A", "brightness"): "brightness-only",
}


def selected_lambda(sample, task, kind):
    r = sel[(sel["sample"] == sample) & (sel.task == task) & (sel.config == CONFIG_NAMES[(sample, kind)])]
    assert len(r) == 1
    lam = float(PL.PENALTY_GRID[int(r.penalty_index.iloc[0])])
    assert abs(lam / float(r.penalty.iloc[0]) - 1) < 1e-6
    return lam, int(r.penalty_index.iloc[0])


def preprocess_catalogue(Ctr, Cva):
    """Catalogue block for the linear model: signed log1p on the 12 positive-scale columns, shared-train median impute."""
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
    return out[0], out[1]


results = {}          # json log
t_start = time.time()
for sample in SAMPLES:
    ix = pd.read_csv(PROBE / "export_meta" / f"{sample}_index.csv", dtype={"clump_id": str})
    lab = pd.read_csv(PROBE / "export_meta" / f"{sample}_labels.csv", dtype={"clump_id": str})
    assert (ix.clump_id.to_numpy() == lab.clump_id.to_numpy()).all()
    row_of = {c: i for i, c in enumerate(ix.clump_id)}
    is_tr = (ix.partition == "train").to_numpy()
    is_va = (ix.partition == "validation").to_numpy()
    bright = np.load(PROBE / f"{sample}_brightness.npy")
    nets = {}
    for net in NETS:
        fld = np.load(PROBE / "features" / f"{sample}_{net}_field.npy")
        tgt = np.load(PROBE / "features" / f"{sample}_{net}_target.npy")
        n = fld.shape[0]
        nets[net] = np.concatenate([fld.reshape(n, -1), tgt.reshape(n, -1)], axis=1)
        del fld, tgt
    blocks = {"resnet18": nets["resnet18"], "convnext_tiny": nets["convnext_tiny"], "brightness": bright}
    assert all(v.shape[0] == len(ix) for v in blocks.values())
    for task in TASKS:
        kind = PL.TASK_KIND[task]
        y_all = lab[task].to_numpy(float)
        elig = lab[f"eligible_{task}"].to_numpy(bool) & lab[task].notna().to_numpy()
        # shared rows (catalogue-eligible AND image-eligible), in the catalogue loader's order
        sh_tr = members[(members["sample"] == sample) & (members.task == task) & (members.partition == "train")].clump_id.tolist()
        sh_va = members[(members["sample"] == sample) & (members.task == task) & (members.partition == "validation")].clump_id.tolist()
        r_tr = np.array([row_of[c] for c in sh_tr])
        r_va = np.array([row_of[c] for c in sh_va])
        assert elig[r_tr].all() and elig[r_va].all() and is_tr[r_tr].all() and is_va[r_va].all()
        y_tr, y_va = y_all[r_tr], y_all[r_va]
        # labels agree with the catalogue bundle's labels
        for part, ids, yy in (("train", sh_tr, y_tr), ("validation", sh_va, y_va)):
            cb = pd.read_csv(IN / f"catalogue_{task}_{part}.csv", dtype={"clump_id": str}, float_precision="round_trip",
                             usecols=["clump_id", "y"]).set_index("clump_id").y
            assert np.array_equal(cb.loc[ids].to_numpy(float), yy)
        tag = f"{sample}__{task}"
        info = {"n_shared_train": int(len(r_tr)), "n_shared_val": int(len(r_va))}
        # ---- constant on shared-train
        const = float(y_tr.mean())
        np.savez(OUT / f"refit_shared__{tag}__constant.npz", val_pred=np.full(len(r_va), const))
        info["constant_shared_train"] = const
        # ---- refits with the probe's selected penalties
        for k in ("resnet18", "convnext_tiny", "brightness"):
            lam, lam_idx = selected_lambda(sample, task, k)
            F = blocks[k]
            pv, meta = fit_selected(task, lam, F[r_tr], y_tr, F[r_va])
            meta["penalty_index"] = lam_idx
            np.savez(OUT / f"refit_shared__{tag}__{k}.npz", val_pred=pv)
            info[f"refit_shared__{k}"] = meta
            # ---- pipeline check: probe's own train rows -> probe's own validation rows vs the saved predictions
            own_tr = np.flatnonzero(is_tr & elig)
            own_va = np.flatnonzero(is_va & elig)
            pv_own, meta_own = fit_selected(task, lam, F[own_tr], y_all[own_tr], F[own_va])
            key = {"resnet18": "resnet18__field_target", "convnext_tiny": "convnext_tiny__field_target",
                   "brightness": "brightness__brightness"}[k]
            saved = np.load(PROBE / "fits" / f"{sample}__{key}__none__{task}.npz")["val_pred"][lam_idx]
            meta_own["max_abs_diff_vs_probe_saved_validation_prediction"] = float(np.max(np.abs(pv_own - saved)))
            meta_own["n_val_own"] = int(len(own_va))
            info[f"pipeline_check__{k}"] = meta_own
            np.savez(OUT / f"refit_probe_own__{tag}__{k}.npz", val_pred=pv_own, saved=saved)
            log(f"{tag:22s} {k:14s} lam={lam:.3g} n_tr={len(r_tr)} it={meta['n_iter']} conv={meta['converged']} "
                f"{meta['fit_seconds']}s | pipeline check max|diff|={meta_own['max_abs_diff_vs_probe_saved_validation_prediction']:.2e}")
        # ---- exploratory combinations
        Ctr = pd.read_csv(IN / f"catalogue_{task}_train.csv", dtype={"clump_id": str}, float_precision="round_trip"
                          ).set_index("clump_id").loc[sh_tr, FEATURES].to_numpy(float)
        Cva = pd.read_csv(IN / f"catalogue_{task}_validation.csv", dtype={"clump_id": str}, float_precision="round_trip"
                          ).set_index("clump_id").loc[sh_va, FEATURES].to_numpy(float)
        Ptr, Pva = preprocess_catalogue(Ctr, Cva)
        combos = {"combo_catalogue_only": (Ptr, Pva),
                  "combo_catalogue+brightness": (np.hstack([Ptr, bright[r_tr]]), np.hstack([Pva, bright[r_va]])),
                  "combo_catalogue+resnet18": (np.hstack([Ptr, blocks["resnet18"][r_tr]]), np.hstack([Pva, blocks["resnet18"][r_va]])),
                  "combo_catalogue+convnext_tiny": (np.hstack([Ptr, blocks["convnext_tiny"][r_tr]]),
                                                    np.hstack([Pva, blocks["convnext_tiny"][r_va]]))}
        info["catalogue_missing_before_imputation_train"] = int(np.isnan(Ctr).sum())
        info["catalogue_missing_before_imputation_val"] = int(np.isnan(Cva).sum())
        for name, (Ftr, Fva) in combos.items():
            t0 = time.time()
            preds, grid, best = fit_grid(task, Ftr, y_tr, Fva, y_va)
            main = PL.TASK_MAIN_METRIC[task]
            np.savez(OUT / f"{name}__{tag}.npz", val_pred=preds[best], grid_val_pred=preds, selected_index=best)
            info[name] = {"selected_index": best, "selected_penalty": grid[best]["penalty"],
                          "at_grid_edge": bool(best in (0, 12)), "n_features": int(Ftr.shape[1]),
                          "n_nonconverged_in_grid": int(sum(not g["converged"] for g in grid)),
                          "selected_converged": bool(grid[best]["converged"]),
                          "selected_val_main_metric": grid[best]["val"][main], "grid": grid}
            log(f"{tag:22s} {name:32s} p={Ftr.shape[1]:5d} best lam={grid[best]['penalty']:.2e} {main}={grid[best]['val'][main]:.4f} "
                f"nonconv={info[name]['n_nonconverged_in_grid']} {time.time() - t0:.0f}s")
        results[tag] = info
        (WORK / "outputs" / "probe_refit_results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    del nets, blocks

log(f"all done in {time.time() - t_start:.0f}s")
