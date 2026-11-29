#!/usr/bin/env python3
"""Stage 1 of the round-2 save-run (pt10, the round-2 runtime: Python 3.11, LightGBM 4.6.0 built with CUDA): refit the 18 round-2
catalogue models with the FROZEN `model.fit_model`, the frozen configurations and seed 42, exactly as
`Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02_catalogue_fit.py` did, and SAVE every fitted model.

Cohorts (as in round 2)      own        the full original catalogue training set (the frozen round-1 configuration refit)
                             shared_B   the shared-train clumps of sample B (catalogue-eligible AND image-eligible)
                             shared_A   the same for sample A
Tasks                        presence, binary_class, mean_class;     families  lightgbm, random_forest.   3 x 3 x 2 = 18 models.

Saved per model (``--out``)  <cohort>__<task>__<family>.joblib      the fitted `FittedMaruccia` object (a pickle: load only with the SHA-256
                                                                     checked, in an environment matching the round-2 runtime)
                             <cohort>__<task>__<family>.lgbm.txt     LightGBM only: the native text model (booster.save_model), safe to load
                             <cohort>__<task>__<family>.json         sidecar: configuration, preprocessing, hashes, verification
Also written                 ``--pred-dir``: the validation predictions of the refit model (to compare with round 2 and with later scoring)
                             ``--manifest``: catalogue_manifest.json (every model, hash, verification, environment, code hashes)

Verification built in: the refit model's validation predictions are compared with the saved round-2 predictions
(``--ref-preds`` = outputs/cat_preds of the round-2 run).  Random forests must agree to 1e-9; class-task LightGBM to 1e-6 (about 1e-8
is expected); presence LightGBM trained on CUDA is not bit-reproducible (identical round-2 runs differed by up to 0.12), so its
difference is REPORTED, never a failure.  The native text model is also checked against the in-memory model (1e-12) and the joblib
file is reloaded once (its SHA-256 recomputed first) and must reproduce the same predictions exactly.

Train and validation only: no test file is named or opened (``r2s_common.read_input_csv`` refuses a path with a 'test' token).
No new tuning; no setting is changed.  Existing saved files are never overwritten unless ``--overwrite``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

import r2s_common as C

TASKS = ("presence", "binary_class", "mean_class")
COHORTS = ("own", "shared_B", "shared_A")
FAMILIES = ("lightgbm", "random_forest")
TASK_TO_CAT = {"presence": "presence", "binary_class": "classification", "mean_class": "regression"}
FEATURES = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass", "f70_1kpc", "f160_1kpc",
            "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_70_250", "color_250_350"]

fit_model = None        # the frozen model.fit_model, set by load_frozen()


def load_frozen(extra_dirs=()):
    global fit_model
    mod = C.frozen_model(extra_dirs)
    fit_model = mod.fit_model
    return mod


# --- the two functions below are the round-2 ones, verbatim (a test compares their syntax trees with 02_catalogue_fit.py) ---
def fit_one(key, cfg, train, seed):
    X, y = train[FEATURES], train["y"].to_numpy()
    task = cfg["task"]
    cat_task = "regression" if task == "regression" else "classification"
    if cat_task == "classification":
        y = y.astype(np.int8)
    model, meta = fit_model(X, y, train["component"], seed=seed, jobs=cfg["jobs"], device=cfg["device"],
                            estimator=cfg["estimator"], selection="all", feature_set=cfg["feature_set"], task=cat_task,
                            overrides=cfg["overrides"])
    return model, meta, cat_task


def predict(model, cat_task, frame):
    X = frame[FEATURES]
    if cat_task == "regression":
        raw = model.predict_raw(X)
        return {"predicted": np.clip(raw, 1.0, 2.0), "raw_prediction": raw}
    return {"probability_class_1": model.predict_proba(X)[:, 1]}
# --- end of the verbatim part ---


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_split(inputs: Path, task: str, partition: str) -> pd.DataFrame:
    C.assert_partition(partition)
    return C.read_input_csv(Path(inputs) / f"catalogue_{task}_{partition}.csv", dtype={"clump_id": str, "component": str},
                            float_precision="round_trip")


def subset(cohort: str, task: str, tr_all, va_all, members):
    """The training and validation rows of a cohort, in the row order of the round-2 run (02_catalogue_fit.py)."""
    if cohort == "own":
        return tr_all, va_all
    s = cohort.split("_")[1]
    m_tr = set(members[(members["sample"] == s) & (members.task == task) & (members.partition == "train")].clump_id)
    m_va = set(members[(members["sample"] == s) & (members.task == task) & (members.partition == "validation")].clump_id)
    tr = tr_all[tr_all.clump_id.isin(m_tr)].reset_index(drop=True)
    va = va_all[va_all.clump_id.isin(m_va)].reset_index(drop=True)
    assert len(tr) == len(m_tr) and len(va) == len(m_va), (cohort, task, len(tr), len(m_tr), len(va), len(m_va))
    return tr, va


def model_stem(cohort, task, fam):
    return f"{cohort}__{task}__{fam}"


def model_id(cohort, task, fam):
    return f"r2_catalogue_{cohort}_{task}_{fam}"


def _file_record(path: Path) -> dict:
    return {"name": path.name, "sha256": C.sha256_file(path), "bytes": path.stat().st_size}


def transform_record(model) -> dict:
    t = model.transform
    sc = t.scaler
    return {"usable_features": list(t.usable_features), "dropped_features": list(t.dropped_features),
            "features_": list(t.features_), "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
            "scaler_var": sc.var_.tolist(), "scaler_n_samples_seen": int(np.max(sc.n_samples_seen_)),
            "note": "x_scaled = (x - mean) / scale on the usable features (NaN stays NaN); non-finite values are mapped to NaN first"}


def estimator_record(model, fam: str) -> dict:
    est = model.estimator
    if fam == "lightgbm":
        return {"class": type(est).__name__, "params": est.get_params(), "n_features_in": int(est.n_features_in_),
                "n_estimators_fitted": int(est.booster_.current_iteration())}
    forest = est.steps[-1][1]
    imputer = est.steps[0][1]
    return {"class": type(forest).__name__, "params": forest.get_params(), "n_estimators_fitted": int(len(forest.estimators_)),
            "imputer_strategy": imputer.strategy, "imputer_statistics_median": imputer.statistics_.tolist()}


def primary_pred_col(cat_task: str) -> str:
    return "predicted" if cat_task == "regression" else "probability_class_1"


def round2_spread(repeats_dir, stem, va, pred):
    """Presence LightGBM only: place the refit in the spread of round 2's 20 repeated CUDA fits (02b_presence_gpu_repeats.py)."""
    cohort, task, fam = stem.split("__")
    if repeats_dir is None or (task, fam) != ("presence", "lightgbm"):
        return None
    f = Path(repeats_dir) / f"{stem}_repeats.npz"
    if not f.is_file():
        return None
    with np.load(f, allow_pickle=False) as z:                 # only this key is read (the file's clump_id key is a pickled object array)
        R = z["probability_class_1"]
    y = va["y"].to_numpy(float)
    p = pred["probability_class_1"]
    ll = np.array([C.log_loss(y, r) for r in R])
    me = float(C.log_loss(y, p))
    dmax = [float(np.max(np.abs(p - r))) for r in R]
    return {"n_round2_repeats": int(len(R)), "round2_repeats_log_loss": {"mean": float(ll.mean()), "sd": float(ll.std(ddof=1)),
                                                                          "min": float(ll.min()), "max": float(ll.max())},
            "refit_log_loss": me, "refit_log_loss_z_vs_round2_repeats": float((me - ll.mean()) / ll.std(ddof=1)),
            "refit_log_loss_within_round2_min_max": bool(ll.min() <= me <= ll.max()),
            "max_abs_diff_vs_each_round2_repeat": {"min": float(min(dmax)), "median": float(np.median(dmax)), "max": float(max(dmax))},
            "note": "the CUDA build is not bit-reproducible; the saved model is one more draw from the same spread, not the round-2 first fit"}


def verify_against_round2(ref_dir, stem, va, pred, cat_task, policy, repeats_dir=None):
    """Compare the refit's validation predictions with the saved round-2 predictions; returns a json-able record."""
    ref_path = None if ref_dir is None else Path(ref_dir) / f"{stem}.csv"
    if ref_path is None or not ref_path.is_file():
        return {"status": "no_reference", "reference_file": None if ref_path is None else str(ref_path)}
    ref = C.read_input_csv(ref_path, dtype={"clump_id": str}, float_precision="round_trip")
    same_ids = bool(np.array_equal(ref["clump_id"].to_numpy(), va["clump_id"].to_numpy()))
    same_y = bool(np.array_equal(ref["y"].to_numpy(float), va["y"].to_numpy(float)))
    if not (same_ids and same_y):
        return {"status": "MISMATCH", "reason": "clump ids or labels differ from the round-2 prediction file",
                "same_ids": same_ids, "same_y": same_y, "reference_file": str(ref_path)}
    out = {"reference_file": str(ref_path), "reference_sha256": C.sha256_file(ref_path), "same_ids": True, "same_y": True,
           "columns": {}}
    worst = "ok"
    for col in pred:
        rec = C.compare_arrays(pred[col], ref[col].to_numpy(float), policy)
        out["columns"][col] = rec
        if rec["status"] == "MISMATCH":
            worst = "MISMATCH"
        elif rec["status"] == "reported" and worst == "ok":
            worst = "reported"
    out["status"] = worst
    out["policy"] = policy
    sp = round2_spread(repeats_dir, stem, va, pred)
    if sp is not None:
        out["round2_spread"] = sp
    col = primary_pred_col(cat_task)
    out["max_abs_diff"] = out["columns"][col]["max_abs_diff"]
    if cat_task == "classification":
        y = va["y"].to_numpy(float)
        ll_new, ll_old = C.log_loss(y, pred[col]), C.log_loss(y, ref[col].to_numpy(float))
        out["log_loss_refit"], out["log_loss_round2"], out["log_loss_difference"] = ll_new, ll_old, ll_new - ll_old
    else:
        y = va["y"].to_numpy(float)
        r_new = float(np.sqrt(np.mean((pred[col] - y) ** 2)))
        r_old = float(np.sqrt(np.mean((ref[col].to_numpy(float) - y) ** 2)))
        out["rmse_refit"], out["rmse_round2"], out["rmse_difference"] = r_new, r_old, r_new - r_old
    return out


def save_and_check(model, fam, cat_task, va, pred, out_dir: Path, stem: str, overwrite: bool, reload_pickle: bool) -> dict:
    """Write the joblib (+ native LightGBM text) and run the round-trip checks; returns {'files': ..., 'checks': ...}."""
    import joblib
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jl = out_dir / f"{stem}.joblib"
    tx = out_dir / f"{stem}.lgbm.txt"
    targets = [jl] + ([tx] if fam == "lightgbm" else [])
    C.refuse_overwrite(targets + [out_dir / f"{stem}.json"], overwrite)
    joblib.dump(model, jl)
    files = {"joblib": _file_record(jl)}
    checks = {}
    col = primary_pred_col(cat_task)
    if fam == "lightgbm":
        import lightgbm as lgb
        booster = model.estimator.booster_
        booster.save_model(str(tx))
        files["lightgbm_text"] = _file_record(tx)
        Xs = model.transform.transform(va[FEATURES]).to_numpy(dtype=np.float64)
        native = lgb.Booster(model_file=str(tx)).predict(Xs)
        d = float(np.max(np.abs(native - pred[col if cat_task == "classification" else "raw_prediction"])))
        checks["native_text_vs_in_memory"] = {"max_abs_diff": d, "tolerance": 1e-12, "status": "ok" if d <= 1e-12 else "MISMATCH",
                                              "note": "booster loaded from the text file, predicting the validation rows"}
    if reload_pickle:
        # the file was written seconds ago by this process: hash it, then load it and require identical predictions
        h1 = C.sha256_file(jl)
        assert h1 == files["joblib"]["sha256"]
        again = joblib.load(jl)
        p2 = predict(again, cat_task, va)
        d = max(float(np.max(np.abs(p2[k] - pred[k]))) for k in pred)
        checks["joblib_reload_vs_in_memory"] = {"max_abs_diff": d, "tolerance": 1e-12, "status": "ok" if d <= 1e-12 else "MISMATCH",
                                                "note": ("own output of this run; SHA-256 recomputed before the load.  Not required to be 0: "
                                                         "a forest predicting with n_jobs > 1 sums the trees in a thread-dependent order (~2e-16)")}
    return {"files": files, "checks": checks}


def run_one(cohort, task, fam, cfg, tr, va, *, out_dir, pred_dir, ref_dir, overwrite, reload_pickle, device_overridden, extra,
            repeats_dir=None):
    stem = model_stem(cohort, task, fam)
    C.refuse_overwrite([Path(out_dir) / f"{stem}.joblib", Path(out_dir) / f"{stem}.json"], overwrite)     # fail before fitting
    t0 = time.time()
    model, meta, cat_task = fit_one(stem, cfg, tr, cfg["seed"])
    pred = predict(model, cat_task, va)
    sec = time.time() - t0
    saved = save_and_check(model, fam, cat_task, va, pred, Path(out_dir), stem, overwrite, reload_pickle)
    # predictions of the refit model
    pdir = Path(pred_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    pf = pdir / f"{stem}.csv"
    pd.DataFrame({"clump_id": va.clump_id.to_numpy(), "y": va.y.to_numpy(), **pred}).to_csv(pf, index=False, float_format="%.17g")
    policy = "reported" if device_overridden else C.comparison_policy(fam, task, cfg["device"])
    ver = verify_against_round2(ref_dir, stem, va, pred, cat_task, policy, repeats_dir)
    rec = {
        "model_id": model_id(cohort, task, fam), "round": "2", "cohort": cohort, "task": task, "family": fam,
        "frozen_key": f"{TASK_TO_CAT[task]}_{fam}", "labels_version": "v3.1", "status": "validation_only",
        "task_internal": cat_task, "n_train": int(len(tr)), "n_validation": int(len(va)),
        "train_clump_ids_sha256": C.sha256_text_list(tr.clump_id), "validation_clump_ids_sha256": C.sha256_text_list(va.clump_id),
        "config": cfg, "device_overridden": bool(device_overridden),
        "fit_metadata": {k: meta[k] for k in ("estimator", "task", "seed", "jobs", "device", "feature_set", "selection", "parameters",
                                              "parameter_overrides", "missing_treatment", "selected_features",
                                              "constant_or_unobserved_features")},
        "transform": transform_record(model), "estimator": estimator_record(model, fam),
        "classes": [int(c) for c in model.classes_] if cat_task == "classification" else None,
        "files": saved["files"], "checks": saved["checks"], "verification_vs_round2": ver,
        "prediction_file": {"name": pf.name, "sha256": C.sha256_file(pf)},
        "fit_predict_seconds": round(sec, 2),
        "loading": ("joblib.load(<file>) only after checking its SHA-256 against this sidecar / the registry; `model.py` (the frozen "
                    "week-9 file, SHA-256 0ecb5924...) must be importable as module `model`; Python 3.11, numpy 1.26.3, pandas 2.1.4, "
                    "scikit-learn 1.3.0, LightGBM 4.6.0.  LightGBM models can instead be loaded from the native text file: "
                    "lightgbm.Booster(model_file=...).predict(x_scaled), with x_scaled from the `transform` block of this sidecar."),
        **extra,
    }
    C.write_json(Path(out_dir) / f"{stem}.json", rec)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="directory holding the round-2 pt10 inputs (catalogue_*_{train,validation}.csv, "
                                                    "membership.csv, frozen_configs.json)")
    ap.add_argument("--orig-dir", default=None, help="directory with copies of the originals (model.py, cr_common.py) when the "
                                                     "repository layout is not available (pt10)")
    ap.add_argument("--ref-preds", default=None, help="outputs/cat_preds of the round-2 run (the saved round-2 predictions)")
    ap.add_argument("--ref-repeats", default=None, help="round-2 outputs/cat_preds_repeats (20 repeated CUDA presence fits; places the refit in the spread)")
    ap.add_argument("--out", default=str(C.DEFAULT_CATALOGUE_DIR), required=not C.IN_REPO,
                    help="where the models are written (default in the repository: Models/round2_shared_clumps_2026-11-27/catalogue; required on pt10)")
    ap.add_argument("--pred-dir", default=str(C.RUN / "outputs" / "cat_preds_refit"))
    ap.add_argument("--manifest", default=str(C.RUN / "outputs" / "catalogue_manifest.json"))
    ap.add_argument("--cohorts", nargs="+", default=list(COHORTS), choices=COHORTS)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    ap.add_argument("--overwrite", action="store_true", help="overwrite saved files (a deliberate redo only)")
    ap.add_argument("--no-reload-pickle", action="store_true", help="skip the reload of the joblib file after writing it")
    ap.add_argument("--device-override", default=None, choices=["cpu"],
                    help="TEST ONLY (e.g. a machine without CUDA): train LightGBM on this device instead of the frozen one; recorded "
                         "in every sidecar and the manifest; nothing is then claimed about round 2")
    ap.add_argument("--skip-input-pins", action="store_true", help="TEST ONLY: do not check the SHA-256 of the inputs (synthetic data)")
    args = ap.parse_args(argv)

    extra_dirs = [Path(args.orig_dir)] if args.orig_dir else []
    load_frozen(extra_dirs)
    crc = C.cr_common(extra_dirs)
    assert tuple(crc.PARTITIONS) == ("train", "validation"), crc.PARTITIONS
    assert crc.SEED == 42
    inputs = Path(args.inputs)
    needed = ["frozen_configs.json", "membership.csv"] + [f"catalogue_{t}_{p}.csv" for t in args.tasks for p in crc.PARTITIONS]
    pins = {} if args.skip_input_pins else C.verify_pinned(inputs, C.PINNED_CATALOGUE_INPUTS, required=needed)
    env = C.capture_env()
    log("env:", {k: env.get(k) for k in ("python", "numpy", "pandas", "scikit-learn", "lightgbm", "joblib")})
    log("lib_lightgbm.so sha256:", env.get("lib_lightgbm_so_sha256"))

    cfg_all = json.loads(C.refuse_test_path(inputs / "frozen_configs.json").read_text())["configs"]
    members = C.read_input_csv(inputs / "membership.csv", dtype={"clump_id": str})
    C.check_membership_partitions(members)

    records, any_mismatch = [], False
    for task in args.tasks:
        tr_all, va_all = load_split(inputs, task, "train"), load_split(inputs, task, "validation")
        for fam in args.families:
            cfg = dict(cfg_all[f"{TASK_TO_CAT[task]}_{fam}"])
            assert cfg["seed"] == crc.SEED and cfg["selection"] == "all" and cfg["feature_set"] == "base"
            overridden = False
            if args.device_override and cfg["device"] != args.device_override:
                cfg["device"], overridden = args.device_override, True
            for cohort in args.cohorts:
                tr, va = subset(cohort, task, tr_all, va_all, members)
                rec = run_one(cohort, task, fam, cfg, tr, va, out_dir=args.out, pred_dir=args.pred_dir, ref_dir=args.ref_preds,
                              overwrite=args.overwrite, reload_pickle=not args.no_reload_pickle, device_overridden=overridden, repeats_dir=args.ref_repeats,
                              extra={"frozen_config_device": cfg_all[f"{TASK_TO_CAT[task]}_{fam}"]["device"]})
                v = rec["verification_vs_round2"]
                bad = v["status"] == "MISMATCH" or any(c["status"] == "MISMATCH" for c in rec["checks"].values())
                any_mismatch |= bad
                extra_txt = (f" log_loss refit {v['log_loss_refit']:.6f} round2 {v['log_loss_round2']:.6f}" if "log_loss_refit" in v
                             else f" rmse refit {v['rmse_refit']:.6f} round2 {v['rmse_round2']:.6f}" if "rmse_refit" in v else "")
                log(f"{cohort:9s} {task:12s} {fam:13s} n_train={len(tr):6d} n_val={len(va):5d} device={cfg['device']} {cfg['setting']:8s} "
                    f"{rec['fit_predict_seconds']:6.1f}s  vs round 2: {v['status']:10s} max|diff|="
                    f"{v.get('max_abs_diff', float('nan')):.3e}{extra_txt}" + ("  <-- CHECK FAILED" if bad else ""))
                records.append(rec)

    manifest = {
        "run": C.RUN_NAME, "stage": "catalogue_save", "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "labels_version": "v3.1", "test_partition_opened": False, "partitions_used": list(crc.PARTITIONS),
        "n_models": len(records), "device_override": args.device_override,
        "any_check_failed": bool(any_mismatch), "environment": env,
        "inputs_sha256": pins, "input_pins_verified": not args.skip_input_pins,
        "code_sha256": {"01_catalogue_save.py": C.sha256_file(Path(__file__)), "r2s_common.py": C.sha256_file(HERE / "r2s_common.py"),
                        "frozen_model.py": C.PINNED_CODE["frozen_model.py"], "cr_common.py": C.PINNED_CODE["cr_common.py"]},
        "models": {r["model_id"]: {"stem": model_stem(r["cohort"], r["task"], r["family"]), "files": r["files"],
                                   "verification_status": r["verification_vs_round2"]["status"],
                                   "max_abs_diff_vs_round2": r["verification_vs_round2"].get("max_abs_diff"),
                                   "checks": {k: v["status"] for k, v in r["checks"].items()},
                                   "n_train": r["n_train"], "n_validation": r["n_validation"], "device": r["config"]["device"]}
                   for r in records},
    }
    C.write_json(args.manifest, manifest)
    log(f"wrote {len(records)} models to {args.out}; manifest {args.manifest}")
    if any_mismatch:
        log("AT LEAST ONE CHECK FAILED (see the lines marked above); the models are saved but must not be registered before it is understood")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
