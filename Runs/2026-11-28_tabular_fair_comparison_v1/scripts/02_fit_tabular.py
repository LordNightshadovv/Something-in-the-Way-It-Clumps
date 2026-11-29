#!/usr/bin/env python3
"""Stage 2 (Mac for the random forests and linear models; pt10 for LightGBM): fit the comparators on the shared TRAIN
clumps and save per-clump VALIDATION predictions (probability and the model's explicit hard label).

Comparators (names in tfc_models.COMPARATORS, plus the two optional linear variants):
  lgbm_frozen / rf_frozen                     frozen week-9 settings (selected on macro_f1 at 0.5): `original`
  lgbm_logloss_optimal / rf_logloss_optimal   best mean validation log loss of the same sweep: `shallow` / `leaf15`
  linear_l2_plain / linear_l2_missing_ind     optional, no indicators vs indicators (audit M6b)
Feature sets: full, no_midir_derived (== herschel_only), herschel_photometry_only (extra).  Seeds 42, 17, 103.
Outputs: <out-dir>/<stem>.csv (clump_id, y, probability_class_1, predicted) and <stem>.json (sidecar).  Nothing is
overwritten (`--resume` re-uses finished files).  Train and validation only; no held-out file exists in the bundle.

Label version (round 3).  `--label-version v3.2` (the default, `tfc_labels.DEFAULT_LABEL_VERSION`) or `v3.1` (round 2, for
comparison).  The bundle directory is checked against the receipt of that version BEFORE anything is fitted (fail closed: a bundle
of the other version, an edited file or a missing manifest stops the run), and every sidecar records the version and the receipt.
Directories default per version: v3.2 `outputs/inputs_v3_2`, `outputs/preds_v3_2`; v3.1 the legacy `outputs/inputs`, `outputs/preds`.

Models.  Every fitted model is saved (`tfc_modelio`): LightGBM as native text AND joblib, forests as joblib, linear models as
allow_pickle-free `.npz`, each with a json sidecar, plus `manifest.csv` (SHA-256 per file).  Default directory
`Models/round3_post_antigravity/catalogue/<run-id>/` for a real run (default `--out-dir`); `--smoke` or a non-default `--out-dir`
writes `<out-dir>/saved_models` instead, and `--smoke` refuses any directory named `Models`.

Examples (see outputs/PLAN.md):
  python -B scripts/02_fit_tabular.py --comparators rf_frozen rf_logloss_optimal linear_l2_plain linear_l2_missing_ind
  python -B scripts/02_fit_tabular.py --comparators lgbm_frozen lgbm_logloss_optimal --device cpu --jobs 4      # pt10
  python -B scripts/02_fit_tabular.py --comparators lgbm_frozen --device cuda --cuda-repeats 3                  # pt10, GPU
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import tfc_common as C
import tfc_cohort as K
import tfc_compare as P
import tfc_features as F
import tfc_labels as LV
import tfc_linear as L
import tfc_modelio as MIO
import tfc_models as M
from tfc_metrics import n_ties

ALL_COMPARATORS = list(M.COMPARATORS) + list(L.VARIANTS)
CANONICAL_SET = {"herschel_only": "no_midir_derived"}      # identical column tuples, asserted below


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def versions():
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def code_hashes():
    here = Path(__file__).resolve().parent
    return {p.name: C.sha256_file(p) for p in sorted(here.glob("*.py"))}


def canonical_sets(names):
    out, notes = [], {}
    for n in names:
        c = CANONICAL_SET.get(n, n)
        if c != n:
            assert F.get_feature_set(n) == F.get_feature_set(c), (n, c)
            notes[n] = f"same columns as {c}; fitted once as {c}"
        if c not in out:
            out.append(c)
    return out, notes


def job_meta(sample, task, comparator, feature_set, p1_mode, seed, repeat, **extra):
    cfg = M.comparator_spec(comparator, task) if comparator in M.COMPARATOR_FAMILY else None
    if cfg:
        base = {"family": cfg["family"], "setting": cfg["setting"], "preprocessing": "native", "seed_invariant": False}
    else:
        base = {"family": "logistic_l2", "setting": "cv_c_on_train", "seed_invariant": True,
                "preprocessing": L.PREPROCESSING_LABEL[L.VARIANTS[comparator]]}
    return {"sample": sample, "task": task, "comparator": comparator, "feature_set": feature_set, "p1_mode": p1_mode,
            "seed": int(seed) if not base["seed_invariant"] else None, "repeat": int(repeat), **base, **extra}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", nargs="+", default=list(C.SAMPLES), choices=list(C.SAMPLES))
    ap.add_argument("--tasks", nargs="+", default=["presence"], choices=list(C.TASKS))
    ap.add_argument("--feature-sets", nargs="+", default=["full", "no_midir_derived", "herschel_photometry_only"],
                    choices=sorted(F.FEATURE_SETS))
    ap.add_argument("--comparators", nargs="+", default=list(M.COMPARATORS), choices=ALL_COMPARATORS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--p1-modes", nargs="+", default=["none"], choices=list(K.P1_MODES))
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="LightGBM only")
    ap.add_argument("--cuda-repeats", type=int, default=1, help="repeats per (config, seed); >= 3 required for cuda")
    ap.add_argument("--cpu-repeats", type=int, default=1, help="CPU determinism check: >1 asserts bit-identical repeats")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--label-version", choices=list(LV.LABEL_VERSIONS), default=LV.DEFAULT_LABEL_VERSION,
                    help="presence-label version: v3.2 (round 3, default) or v3.1 (round 2); the bundle must be of this version")
    ap.add_argument("--bundle-dir", type=Path, default=None, help="default: outputs/inputs_v3_2 (v3.2) or outputs/inputs (v3.1)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: outputs/preds_v3_2 (v3.2) or outputs/preds (v3.1)")
    ap.add_argument("--resume", action="store_true", help="skip jobs whose files exist instead of refusing")
    ap.add_argument("--smoke", action="store_true", help="a smoke run: needs an explicit --out-dir, refuses a 'Models' directory")
    ap.add_argument("--models-dir", type=Path, default=None, help="where to save the fitted models (see the module docstring)")
    ap.add_argument("--run-id", default=None, help="name of the model directory below Models/.../catalogue/")
    ap.add_argument("--no-save-models", action="store_true", help="do not save models (smoke runs / non-default --out-dir only)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    version = LV.set_active(a.label_version)
    out_dir_is_default = a.out_dir is None
    if a.smoke and out_dir_is_default:
        sys.exit("--smoke needs an explicit --out-dir (smoke results never go to the default prediction directory)")
    if a.no_save_models and out_dir_is_default and not a.smoke:
        sys.exit("--no-save-models is refused for a run into the default prediction directory: every fitted model of a real run is saved")
    a.bundle_dir = a.bundle_dir or C.inputs_dir(version)
    a.out_dir = a.out_dir or C.preds_dir(version)
    if a.smoke and a.out_dir.resolve() in (C.preds_dir("v3.2").resolve(), C.preds_dir("v3.1").resolve()):
        sys.exit("--smoke may not write into a default prediction directory (outputs/preds_v3_2, outputs/preds): use a scratch --out-dir")
    run_id = a.run_id or MIO.default_run_id(version)
    save_models = not a.no_save_models
    models_dir = MIO.resolve_models_dir(a.models_dir, smoke=a.smoke, out_dir=a.out_dir, out_dir_is_default=out_dir_is_default,
                                        run_id=run_id) if save_models else None

    n_repeats = M.require_cuda_repeats(a.device, a.cuda_repeats if a.device == "cuda" else a.cpu_repeats)
    label_receipt = LV.verify_bundle(a.bundle_dir, version)                       # fail closed: wrong / edited bundle stops here
    log(f"label_version {version}: bundle {a.bundle_dir} verified against the receipt "
        f"(assembly summary {label_receipt['assembly_summary_sha256'][:12]}..., membership {label_receipt['membership_sha256'][:12]}...)")
    inputs_sha = {**label_receipt["bundle_files"], "bundle_manifest.json": label_receipt["bundle_manifest_sha256"]}
    sets, notes = canonical_sets(a.feature_sets)
    for s in sets:
        F.get_feature_set(s)                                 # forbidden-column assertion
    if a.seeds and set(a.seeds) != set(C.SEEDS):
        log("WARNING: seeds differ from the matched set", C.SEEDS, "- the aggregator will refuse unmatched seeds")
    uses_lgbm = any(M.COMPARATOR_FAMILY.get(c) == "lightgbm" for c in a.comparators)
    if uses_lgbm and not a.dry_run:
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            sys.exit("LightGBM is not installed here; run the lgbm_* comparators on pt10 (see outputs/PLAN.md)")
    jobs = []
    for sample in a.samples:
        for task in a.tasks:
            for fs in sets:
                for p1 in a.p1_modes:
                    if p1 != "none" and task != "presence":
                        continue
                    for comp in a.comparators:
                        if comp in M.COMPARATOR_FAMILY and M.comparator_alias_of(comp, task):
                            notes[f"{comp}@{task}"] = f"same setting as {M.comparator_alias_of(comp, task)}; not refitted"
                            continue
                        if comp in L.VARIANTS:
                            jobs.append((sample, task, comp, fs, p1, None, 0))
                        else:
                            for seed in a.seeds:
                                for rep in range(n_repeats if a.device == "cuda" or a.cpu_repeats > 1 else 1):
                                    if M.COMPARATOR_FAMILY[comp] == "random_forest" and rep:
                                        continue
                                    jobs.append((sample, task, comp, fs, p1, seed, rep))
    log(f"{len(jobs)} fits planned; aliases: {notes}")
    log("models: " + (f"saved to {models_dir}" if save_models else "NOT saved (--no-save-models)"))
    if a.dry_run:
        for j in jobs[:12]:
            print(j)
        for comp in a.comparators:
            for task in a.tasks:
                if comp in M.COMPARATOR_FAMILY and M.COMPARATOR_FAMILY[comp] == "lightgbm":
                    print(task, comp, M.lightgbm_params(M.comparator_spec(comp, task)["setting"], device=a.device, n_jobs=a.jobs))
        return

    a.out_dir.mkdir(parents=True, exist_ok=True)
    alias_path = a.out_dir / "feature_set_aliases.json"
    if notes and not alias_path.exists():
        C.write_json(alias_path, notes)
    cache = {}
    ver, hashes = versions(), code_hashes()
    membership = pd.read_csv(a.bundle_dir / "membership.csv", dtype={"clump_id": str})

    def frames(sample, task, p1):
        key = (sample, task, p1)
        if key not in cache:
            tr = K.shared_frame(sample, task, "train", bundle_dir=a.bundle_dir, membership=membership, p1_mode=p1)
            va = K.shared_frame(sample, task, "validation", bundle_dir=a.bundle_dir, membership=membership, p1_mode=p1)
            assert not set(tr.clump_id) & set(va.clump_id) and not set(tr.component) & set(va.component)
            cache[key] = (tr, va)
        return cache[key]

    pending_repeats, determinism, n_saved = {}, {}, 0
    for sample, task, comp, fs, p1, seed, rep in jobs:
        tr, va = frames(sample, task, p1)
        meta = job_meta(sample, task, comp, fs, p1, seed if seed is not None else 0, rep,
                        n_train=int(len(tr)), n_val=int(len(va)), train_base_rate=float(tr.y.mean()),
                        val_base_rate=float(va.y.mean()), features=list(F.get_feature_set(fs)),
                        device=a.device if M.COMPARATOR_FAMILY.get(comp) == "lightgbm" else "cpu", jobs=a.jobs,
                        label_version=version, label_receipt=label_receipt, smoke=bool(a.smoke))
        meta["seed"] = None if meta["seed_invariant"] else int(seed)
        stem = P.pred_stem({**meta, "seed": meta["seed"] if meta["seed"] is not None else "NA"})
        csv_path, json_path = a.out_dir / f"{stem}.csv", a.out_dir / f"{stem}.json"
        if meta["family"] == "lightgbm" and meta["device"] == "cpu" and n_repeats > 1 and rep > 0:
            key = (sample, task, comp, fs, p1, seed)
            if a.resume and key not in pending_repeats:
                stem0 = P.pred_stem({**meta, "seed": meta["seed"], "repeat": 0})
                if (a.out_dir / f"{stem0}.csv").exists() and (a.out_dir / f"{stem0}.json").exists():
                    log("skip (repeat of resumed fit)", stem)
                    continue
        if csv_path.exists() or json_path.exists():
            if a.resume and csv_path.exists() and json_path.exists():
                if save_models and not (models_dir / f"{stem}.json").exists():
                    raise RuntimeError(f"{stem}: predictions exist but no saved model in {models_dir}: it was fitted without saving; "
                                       "use a new --out-dir (every fitted model of a real run must be saved)")
                log("skip (exists)", stem)
                continue
            raise FileExistsError(f"{stem} exists; use --resume or choose a new --out-dir")
        Xtr, Xva = F.select_columns(tr, fs), F.select_columns(va, fs)
        ytr = tr.y.to_numpy().astype(int)
        t0 = time.time()
        if comp in L.VARIANTS:
            model = L.fit_linear(Xtr, ytr, tr.component, add_indicators=L.VARIANTS[comp])
            meta["selected_C"] = model.c
            meta["preprocessing_detail"] = model.pre.describe()
            meta["cv_log_loss_by_C"] = model.cv_table.to_dict("records")
            meta["unseen_missing_in_validation"] = model.pre.unseen_missing_counts(Xva)
        else:
            cfg = M.comparator_spec(comp, task)
            model, info = M.fit_tree(cfg["family"], cfg["setting"], Xtr, ytr, tr.component, seed,
                                     device=meta["device"], jobs=a.jobs)
            meta["parameters"] = info["parameters"]
            meta["selected_features"] = info["selected_features"]
        p, yhat = M.predict_both(model, Xva)
        meta.update(fit_predict_seconds=round(time.time() - t0, 2), n_exact_ties=n_ties(p),
                    n_predict_vs_strict_disagreements=int(np.count_nonzero(yhat != (p > 0.5))),
                    versions=ver, code_sha256=hashes)
        if meta["family"] == "lightgbm" and meta["device"] == "cpu" and n_repeats > 1:   # determinism check
            key = (sample, task, comp, fs, p1, seed)
            if rep == 0:
                pending_repeats[key] = p
            elif key not in pending_repeats:                   # rep 0 was finished in an earlier (resumed) run
                continue
            else:
                same = np.array_equal(pending_repeats[key], p)
                determinism[stem.replace(f"__r{rep}", "")] = {"bit_identical_to_first_fit": bool(same), "repeat": rep,
                                                              "max_abs_difference": float(np.max(np.abs(pending_repeats[key] - p)))}
                if not same:
                    raise RuntimeError(f"CPU LightGBM is not deterministic for {stem}: max diff "
                                       f"{np.max(np.abs(pending_repeats[key] - p)):.3g}")
                continue                                       # repeats beyond the first are checks, not outputs
        if save_models:                       # models first: a prediction file on disk implies that its model is saved
            saved = (MIO.save_linear(model, meta, models_dir, stem, overwrite=a.resume) if comp in L.VARIANTS else
                     MIO.save_tree(model, meta, models_dir, stem, family=meta["family"], overwrite=a.resume))
            MIO.write_sidecar(models_dir, stem, saved, label_version=version, label_receipt=label_receipt, inputs_sha256=inputs_sha,
                              code_sha256=hashes, versions=ver, run_id=run_id, smoke=a.smoke, overwrite=a.resume)
            n_saved += 1
        out = pd.DataFrame({"clump_id": va.clump_id.to_numpy(), "y": va.y.to_numpy().astype(int),
                            "probability_class_1": p, "predicted": yhat})
        out.to_csv(csv_path, index=False, float_format="%.17g")
        C.write_json(json_path, meta)
        log(f"{stem}  n_train={len(tr)} n_val={len(va)} {meta['fit_predict_seconds']}s ties={meta['n_exact_ties']}")

    if save_models:
        manifest = MIO.write_manifest(models_dir)
        log(f"saved {n_saved} models to {models_dir}; manifest {manifest} ({len(MIO.read_manifest(models_dir))} files)")

    if determinism:
        path = a.out_dir / "cpu_determinism_check.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        C.write_json(path, {**old, **determinism})
        log(f"CPU determinism: {sum(v['bit_identical_to_first_fit'] for v in determinism.values())}/{len(determinism)} repeats bit-identical")

    # CUDA: record the per-row probability spread over the repeats of each (config, seed)
    if a.device == "cuda":
        groups = {}
        for jp in sorted(a.out_dir.glob("*.json")):
            m = json.loads(jp.read_text())
            if m.get("device") == "cuda":
                key = re.sub(r"__r\d+$", "", jp.stem)
                groups.setdefault(key, []).append(jp.with_suffix(".csv"))
        spread = {}
        for key, paths in groups.items():
            if len(paths) >= 2:
                mat = np.vstack([pd.read_csv(q).probability_class_1.to_numpy() for q in paths])
                spread[key] = M.probability_spread(mat)
        if spread:
            C.write_json(a.out_dir / "cuda_probability_spread.json", spread)


if __name__ == "__main__":
    main()
