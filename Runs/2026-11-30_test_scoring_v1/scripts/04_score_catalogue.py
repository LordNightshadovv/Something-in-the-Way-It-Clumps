#!/usr/bin/env python3
"""Score the listed catalogue models (round 3: 52 models; round 2: 18 models) on one partition.  ONE-SHOT machinery; dry run = validation.

What is scored (read from ``Policies/round2_round3_test_plan_v1.json`` through ``ts_common``; nothing is hard-coded here):
  round 3  (labels v3.2)  lgbm_logloss_optimal, lgbm_frozen, rf_logloss_optimal, rf_frozen (seeds 42, 17, 103), linear_l2_missing_ind;
                          tasks presence, binary_class; samples A, B; feature set ``full``; p1-none.  binary_class ``*_logloss_optimal``
                          is the frozen alias (one file, listed under both names in the summary).
  round 2  (labels v3.1)  cohorts shared_A, shared_B, own x presence / binary_class / mean_class x lightgbm / random_forest, seed 42.
Every model predicts EVERY row of the frozen week-9 loader for its task and the chosen partition (the model's own full cohort); the
shared cohorts are subsets by ``clump_id`` and are formed downstream (05).  Nothing here depends on the other rows of the frame, so the
prediction of a row equals the prediction the validation runs stored for it (checked in the dry run).

Phases (``--phase``):
  build_inputs  (Mac)  verifies the three freeze records and the SHA-256 of every model file about to be loaded (``ts_common``), then writes
                       ``<out>/inputs/{r3,r2}_<task>.csv`` (clump_id, y, the 14 base features, component; ``%.17g``, read back with
                       ``float_precision=round_trip`` exactly as the fits' bundles were), ``INPUTS_MANIFEST.json``, ``MODEL_HASHES.json`` (frozen SHA-256 of every
                       model file; the only hash reference available on pt10, where the repository does not exist) and ``MODEL_FILES.txt`` (for rsync).
  predict       (Mac: random forests + linear;  pt10 runtime: LightGBM native text, and the round-2 forests) re-checks the inputs manifest (partition, plan SHA-256,
                       file hashes) and every model file hash, then predicts: ``<out>/preds_catalogue_r3/<stem>.csv``, ``<out>/preds_catalogue_r2/<stem>.csv``
                       (clump_id, y, pred, + the stored files' columns) and ``<out>/catalogue_scoring_summary.json``.  Validation mode compares each prediction
                       file with the stored one (round 3: ``Runs/2026-11-28_tabular_fair_comparison_v1/outputs/preds_v3_2``; round 2: the predictions the save run recorded
                       for the saved model, ``Runs/2026-11-29_round2_save_v1/outputs/cat_preds_refit``) and records max |diff|.
Model loading: LightGBM from the native ``.lgbm.txt`` with the z-score parameters of the sidecar (no unpickling); linear from the
allow_pickle=False ``.npz`` (``tfc_modelio.SavedLinear``); forests via joblib ONLY after the SHA-256 check (``tfc_modelio.load_tree`` for round 3;
the pinned frozen ``model.py`` imported as module ``model`` for the round-2 pickles).  ``--families`` / ``--rounds`` select what runs in this environment.

Loaders.  Validation: ``tfc_cohort.load_catalogue_rows`` UNCHANGED (frozen week-9 ``data.load_split`` pointed at the assembly of the label version, loader
metadata checked against the receipt).  Held-out partition: ``_held_out_rows`` (the only function that passes the loader's access flag; reachable
only after ``ts_common.start`` has passed - it checks ``_GUARD``): the same body as ``load_catalogue_rows`` with the frozen loader's own flag, which
hash-checks every file it reads against ``assembly_summary.json`` (itself pinned by the label receipt); the receipt has no per-partition y hash for the held-out
partition, so the loader's file hashes are compared with ``output_sha256`` of that summary instead.  ``--check-paths-only`` prints whether the expected files
exist (``os.path.exists``) and opens nothing.

Usage (dry run, Mac):  python 04_score_catalogue.py --phase build_inputs --partition validation --out <dir>/inputs_run
                       python 04_score_catalogue.py --phase predict --partition validation --inputs <dir>/inputs_run/inputs --out <dir>/pred_mac --families random_forest linear --rounds r3
       (pt10)          ~/astro-week9-pilot-20261121/runtime/bin/python -I 04_score_catalogue.py --phase predict ... --families lightgbm random_forest --rounds r3 r2
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

import ts_common as TS

STEP = "04_score_catalogue"
FEATURES = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass", "f70_1kpc", "f160_1kpc", "f250_1kpc", "f350_1kpc",
            "f500_1kpc", "color_70_250", "color_250_350"]
ROUND_VERSION = {"r3": "v3.2", "r2": "v3.1"}
TASK_TO_CAT = {"presence": "presence", "binary_class": "classification", "mean_class": "regression"}
TFC_SCRIPTS = TS.TFC / "scripts"
R2S_SCRIPTS = TS.R2SAVE / "scripts"
_GUARD = {"ok": False}            # set by main() only after ts_common.start() returned (the guards of the partition switch passed)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _tfc():
    """The frozen run's modules (read-only imports; the run is never edited)."""
    sys.path.insert(0, str(TFC_SCRIPTS))
    import tfc_common as C
    import tfc_cohort as K
    import tfc_labels as L
    import tfc_modelio as MIO
    return C, K, L, MIO


# ---- the plan -> model lists ------------------------------------------------------------------------------------------------
def r3_models(plan: dict):
    """Unique round-3 model files; aliases (binary_class ``*_logloss_optimal``) are listed under the stem they share."""
    by_stem = {}
    for e in TS.expand_catalogue_round3(plan):
        d = by_stem.setdefault(e["stem"], {**e, "round": "r3", "names": []})
        d["names"].append({"sample": e["sample"], "task": e["task"], "comparator": e["comparator"], "alias_of": e["alias_of"]})
    out = []
    for stem, d in by_stem.items():
        comp = d["comparator"] if not d["alias_of"] else d["alias_of"]
        d["family"] = "linear" if comp.startswith("linear") else ("lightgbm" if comp.startswith("lgbm") else "random_forest")
        d["file_comparator"] = comp
        ext = {"linear": ".npz", "lightgbm": ".lgbm.txt", "random_forest": ".joblib"}[d["family"]]
        d["model_file"] = TS.R3_CAT_MODELS / f"{stem}{ext}"
        d["sidecar"] = TS.R3_CAT_MODELS / f"{stem}.json"
        d["ref"] = TS.TFC / "outputs/preds_v3_2" / f"{stem}.csv"
        d["ref_col"] = "probability_class_1"
        out.append(d)
    return out


def r2_models(plan: dict):
    out = []
    for e in TS.expand_catalogue_round2(plan):
        d = {**e, "round": "r2", "names": [{"cohort": e["cohort"], "task": e["task"], "family": e["family"]}], "family": e["family"]}
        ext = ".lgbm.txt" if e["family"] == "lightgbm" else ".joblib"
        d["model_file"] = TS.R2_CAT_MODELS / f"{e['stem']}{ext}"
        d["sidecar"] = TS.R2_CAT_MODELS / f"{e['stem']}.json"
        d["ref"] = TS.R2SAVE / "outputs/cat_preds_refit" / f"{e['stem']}.csv"
        d["ref_col"] = "predicted" if e["task"] == "mean_class" else "probability_class_1"
        out.append(d)
    return out


def model_files_of(m: dict):
    return [m["model_file"], m["sidecar"]]


# ---- loaders ------------------------------------------------------------------------------------------------------------------
def load_rows(partition: str, task: str, version: str):
    """The frozen loader's rows (cell D, buffer 0, 14 base features, complete_physical, sky region) of one task and partition."""
    C, K, L, _ = _tfc()
    if partition in C.PARTITIONS:
        return K.load_catalogue_rows(partition, task, label_version=version)      # the validation path of the frozen run, unchanged
    return _held_out_rows(partition, task, version)


def _held_out_rows(partition: str, task: str, version: str):
    """Held-out branch: the body of ``tfc_cohort.load_catalogue_rows`` with the frozen loader's access flag.  Guarded."""
    if not _GUARD["ok"]:
        raise TS.TestRefused("held-out rows requested before the partition switch of ts_common.start() passed")
    C, K, L, _ = _tfc()
    from tfc_features import BASE_FEATURES, assert_no_forbidden
    data = C.load_frozen("data", version)
    X, y, ids, groups, meta = data.load_split(C.ROOT, partition, C.CELL, C.BUFFER, feature_set="base", complete_physical=True,
                                              task=C.TASK_TO_CAT[task], allow_test=True)      # GUARDED: the only use of the loader's access flag
    r = L.receipt(version)
    hashes = meta.get("input_sha256", {})
    asm = str(Path(r["assembly_rel"]) / "assembly_summary.json")
    if hashes.get(asm) != r["assembly_summary_sha256"]:
        raise L.LabelReceiptError(f"label_version {version}: the loader did not read {asm} with the receipt hash")
    summary = json.loads((C.ROOT / r["assembly_rel"] / "assembly_summary.json").read_text())
    for rel, h in hashes.items():                         # every file the loader read equals the summary's recorded hash (it also checked this itself)
        name = Path(rel).name
        if name in summary["output_sha256"] and summary["output_sha256"][name] != h:
            raise L.LabelReceiptError(f"{rel}: hash differs from output_sha256 of the assembly summary")
    meta = {**meta, "label_version": version}
    assert tuple(X.columns) == BASE_FEATURES, "the frozen loader's columns changed"
    assert_no_forbidden(X.columns, "frozen loader output")
    frame = X.copy()
    frame.insert(0, "component", groups.astype(str).to_numpy())
    frame.insert(0, "y", y.to_numpy())
    frame.insert(0, "clump_id", ids.astype(str).to_numpy())
    return frame, meta


def expected_loader_paths(partition: str, version: str) -> dict:
    """The files the frozen loader would read for ``partition`` (names built by the loader's own formatting).  Paths only; nothing is opened."""
    C, _, L, _ = _tfc()
    d = C.load_frozen("data", version)
    stem = f"{partition}_buffer_{C.BUFFER}arcmin"
    asm = C.ROOT / L.receipt(version)["assembly_rel"]
    out = {f"{k}_{stem}": asm / f"{k}_{stem}.csv" for k in ("X", "y", "ids")}
    out[f"split_{stem}"] = C.ROOT / d.SPATIAL / f"{stem}.csv"
    return {k: str(v) for k, v in out.items()}


# ---- build_inputs -------------------------------------------------------------------------------------------------------------
def phase_build_inputs(ctx, args):
    plan = ctx.plan
    freezes = TS.verify_freezes(skip=("image_round3",))                         # aborts on any difference
    log("freeze records verified:", {k: v.get("n_hashes") for k, v in freezes.items()})
    models = r3_models(plan) + r2_models(plan)
    files = sorted({str(p.resolve().relative_to(TS.ROOT.resolve())) for m in models for p in model_files_of(m)})
    hashes = TS.verify_model_files([TS.ROOT / f for f in files])                 # abort on any mismatch / unknown file
    log(f"{len(files)} model files hash-verified against the freeze records")
    (ctx.out / "MODEL_HASHES.json").write_text(json.dumps(hashes, indent=1) + "\n")
    (ctx.out / "MODEL_FILES.txt").write_text("\n".join(files) + "\n")
    d = ctx.out / "inputs"
    d.mkdir(exist_ok=True)
    man_files, loader_meta = {}, {}
    for rnd, cat in (("r3", plan["round3"]["catalogue"]), ("r2", plan["round2"]["catalogue"])):
        for task in cat["tasks"]:
            frame, meta = load_rows(ctx.partition, task, ROUND_VERSION[rnd])
            path = d / f"{rnd}_{task}.csv"
            if ctx.is_test and path.exists():
                raise TS.TestRefused(f"refusing to overwrite {path}")
            frame.to_csv(path, index=False, float_format="%.17g")
            man_files[path.name] = {"sha256": TS.sha256_file(path), "rows": int(len(frame)), "columns": list(frame.columns)}
            loader_meta[f"{rnd}/{task}"] = {k: v for k, v in meta.items() if k not in ("input_sha256",)}
            loader_meta[f"{rnd}/{task}"]["input_sha256"] = dict(meta.get("input_sha256", {}))
            log(f"{rnd} {task}: {len(frame)} rows, base rate {float(np.mean(frame.y)):.4f}")
    ctx.write_json("inputs/INPUTS_MANIFEST.json", {"partition": ctx.partition, "label_versions": ROUND_VERSION, "files": man_files,
                                                  "loader_metadata": loader_meta, "freezes": freezes,
                                                  "n_model_files_verified": len(files)})
    log("inputs written to", d)


# ---- predict --------------------------------------------------------------------------------------------------------------------
def read_inputs(inputs: Path, ctx) -> dict:
    man = json.loads((inputs / "INPUTS_MANIFEST.json").read_text())
    meta = man["_meta"]
    if meta["partition"] != ctx.partition or man["partition"] != ctx.partition:
        raise RuntimeError(f"the inputs were built for partition {man['partition']!r}, this run is {ctx.partition!r}")
    if meta["plan_sha256"] != ctx.plan_sha:
        raise RuntimeError("the inputs were built from another plan file (plan SHA-256 differs)")
    frames = {}
    for name, rec in man["files"].items():
        p = inputs / name
        if TS.sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"{p}: SHA-256 differs from the inputs manifest (damaged copy?)")
        key = name[:-4]
        frames[key] = pd.read_csv(p, dtype={"clump_id": str, "component": str}, float_precision="round_trip")
        if len(frames[key]) != rec["rows"]:
            raise RuntimeError(f"{p}: row count differs from the manifest")
    ctx.inputs.update({f"inputs/{n}": r["sha256"] for n, r in man["files"].items()})
    return frames


def _has_repository() -> bool:
    """True on the Mac (the git repository exists: the freeze records AND every file they hash are present).  pt10 holds the freeze JSON files
    (03 needs their model hashes) but not the files they hash, so it relies on MODEL_HASHES.json from build_inputs; the test is the repository
    itself (same rule as ``ts_common.require_test_authorised``), not the presence of a freeze record."""
    return (TS.ROOT / ".git").exists()


def verify_models(models, inputs: Path) -> dict:
    """Repository present: the freeze records.  Otherwise (pt10): MODEL_HASHES.json written by build_inputs on the Mac after it checked the records."""
    paths = [p for m in models for p in model_files_of(m)]
    if _has_repository():
        return TS.verify_model_files(paths)
    idx = json.loads((inputs.parent / "MODEL_HASHES.json").read_text()) if (inputs.parent / "MODEL_HASHES.json").exists() else json.loads((inputs / "MODEL_HASHES.json").read_text())
    got, bad = {}, []
    for p in paths:
        rel = str(Path(p).resolve().relative_to(TS.ROOT.resolve()))
        h = TS.sha256_file(p)
        got[rel] = h
        if idx.get(rel) != h:
            bad.append(rel)
    if bad:
        raise TS.FreezeError(f"{len(bad)} model files differ from MODEL_HASHES.json: {bad[:3]}")
    return got


def _transform_params(side: dict, rnd: str) -> dict:
    t = side["transform"]
    if rnd == "r3":
        return t
    return {"usable_features": t["usable_features"], "mean": t["scaler_mean"], "scale": t["scaler_scale"], "features_used_by_estimator": t["features_"]}


def _frozen_model_module():
    """Round-2 pickles refer to module ``model`` (the pinned frozen week-9 model.py), imported by path with its SHA-256 checked."""
    sys.path.insert(0, str(R2S_SCRIPTS))
    import r2s_common as R2C
    return R2C.frozen_model()


def predict_one(m: dict, frame: pd.DataFrame, task: str, expected_sha: str, MIO) -> pd.DataFrame:
    X = frame[FEATURES]
    side = json.loads(Path(m["sidecar"]).read_text())
    # ``component`` (the catalogue loader's shared_entity_component_id, read as a string) travels with the predictions: 05 uses it as the cluster id
    # of every cohort that holds catalogue-only clumps (not in the export index); without it those cohorts were bootstrapped iid only.
    out = pd.DataFrame({"clump_id": frame.clump_id.to_numpy(), "y": frame.y.to_numpy(), "component": frame.component.to_numpy()})
    fam = m["family"]
    if fam == "lightgbm":
        import lightgbm as lgb
        Xs = MIO.apply_transform_params(_transform_params(side, m["round"]), X).to_numpy(dtype=np.float64)
        raw = lgb.Booster(model_file=str(m["model_file"])).predict(Xs)
        if m["round"] == "r2" and task == "mean_class":
            out["pred"], out["predicted"], out["raw_prediction"] = np.clip(raw, 1.0, 2.0), np.clip(raw, 1.0, 2.0), raw
        else:
            out["pred"], out["probability_class_1"], out["predicted"] = raw, raw, (raw > 0.5).astype(np.int8)
    elif fam == "linear":
        model = MIO.load_linear(m["model_file"], expected_sha)
        p = model.predict_proba(X)[:, 1]
        out["pred"], out["probability_class_1"], out["predicted"] = p, p, np.asarray(model.predict(X)).astype(np.int8)
    elif fam == "random_forest":
        if m["round"] == "r3":
            model = MIO.load_tree(m["model_file"], expected_sha)
            p = np.asarray(model.predict_proba(X))[:, 1]
            out["pred"], out["probability_class_1"], out["predicted"] = p, p, np.asarray(model.predict(X)).astype(np.int8)
        else:
            import joblib
            _frozen_model_module()
            if TS.sha256_file(m["model_file"]) != expected_sha:           # joblib is a pickle: hash first (verify_models did; repeated at the point of use)
                raise TS.FreezeError(f"{m['model_file']}: SHA-256 differs at load time")
            model = joblib.load(str(m["model_file"]))
            if task == "mean_class":
                raw = np.asarray(model.predict_raw(X))
                out["pred"], out["predicted"], out["raw_prediction"] = np.clip(raw, 1.0, 2.0), np.clip(raw, 1.0, 2.0), raw
            else:
                p = np.asarray(model.predict_proba(X))[:, 1]
                out["pred"], out["probability_class_1"], out["predicted"] = p, p, (p > 0.5).astype(np.int8)       # plan hard_label_rule "p > 0.5"
    else:
        raise ValueError(fam)
    return out


def compare_stored(pred: pd.DataFrame, m: dict) -> dict:
    """Compare our prediction file with the file the validation run stored for the same model (reference columns get the suffix ``__ref``)."""
    ref_path = Path(m["ref"])
    if not ref_path.exists():
        return {"status": "no_reference_file", "reference": str(ref_path)}
    ref = pd.read_csv(ref_path, dtype={"clump_id": str}, float_precision="round_trip")
    ref = ref.rename(columns=lambda c: c if c == "clump_id" else f"{c}__ref")
    j = ref.merge(pred, on="clump_id", how="left", validate="one_to_one")
    rc = f"{m['ref_col']}__ref"
    mine, theirs = j["pred"].to_numpy(float), j[rc].to_numpy(float)
    miss = int(np.isnan(mine).sum())
    ok = ~np.isnan(mine)
    rec = {"status": "compared", "reference": str(ref_path.relative_to(TS.ROOT)), "reference_column": m["ref_col"], "n_reference_rows": int(len(ref)),
           "n_reference_ids_missing_from_prediction": miss,
           "max_abs_diff": float(np.max(np.abs(mine[ok] - theirs[ok]))) if ok.any() else float("nan"),
           "n_rows_exactly_equal": int((mine[ok] == theirs[ok]).sum()),
           "y_equal": bool(np.array_equal(j["y"].to_numpy(float)[ok], j["y__ref"].to_numpy(float)[ok]))}
    if "predicted__ref" in j and "predicted" in j and m["ref_col"] == "probability_class_1":
        rec["n_hard_label_disagreements"] = int((j["predicted"].to_numpy(float)[ok] != j["predicted__ref"].to_numpy(float)[ok]).sum())
    if "raw_prediction__ref" in j and "raw_prediction" in j:
        rec["max_abs_diff_raw_prediction"] = float(np.max(np.abs(j["raw_prediction"].to_numpy(float)[ok] - j["raw_prediction__ref"].to_numpy(float)[ok])))
    return rec


def phase_predict(ctx, args):
    plan = ctx.plan
    inputs = Path(args.inputs)
    frames = read_inputs(inputs, ctx)
    models = [m for m in (r3_models(plan) + r2_models(plan)) if m["round"] in args.rounds and m["family"] in args.families
              and (not args.only or f"{m['round']}:{m['family']}" in args.only)]
    have_lgbm = True
    try:
        import lightgbm  # noqa: F401
        lgbm_version = lightgbm.__version__
    except ImportError:
        have_lgbm, lgbm_version = False, None
    skipped = [m["stem"] for m in models if m["family"] == "lightgbm" and not have_lgbm]
    models = [m for m in models if not (m["family"] == "lightgbm" and not have_lgbm)]
    if _has_repository():
        TS.verify_freezes(skip=("image_round3",))
    hashes = verify_models(models, inputs)
    _, _, _, MIO = _tfc()
    env = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgbm_version,
           "host": platform.node(), "platform": platform.platform()}
    try:
        import sklearn
        env["scikit-learn"] = sklearn.__version__
    except ImportError:
        pass
    summary = {"environment": env, "skipped_missing_lightgbm": skipped, "models": {}}
    for m in models:
        task = m["task"]
        frame = frames[f"{m['round']}_{task}"]
        rel = str(Path(m["model_file"]).resolve().relative_to(TS.ROOT.resolve()))
        pred = predict_one(m, frame, task, hashes[rel], MIO)
        if not np.isfinite(pred["pred"].to_numpy(float)).all():
            raise RuntimeError(f"{m['stem']}: non-finite predictions")
        d = ctx.out / f"preds_catalogue_{m['round']}"
        d.mkdir(exist_ok=True)
        path = d / f"{m['stem']}.csv"
        if ctx.is_test and path.exists():
            raise TS.TestRefused(f"refusing to overwrite {path}")
        pred.to_csv(path, index=False, float_format="%.17g")
        rec = {"round": m["round"], "family": m["family"], "task": task, "n_rows": int(len(pred)), "names": m["names"],
               "model_file": rel, "model_file_sha256": hashes[rel], "sidecar_sha256": hashes[str(Path(m["sidecar"]).resolve().relative_to(TS.ROOT.resolve()))],
               "prediction_file": str(path.relative_to(ctx.out)), "prediction_sha256": TS.sha256_file(path)}
        if not ctx.is_test:
            rec["vs_stored"] = compare_stored(pred, m)
        summary["models"][m["stem"]] = rec
        log(f"{m['round']} {m['stem']}: {len(pred)} rows" + (f", max|diff| vs stored {rec['vs_stored'].get('max_abs_diff')}" if not ctx.is_test else ""))
    if not ctx.is_test:
        diffs = {}
        for stem, r in summary["models"].items():
            v = r.get("vs_stored", {})
            if v.get("status") == "compared":
                diffs.setdefault((r["round"], r["family"]), []).append(v["max_abs_diff"])
        summary["max_abs_diff_by_round_family"] = {f"{k[0]}/{k[1]}": {"n_models": len(v), "max": float(np.nanmax(v))} for k, v in sorted(diffs.items())}
    ctx.write_json("catalogue_scoring_summary.json", summary)
    log("summary written; models scored:", len(summary["models"]), "skipped (no LightGBM here):", len(skipped))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    TS.add_common_args(ap)
    ap.add_argument("--phase", choices=["build_inputs", "predict"], default=None)
    ap.add_argument("--inputs", type=Path, default=None, help="predict: the <out>/inputs directory written by build_inputs")
    ap.add_argument("--rounds", nargs="+", default=["r3", "r2"], choices=["r3", "r2"])
    ap.add_argument("--families", nargs="+", default=["lightgbm", "random_forest", "linear"], choices=["lightgbm", "random_forest", "linear"])
    ap.add_argument("--only", nargs="+", default=None, metavar="ROUND:FAMILY",
                    help="restrict to e.g. r3:lightgbm r2:lightgbm r2:random_forest (pt10 holds only those model files)")
    ap.add_argument("--check-paths-only", action="store_true", help="print whether the expected loader files exist (os.path.exists) and exit; opens nothing")
    argv = sys.argv[1:]
    if "--check-paths-only" in argv and "--out" not in argv:
        argv += ["--out", os.devnull]                    # nothing is written in this mode
    a = ap.parse_args(argv)
    if a.check_paths_only:                                # existence only: no partition file is opened, so no guard is needed
        res = {rnd: {k: os.path.exists(v) for k, v in expected_loader_paths(a.partition, v_).items()} for rnd, v_ in ROUND_VERSION.items()}
        print(json.dumps(res, indent=1))
        sys.exit(0 if all(all(x.values()) for x in res.values()) else 1)
    if a.phase is None:
        ap.error("--phase is required")
    ctx = TS.start(a, STEP)                               # test mode: every guard, the new output directory and the lock file
    _GUARD["ok"] = True
    if a.phase == "build_inputs":
        phase_build_inputs(ctx, a)
    else:
        if a.inputs is None:
            ap.error("--inputs is required for --phase predict")
        phase_predict(ctx, a)


if __name__ == "__main__":
    main()
