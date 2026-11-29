"""Synthetic stand-ins for the round-2 inputs (no project data, no test partition)."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass", "f70_1kpc", "f160_1kpc",
            "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_70_250", "color_250_350"]
TASKS = ("presence", "binary_class", "mean_class")
TASK_TO_CAT = {"presence": "presence", "binary_class": "classification", "mean_class": "regression"}


def frozen_configs() -> dict:
    """The structure of outputs/pt10_inputs/frozen_configs.json (settings copied from it; 800 rounds etc. are cheap on 300 rows)."""
    def lgbm(task, setting, overrides, params):
        return {"task": task, "estimator": "lightgbm", "setting": setting, "overrides": overrides, "parameters": params, "seed": 42,
                "jobs": 2, "device": "cuda", "feature_set": "base", "selection": "all", "missing_treatment": "lightgbm_native"}

    def rf(task, setting, overrides, params):
        return {"task": task, "estimator": "random_forest", "setting": setting, "overrides": overrides, "parameters": params, "seed": 42,
                "jobs": 2, "device": "cpu", "feature_set": "base", "selection": "all", "missing_treatment": "training_median"}
    sh = {"learning_rate": 0.03, "n_estimators": 100, "num_leaves": 7, "min_child_samples": 50}
    return {"configs": {
        "regression_lightgbm": lgbm("regression", "shallow", sh, sh),
        "regression_random_forest": rf("regression", "leaf15", {"min_samples_leaf": 15}, {"n_estimators": 100, "min_samples_leaf": 15}),
        "classification_lightgbm": lgbm("classification", "shallow", sh, sh),
        "classification_random_forest": rf("classification", "leaf15", {"min_samples_leaf": 15}, {"n_estimators": 100, "min_samples_leaf": 15}),
        "presence_lightgbm": lgbm("presence", "original", {}, {"learning_rate": 0.2, "n_estimators": 60, "num_leaves": 25}),
        "presence_random_forest": rf("presence", "original", {}, {"n_estimators": 100})}}


def make_catalogue_inputs(d: Path, n_train=260, n_val=90, seed=0, decoy_test_files=True) -> Path:
    """catalogue_{task}_{train,validation}.csv + membership.csv + frozen_configs.json (+ decoy 'test' files that must never be opened)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for task in TASKS:
        for part, n, off in (("train", n_train, 1000), ("validation", n_val, 5000)):
            X = rng.normal(size=(n, len(FEATURES))) * 3 + 5
            X[rng.random(X.shape) < 0.08] = np.nan
            z = np.nan_to_num(X[:, 0]) - np.nan_to_num(X[:, 1]) + rng.normal(size=n)
            if task == "mean_class":
                y = np.round(np.clip(1.5 + 0.12 * z + rng.normal(scale=0.1, size=n), 1.0, 2.0), 2)
            else:
                y = (z > np.median(z)).astype(int)
            ids = np.arange(off, off + n).astype(str)
            df = pd.DataFrame(X, columns=FEATURES)
            df.insert(0, "y", y)
            df.insert(0, "clump_id", ids)
            df["component"] = ids
            df.to_csv(d / f"catalogue_{task}_{part}.csv", index=False, float_format="%.17g")
            for s, keep in (("B", 0.8), ("A", 0.7)):
                sel = ids[rng.random(n) < keep]
                rows += [(s, task, part, c) for c in sel]
    pd.DataFrame(rows, columns=["sample", "task", "partition", "clump_id"]).to_csv(d / "membership.csv", index=False)
    (d / "frozen_configs.json").write_text(json.dumps(frozen_configs(), indent=1))
    if decoy_test_files:
        for task in TASKS:
            (d / f"catalogue_{task}_test.csv").write_text("clump_id,y\nDECOY,1\n")
        (d / "membership_test.csv").write_text("sample,task,partition,clump_id\nB,presence,test,DECOY\n")
    return d


# ------------------------------------------------------------------------------------------------------------------------------
# synthetic probe world (sample B only): export dir, features, v1 fits, selected configs, shared + combo reference predictions
# ------------------------------------------------------------------------------------------------------------------------------
def make_probe_world(root: Path, PL, mod, n=150, seed=1):
    """Builds everything 02_probe_save.py reads and the 'round-2' reference outputs it compares with (computed here with plain scikit-learn)."""
    from sklearn.linear_model import LogisticRegression, Ridge
    root = Path(root)
    exp, feat, fits = root / "export", root / "features", root / "fits"
    cat = make_catalogue_inputs(root / "cat_inputs", n_train=0 + 140, n_val=60, seed=seed, decoy_test_files=True)
    for p in (exp, feat, fits, root / "probe_preds"):
        p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    # index / labels: use the catalogue clump ids of the 'presence' task (train 1000.., validation 5000..) plus extra image-only clumps
    ids_tr = pd.read_csv(cat / "catalogue_presence_train.csv", dtype={"clump_id": str}).clump_id.tolist()
    ids_va = pd.read_csv(cat / "catalogue_presence_validation.csv", dtype={"clump_id": str}).clump_id.tolist()
    extra_tr = [str(2000 + i) for i in range(20)]
    extra_va = [str(6000 + i) for i in range(10)]
    ids = ids_tr + extra_tr + ids_va + extra_va
    part = ["train"] * (len(ids_tr) + len(extra_tr)) + ["validation"] * (len(ids_va) + len(extra_va))
    N = len(ids)
    pd.DataFrame({"clump_id": ids, "partition": part, "array_row": np.arange(N), "pmw_glon_deg": rng.uniform(10, 40, N)}).to_csv(
        exp / "B_index.csv", index=False)
    lab = {"clump_id": ids}
    for task in TASKS:
        # labels agree with the catalogue bundle for the shared clumps; image-only clumps get their own labels
        src = pd.concat([pd.read_csv(cat / f"catalogue_{task}_train.csv", dtype={"clump_id": str}, usecols=["clump_id", "y"]),
                         pd.read_csv(cat / f"catalogue_{task}_validation.csv", dtype={"clump_id": str}, usecols=["clump_id", "y"])]).set_index("clump_id").y
        y = np.array([src.get(c, np.nan) for c in ids], dtype=float)
        miss = np.isnan(y)
        y[miss] = (rng.random(miss.sum()) > 0.5).astype(float) if task != "mean_class" else np.round(rng.uniform(1, 2, miss.sum()), 2)
        lab[task] = y
        lab[f"eligible_{task}"] = np.ones(N, dtype=bool)
    pd.DataFrame(lab)[["clump_id", "presence", "eligible_presence", "binary_class", "eligible_binary_class", "mean_class", "eligible_mean_class"]].to_csv(
        exp / "B_labels.csv", index=False)
    np.save(exp / "B_brightness.npy", rng.normal(size=(N, 20)))
    np.save(exp / "B_brightness_allsub.npy", rng.normal(size=(N, 20)))
    np.save(exp / "B_validity.npy", rng.uniform(size=N))
    for net in ("resnet18", "convnext_tiny"):
        np.save(feat / f"B_{net}_field.npy", rng.normal(size=(N, 5, 6)).astype(np.float32))
        np.save(feat / f"B_{net}_target.npy", rng.normal(size=(N, 5, 6)).astype(np.float32))
    # v1 fits: the plain fit_probe loop (13 penalties), json + npz, exactly the files 02_probe_save.py reads
    S = mod.Sample("B", exp, exp, feat, {}, check_pins=False)
    sel_rows = []
    keys = []
    for net, fsets, vals in [("brightness", ("brightness",), ("none",)), ("brightness_allsub", ("brightness",), ("none",)),
                             ("resnet18", ("field", "field_target"), ("none", "validity")),
                             ("convnext_tiny", ("field", "field_target"), ("none", "validity"))]:
        for fs in fsets:
            for v in vals:
                for task in TASKS:
                    key = f"B__{net}__{fs}__{v}__{task}"
                    keys.append(key)
                    F = S.feature_block(net, fs, v)
                    tr, va = S.own_rows(task)
                    y = S.y(task)
                    Xtr, Xva = PL.standardize(F[tr], F[va])
                    kind = PL.TASK_KIND[task]
                    preds, grid = [], []
                    main = PL.TASK_MAIN_METRIC[task]
                    for lam in PL.PENALTY_GRID:
                        p = PL.sk_param(kind, lam, len(tr))
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            if kind == "clf":
                                m = LogisticRegression(C=p, penalty="l2", solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True).fit(Xtr, y[tr].astype(int))
                                pv = m.predict_proba(Xva)[:, 1]
                            else:
                                m = Ridge(alpha=p, fit_intercept=True).fit(Xtr, y[tr])
                                pv = m.predict(Xva)
                        preds.append(pv)
                        grid.append({"penalty": float(lam), "sk_param": float(p), "val": PL.all_metrics(task, y[va], pv)})
                    meta = {"sample": "B", "net": net, "feature_set": fs, "validity": v, "key": key, "task": task, "reading": "primary",
                            "n_train": int(len(tr)), "n_val": int(len(va)), "n_features": int(F.shape[1]), "main_metric": main, "grid": grid}
                    (fits / f"{key}.json").write_text(json.dumps(meta))
                    np.savez(fits / f"{key}.npz", val_pred=np.array(preds))
                    idx = mod.selection_from_fit(meta, task)
                    sel_rows.append({"sample": "B", "task": task, "config": mod.cfg_label(meta), "penalty": float(PL.PENALTY_GRID[idx]),
                                     "penalty_index": idx, "at_grid_edge": idx in (0, 12), "n_features": int(F.shape[1]),
                                     "n_train": int(len(tr)), "n_val": int(len(va)), "n_nonconverged_in_grid": 0, "selected_converged": True})
    pd.DataFrame(sel_rows).to_csv(root / "selected_configs.csv", index=False)
    return {"exp": exp, "feat": feat, "fits": fits, "cat": cat, "sel": root / "selected_configs.csv", "refs": root / "probe_preds",
            "keys": keys, "S": S}


def add_probe_refs(world, PL, mod, combo_index=4):
    """'Round-2' reference predictions of the shared refits and the combinations (plain scikit-learn, independent of fit_and_save)."""
    from sklearn.linear_model import LogisticRegression, Ridge
    import pandas as pd
    S, cat, refs = world["S"], world["cat"], world["refs"]
    sel = pd.read_csv(world["sel"])
    sel_cfg = {(r["sample"], r["task"], r["config"]): r for _, r in sel.iterrows()}
    members = pd.read_csv(cat / "membership.csv", dtype={"clump_id": str})

    def plain_fit(task, lam, Ftr, ytr, Fva):
        kind = PL.TASK_KIND[task]
        Xtr, Xva = PL.standardize(Ftr, Fva)
        p = PL.sk_param(kind, lam, len(ytr))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "clf":
                return LogisticRegression(C=p, penalty="l2", solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True).fit(Xtr, ytr.astype(int)).predict_proba(Xva)[:, 1]
            return Ridge(alpha=p, fit_intercept=True).fit(Xtr, ytr).predict(Xva)

    for task in TASKS:
        sh_tr, sh_va = mod.shared_ids(members, "B", task)
        r_tr = np.array([S.row_of[c] for c in sh_tr])
        r_va = np.array([S.row_of[c] for c in sh_va])
        y = S.y(task)
        for k in ("resnet18", "convnext_tiny", "brightness"):
            lam, idx = mod.sel_lambda(sel_cfg, "B", task, k)
            F = mod.block_for(S, k)
            np.savez(refs / f"refit_shared__B__{task}__{k}.npz", val_pred=plain_fit(task, lam, F[r_tr], y[r_tr], F[r_va]))
        Ctr = pd.read_csv(cat / f"catalogue_{task}_train.csv", dtype={"clump_id": str}, float_precision="round_trip").set_index("clump_id").loc[sh_tr, mod.FEATURES].to_numpy(float)
        Cva = pd.read_csv(cat / f"catalogue_{task}_validation.csv", dtype={"clump_id": str}, float_precision="round_trip").set_index("clump_id").loc[sh_va, mod.FEATURES].to_numpy(float)
        Ptr, Pva, med = mod.preprocess_catalogue(Ctr, Cva)
        parts = {"combo_catalogue_only": [], "combo_catalogue+brightness": ["brightness"], "combo_catalogue+resnet18": ["resnet18"],
                 "combo_catalogue+convnext_tiny": ["convnext_tiny"]}
        for name, ks in parts.items():
            blocks = [mod.block_for(S, k) for k in ks]
            Ftr = np.hstack([Ptr] + [b[r_tr] for b in blocks])
            Fva = np.hstack([Pva] + [b[r_va] for b in blocks])
            lam = float(PL.PENALTY_GRID[combo_index])
            np.savez(refs / f"{name}__B__{task}.npz", val_pred=plain_fit(task, lam, Ftr, y[r_tr], Fva), selected_index=np.asarray(combo_index))
    return world
