from pathlib import Path
import json, os, time, tempfile
import joblib
import platform, sys, sklearn, scipy, lightgbm, hashlib, datetime
import numpy as np, pandas as pd
import abl_features as F, abl_models as C, abl_models_mc as R, abl_boot as B, abl_metrics_mc as RM, tfc_metrics as CM


def run(root, output, n_boot=2000, jobs=None):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    jobs = jobs or max(1, min(4, os.cpu_count() or 1))
    (output / "environment.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "sklearn": sklearn.__version__,
                "scipy": scipy.__version__,
                "lightgbm": lightgbm.__version__,
                "joblib": joblib.__version__,
                "jobs": jobs,
                "seeds": [42, 17, 103],
                "bootstrap_replicates": n_boot,
                "input_zip_sha256": os.environ.get("INPUT_ZIP_SHA256", "unknown"),
            },
            indent=2,
        )
    )
    records = []
    preds = []
    diffs = []
    meta = []
    reload_checks = []
    boot_seeds = {}
    # Fit and validate the complete frozen grid before opening test rows.
    gates = []
    cache = tempfile.TemporaryDirectory(prefix="catalogue_ablation_models_")
    cache_path = Path(cache.name)
    class_ref = pd.read_csv(root / "reference/dec9_classification_metrics.csv")
    mean_ref = pd.read_csv(root / "reference/dec9_mean_class_metrics.csv")
    c_ref = pd.read_csv(root / "reference/dec9_selected_c.csv").set_index("feature_set")
    for task in ("presence", "binary_class", "mean_class"):
        train = pd.read_csv(
            root / f"data/{task}_train.csv",
            dtype={"clump_id": str, "component": str},
            float_precision="round_trip",
        )
        va = pd.read_csv(
            root / f"data/{task}_validation.csv",
            dtype={"clump_id": str, "component": str},
            float_precision="round_trip",
        )
        assert train.clump_id.is_unique and va.clump_id.is_unique
        assert not set(train.clump_id) & set(va.clump_id)
        assert not set(train.component) & set(va.component)
        folds = None
        if task != "mean_class":
            f = pd.read_csv(
                root / f"data/{task}_train_cv_folds.csv", dtype={"clump_id": str}
            )
            assert f.clump_id.is_unique
            folds = (
                train[["clump_id"]]
                .merge(f, on="clump_id", how="left", validate="one_to_one")
                .cv_fold.to_numpy()
            )
            assert np.isfinite(folds).all()
        ref = mean_ref if task == "mean_class" else class_ref[class_ref.task == task]
        for model in R.MODEL_NAMES if task == "mean_class" else C.MODEL_NAMES:
            for fs in F.FEATURE_SET_NAMES:
                X = F.build_frame(train, fs)
                V = F.build_frame(va, fs)
                for seed in (
                    (42,) if model == "linear_l2_missing_ind" else (42, 17, 103)
                ):
                    fit, info = (
                        R.fit_model(model, X, train.y, train.component, seed, jobs)
                        if task == "mean_class"
                        else C.fit_model(
                            model, X, train.y, train.component, seed, jobs, folds=folds
                        )
                    )
                    rows = ref[(ref.model == model) & (ref.feature_set == fs)]
                    rows = (
                        rows[rows.seed.isna()]
                        if model == "linear_l2_missing_ind"
                        else rows[rows.seed == seed]
                    )
                    assert len(rows) == 1
                    if task == "mean_class":
                        value = RM.rmse(va.y, R.predict(fit, V)[0])
                        reference = float(rows.iloc[0].rmse)
                        tol = 0.003 if model == "lgbm_regressor" else 0.004
                    else:
                        value = CM.log_loss(va.y, C.predict_pos(fit, V))
                        reference = float(rows.iloc[0].log_loss)
                        tol = {
                            "lgbm_logloss_optimal": 0.001,
                            "linear_l2_missing_ind": 0.0005,
                            "rf_logloss_optimal": 0.003,
                        }[model]
                    c_ok = (
                        True
                        if model != "linear_l2_missing_ind"
                        else np.isclose(
                            info["selected_C"],
                            float(c_ref.loc[fs, task]),
                            rtol=1e-8,
                            atol=1e-12,
                        )
                    )
                    gates.append(
                        dict(
                            task=task,
                            model=model,
                            feature_set=fs,
                            seed=seed,
                            observed=value,
                            reference=reference,
                            tolerance=tol,
                            selected_c_ok=c_ok,
                            passed=bool(
                                np.isfinite(value)
                                and abs(value - reference) <= tol
                                and c_ok
                            ),
                        )
                    )
                    if isinstance(fit, C.FittedTree):
                        fit._fm = None  # module objects cannot be pickled; restore the verified module on load
                    joblib.dump(
                        (fit, info),
                        cache_path / f"{task}__{model}__{fs}__{seed}.joblib",
                        compress=0,
                    )
                print("validation", task, model, fs, flush=True)
    pd.DataFrame(gates).to_csv(output / "validation_reproduction_gate.csv", index=False)
    if not all(g["passed"] for g in gates):
        raise RuntimeError(
            "Dec 9 ablation reproduction gate failed; inspect validation_reproduction_gate.csv. No test predictions were scored."
        )
    # Test scoring uses joblib-reloaded copies of the gated fits, so each reload is re-validated against the gated in-memory value.
    gated = {
        (g["task"], g["model"], g["feature_set"], g["seed"]): g["observed"]
        for g in gates
    }
    for ti, task in enumerate(("presence", "binary_class", "mean_class")):
        train = pd.read_csv(
            root / f"data/{task}_train.csv",
            dtype={"clump_id": str, "component": str},
            float_precision="round_trip",
        )
        test = pd.read_csv(
            root / f"data/{task}_test.csv",
            dtype={"clump_id": str, "component": str},
            float_precision="round_trip",
        )
        assert (
            train.clump_id.is_unique
            and test.clump_id.is_unique
            and not set(train.clump_id) & set(test.clump_id)
        )
        va = pd.read_csv(
            root / f"data/{task}_validation.csv",
            dtype={"clump_id": str, "component": str},
            float_precision="round_trip",
        )
        assert va.clump_id.is_unique and not set(va.clump_id) & set(test.clump_id)
        assert not set(test.component) & (set(train.component) | set(va.component))
        folds = None
        if task != "mean_class":
            f = pd.read_csv(
                root / f"data/{task}_train_cv_folds.csv", dtype={"clump_id": str}
            )
            assert f.clump_id.is_unique
            folds = (
                train[["clump_id"]]
                .merge(f, on="clump_id", how="left", validate="one_to_one")
                .cv_fold.to_numpy()
            )
            assert np.isfinite(folds).all()
        models = R.MODEL_NAMES if task == "mean_class" else C.MODEL_NAMES
        y = test.y.to_numpy()
        constant = float(train.y.mean())
        pp = {}
        scores = {}
        for model in models:
            for fs in F.FEATURE_SET_NAMES:
                X = F.build_frame(train, fs)
                T = F.build_frame(test, fs)
                V = F.build_frame(va, fs)
                for seed in (
                    (42,) if model == "linear_l2_missing_ind" else (42, 17, 103)
                ):
                    fit, info = joblib.load(
                        cache_path / f"{task}__{model}__{fs}__{seed}.joblib"
                    )
                    if isinstance(fit, C.FittedTree):
                        fit._fm = C.load_frozen_model()
                    # Same validation metric, frame and function as the gate, on the reloaded model, before any test row is predicted.
                    reloaded = (
                        RM.rmse(va.y, R.predict(fit, V)[0])
                        if task == "mean_class"
                        else CM.log_loss(va.y, C.predict_pos(fit, V))
                    )
                    expected = gated[task, model, fs, seed]
                    reload_diff = abs(float(reloaded) - float(expected))
                    if not reload_diff <= 1e-12:
                        raise RuntimeError(
                            f"Reloaded model differs from the gated fit: {task} {model} {fs} seed {seed}: "
                            f"gated validation metric {expected!r}, reloaded {reloaded!r}, abs difference {reload_diff!r} > 1e-12. "
                            "No test predictions were scored with this model."
                        )
                    reload_checks.append(
                        dict(
                            task=task,
                            model=model,
                            feature_set=fs,
                            seed=seed,
                            validation_metric="rmse" if task == "mean_class" else "log_loss",
                            gated=expected,
                            reloaded=reloaded,
                            abs_diff=reload_diff,
                        )
                    )
                    p = (
                        R.predict(fit, T)[0]
                        if task == "mean_class"
                        else C.predict_pos(fit, T)
                    )
                    assert np.isfinite(p).all()
                    pp[model, fs, seed] = p
                    score = (
                        RM.score_regression(y, p, constant)
                        if task == "mean_class"
                        else CM.score_binary(y, p)
                    )
                    metrics = (
                        ("rmse", "mae", "r2_vs_train_mean")
                        if task == "mean_class"
                        else ("log_loss", "average_precision", "roc_auc")
                    )
                    # Existing regression metric helper names R2 as r2_vs_constant.
                    if task == "mean_class":
                        metrics = ("rmse", "mae", "r2_vs_constant")
                    scores[model, fs, seed] = {k: score[k] for k in metrics}
                    records.append(
                        dict(
                            task=task,
                            model=model,
                            feature_set=fs,
                            seed=seed,
                            **scores[model, fs, seed],
                        )
                    )
                    meta.append(
                        dict(
                            task=task,
                            model=model,
                            feature_set=fs,
                            seed=seed,
                            metadata=json.dumps(info, default=str),
                        )
                    )
                    preds.extend(
                        dict(
                            task=task,
                            model=model,
                            feature_set=fs,
                            seed=seed,
                            clump_id=i,
                            y=a,
                            prediction=b,
                        )
                        for i, a, b in zip(test.clump_id, y, p)
                    )
                print(task, model, fs, flush=True)
        blocks = B.sky_blocks(test.pmw_glon_deg, test.pmw_glat_deg, 0.5, 0.5)
        for scheme, groups in [
            ("block", blocks),
            ("component", test.component.to_numpy()),
        ]:
            bootstrap_seed = int(20261210 + ti * 10 + (scheme == "component"))
            boot_seeds[task, scheme] = bootstrap_seed
            W = B.group_bootstrap_counts(groups, n_boot, bootstrap_seed)
            for model in models:
                seeds = (42,) if model == "linear_l2_missing_ind" else (42, 17, 103)
                for aggregation, ss in [("seed42", (42,)), ("mean3", seeds)]:
                    full = {
                        s: (
                            RM.draw_metrics(y, pp[model, "full", s], constant, W)
                            if task == "mean_class"
                            else B.draw_metrics(y, pp[model, "full", s], W)
                        )
                        for s in ss
                    }
                    for fs in F.FEATURE_SET_NAMES:
                        if fs == "full":
                            continue
                        draws = {
                            s: (
                                RM.draw_metrics(y, pp[model, fs, s], constant, W)
                                if task == "mean_class"
                                else B.draw_metrics(y, pp[model, fs, s], W)
                            )
                            for s in ss
                        }
                        for metric in scores[model, fs, ss[0]]:
                            delta = np.mean(
                                [draws[s][metric] - full[s][metric] for s in ss], axis=0
                            )
                            lo, hi = B.interval(delta)
                            point = np.mean(
                                [
                                    scores[model, fs, s][metric]
                                    - scores[model, "full", s][metric]
                                    for s in ss
                                ]
                            )
                            diffs.append(
                                dict(
                                    task=task,
                                    model=model,
                                    feature_set=fs,
                                    metric=metric,
                                    aggregation=aggregation,
                                    scheme=scheme,
                                    delta=point,
                                    lo=lo,
                                    hi=hi,
                                    n_groups=len(np.unique(groups)),
                                    n_finite=int(np.isfinite(delta).sum()),
                                    n_boot=n_boot,
                                    bootstrap_seed=bootstrap_seed,
                                )
                            )
        pd.DataFrame(records).to_csv(output / "per_seed_metrics.csv", index=False)
        pd.DataFrame(diffs).to_csv(output / "paired_differences.csv", index=False)
        pd.DataFrame(meta).to_csv(output / "fit_metadata.csv", index=False)
        pd.DataFrame(reload_checks).to_csv(output / "reload_check.csv", index=False)
        pd.DataFrame(preds).to_csv(
            output / "test_predictions.csv.gz", index=False, compression="gzip"
        )
    absolute = pd.DataFrame(records)
    metric_columns = [
        "log_loss",
        "average_precision",
        "roc_auc",
        "rmse",
        "mae",
        "r2_vs_constant",
    ]
    mean_scores = absolute.groupby(["task", "model", "feature_set"], as_index=False)[
        metric_columns
    ].mean()
    mean_scores["aggregation"] = "mean3"  # linear is deterministic and represented once
    seed_scores = absolute[absolute.seed == 42].copy()
    seed_scores["aggregation"] = "seed42"
    pd.concat([seed_scores, mean_scores], ignore_index=True).to_csv(
        output / "aggregated_metrics.csv", index=False
    )
    # Apply the Dec 9 two-model rule to the post-test results. Binary class remains descriptive.
    table = pd.DataFrame(diffs)
    verdicts = []
    for task, models, metric in [
        ("presence", ("lgbm_logloss_optimal", "linear_l2_missing_ind"), "log_loss"),
        ("mean_class", ("lgbm_regressor", "rf_regressor"), "rmse"),
    ]:
        for group in F.GROUP_NAMES:
            rows = table[
                (table.task == task)
                & (table.model.isin(models))
                & (table.feature_set == "drop_group_" + group)
                & (table.scheme == "block")
                & (table.aggregation == "mean3")
                & (table.metric == metric)
            ]
            valid = (
                len(rows) == 2
                and (rows.n_finite == n_boot).all()
                and np.isfinite(rows[["lo", "hi"]].to_numpy()).all()
            )
            verdict = (
                "not_evaluated"
                if not valid
                else (
                    "important"
                    if (rows.lo > 0).all()
                    else (
                        "removal_improves" if (rows.hi < 0).all() else "not_important"
                    )
                )
            )
            verdicts.append(
                dict(
                    task=task,
                    group=group,
                    verdict=verdict,
                    bootstrap_seed=boot_seeds[task, "block"],
                    interpretation="post-test exploratory; not an independent confirmatory verdict",
                )
            )
    pd.DataFrame(verdicts).to_csv(output / "group_verdicts.csv", index=False)
    assert len(reload_checks) == len(gates), "every gated model must be reload-checked"
    cache.cleanup()
    (output / "analysis.json").write_text((root / "analysis.json").read_text())
    (output / "receipt.json").write_text((root / "receipt.json").read_text())

    marker = {
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "bootstrap_replicates": n_boot,
        "reload_checked_models": len(reload_checks),
        "max_reload_abs_diff": max(r["abs_diff"] for r in reload_checks),
        "analysis_sha256": hashlib.sha256(
            (output / "analysis.json").read_bytes()
        ).hexdigest(),
        "receipt_sha256": hashlib.sha256(
            (output / "receipt.json").read_bytes()
        ).hexdigest(),
    }
    (output / "COMPLETE.json").write_text(json.dumps(marker, indent=2))
