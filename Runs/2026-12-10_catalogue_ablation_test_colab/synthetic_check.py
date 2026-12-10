from pathlib import Path
import sys, tempfile, json
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H / "code"))
import abl_features as F
from run import run
import abl_models as C, abl_models_mc as R, abl_metrics_mc as RM, tfc_metrics as CM

rng = np.random.default_rng(7)
with tempfile.TemporaryDirectory() as t:
    root = Path(t)
    (root / "data").mkdir()
    (root / "analysis.json").write_text("{}")
    (root / "receipt.json").write_text("{}")
    for task in ("presence", "binary_class", "mean_class"):
        for part, n, start in [
            ("train", 100, 0),
            ("validation", 36, 100),
            ("test", 36, 200),
        ]:
            frame = pd.DataFrame({f: rng.uniform(0.1, 10, n) for f in F.BASE_FEATURES})
            frame.loc[frame.index[::3], "f70_1kpc"] = np.nan
            frame["clump_id"] = [str(i) for i in range(start, start + n)]
            frame["component"] = frame.clump_id
            signal = (frame["mass"].to_numpy() - 5.0) / 3.0 + rng.normal(0, 0.6, n)
            frame["y"] = (
                (1 + 1 / (1 + np.exp(-signal)))
                if task == "mean_class"
                else (signal > 0).astype(int)
            )
            frame["pmw_glon_deg"] = rng.uniform(10, 20, n)
            frame["pmw_glat_deg"] = rng.uniform(-1, 1, n)
            frame.to_csv(root / "data" / f"{task}_{part}.csv", index=False)
            if part == "train" and task != "mean_class":
                pd.DataFrame(
                    {"clump_id": frame.clump_id, "cv_fold": np.arange(n) % 5}
                ).to_csv(root / "data" / f"{task}_train_cv_folds.csv", index=False)
    (root / "reference").mkdir()
    cr = []
    mr = []
    cs = {fs: {"feature_set": fs} for fs in F.FEATURE_SET_NAMES}
    for task in ("presence", "binary_class", "mean_class"):
        tr = pd.read_csv(
            root / f"data/{task}_train.csv", dtype={"clump_id": str, "component": str}
        )
        va = pd.read_csv(
            root / f"data/{task}_validation.csv",
            dtype={"clump_id": str, "component": str},
        )
        folds = np.arange(len(tr)) % 5
        for model in R.MODEL_NAMES if task == "mean_class" else C.MODEL_NAMES:
            for fs in F.FEATURE_SET_NAMES:
                X = F.build_frame(tr, fs)
                V = F.build_frame(va, fs)
                for seed in (
                    (42,) if model == "linear_l2_missing_ind" else (42, 17, 103)
                ):
                    fit, info = (
                        R.fit_model(model, X, tr.y, tr.component, seed, 1)
                        if task == "mean_class"
                        else C.fit_model(
                            model, X, tr.y, tr.component, seed, 1, folds=folds
                        )
                    )
                    row = {
                        "task": task,
                        "model": model,
                        "feature_set": fs,
                        "seed": None if model == "linear_l2_missing_ind" else seed,
                    }
                    if task == "mean_class":
                        row["rmse"] = RM.rmse(va.y, R.predict(fit, V)[0])
                        mr.append(row)
                    else:
                        row["log_loss"] = CM.log_loss(va.y, C.predict_pos(fit, V))
                        cr.append(row)
                        if model == "linear_l2_missing_ind":
                            cs[fs][task] = info["selected_C"]
    pd.DataFrame(cr).to_csv(
        root / "reference/dec9_classification_metrics.csv", index=False
    )
    pd.DataFrame(mr).to_csv(root / "reference/dec9_mean_class_metrics.csv", index=False)
    pd.DataFrame(cs.values()).to_csv(
        root / "reference/dec9_selected_c.csv", index=False
    )
    run(root, root / "outputs", n_boot=20, jobs=1)
    a = pd.read_csv(root / "outputs/per_seed_metrics.csv")
    d = pd.read_csv(root / "outputs/paired_differences.csv")
    p = pd.read_csv(root / "outputs/test_predictions.csv.gz")
    assert (
        len(a) == 25 * (7 * 2 + 6)
        and len(d) == 24 * 3 * 2 * 2 * 8
        and len(p) == len(a) * 36
    )
    assert (
        set(a.task) == {"presence", "binary_class", "mean_class"}
        and d[["delta", "lo", "hi"]].notna().all().all()
    )
    print("synthetic end-to-end passed", len(a), len(d), len(p))
