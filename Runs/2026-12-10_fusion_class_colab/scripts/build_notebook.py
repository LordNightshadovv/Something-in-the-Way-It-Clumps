#!/usr/bin/env python3
"""Generate `Week11_fusion_class.ipynb` (binary class + mean class image/catalogue fusion) from the embedded bundle.

Authoring: Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), 2026-12-10; see README.md.
Revision 2026-12-10 (editor: a second Claude Sonnet subagent, claude-sonnet-5-5 as stated in its environment, effort not verified): no Google Drive.  The frozen embedding is
uploaded through the Colab file picker (`EMBEDDING_SOURCE = "upload"`; `"path"` for runs outside Colab) and the results are written under `/content` and downloaded as one zip.
Nothing else was changed (gates, models, hyperparameters, bootstrap, scoring, embedded bundle).

Mirrors `Runs/2026-12-06_fusion_colab/scripts/build_notebook.py` (presence).  `make_notebook(bundle_path, expected)` returns the notebook object; the tests call it
with a SYNTHETIC bundle and the reference values computed on synthetic data, so the code cells they run are the real notebook's code cells (only the embedded
payload, its SHA-256 and the EXPECTED block differ).  `main()` writes the real notebook.

Run:  python3 Runs/2026-12-10_fusion_class_colab/scripts/build_notebook.py   (after build_inputs.py)
"""
from __future__ import annotations

import base64
import hashlib
import pprint
import sys
import textwrap
from pathlib import Path

sys.dont_write_bytecode = True

import nbformat as n

RUN = Path(__file__).resolve().parents[1]
BUNDLE = RUN / "week11_fusion_class_inputs.zip"
NOTEBOOK = RUN / "Week11_fusion_class.ipynb"

# Fixed reference values the notebook asserts before fitting anything (section 1).  Real values as stated by the supervisor / saved files:
#   image heads: Runs/2026-11-29_round3_shared_train_followup_v1/outputs/refit_results_shared_train.csv (binary val log loss, mean-class val RMSE clipped)
#   catalogue references: round-3 lgbm_frozen seed 42 (binary) and round-2 LightGBM (mean class; see Models/ROUNDS.md section 2)
REAL_EXPECTED = {
    "embedding_rows": 12111,
    "embedding_dim": 7680,
    "binary_class": {
        "n_train": 2199,
        "n_validation": 436,
        "lambda": 3.16227766,
        "grid_index": 15,
        "image_log_loss": 0.5433366527,
        "catalogue_log_loss": 0.5615314993,
    },
    "mean_class": {
        "n_train": 2199,
        "n_validation": 436,
        "lambda": 31.6227766,
        "grid_index": 17,
        "image_rmse": 0.4136974884,
        "catalogue_rmse": 0.4186219009,
        "catalogue_mae": 0.3801351908,
        "constant_rmse": 0.451832143414797,
        "train_mean": 1.4515916325602547,
    },
}

# Where the frozen embedding is on the Mac (printed by the upload cell; `~` = the user's home folder, no user name is written into the notebook).
EMBEDDING_ON_MAC = (
    "~/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/"
    "Runs/2026-12-06_last_block_colab/outputs/20261206T100444685357Z/frozen_fusion.npz"
)

INTRO = """# Week 11: frozen image and catalogue fusion, binary class and mean class

Sample B shared class cohort (2,199 training and 436 validation clumps) · labels v3.2 · validation only. Two tasks run in one notebook. **Binary class** (the clump's mean YSO class above 1.5; scored by log loss) and **mean class** (mean YSO class in [1, 2]; scored by RMSE of predictions clipped to [1, 2]). For each task there are four matched arms: image alone or image + 14 catalogue inputs, each with a linear L2 head (logistic for binary class, ridge for mean class) or a 16-unit ReLU head. Two existing models are references, not newly fitted: the frozen ConvNeXt-Tiny image head and the existing catalogue LightGBM.

**Setup:** Upload this notebook to Colab. The catalogue bundle is embedded in this notebook. The existing frozen embedding is not read from any cloud storage: the cell after the setup cell opens a file picker, and you choose the single file `frozen_fusion.npz` (373 MB). On the Mac it is at `~/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Runs/2026-12-06_last_block_colab/outputs/20261206T100444685357Z/frozen_fusion.npz` (that cell prints this path before the picker opens). Its SHA-256 is checked in section 1; any other file stops the notebook before anything is fitted. Run the cells in order. CPU works; a GPU is optional for the neural cells. No held-out partition is accessed. Outputs go to a new timestamped folder `/content/fusion_class_runs/<UTC timestamp>/{binary_class,mean_class}/` on the Colab session disk; the last cell zips that folder and downloads `fusion_class_outputs_<UTC timestamp>.zip` to your computer. Colab session storage is temporary, so run the last cell and check that the zip arrived before the session ends.

**Caveats.** This is an exploratory validation-only analysis, not an independent final evaluation. The same validation clumps already chose the penalties of the frozen image heads and the catalogue settings, and they also select the neural checkpoints here. Paired intervals describe validation-sample variability only and do not correct for that repeated selection. The two tasks' catalogue references come from different rounds: the binary-class reference is the round-3 LightGBM (`lgbm_frozen`, seed 42; no log-loss-optimal LightGBM exists for binary class), while the mean-class reference is the round-2 LightGBM (labels v3.1, identical to v3.2 for mean class). They are not like-for-like across tasks. The catalogue inputs include derived quantities that can incorporate mid-infrared fluxes, affecting comparisons with image-only inputs (see `Runs/2026-11-28_tabular_fair_comparison_v1/scripts/tfc_features.py` in the project).

**One deviation from the presence fusion notebook:** the mean-class neural heads are trained on the training-mean-centred target (the training mean is added back at prediction). See section 4."""

MD_UPLOAD = """## Frozen embedding: file upload

The next cell opens a file picker. Choose **one file**, `frozen_fusion.npz` (373 MB), the frozen ConvNeXt-Tiny field + target embedding that the presence fusion run used; the cell prints where it is on the Mac. The upload can take several minutes. The cell writes the file to the Colab session disk and then frees the uploaded copy from memory. Section 1 checks the file's SHA-256 against the value recorded in the embedded bundle and stops the notebook, before anything is fitted, if it is any other file. If the same file is already on the session disk (a re-run in the same session), the upload is skipped. Outside Colab, set `EMBEDDING_SOURCE = "path"` and `EMBEDDING_PATH` in that cell."""

CODE_UPLOAD = """EMBEDDING_SOURCE = "upload"  # "upload": Colab file picker (default) | "path": read EMBEDDING_PATH from disk (outside Colab)
EMBEDDING_PATH = "frozen_fusion.npz"  # used only when EMBEDDING_SOURCE == "path"
UPLOAD_TARGET = Path("/content/frozen_fusion_upload/frozen_fusion.npz")
EMBEDDING_ON_MAC = __MAC__
expected_embedding_sha = json.loads((work / "provenance.json").read_text())["embedding_sha256"]
if EMBEDDING_SOURCE == "upload":
    embedding_path = UPLOAD_TARGET
    if embedding_path.exists() and sha256(embedding_path) == expected_embedding_sha:
        print("The frozen embedding (expected SHA-256) is already on the session disk; skipping the upload.")
    else:
        try:
            from google.colab import files
        except ImportError:
            raise RuntimeError('EMBEDDING_SOURCE = "upload" needs Colab; outside Colab set EMBEDDING_SOURCE = "path" and EMBEDDING_PATH.')
        print("=" * 100)
        print("UPLOAD ONE FILE: frozen_fusion.npz (373 MB)")
        print("On the Mac:", EMBEDDING_ON_MAC)
        print("Expected SHA-256:", expected_embedding_sha)
        print("Click 'Choose files' below, select that single .npz file, and wait for the upload to finish (several minutes).")
        print("Any other file is refused by the SHA-256 gate in section 1, before anything is fitted.")
        print("=" * 100)
        uploaded = files.upload()
        upload_names = list(uploaded)
        if len(upload_names) != 1 or not upload_names[0].lower().endswith(".npz"):
            del uploaded
            raise RuntimeError(f"Upload exactly one .npz file (frozen_fusion.npz); got {upload_names}")
        embedding_path.parent.mkdir(parents=True, exist_ok=True)
        embedding_path.write_bytes(uploaded[upload_names[0]])
        del uploaded  # the dict holds the whole file (373 MB) in memory
        print("Uploaded", upload_names[0], "->", embedding_path, embedding_path.stat().st_size, "bytes")
elif EMBEDDING_SOURCE == "path":
    embedding_path = Path(EMBEDDING_PATH)
else:
    raise ValueError(f"EMBEDDING_SOURCE must be 'upload' or 'path', got {EMBEDDING_SOURCE!r}")
assert embedding_path.is_file(), f"Frozen embedding not found: {embedding_path}"
print("Frozen embedding file:", embedding_path)
""".replace("__MAC__", repr(EMBEDDING_ON_MAC))

MD_HELPERS = """## Helper functions

Head application, scores (binary class: log loss, average precision, Brier, ROC AUC, accuracy at 0.5; mean class: RMSE, MAE, R² against the training-mean constant, all on predictions clipped to [1, 2]), row-wise losses and the paired cluster bootstrap. They are defined once here and used for both tasks."""

CODE_HELPERS = '''# defs: scoring
def clip_mean(p):
    return np.clip(np.asarray(p, dtype="float64"), 1.0, 2.0)


def apply_head(h, e):
    return ((e.astype("float64") - h["mean"]) / h["scale"]) @ h["coef"] + float(h["bias"])


def rmse(y, p):
    return float(np.sqrt(np.mean((clip_mean(p) - y) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(clip_mean(p) - y)))


def row_loss(task, y, p):
    """Row-wise log loss (binary class) or squared error of the clipped prediction (mean class)."""
    if task == "binary_class":
        p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
        return -np.where(y == 1, np.log(p), np.log1p(-p))
    return (clip_mean(p) - y) ** 2


def score_row(task, name, y, p, train_mean):
    if task == "binary_class":
        p = np.asarray(p, dtype="float64")
        return dict(
            model=name,
            log_loss=log_loss(y, p),
            average_precision=average_precision_score(y, p),
            brier=brier_score_loss(y, p),
            roc_auc=roc_auc_score(y, p),
            accuracy_at_0_5=float(np.mean((p > 0.5) == (y == 1))),
        )
    raw = np.asarray(p, dtype="float64")
    q = clip_mean(raw)
    sse = float(np.sum((q - y) ** 2))
    sst = float(np.sum((y - train_mean) ** 2))
    return dict(
        model=name,
        rmse=rmse(y, q),
        mae=mae(y, q),
        r2_vs_train_mean=1 - sse / sst,
        n_clipped=int(np.count_nonzero(raw != q)),
    )


def paired_bootstrap(task, loss, pairs, cluster, draws, seed):
    """Paired cluster bootstrap. Binary class: mean row-log-loss difference. Mean class: RMSE difference,
    sqrt(resampled MSE of a) - sqrt(resampled MSE of b) per draw (point estimate: full-sample RMSE difference)."""
    cluster = np.unique(cluster, return_inverse=True)[1]
    sizes = np.bincount(cluster)
    comparisons = []
    for a, b in pairs:
        if task == "binary_class":
            d = loss[a] - loss[b]
            sums = np.bincount(cluster, weights=d)
            point = float(d.mean())
        else:
            sa = np.bincount(cluster, weights=loss[a])
            sb = np.bincount(cluster, weights=loss[b])
            point = float(np.sqrt(loss[a].mean()) - np.sqrt(loss[b].mean()))
        rng = np.random.default_rng(seed)
        values = []
        for _ in range(draws):
            ix = rng.integers(len(sizes), size=len(sizes))
            if task == "binary_class":
                values.append(sums[ix].sum() / sizes[ix].sum())
            else:
                m = sizes[ix].sum()
                values.append(np.sqrt(sa[ix].sum() / m) - np.sqrt(sb[ix].sum() / m))
        lo, hi = np.quantile(values, [0.025, 0.975])
        comparisons.append(
            dict(
                model=a,
                reference=b,
                delta=point,
                lower=lo,
                upper=hi,
                metric="mean_row_log_loss_difference"
                if task == "binary_class"
                else "rmse_difference",
            )
        )
    return pd.DataFrame(comparisons)
'''

MD_JOIN = """## 1. Join the frozen embeddings by clump ID

Check the full row set, labels, partitions, branch, the frozen heads and the catalogue references before fitting anything. The embedding file is large; hashing it also records the exact file used. Hard gates: 2,199 training and 436 validation clumps, partitions equal to the embedding's, the frozen image heads reproduce their saved validation scores (binary class log loss 0.5433366527, mean class RMSE 0.4136974884, clipped; within 1e-5), the catalogue references reproduce theirs (binary class log loss 0.5615314993, mean class RMSE 0.4186219009 and MAE 0.3801351908; within 1e-6). The binary-class validation clump 9049 of the round-3 file is not in sample B nor in the embedding and is not in the bundle."""

CODE_JOIN = """rows = pd.read_csv(work / "class_rows.csv", float_precision="round_trip")
provenance = json.loads((work / "provenance.json").read_text())
receipt = json.loads((work / "receipt.json").read_text())
features = provenance["features"]
assert len(features) == 14
heads = {t: dict(np.load(work / f"head_{t}.npz", allow_pickle=False)) for t in TASKS}
embedding_sha = sha256(embedding_path)
assert embedding_sha == provenance["embedding_sha256"], "Unexpected frozen embedding file"
z = np.load(embedding_path, allow_pickle=False)
assert str(z["branch"]) == "frozen"
ids = pd.DataFrame(
    {
        "clump_id": z["clump_id"],
        "embed_partition": z["partition"],
        "position": np.arange(len(z["clump_id"])),
    }
)
assert ids.clump_id.is_unique and rows.clump_id.is_unique
joined = rows.merge(ids, on="clump_id", how="left", validate="one_to_one", indicator=True)
assert (joined._merge == "both").all() and (joined.partition == joined.embed_partition).all()
joined = joined.sort_values("position").reset_index(drop=True)
assert set(joined.partition) == {"train", "validation"}
counts = joined.partition.value_counts().to_dict()
for t in TASKS:
    assert counts == {
        "train": EXPECTED[t]["n_train"],
        "validation": EXPECTED[t]["n_validation"],
    }, (t, counts)
E_all = z["embedding"]
assert E_all.shape == (EXPECTED["embedding_rows"], EXPECTED["embedding_dim"])
assert np.isfinite(E_all).all()
E = E_all[joined.position.to_numpy()]
del E_all
tr = np.flatnonzero(joined.partition.eq("train"))
va = np.flatnonzero(joined.partition.eq("validation"))
component = joined.component.to_numpy()
y = {
    "binary_class": joined.y_binary_class.to_numpy(dtype=int),
    "mean_class": joined.y_mean_class.to_numpy(dtype="float64"),
}
assert set(y["binary_class"]) == {0, 1}
assert ((y["mean_class"] >= 1) & (y["mean_class"] <= 2)).all()
assert ((y["mean_class"] > 1.5).astype(int) == y["binary_class"]).all()
is_val = joined.partition.eq("validation")
ref_image, ref_cat = {}, {}
for t in TASKS:
    for col in (f"image_reference_{t}", f"catalogue_reference_{t}"):
        assert joined[col].notna().equals(is_val), col
    ref_image[t] = joined[f"image_reference_{t}"].to_numpy()[va]
    ref_cat[t] = joined[f"catalogue_reference_{t}"].to_numpy()[va]

# image standardisation of the frozen heads = class-cohort training statistics
mu = E[tr].mean(axis=0, dtype="float64")
sd = E[tr].std(axis=0, dtype="float64")
sd = np.where(sd > 0, sd, 1.0)
standardisation_diff = {}
for t in TASKS:
    h = heads[t]
    assert np.array_equal(h["mean"], heads["binary_class"]["mean"])
    assert np.array_equal(h["scale"], heads["binary_class"]["scale"])
    np.testing.assert_allclose(h["mean"], mu, atol=1e-6, rtol=0)
    np.testing.assert_allclose(h["scale"], sd, atol=0, rtol=1e-5)
    standardisation_diff[t] = dict(
        max_abs_mean_diff=float(np.max(np.abs(h["mean"] - mu))),
        max_rel_scale_diff=float(np.max(np.abs(h["scale"] - sd) / sd)),
    )
    np.testing.assert_allclose(float(h["lam"]), EXPECTED[t]["lambda"], atol=0, rtol=1e-7)
    assert int(h["grid_index"]) == EXPECTED[t]["grid_index"]
    assert h["coef"].shape == (E.shape[1],)

# binary class: frozen image head and catalogue LightGBM reference
yv = y["binary_class"][va]
frozen_p = expit(apply_head(heads["binary_class"], E[va]))
np.testing.assert_allclose(frozen_p, ref_image["binary_class"], atol=1e-5, rtol=0)
np.testing.assert_allclose(log_loss(yv, frozen_p), EXPECTED["binary_class"]["image_log_loss"], atol=1e-5, rtol=0)
np.testing.assert_allclose(log_loss(yv, ref_image["binary_class"]), EXPECTED["binary_class"]["image_log_loss"], atol=1e-5, rtol=0)
np.testing.assert_allclose(log_loss(yv, ref_cat["binary_class"]), EXPECTED["binary_class"]["catalogue_log_loss"], atol=1e-6, rtol=0)
print("Binary class: frozen image loss", log_loss(yv, frozen_p), "max probability difference", np.max(abs(frozen_p - ref_image["binary_class"])))
print("Binary class: LightGBM reference loss", log_loss(yv, ref_cat["binary_class"]))

# mean class: frozen image head (clipped RMSE) and round-2 LightGBM reference
ym = y["mean_class"][va]
frozen_raw = apply_head(heads["mean_class"], E[va])
np.testing.assert_allclose(frozen_raw, ref_image["mean_class"], atol=1e-5, rtol=0)
np.testing.assert_allclose(rmse(ym, frozen_raw), EXPECTED["mean_class"]["image_rmse"], atol=1e-5, rtol=0)
np.testing.assert_allclose(rmse(ym, ref_image["mean_class"]), EXPECTED["mean_class"]["image_rmse"], atol=1e-5, rtol=0)
np.testing.assert_allclose(rmse(ym, ref_cat["mean_class"]), EXPECTED["mean_class"]["catalogue_rmse"], atol=1e-6, rtol=0)
np.testing.assert_allclose(mae(ym, ref_cat["mean_class"]), EXPECTED["mean_class"]["catalogue_mae"], atol=1e-6, rtol=0)
train_mean = float(y["mean_class"][tr].mean())
assert abs(train_mean - EXPECTED["mean_class"]["train_mean"]) < 1e-9
np.testing.assert_allclose(rmse(ym, np.full(len(va), train_mean)), EXPECTED["mean_class"]["constant_rmse"], atol=1e-6, rtol=0)
print("Mean class: frozen image RMSE", rmse(ym, frozen_raw), "max difference", np.max(abs(frozen_raw - ref_image["mean_class"])))
print("Mean class: LightGBM reference RMSE", rmse(ym, ref_cat["mean_class"]), "MAE", mae(ym, ref_cat["mean_class"]), "constant RMSE", rmse(ym, np.full(len(va), train_mean)))
print("Image standardisation vs training statistics:", standardisation_diff)
print(joined.groupby("partition")[["y_binary_class", "y_mean_class"]].agg(["size", "mean"]))
"""

MD_PRE = """## 2. Fit preprocessing on training clumps

Image columns use the frozen heads' training means and scales (identical for both tasks and equal to the class-cohort training statistics, checked above). Catalogue columns use signed log1p on the first 12, training medians and training means/scales, all fitted on the 2,199 class-cohort training rows only. Missing values are imputed using the training median, without extra indicator columns. Both head architectures receive exactly the same processed input for a given modality. The two tasks share the same rows and the same processed inputs."""

CODE_PRE = """raw = joined[features].astype(float).replace([np.inf, -np.inf], np.nan)
flags = []
logged = raw.copy()
for k in features[:12]:
    logged[k] = np.sign(raw[k]) * np.log1p(np.abs(raw[k]))
median = logged.iloc[tr].median()
assert median.notna().all()
filled = logged.fillna(median)
center = filled.iloc[tr].mean()
scale = filled.iloc[tr].std(ddof=0).replace(0, 1)
cat = ((filled - center) / scale).to_numpy(dtype="float64")
assert cat.shape[1] == 14
image = (E.astype("float64") - heads["binary_class"]["mean"]) / heads["binary_class"]["scale"]
assert np.isfinite(cat).all() and np.isfinite(image).all()
X64 = {"image": image, "image_catalogue": np.column_stack([image, cat])}
X32 = {k: v.astype("float32") for k, v in X64.items()}
assert X64["image"].shape[1] == EXPECTED["embedding_dim"]
assert X64["image_catalogue"].shape[1] == EXPECTED["embedding_dim"] + 14
y_train_mean = {"binary_class": None, "mean_class": float(y["mean_class"][tr].mean())}
for t in TASKS:
    preprocess = {
        "features": features,
        "missing_indicators": flags,
        "median": median.to_dict(),
        "center": center.to_dict(),
        "scale": scale.to_dict(),
        "image_center_and_scale": f"head_{t}.npz in the bundle (source hash in provenance)",
        "fit_rows": "training partition of the class cohort only",
        "n_train": int(len(tr)),
        "mean_class_target_centering": (
            {"train_mean": y_train_mean[t], "applies_to": "MLP heads only"}
            if t == "mean_class"
            else None
        ),
    }
    (out[t] / "preprocessing.json").write_text(json.dumps(preprocess, indent=2))
del E
print("Catalogue columns:", cat.shape[1], "| image columns:", image.shape[1])
"""

MD_LINEAR = """## 3. Linear L2 heads

Both arms use the penalty λ of the task's frozen image head (binary class λ = 3.16227766, mean class λ = 31.6227766), mapped to scikit-learn exactly as the image-probe code does: objective mean loss + λ/2‖w‖² with an unpenalized intercept, so binary class uses `LogisticRegression(C = 1/(n_train × λ))` (lbfgs, max_iter 1000, tol 1e-6, convergence checked) and mean class uses `Ridge(alpha = n_train × λ)` (default solver). These are fixed, matched penalties, not new validation grid searches. Linear fits use float64 copies of the inputs, as the saved heads did. Mean-class predictions are clipped to [1, 2] for scoring; the raw values are also saved. The frozen image reference and the catalogue LightGBM are retained separately."""

CODE_LINEAR_DEFS = '''# defs: linear
def fit_linear(task, x, y_train, lam):
    n = len(y_train)
    if task == "binary_class":
        model = LogisticRegression(C=1 / (n * lam), solver="lbfgs", max_iter=1000, tol=1e-6)
        model.fit(x, np.asarray(y_train, dtype=int))
        if model.n_iter_[0] >= model.max_iter:
            raise RuntimeError("Linear head did not converge")
        return model, {"C": 1 / (n * lam), "n_iter": int(model.n_iter_[0])}
    model = Ridge(alpha=n * lam)
    model.fit(x, np.asarray(y_train, dtype="float64"))
    return model, {"alpha": n * lam}


def predict_linear(task, model, x):
    if task == "binary_class":
        return model.predict_proba(x)[:, 1]
    return model.predict(x)
'''

CODE_LINEAR = """# P[task][name]: validation predictions (probability for binary class, unclipped value for mean class)
P = {t: {} for t in TASKS}
for t in TASKS:
    P[t]["frozen_image"] = ref_image[t]
    P[t]["catalogue_lgbm"] = ref_cat[t]
linear_params = {t: {} for t in TASKS}
for t in TASKS:
    lam = float(heads[t]["lam"])
    for modality, x in X64.items():
        model, param = fit_linear(t, x[tr], y[t][tr], lam)
        P[t][modality + "_linear"] = predict_linear(t, model, x[va])
        np.savez(out[t] / (modality + "_linear.npz"), coef=model.coef_, intercept=model.intercept_, **param)
        linear_params[t][modality] = param
        if t == "binary_class":
            print(t, modality, "iterations", param["n_iter"], "validation loss", log_loss(y[t][va], P[t][modality + "_linear"]))
        else:
            print(t, modality, "ridge alpha", param["alpha"], "validation RMSE", rmse(y[t][va], P[t][modality + "_linear"]))
"""

MD_MLP = """## 4. Train 16-unit ReLU heads

Each task, modality and seed has its own model, optimizer, best checkpoint and patience counter. Three seeds show initialization variability. The training loop is the presence notebook's: predict, measure the loss, backpropagate, update, and evaluate. Fixed choices: Adam, learning rate 0.001, batch 256, weight decay 0.0001, max 50 epochs, patience 6, the epoch-`seed+epoch` permutation of the training rows. Weights are saved per seed; no held-out rows are used.

- **Binary class:** binary cross-entropy with logits; validation log loss selects each checkpoint (as in presence).
- **Mean class (the one deviation from presence):** mean squared error on the **training-mean-centred target** (y minus the training mean, a training-only statistic, added back at prediction). With about 9 batches per epoch at learning rate 0.001 an uncentred output bias (target near 1.45) would barely move, so the network would spend its early epochs just learning the offset. Checkpoints are selected on the validation MSE of predictions clipped to [1, 2]. A warning is printed (and recorded in `settings.json`) if any best epoch is the maximum, 50, which would mean the head may be undertrained."""

CODE_MLP_DEFS = '''# defs: mlp
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
histories = {t: [] for t in TASKS}


def train_mlp(task, modality, x, seed):
    binary = task == "binary_class"
    offset = 0.0 if binary else float(y[task][tr].mean())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = nn.Sequential(
        nn.Linear(x.shape[1], MLP["hidden"]), nn.ReLU(), nn.Linear(MLP["hidden"], 1)
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=MLP["lr"], weight_decay=MLP["weight_decay"]
    )
    loss_fn = (
        nn.functional.binary_cross_entropy_with_logits
        if binary
        else nn.functional.mse_loss
    )
    xt = torch.from_numpy(x[tr])
    yt = torch.from_numpy((y[task][tr] - offset).astype("float32"))
    xv = torch.from_numpy(x[va]).to(device)
    yval = torch.from_numpy(y[task][va].astype("float32")).to(device)
    best = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, MLP["max_epochs"] + 1):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(tr))
        total = 0.0
        for start in range(0, len(order), MLP["batch_size"]):
            idx = order[start : start + MLP["batch_size"]]
            xb = xt[idx].to(device)
            yb = yt[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb).flatten()
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        record = dict(task=task, modality=modality, seed=seed, epoch=epoch, train_loss=total / len(tr))
        with torch.no_grad():
            out_v = model(xv).flatten()
            if binary:
                val = float(loss_fn(out_v, yval))
            else:
                pred_v = clip_mean(out_v.cpu().numpy().astype("float64") + offset)
                val = float(np.mean((pred_v - y[task][va]) ** 2))
                record["val_rmse"] = val**0.5
        if not np.isfinite(val):
            raise ValueError("Non-finite validation loss")
        record["val_loss"] = val
        histories[task].append(record)
        if val < best - MLP["min_delta"]:
            best = val
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"{task} {modality} seed {seed} epoch {epoch}: train {total / len(tr):.5f} validation {val:.5f} best {best_epoch}",
            flush=True,
        )
        if epoch - best_epoch >= MLP["patience"]:
            break
    model.load_state_dict(best_state)
    torch.save(best_state, out[task] / f"{modality}_mlp_seed{seed}.pt")
    with torch.no_grad():
        out_v = model(xv).flatten()
        if binary:
            p = torch.sigmoid(out_v).cpu().numpy().astype("float64")
        else:
            p = out_v.cpu().numpy().astype("float64") + offset
    if best_epoch == MLP["max_epochs"]:
        print(f"WARNING: {task} {modality} seed {seed}: best epoch is the maximum ({best_epoch}); the head may be undertrained.")
    return p, best_epoch
'''

CODE_MLP = """best_epochs = {t: {} for t in TASKS}
hit_max_epochs = {t: [] for t in TASKS}
for t in TASKS:
    for modality, x in X32.items():
        for seed in SEEDS:
            p, ep = train_mlp(t, modality, x, seed)
            P[t][f"{modality}_mlp_s{seed}"] = p
            best_epochs[t][f"{modality}_s{seed}"] = ep
            if ep == MLP["max_epochs"]:
                hit_max_epochs[t].append(f"{modality}_s{seed}")
    pd.DataFrame(histories[t]).to_csv(out[t] / "training_history.csv", index=False)
for t in TASKS:
    print(t, "best epochs:", best_epochs[t])
    if hit_max_epochs[t]:
        print("WARNING:", t, "heads whose best epoch is the maximum:", hit_max_epochs[t])
"""

MD_RESULTS = """## 5. Paired validation results

Report each seed separately. Differences are resampled by spatial cluster (`component`), preserving the pairing: 2,000 draws, random generator seed 42 for every pair. **Binary class:** the statistic is the mean row-wise log-loss difference. **Mean class:** the statistic is the RMSE difference, computed in every draw as the square root of the resampled MSE of the first model minus that of the second (clipped predictions); the point estimate is the full-sample RMSE difference. Negative differences favor the first model. The interval describes validation-sample variability and does not correct for repeated model selection. The constant prediction (training positive rate or training mean) is reported for orientation only."""

CODE_RESULTS = """import sklearn, scipy

modalities = list(X32)
pairs = [
    ("image_catalogue_linear", "image_linear"),
    ("image_linear", "frozen_image"),
    ("image_catalogue_linear", "catalogue_lgbm"),
]
pairs += [(f"image_catalogue_mlp_s{s}", f"image_mlp_s{s}") for s in SEEDS]
pairs += [
    (f"image_catalogue_mlp_s{s}", ref)
    for s in SEEDS
    for ref in ("frozen_image", "catalogue_lgbm")
]
pairs += [(f"{m}_mlp_s{s}", f"{m}_linear") for m in modalities for s in SEEDS]
learned = [k for k in P["binary_class"] if "_linear" in k or "_mlp_" in k]
settings_common = {
    "embedding_sha256": embedding_sha,
    "bundle_sha256": sha256(archive),
    "branch": "frozen",
    "expected_reference_values": EXPECTED,
    "image_standardisation_vs_training_statistics": standardisation_diff,
    "seeds": SEEDS,
    "mlp": MLP,
    "linear_fit_dtype": "float64",
    "mlp_input_dtype": "float32",
    "python": sys.version,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "sklearn": sklearn.__version__,
    "scipy": scipy.__version__,
    "torch": torch.__version__,
    "device": str(device),
    "provenance": provenance,
}
label_notes = {
    "binary_class": "v3.2",
    "mean_class": "v3.2 (mean-class labels are identical to v3.1; the round-2 catalogue reference was trained on v3.1)",
}
for t in TASKS:
    yv = y[t][va]
    names = list(P[t])
    pred = pd.DataFrame({"clump_id": joined.clump_id.to_numpy()[va], "y": yv, "component": component[va]})
    losses = {}
    for name in names:
        raw_p = P[t][name]
        pred[name] = raw_p if t == "binary_class" else clip_mean(raw_p)
        if t == "mean_class" and name in learned:
            pred[name + "_raw"] = raw_p
        losses[name] = row_loss(t, yv, raw_p)
        pred[name + ("_row_log_loss" if t == "binary_class" else "_row_squared_error")] = losses[name]
    const_value = float(y[t][tr].mean())
    scores = pd.DataFrame(
        [score_row(t, name, yv, P[t][name], const_value) for name in names]
        + [score_row(t, "constant_train_mean" if t == "mean_class" else "constant_train_rate", yv, np.full(len(va), const_value), const_value)]
    )
    print(t)
    print(scores.to_string(index=False))
    metric_cols = [c for c in scores.columns if c not in ("model", "n_clipped")]
    mean_seed = []
    for m in modalities:
        sub = scores[scores.model.isin([f"{m}_mlp_s{s}" for s in SEEDS])]
        mean_seed.append({"model": m + "_mlp_mean_per_seed", **{"mean_" + c: sub[c].mean() for c in metric_cols}})
        print(m, "mean per-seed:", {c: round(sub[c].mean(), 6) for c in metric_cols})
    paired = paired_bootstrap(t, losses, pairs, component[va], BOOTSTRAP["draws"], BOOTSTRAP["seed"])
    print(paired.to_string(index=False))
    pred.to_csv(out[t] / "validation_predictions_and_row_losses.csv", index=False)
    scores.to_csv(out[t] / "validation_scores.csv", index=False)
    pd.DataFrame(mean_seed).to_csv(out[t] / "mlp_mean_seed_scores.csv", index=False)
    paired.to_csv(out[t] / "paired_cluster_bootstrap.csv", index=False)
    settings = dict(
        settings_common,
        task=t,
        label_version=label_notes[t],
        n_train=int(len(tr)),
        n_validation=int(len(va)),
        penalty_lambda=float(heads[t]["lam"]),
        penalty_grid_index=int(heads[t]["grid_index"]),
        linear=linear_params[t],
        best_epochs=best_epochs[t],
        best_epoch_at_max_epochs=hit_max_epochs[t],
        mlp_loss="binary_cross_entropy_with_logits" if t == "binary_class" else "mse_loss on the training-mean-centred target",
        mlp_checkpoint_metric="validation log loss" if t == "binary_class" else "validation MSE of predictions clipped to [1, 2]",
        mlp_target_offset=0.0 if t == "binary_class" else y_train_mean[t],
        bootstrap={"cluster_column": "component", "clusters": int(len(np.unique(component[va]))), **BOOTSTRAP},
        catalogue_reference=provenance["catalogue_references"][t],
    )
    (out[t] / "settings.json").write_text(json.dumps(settings, indent=2, default=str))
print("Saved to", run_dir)
"""


MD_DOWNLOAD = """## 6. Download the results

Zips the whole run folder (`/content/fusion_class_runs/<UTC timestamp>/`, one sub-folder per task, including the saved neural-head `.pt` state dicts and the linear-head `.npz` weights) as `fusion_class_outputs_<UTC timestamp>.zip` and starts the browser download. Colab session storage is temporary: run this cell before the session ends and check that the zip arrived."""

CODE_DOWNLOAD = """zip_path = Path(f"/content/fusion_class_outputs_{run_dir.name}.zip")
if zip_path.exists():
    zip_path.unlink()
run_files = sorted(f for f in run_dir.rglob("*") if f.is_file())
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in run_files:
        zf.write(f, f.relative_to(run_dir.parent).as_posix())
with zipfile.ZipFile(zip_path) as zf:
    assert zf.testzip() is None
    zip_names = zf.namelist()
assert len(zip_names) == len(run_files)
for t in TASKS:
    assert f"{run_dir.name}/{t}/settings.json" in zip_names, t
print(len(zip_names), "files in", zip_path, "|", zip_path.stat().st_size, "bytes | sha256", sha256(zip_path))
for name in zip_names:
    print("  ", name)
try:
    from google.colab import files
except ImportError:
    print("Not running in Colab: the zip stays at", zip_path)
else:
    files.download(str(zip_path))
    print("Download started. If the browser blocks it, allow downloads for this page, or take the zip from the Files panel (folder icon, left side).")
"""


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_notebook(bundle_path, expected=None, black_format: bool = True):
    """The notebook with ``bundle_path`` embedded and ``expected`` as its hard reference values (default: the real ones)."""
    expected = REAL_EXPECTED if expected is None else expected
    bundle_path = Path(bundle_path)
    sha = sha256_file(bundle_path)
    cells = []

    def md(s):
        cells.append(n.v4.new_markdown_cell(s))

    def code(s):
        cells.append(n.v4.new_code_cell(s))

    def form(s):
        cells.append(n.v4.new_code_cell(s, metadata={"cellView": "form"}))

    md(INTRO)
    payload = base64.b64encode(bundle_path.read_bytes()).decode("ascii")
    chunks = "\n".join("    " + repr(chunk) for chunk in textwrap.wrap(payload, 100))
    form(
        '#@title Restore the embedded catalogue bundle { display-mode: "form" }\nimport base64\nfrom pathlib import Path\nembedded_bundle = (\n'
        + chunks
        + "\n)\narchive = Path('/content/week11_fusion_class_inputs.zip')\narchive.write_bytes(base64.b64decode(embedded_bundle))\ndel embedded_bundle\nprint('Embedded catalogue bundle restored.')"
    )
    setup = """from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, zipfile, random, copy, sys, platform
import numpy as np, pandas as pd, torch
from torch import nn
from scipy.special import expit
from sklearn.metrics import log_loss, average_precision_score, brier_score_loss, roc_auc_score
from sklearn.linear_model import LogisticRegression, Ridge
archive = Path('/content/week11_fusion_class_inputs.zip')
work = Path('/content/week11_fusion_class'); work.mkdir(exist_ok=True)
run_dir = Path('/content/fusion_class_runs') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); run_dir.mkdir(parents=True)
TASKS = ['binary_class', 'mean_class']
out = {t: run_dir / t for t in TASKS}
for p in out.values(): p.mkdir()
SEEDS = [42, 17, 103]
MLP = dict(hidden=16, lr=0.001, weight_decay=0.0001, batch_size=256, max_epochs=50, patience=6, min_delta=1e-6)
BOOTSTRAP = dict(draws=2000, seed=42)
# --- fixed reference values: hard gates in section 1 ---
EXPECTED = __EXPECTED__
# --- end of fixed reference values ---
def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
assert sha256(archive) == '__SHA__', 'Wrong companion archive'
with zipfile.ZipFile(archive) as z: z.extractall(work)
print('Output folder:', run_dir)
"""
    setup = setup.replace("__EXPECTED__", pprint.pformat(expected, sort_dicts=False, width=100)).replace("__SHA__", sha)
    code(setup)
    md(MD_UPLOAD)
    code(CODE_UPLOAD)
    md(MD_HELPERS)
    code(CODE_HELPERS)
    md(MD_JOIN)
    code(CODE_JOIN)
    md(MD_PRE)
    code(CODE_PRE)
    md(MD_LINEAR)
    code(CODE_LINEAR_DEFS)
    code(CODE_LINEAR)
    md(MD_MLP)
    code(CODE_MLP_DEFS)
    code(CODE_MLP)
    md(MD_RESULTS)
    code(CODE_RESULTS)
    md(MD_DOWNLOAD)
    code(CODE_DOWNLOAD)
    if black_format:
        import black

        for cell in cells:
            if cell.cell_type == "code" and cell.metadata.get("cellView") != "form":
                cell.source = black.format_str(cell.source, mode=black.Mode())
    return n.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )


def main() -> None:
    nb = make_notebook(BUNDLE)
    n.write(nb, NOTEBOOK)
    print("wrote", NOTEBOOK, NOTEBOOK.stat().st_size, "bytes; bundle sha256", sha256_file(BUNDLE))


if __name__ == "__main__":
    main()
