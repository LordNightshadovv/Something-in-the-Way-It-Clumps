"""Inference-only implementation for the Colab notebook."""
import sys, json, hashlib, zipfile, datetime
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.special import expit
from sklearn.metrics import (
    log_loss,
    average_precision_score,
    roc_auc_score,
    mean_absolute_error,
)
import torchvision
from torchvision.models import ConvNeXt_Tiny_Weights
from IPython.display import display

W = Path("/content/fusion_input")
# Fixed output root, created once per run of this cell. Cells pass sub-folders to report() and never reassign it.
ROOT = Path("/content/fusion_results") / datetime.datetime.now(
    datetime.timezone.utc
).strftime("%Y%m%dT%H%M%S%fZ")
ROOT.mkdir(parents=True)
sys.path.insert(0, str(W))
import probe_torch_v2 as PT, probe_lib_v1 as PL

SEEDS = (42, 17, 103)
TASKS = ("presence", "binary_class", "mean_class")
# Shared sample-B held-out cohort sizes. A dict so tests can use small synthetic cohorts; the notebook never changes it.
EXPECTED_TEST_N = {"presence": 2473, "binary_class": 648, "mean_class": 648}
# Absolute tolerance of the held-out image-pipeline replay (see image_replay_gate).
IMAGE_REPLAY_ATOL = 1e-4


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def extract(images, pool, model, device):
    out = []
    for i in range(0, len(images), 25):
        field, target = PT.extract_v2(
            "convnext_tiny",
            model,
            np.asarray(images[i : i + 25]),
            np.asarray(pool[i : i + 25]),
            "gray",
            device,
            ("none",),
        )["none"]
        out.append(
            np.concatenate(
                [field.reshape(len(field), -1), target.reshape(len(target), -1)], axis=1
            )
        )
    return np.concatenate(out)


def predict(task, rows, E):
    d = W / "models" / task
    pre = json.loads((d / "preprocessing.json").read_text())
    head = np.load(d / "head.npz")
    features = pre["features"]
    require(
        E.shape == (len(rows), 7680) and np.isfinite(E).all(),
        "Bad embedding shape or values",
    )
    x = (E.astype("float64") - head["mean"]) / head["scale"]
    raw = rows[features].astype(float).replace([np.inf, -np.inf], np.nan).copy()
    for k in features[:12]:
        raw[k] = np.sign(raw[k]) * np.log1p(np.abs(raw[k]))
    for k in features:
        raw[k] = (raw[k].fillna(pre["median"][k]) - pre["center"][k]) / pre["scale"][k]
    cat = raw.to_numpy()
    require(np.isfinite(cat).all(), "Bad catalogue features")
    if task == "presence":
        x = x.astype("float32")
        cat = cat.astype("float32")
    p = {}
    for modality, X in [("image", x), ("image_catalogue", np.column_stack([x, cat]))]:
        a = np.load(d / (modality + "_linear.npz"))
        v = X @ a["coef"].reshape(-1) + float(a["intercept"].reshape(-1)[0])
        p[modality + "_linear"] = v if task == "mean_class" else expit(v)
        for s in SEEDS:
            model = torch.nn.Sequential(
                torch.nn.Linear(X.shape[1], 16), torch.nn.ReLU(), torch.nn.Linear(16, 1)
            )
            model.load_state_dict(
                torch.load(
                    d / (modality + "_mlp_seed" + str(s) + ".pt"),
                    map_location="cpu",
                    weights_only=True,
                )
            )
            model.eval()
            with torch.no_grad():
                logits = model(torch.from_numpy(X.astype("float32"))).ravel()
                if task == "mean_class":
                    v = (
                        logits.numpy().astype("float64")
                        + pre["mean_class_target_centering"]["train_mean"]
                    )
                else:
                    v = torch.sigmoid(logits).numpy().astype("float64")
            p[modality + "_mlp_s" + str(s)] = v
    return p


def val(task):
    filename = (
        "presence_validation_rows.csv"
        if task == "presence"
        else "class_validation_rows.csv"
    )
    r = pd.read_csv(W / filename, float_precision="round_trip")
    r = r[r.partition == "validation"].copy()
    z = np.load(W / "validation_embedding.npz")
    idx = pd.DataFrame({"clump_id": z["clump_id"], "ix": np.arange(len(z["clump_id"]))})
    expected_ids = set(r.clump_id)
    require(r.clump_id.is_unique and idx.clump_id.is_unique, "Duplicate validation ids")
    require(
        len(expected_ids)
        == {"presence": 1809, "binary_class": 436, "mean_class": 436}[task],
        "Unexpected validation cohort",
    )
    require(expected_ids <= set(idx.clump_id), "Missing validation embeddings")
    r = r.merge(idx, on="clump_id", validate="one_to_one")
    E = z["embedding"][r.ix.to_numpy()]
    ref = pd.read_csv(
        W / (task + "_validation_predictions.csv"), float_precision="round_trip"
    )
    require(
        ref.clump_id.is_unique and set(ref.clump_id) == expected_ids,
        "Validation prediction ids differ",
    )
    r = r.merge(
        ref[["clump_id", "catalogue_lgbm"]], on="clump_id", validate="one_to_one"
    )
    reference_column = (
        "probability_class_1" if task == "presence" else "catalogue_reference_" + task
    )
    np.testing.assert_allclose(
        r.catalogue_lgbm,
        r[reference_column],
        atol=1e-10,
        rtol=1e-10,
        err_msg="Validation catalogue reference mismatch",
    )
    coords = pd.read_csv(W / "validation_index.csv")[
        ["clump_id", "pmw_glon_deg", "pmw_glat_deg"]
    ]
    require(
        coords.clump_id.is_unique and expected_ids <= set(coords.clump_id),
        "Missing validation coordinates",
    )
    r = r.drop(columns=["pmw_glon_deg", "pmw_glat_deg"], errors="ignore").merge(
        coords, on="clump_id", validate="one_to_one"
    )
    require(
        set(r.clump_id) == expected_ids and len(r) == len(expected_ids),
        "Validation cohort changed in joins",
    )
    # merge preserves left order; index by ids again to avoid relying on ordering
    E = z["embedding"][r.ix.to_numpy()]
    r["y"] = r["y"] if task == "presence" else r["y_" + task]
    return r, E, ref


def heldout(task):
    ix = pd.read_csv(W / "B_index.csv")
    ix["export_position"] = np.arange(len(ix))
    require(ix.partition.eq("test").all(), "Unexpected image partition")
    labels = pd.read_csv(W / "B_labels.csv")
    c = pd.read_csv(W / (task + "_test_features.csv"))
    ref = pd.read_csv(W / (task + "_test_reference.csv"))
    for d in (ix, labels, c, ref):
        require(d.clump_id.is_unique, "Duplicate ids")
    eligible = ix.merge(
        labels[["clump_id", "eligible_" + task]], on="clump_id", validate="one_to_one"
    )
    expected = set(
        eligible.loc[eligible["eligible_" + task].astype(bool), "clump_id"]
    ) & set(c.clump_id)
    require(
        expected <= set(ref.clump_id),
        "Reference predictions do not cover the eligible shared cohort",
    )
    r = (
        ix.merge(labels, on="clump_id", validate="one_to_one")
        .loc[lambda x: x["eligible_" + task].astype(bool)]
        .merge(c, on="clump_id", validate="one_to_one", suffixes=("", "_cat"))
        .merge(
            ref[["clump_id", "y", "pred"]],
            on="clump_id",
            validate="one_to_one",
            suffixes=("", "_ref"),
        )
    )
    require(
        set(r.clump_id) == expected
        and len(r) == EXPECTED_TEST_N[task],
        "Unexpected shared cohort",
    )
    require(
        len(r) > 0 and np.array_equal(r["y"].to_numpy(), r["y_ref"].to_numpy()),
        "Catalogue labels disagree",
    )
    require(np.allclose(r["y"], r[task], equal_nan=False), "Image labels disagree")
    require(r["eligible_" + task].astype(bool).all(), "Ineligible clump in cohort")
    r["catalogue_lgbm"] = r["pred"]
    return r


def image_replay_gate(emb, clump_ids, atol=IMAGE_REPLAY_ATOL):
    """Gate the held-out image pipeline (ellipse pooling, image row order, ConvNeXt extraction) before any scoring.

    The validation gate uses pre-computed pools, so it cannot see these steps on the test arrays. The 1 December test run
    already scored the frozen image-only heads of round 3 (ConvNeXt-Tiny field + target, allsub, gray) on these same clumps.
    Here those saved heads are applied to the freshly extracted embeddings, with the standardisation and head of the original
    scorer, and compared by clump_id with that run's stored predictions on every clump it scored (a superset of the fusion
    cohorts). The reference predictions were revealed on 1 December, so this reveals nothing new. These heads are not the
    fusion heads (different training rows); they serve only as a fixed end-to-end reference for the image path."""
    d = W / "image_replay"
    meta = json.loads((d / "meta.json").read_text())
    clump_ids = np.asarray(clump_ids)
    require(
        emb.shape == (len(clump_ids), 7680) and np.isfinite(emb).all(),
        "Bad test embedding shape or values",
    )
    require(pd.Index(clump_ids).is_unique, "Duplicate test image ids")
    labels = pd.read_csv(W / "B_labels.csv").set_index("clump_id")
    position = pd.Series(np.arange(len(clump_ids)), index=clump_ids)
    worst = {}
    for task in TASKS:
        m = meta[task]
        ref = pd.read_csv(d / m["predictions"], float_precision="round_trip")
        require(
            ref.clump_id.is_unique and len(ref) == m["n"],
            task + ": bad 1 December reference predictions",
        )
        require(
            set(ref.clump_id) <= set(position.index) and set(ref.clump_id) <= set(labels.index),
            task + ": 1 December clumps missing from the test images or labels",
        )
        require(
            np.array_equal(
                labels.loc[ref.clump_id, task].to_numpy(dtype=float),
                ref.y.to_numpy(dtype=float),
            ),
            task + ": test labels differ from the 1 December labels",
        )
        head = np.load(d / m["head"], allow_pickle=False)
        row = np.flatnonzero(head["grid_index"] == m["grid_index"])
        require(len(row) == 1, task + ": selected penalty not in the saved head")
        row = int(row[0])
        require(
            str(head["area"]) == "none"
            and not bool(head["has_area"])
            and str(head["kind"]) == ("reg" if task == "mean_class" else "clf"),
            task + ": unexpected head type",
        )
        E = emb[position.loc[ref.clump_id].to_numpy()]
        x = (E.astype("float64") - head["feature_mean"]) / head["feature_scale"]
        v = x @ head["coef"][row] + float(head["intercept"][row])
        raw = v if task == "mean_class" else expit(v)
        shown = np.clip(raw, 1, 2) if task == "mean_class" else raw
        worst[task] = float(
            max(
                np.max(np.abs(raw - ref.pred_raw.to_numpy(dtype=float))),
                np.max(np.abs(shown - ref.pred.to_numpy(dtype=float))),
            )
        )
        require(
            worst[task] <= atol,
            f"{task}: held-out image pipeline differs from the 1 December frozen-head predictions"
            f" (max abs difference {worst[task]:.3g} > {atol:g})",
        )
        print(task, "image replay agrees with 1 December on", len(ref), "clumps; max abs difference", worst[task])
    return worst


def losses(y, p, task):
    p = np.asarray(p, dtype="float64")
    require(np.isfinite(p).all(), "Non-finite prediction")
    if task == "mean_class":
        return (y - np.clip(p, 1, 2)) ** 2
    require(((p >= 0) & (p <= 1)).all(), "Probability outside [0, 1]")
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.where(y == 1, -np.log(p), -np.log1p(-p))


def primary(y, p, task):
    m = np.mean(losses(y, p, task))
    return np.sqrt(m) if task == "mean_class" else m


def report(task, r, p, partition, out_dir):
    out_dir = Path(out_dir)
    y = r.y.to_numpy(dtype=float)
    p["catalogue_lgbm"] = r.catalogue_lgbm.to_numpy()
    lon = r.pmw_glon_deg.to_numpy()
    lat = r.pmw_glat_deg.to_numpy()
    il = np.floor((lon - np.floor(np.min(lon))) / 0.5).astype(np.int64)
    ib = np.floor((lat - np.floor(np.min(lat))) / 0.5).astype(np.int64)
    _, block = np.unique(il * 100000 + ib, return_inverse=True)
    require(
        np.isfinite(r[["pmw_glon_deg", "pmw_glat_deg"]].to_numpy()).all(),
        "Missing sky coordinates",
    )
    pred = pd.DataFrame({"clump_id": r.clump_id, "y": y, "sky_block": block})
    for k, v in p.items():
        pred[k] = v
    pred.to_csv(out_dir / (task + "_predictions.csv"), index=False)
    scores = []
    for k, v in p.items():
        item = {"model": k, "primary": primary(y, v, task)}
        if task == "mean_class":
            item["mae"] = mean_absolute_error(y, np.clip(v, 1, 2))
        else:
            item.update(
                average_precision=average_precision_score(y, v),
                roc_auc=roc_auc_score(y, v),
                brier=np.mean((y - v) ** 2),
                accuracy=np.mean((v > 0.5) == y),
            )
        scores.append(item)
    score = pd.DataFrame(scores)
    score.to_csv(out_dir / (task + "_scores.csv"), index=False)
    pairs = (
        [
            ("image_catalogue_linear", "image_linear"),
            ("image_catalogue_linear", "catalogue_lgbm"),
        ]
        + [(f"image_catalogue_mlp_s{s}", f"image_mlp_s{s}") for s in SEEDS]
        + [(f"image_catalogue_mlp_s{s}", "catalogue_lgbm") for s in SEEDS]
    )
    groups = np.unique(block)
    rng = np.random.default_rng(42)
    counts = rng.multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=2000
    )
    draws = [np.repeat(np.arange(len(block)), count[block]) for count in counts]
    out = []
    for a, b in pairs:
        diff = np.array(
            [
                primary(y[ix], p[a][ix], task) - primary(y[ix], p[b][ix], task)
                for ix in draws
            ]
        )
        out.append(
            {
                "first": a,
                "second": b,
                "difference": primary(y, p[a], task) - primary(y, p[b], task),
                "lower_95": np.quantile(diff, 0.025),
                "upper_95": np.quantile(diff, 0.975),
            }
        )
    # A paired average of seed-specific metrics, not predictions; same sky-block draws for every seed.
    for ref in ["image", "catalogue_lgbm"]:
        a = [f"image_catalogue_mlp_s{s}" for s in SEEDS]
        b = (
            [f"image_mlp_s{s}" for s in SEEDS]
            if ref == "image"
            else ["catalogue_lgbm"] * 3
        )
        calc = lambda ix: np.mean(
            [
                primary(y[ix], p[x][ix], task) - primary(y[ix], p[z][ix], task)
                for x, z in zip(a, b)
            ]
        )
        diff = np.array([calc(ix) for ix in draws])
        out.append(
            {
                "first": "fusion_mlp_mean_of_3_scores",
                "second": ref + "_mlp_mean_of_3_scores" if ref == "image" else ref,
                "difference": calc(np.arange(len(y))),
                "lower_95": np.quantile(diff, 0.025),
                "upper_95": np.quantile(diff, 0.975),
            }
        )
    intervals = pd.DataFrame(out)
    intervals.to_csv(out_dir / (task + "_paired_skyblock.csv"), index=False)
    import matplotlib.pyplot as plt

    show = intervals.iloc[[0, 2, 3, 4, -2]]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    yy = np.arange(len(show))
    ax.hlines(yy, show.lower_95, show.upper_95)
    ax.scatter(show.difference, yy, zorder=3)
    ax.axvline(0, color="gray", lw=1)
    ax.set_yticks(yy, show["first"])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Fusion minus image-only: " + ("RMSE" if task == "mean_class" else "log loss")
    )
    fig.tight_layout()
    fig.savefig(out_dir / (task + "_paired_skyblock.png"), dpi=150)
    plt.show()
    plt.close(fig)
    summaries = []
    for modality in ["image", "image_catalogue"]:
        ss = score[score.model.isin([f"{modality}_mlp_s{s}" for s in SEEDS])]
        summaries.append(
            {
                "model": modality + "_mlp_mean_of_3_scores",
                "mean_primary": ss.primary.mean(),
                "seed_42": float(
                    ss.loc[ss.model.eq(modality + "_mlp_s42"), "primary"].iloc[0]
                ),
                "seed_17": float(
                    ss.loc[ss.model.eq(modality + "_mlp_s17"), "primary"].iloc[0]
                ),
                "seed_103": float(
                    ss.loc[ss.model.eq(modality + "_mlp_s103"), "primary"].iloc[0]
                ),
            }
        )
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(out_dir / (task + "_seed_summary.csv"), index=False)
    display(summary_frame)
    print(
        task,
        partition,
        "rows",
        len(r),
        "sky blocks",
        len(groups),
        "primary =",
        "RMSE" if task == "mean_class" else "log loss",
    )
    display(score)
    display(pd.DataFrame(out))
