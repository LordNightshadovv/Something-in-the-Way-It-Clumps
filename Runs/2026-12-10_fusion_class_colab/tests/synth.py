"""A SYNTHETIC stand-in for the real fusion inputs (same schemas, invented numbers; small dimensions) used by every local run of the notebook.

`make_synthetic(root)` writes a synthetic frozen-embedding npz (marked `synthetic=True`) and builds a synthetic bundle with the SAME code as the real one
(`build_inputs.assemble` / `write_bundle`), from frames shaped like the real source files.  The `expected` dict holds the reference values computed on the
synthetic data, in the layout of `build_notebook.REAL_EXPECTED`, so that `build_notebook.make_notebook(bundle, expected)` yields the notebook's own code cells.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(RUN / "scripts"))
import build_inputs as BI  # noqa: E402

LEVELS = np.array([1.0, 1.0, 4 / 3, 1.5, 5 / 3, 2.0, 2.0])


def _hook(ids, y, values):
    return pd.DataFrame({"clump_id": ids, "y": y, BI.HOOK_COLUMN: np.round(values, 10)})


def make_synthetic(root, n_train=260, n_val=80, n_extra=40, dim=24, seed=0, ref_noise=0.0):
    """Returns a SimpleNamespace with bundle, embedding, expected and the frames."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rs = np.random.RandomState(seed)
    N = n_train + n_val + n_extra
    ids = rs.choice(np.arange(5000, 9000), N, replace=False).astype("int64")
    part = np.array(["train"] * n_train + ["validation"] * n_val + ["train"] * (n_extra // 2) + ["validation"] * (n_extra - n_extra // 2))
    in_cohort = np.arange(N) < n_train + n_val
    latent = rs.normal(size=N)

    # components: groups of 1 to 3 consecutive clumps, never straddling a partition
    comp = np.zeros(N, dtype="int64")
    for p in ("train", "validation"):
        idx = np.flatnonzero(part == p)
        k = 0
        while k < len(idx):
            size = int(rs.randint(1, 4))
            comp[idx[k : k + size]] = ids[idx[k]]
            k += size

    # image embedding (float32) with some signal in the first columns
    E = rs.normal(size=(N, dim)).astype("float32")
    E[:, 0] += 1.2 * latent
    E[:, 1] -= 0.6 * latent
    # catalogue inputs: 12 positive-ish (some negative) + 2 colours, NaN in 5% of the training cells
    F = np.exp(rs.normal(size=(N, 12)) * 0.8 + 0.4 * latent[:, None])
    F[rs.uniform(size=(N, 12)) < 0.03] *= -1
    F = np.column_stack([F, rs.normal(size=(N, 2)) + 0.3 * latent[:, None]])
    F[(part == "train")[:, None] & (rs.uniform(size=F.shape) < 0.05)] = np.nan
    features = pd.DataFrame(F, columns=BI.FEATURES)

    u = latent + 0.8 * rs.normal(size=N)
    cuts = np.quantile(u, [0.2, 0.4, 0.55, 0.65, 0.8, 0.9])
    ymean = LEVELS[np.digitize(u, cuts)]
    ybin = (ymean > 1.5).astype(int)
    cohort = np.flatnonzero(in_cohort)
    tr = cohort[part[cohort] == "train"]
    va = cohort[part[cohort] == "validation"]
    assert set(ybin[tr]) == {0, 1} and set(ybin[va]) == {0, 1} and (ymean[cohort] == 1.5).any()

    # frozen heads (all 19 grid rows saved, as the real files; the selected row is used)
    mu = E[tr].mean(axis=0, dtype="float64")
    sd = E[tr].std(axis=0, dtype="float64")
    sd = np.where(sd > 0, sd, 1.0)
    grid = np.logspace(-7, 2, 19)
    npz = {}
    for task, (coef_scale, bias) in {"binary_class": (0.08, -0.3), "mean_class": (0.02, 1.45)}.items():
        coef = rs.normal(size=(19, dim)) * coef_scale
        coef[:, 0] += coef_scale * 3
        npz[task] = {"grid_index": np.arange(19), "feature_mean": mu, "feature_scale": sd, "coef": coef, "intercept": np.full(19, bias), "lam": grid}
    heads = {t: BI.make_head(npz[t], BI.SELECTED_INDEX[t]) for t in npz}
    Zva = (E[va].astype("float64") - mu) / sd
    hook_bin = expit(Zva @ heads["binary_class"]["coef"] + float(heads["binary_class"]["bias"]))
    hook_mean = Zva @ heads["mean_class"]["coef"] + float(heads["mean_class"]["bias"]) + ref_noise
    cat_bin = np.clip(expit(1.2 * latent[va] + 0.9 * rs.normal(size=len(va))), 0.02, 0.98)
    cat_mean = np.clip(1.45 + 0.25 * latent[va] + 0.2 * rs.normal(size=len(va)), 1.0, 2.0)

    def feat_frame(rows, extra=None):
        d = pd.DataFrame({"clump_id": ids[rows], "y": ybin[rows], "component": comp[rows]})
        for f in BI.FEATURES:
            d[f] = features[f].to_numpy()[rows]
        return d

    binary_val = feat_frame(va)
    dropped = binary_val.iloc[[0]].copy()
    dropped["clump_id"] = BI.DROPPED_BINARY_VALIDATION_ID
    binary_val = pd.concat([binary_val, dropped], ignore_index=True)       # the real round-3 file has one extra validation row (not in sample B)

    def mean_frame(rows, p):
        d = feat_frame(rows).rename(columns={"y": "ybin"})
        d.insert(1, "partition", p)
        d.insert(2, "y", ymean[rows])
        d = d.drop(columns="ybin")
        d["pmw_glon_deg"], d["pmw_glat_deg"] = 10.0 + rs.uniform(size=len(rows)), 0.1 * rs.normal(size=len(rows))
        return d

    mem = [pd.DataFrame({"sample": "B", "task": t, "partition": p, "clump_id": ids[rows]})
           for t in BI.TASKS for p, rows in (("train", tr), ("validation", va))]
    mem.append(pd.DataFrame({"sample": "A", "task": "presence", "partition": "train", "clump_id": ids[:5]}))       # decoy rows of other samples/tasks
    seed_frame = pd.DataFrame({"clump_id": ids[va], "y": ybin[va], "probability_class_1": cat_bin, "predicted": (cat_bin > 0.5).astype(int)})
    mean_lgbm = pd.DataFrame({"clump_id": ids[va], "y": ymean[va], "predicted": cat_mean, "raw_prediction": cat_mean})
    src = {
        "membership": pd.concat(mem, ignore_index=True),
        "binary_train": feat_frame(tr),
        "binary_validation": binary_val,
        "mean_train": mean_frame(tr, "train"),
        "mean_validation": mean_frame(va, "validation"),
        "binary_lgbm": {s: seed_frame.copy() for s in ("s42", "s17", "s103")},
        "mean_lgbm": mean_lgbm,
        "hook_binary": _hook(ids[va], ybin[va], hook_bin),
        "hook_mean": _hook(ids[va], ymean[va], hook_mean),
    }
    assembled = BI.assemble(src, expected_counts=(len(tr), len(va)))

    perm = rs.permutation(N)                                                 # the embedding stores the clumps in another order than the bundle
    emb_path = root / "synthetic_frozen_fusion.npz"
    np.savez(emb_path, embedding=E[perm], clump_id=ids[perm], partition=part[perm], branch=np.asarray("frozen"), synthetic=np.asarray(True))

    h_bin, h_mean = src["hook_binary"][BI.HOOK_COLUMN].to_numpy(), src["hook_mean"][BI.HOOK_COLUMN].to_numpy()
    train_mean = float(ymean[tr].mean())
    rm = lambda y, p: float(np.sqrt(np.mean((np.clip(p, 1, 2) - y) ** 2)))
    ma = lambda y, p: float(np.mean(np.abs(np.clip(p, 1, 2) - y)))
    expected = {
        "embedding_rows": N,
        "embedding_dim": dim,
        "binary_class": {"n_train": len(tr), "n_validation": len(va), "lambda": float(heads["binary_class"]["lam"]), "grid_index": BI.SELECTED_INDEX["binary_class"],
                         "image_log_loss": float(log_loss(ybin[va], h_bin)), "catalogue_log_loss": float(log_loss(ybin[va], cat_bin))},
        "mean_class": {"n_train": len(tr), "n_validation": len(va), "lambda": float(heads["mean_class"]["lam"]), "grid_index": BI.SELECTED_INDEX["mean_class"],
                       "image_rmse": rm(ymean[va], h_mean), "catalogue_rmse": rm(ymean[va], cat_mean), "catalogue_mae": ma(ymean[va], cat_mean),
                       "constant_rmse": rm(ymean[va], np.full(len(va), train_mean)), "train_mean": train_mean},
    }
    provenance = {"source_sha256": {}, "features": BI.FEATURES, "embedding_sha256": BI.sha256_file(emb_path), "synthetic": True,
                  "description": "SYNTHETIC stand-in; invented numbers.",
                  "catalogue_references": {"binary_class": "synthetic", "mean_class": "synthetic"}}
    receipt = {"synthetic": True, "n_train": len(tr), "n_validation": len(va), "reference": expected}
    bundle = root / "synthetic_bundle.zip"
    BI.write_bundle(bundle, assembled["rows"], heads, receipt, provenance)
    return SimpleNamespace(root=root, bundle=bundle, embedding=emb_path, expected=expected, src=src, rows=assembled["rows"], heads=heads, provenance=provenance,
                           receipt=receipt, n_train=len(tr), n_val=len(va), dim=dim, ids=ids, part=part, E=E, ymean=ymean, ybin=ybin, comp=comp, features=features, perm=perm)
