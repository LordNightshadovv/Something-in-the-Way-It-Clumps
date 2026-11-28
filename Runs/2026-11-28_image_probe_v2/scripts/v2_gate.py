#!/usr/bin/env python3
"""Field-recognition gate (policy ``image_cutout_policy_v1.md`` section 9) -- numpy / scikit-learn only, no CNN.

Question (policy): "on the training and validation inputs, test whether per-image summary values predict the source field
better than expected from sky position.  Report it.  Do not tune on it."

Implementation
  * Target = the source Hi-GAL tile of each clump (``field_lon_250`` of the cutout manifest), 18 tiles for sample B.
  * Per-image summary features (``image_summaries`` + brightness totals/peaks): per band the mean, std and the 10 / 50 / 90
    percentiles of z over the 50 x 50 field, and the 20 brightness features of the probe (ellipse / field totals and peaks).
  * Models: multinomial logistic regression (L2, C = 1, standardised inputs; FIXED settings, nothing is tuned) on
        chance            class prior
        pos_linear        [l, b]
        pos_spline        piecewise-linear basis in l (knots every ``knot_deg`` degrees) + b   (a position model that can
                          represent the tile boundaries; the strong position baseline)
        summ_only         summaries
        pos_linear+summ, pos_spline+summ
    scored by grouped cross-validation (GroupKFold over sky blocks of ``block_deg`` x ``block_deg``; every block is held out
    as a whole) on the pooled out-of-fold probabilities: accuracy and log loss.
  * Position-adjusted effect = metric(position + summaries) - metric(position).  Null distributions of that effect:
        global permutation        the summary rows are permuted over all clumps (summaries carry no information at all)
        within-block permutation  the summary rows are permuted inside small sky cells (``perm_block_deg``), which keeps
                                  everything that smooth position explains and destroys the clump-specific part
    p-value = (1 + #{null effect <= observed}) / (1 + B) on the log-loss effect (negative = summaries help).
  * l_from_summaries: grouped-CV ridge regression of the longitude from the summaries (R^2, RMSE in degrees).

Caveat recorded with the result: the tile is a deterministic function of position (nearest tile centre), so a flexible
position model already identifies the tile almost perfectly and leaves little headroom; the informative numbers are the
summaries-only accuracy (do the images carry a field / position signature?) and how it differs between the variants.
"""
from __future__ import annotations

import sys
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np

BANDS = (70, 160, 250, 350, 500)
SUMMARY_STATS = ("mean", "std", "p10", "p50", "p90")
EPS = 1e-12


def image_summary_names() -> List[str]:
    return [f"{b}um_z_{s}" for b in BANDS for s in SUMMARY_STATS]


def image_summaries(z: np.ndarray) -> np.ndarray:
    """(m, 5, 50, 50) normalised bands -> (m, 25): per band mean, std (ddof 0), 10 / 50 / 90 percentiles over the field."""
    z = np.asarray(z, dtype=np.float64)
    m, nb = z.shape[0], z.shape[1]
    f = z.reshape(m, nb, -1)
    pct = np.percentile(f, [10, 50, 90], axis=2)               # (3, m, nb)
    out = np.stack([f.mean(axis=2), f.std(axis=2), pct[0], pct[1], pct[2]], axis=2)   # (m, nb, 5)
    return out.reshape(m, nb * 5)


def sky_blocks(l: np.ndarray, b: np.ndarray, block_l: float, block_b: float) -> np.ndarray:
    """Integer id of the (block_l x block_b) sky cell of each clump."""
    il = np.floor((np.asarray(l, float) - np.floor(np.min(l))) / block_l).astype(np.int64)
    ib = np.floor((np.asarray(b, float) - np.floor(np.min(b))) / block_b).astype(np.int64)
    _, inv = np.unique(il * 100000 + ib, return_inverse=True)
    return inv.astype(np.int64)


def spline_position(l: np.ndarray, b: np.ndarray, knot_deg: float = 0.55) -> np.ndarray:
    """Piecewise-linear basis in l with knots every ``knot_deg`` degrees (fixed by the pooled l range, no label used) + b."""
    from sklearn.preprocessing import SplineTransformer
    l = np.asarray(l, float)
    n_knots = max(4, int(np.ceil((l.max() - l.min()) / knot_deg)) + 1)
    st = SplineTransformer(n_knots=n_knots, degree=1, knots="uniform", extrapolation="constant", include_bias=True)
    return np.concatenate([st.fit_transform(l[:, None]), np.asarray(b, float)[:, None]], axis=1)


def _make_model(C: float, max_iter: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=max_iter))


def _fit_fold(Xtr, ytr, Xte, C, max_iter, n_classes):
    from sklearn.exceptions import ConvergenceWarning
    m = _make_model(C, max_iter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m.fit(Xtr, ytr)
    blk = np.full((len(Xte), n_classes), EPS)
    blk[:, m.classes_] = m.predict_proba(Xte)
    return blk / blk.sum(axis=1, keepdims=True)


def oof_proba(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_classes: int, n_splits: int = 5, C: float = 1.0,
              max_iter: int = 500, n_jobs: int = 1) -> np.ndarray:
    """Out-of-fold class probabilities (n, K) of a multinomial logistic regression, GroupKFold over ``groups``."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import GroupKFold
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(X[tr], y[tr], X[te], C, max_iter, n_classes) for tr, te in folds)
    P = np.full((len(y), n_classes), EPS, dtype=np.float64)
    for (tr, te), blk in zip(folds, res):
        P[te] = blk
    return P


def prior_proba(y: np.ndarray, groups: np.ndarray, n_classes: int, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold class prior (chance model), same folds."""
    from sklearn.model_selection import GroupKFold
    P = np.empty((len(y), n_classes))
    for tr, te in GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups):
        cnt = np.bincount(y[tr], minlength=n_classes).astype(float) + 1e-3
        P[te] = cnt / cnt.sum()
    return P


def score(P: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    p = np.clip(P[np.arange(len(y)), y], 1e-15, 1.0)
    return {"accuracy": float(np.mean(P.argmax(axis=1) == y)), "log_loss": float(-np.mean(np.log(p)))}


def permute_rows(S: np.ndarray, rng: np.random.Generator, blocks: Optional[np.ndarray] = None) -> np.ndarray:
    """Rows of S permuted globally (blocks None) or inside each block."""
    out = S.copy()
    if blocks is None:
        return S[rng.permutation(len(S))]
    for bk in np.unique(blocks):
        idx = np.flatnonzero(blocks == bk)
        out[idx] = S[idx[rng.permutation(len(idx))]]
    return out


def l_from_summaries(S: np.ndarray, l: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> Dict[str, float]:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pred = np.empty(len(l))
    base = np.empty(len(l))
    for tr, te in GroupKFold(n_splits=n_splits).split(S, l, groups):
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(S[tr], l[tr])
        pred[te] = m.predict(S[te])
        base[te] = l[tr].mean()
    rmse = float(np.sqrt(np.mean((pred - l) ** 2)))
    rmse0 = float(np.sqrt(np.mean((base - l) ** 2)))
    return {"rmse_deg": rmse, "baseline_rmse_deg": rmse0, "r2": float(1 - rmse ** 2 / rmse0 ** 2)}


def run_gate(summ: np.ndarray, l: np.ndarray, b: np.ndarray, tile: np.ndarray, *, n_splits: int = 5, block_deg: float = 0.5,
             perm_block_deg: float = 0.25, knot_deg: float = 0.55, n_perm: int = 10, seed: int = 20261128, C: float = 1.0,
             max_iter: int = 500, min_per_tile: int = 20, n_jobs: int = 1, summ_groups: Optional[Dict[str, np.ndarray]] = None) -> dict:
    """Run the gate for one set of summaries.  ``summ`` (n, p); ``tile`` any hashable label per clump.

    ``summ_groups`` optionally maps a name to a column index array for extra summaries-only models."""
    summ = np.asarray(summ, dtype=np.float64)
    l = np.asarray(l, float)
    b = np.asarray(b, float)
    tile = np.asarray(tile)
    classes, counts = np.unique(tile, return_counts=True)
    keep_cls = classes[counts >= min_per_tile]
    dropped = {str(c): int(n) for c, n in zip(classes, counts) if n < min_per_tile}
    keep = np.isin(tile, keep_cls)
    summ, l, b, tile = summ[keep], l[keep], b[keep], tile[keep]
    y = np.searchsorted(keep_cls, tile)
    K = len(keep_cls)
    groups = sky_blocks(l, b, block_deg, block_deg)
    pblocks = sky_blocks(l, b, perm_block_deg, 0.5)
    pos_lin = np.stack([l, b], axis=1)
    pos_spl = spline_position(l, b, knot_deg)
    rng = np.random.default_rng(seed)
    res = {"n_clumps": int(len(y)), "n_tiles": int(K), "tiles": [float(c) for c in keep_cls],
           "tiles_dropped_min_count": dropped, "n_summary_features": int(summ.shape[1]),
           "settings": {"classifier": f"multinomial logistic regression, L2, C={C}, standardised, max_iter={max_iter}; not tuned",
                        "n_splits": n_splits, "cv_group_block_deg": block_deg, "perm_block_deg_l_x_b": [perm_block_deg, 0.5],
                        "knot_deg": knot_deg, "n_perm": n_perm, "seed": seed, "min_per_tile": min_per_tile},
           "n_cv_groups": int(len(np.unique(groups)))}
    models: Dict[str, dict] = {}
    P = {}
    P["chance"] = prior_proba(y, groups, K, n_splits)
    P["pos_linear"] = oof_proba(pos_lin, y, groups, K, n_splits, C, max_iter, n_jobs)
    P["pos_spline"] = oof_proba(pos_spl, y, groups, K, n_splits, C, max_iter, n_jobs)
    P["summ_only"] = oof_proba(summ, y, groups, K, n_splits, C, max_iter, n_jobs)
    P["pos_linear+summ"] = oof_proba(np.concatenate([pos_lin, summ], axis=1), y, groups, K, n_splits, C, max_iter, n_jobs)
    P["pos_spline+summ"] = oof_proba(np.concatenate([pos_spl, summ], axis=1), y, groups, K, n_splits, C, max_iter, n_jobs)
    for name, extra in (summ_groups or {}).items():
        P[f"summ_only[{name}]"] = oof_proba(summ[:, extra], y, groups, K, n_splits, C, max_iter, n_jobs)
    for k, v in P.items():
        models[k] = score(v, y)
    res["models"] = models
    res["effect_of_summaries_given_position"] = {}
    for pos in ("pos_linear", "pos_spline"):
        res["effect_of_summaries_given_position"][pos] = {
            "delta_accuracy": models[pos + "+summ"]["accuracy"] - models[pos]["accuracy"],
            "delta_log_loss": models[pos + "+summ"]["log_loss"] - models[pos]["log_loss"]}
    res["summaries_only_vs_chance"] = {"accuracy": models["summ_only"]["accuracy"], "chance_accuracy": models["chance"]["accuracy"],
                                       "log_loss": models["summ_only"]["log_loss"], "chance_log_loss": models["chance"]["log_loss"]}
    obs_ll = res["effect_of_summaries_given_position"]["pos_spline"]["delta_log_loss"]
    obs_acc = res["effect_of_summaries_given_position"]["pos_spline"]["delta_accuracy"]
    base_ll = models["pos_spline"]["log_loss"]
    base_acc = models["pos_spline"]["accuracy"]
    nulls = {}
    for kind, blocks in (("global_permutation", None), ("within_block_permutation", pblocks)):
        dl, da = [], []
        for _ in range(n_perm):
            Sp = permute_rows(summ, rng, blocks)
            sc = score(oof_proba(np.concatenate([pos_spl, Sp], axis=1), y, groups, K, n_splits, C, max_iter, n_jobs), y)
            dl.append(sc["log_loss"] - base_ll)
            da.append(sc["accuracy"] - base_acc)
        dl, da = np.array(dl), np.array(da)
        nulls[kind] = {"n_perm": int(n_perm), "null_delta_log_loss": [float(x) for x in dl],
                       "null_delta_log_loss_mean": float(dl.mean()) if n_perm else None,
                       "null_delta_log_loss_sd": float(dl.std(ddof=1)) if n_perm > 1 else None,
                       "null_delta_accuracy_mean": float(da.mean()) if n_perm else None,
                       "observed_delta_log_loss": float(obs_ll), "observed_delta_accuracy": float(obs_acc),
                       "observed_minus_null_mean_delta_log_loss": float(obs_ll - dl.mean()) if n_perm else None,
                       "p_value_definition": "(1 + #{null delta_log_loss <= observed delta_log_loss}) / (1 + n_perm): the chance that "
                                             "summaries shuffled as named do at least as well as the real summaries when added to the "
                                             "position model (small = the real summaries carry clump-specific tile information); the "
                                             "smallest attainable value is 1 / (1 + n_perm)",
                       "p_value_log_loss": float((1 + np.sum(dl <= obs_ll)) / (1 + n_perm)) if n_perm else None}
    res["permutation_nulls_pos_spline"] = nulls
    res["l_from_summaries"] = l_from_summaries(summ, l, groups, n_splits)
    res["interpretation_note"] = (
        "The tile is a deterministic function of position, so pos_spline already identifies it with accuracy "
        f"{models['pos_spline']['accuracy']:.3f} (chance {models['chance']['accuracy']:.3f}); the headroom for the summaries is "
        f"{1 - models['pos_spline']['accuracy']:.3f}.  Report only; no threshold is applied or tuned (policy section 9).")
    return res
