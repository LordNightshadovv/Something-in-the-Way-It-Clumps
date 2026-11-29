#!/usr/bin/env python3
"""Numpy-only helpers of image probe v2 (importable on the Mac and on pt10; no torch here).

Everything of ``probe_lib_v1`` (verbatim copy of ``Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py``, SHA-256 f3934cb8...)
is re-used (except the hard-label rule: accuracy and balanced accuracy go through ``v2_metrics``, strict ``p > 0.5``,
whereas the verbatim v1 library uses ``>=``); this module adds the M3 / M5 changes:

  M3a  ``clip_mean_class``      Ridge mean-class predictions bounded to [1, 2] exactly as the catalogue regressors
                                (``np.clip(raw, 1.0, 2.0)``; clipped count = count of raw != clipped)
  M3b  ``penalty_grid``         lambda = 0 (unregularised; low-dimensional models only), 1e-7 ... 1e2 (19 values, 0.5 dex);
                                the v1 grid (1e-4 ... 1e2) is a subset.  ``edge_info`` flags edge-of-grid selections.
  M3c  ``log_n_ellipse``        area control column; ``standardize_with_area`` appends it (optionally up-weighted so that
                                it is effectively unpenalised: ``logN_free``); ellipse-free brightness controls
  M5   ``group_bootstrap_counts`` cluster bootstrap (whole clusters are resampled) over ``shared_entity_component_id`` and the
                                tile / sky-block sensitivities; counts are used as weights by ``v2_metrics.weighted_metrics``
  specs ``Spec`` / ``enumerate_specs`` the configuration matrix (switchable by ``configs/rerun_config.json``)
"""
from __future__ import annotations

import itertools
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib_v1 as PL   # noqa: E402  (verbatim copy of the v1 library)
import v2_metrics as M      # noqa: E402  (hard-label metrics with the strict ``p > 0.5`` rule; see its docstring)

BANDS = PL.BANDS
TASKS = PL.TASKS
TASK_KIND = PL.TASK_KIND
TASK_MAIN_METRIC = PL.TASK_MAIN_METRIC
TASK_METRICS = PL.TASK_METRICS
sha256_file = PL.sha256_file

# --------------------------------------------------------------------------------------------------------------------
# M3a: Ridge clipping
# --------------------------------------------------------------------------------------------------------------------
MEAN_CLASS_RANGE = (1.0, 2.0)


def clip_mean_class(raw) -> np.ndarray:
    """Mean-class predictions bounded to [1, 2] (the catalogue regressors' convention: ``np.clip(raw, 1.0, 2.0)``)."""
    return np.clip(np.asarray(raw, dtype=np.float64), MEAN_CLASS_RANGE[0], MEAN_CLASS_RANGE[1])


def n_clipped(raw) -> int:
    raw = np.asarray(raw, dtype=np.float64)
    return int(np.count_nonzero(raw != clip_mean_class(raw)))


def finalize_prediction(task: str, raw, clipped: bool = True) -> np.ndarray:
    """The prediction that is scored: raw for classification; for mean_class clipped to [1, 2] unless ``clipped`` is False."""
    raw = np.asarray(raw, dtype=np.float64)
    if TASK_KIND[task] == "reg" and clipped:
        return clip_mean_class(raw)
    return raw


# --------------------------------------------------------------------------------------------------------------------
# M3b: penalty grid
# --------------------------------------------------------------------------------------------------------------------
GRID_EXT = np.logspace(-7, 2, 19)                      # 1e-7 ... 1e2, step 0.5 dex
UNREG = 0.0
LOW_DIM_MAX_FEATURES = 64


def is_low_dim(n_features: int) -> bool:
    return int(n_features) <= LOW_DIM_MAX_FEATURES


def penalty_grid(low_dim: bool) -> np.ndarray:
    """lambda values of the mean-loss form (see ``probe_lib_v1.sk_param``).  Low-dimensional models get lambda = 0 first
    (unregularised); every grid is ascending in strength, so a later index is a stronger penalty."""
    return np.concatenate([[UNREG], GRID_EXT]) if low_dim else GRID_EXT.copy()


def sk_param(kind: str, lam: float, n_train: int) -> Optional[float]:
    """scikit-learn parameter of lambda; None for the unregularised option (lambda = 0)."""
    if lam == UNREG:
        return None
    return PL.sk_param(kind, lam, n_train)


def edge_info(best: int, grid: np.ndarray) -> Dict[str, object]:
    """Edge flag of a selection: first index = weakest penalty end (``unregularised`` if the grid starts at 0), last = strongest."""
    n = len(grid)
    weak, strong = best == 0, best == n - 1
    return {"at_grid_edge": bool(weak or strong),
            "edge_side": "weak" if weak else ("strong" if strong else ""),
            "selected_unregularised": bool(grid[best] == UNREG),
            "selected_lambda": float(grid[best])}


def select_best(values: Sequence[float]) -> int:
    """Index of the smallest value; ties go to the later (stronger-penalty) index (the v1 rule).  NaN is never best."""
    v = np.asarray(values, dtype=np.float64)
    m = np.nanmin(v)
    return int(np.flatnonzero(v == m)[-1])


# --------------------------------------------------------------------------------------------------------------------
# M3c: area control and ellipse-free brightness
# --------------------------------------------------------------------------------------------------------------------
AREA_SCALE = {"none": None, "logN": 1.0, "logN_free": 100.0}   # logN_free: column x100 after standardisation (~unpenalised)


def log_n_ellipse(ellipse: np.ndarray) -> np.ndarray:
    """Natural log of the number of ellipse pixels (50 x 50 target mask) of each clump, float64."""
    n = np.asarray(ellipse).reshape(len(ellipse), -1).astype(bool).sum(axis=1)
    if (n <= 0).any():
        raise ValueError("a clump has an empty ellipse mask")
    return np.log(n.astype(np.float64))


def brightness_columns(kind: str) -> np.ndarray:
    """Column indices (of the 20 brightness features) of the control: ``ell`` = all 20 (ellipse + field totals and peaks),
    ``field`` = the 10 field-only columns (ellipse-free)."""
    names = PL.brightness_feature_names()
    if kind == "ell":
        return np.arange(len(names))
    if kind == "field":
        return np.array([i for i, n in enumerate(names) if "_field_" in n])
    raise ValueError(kind)


def standardize_with_area(Ftr: np.ndarray, Fva: np.ndarray, Ltr: Optional[np.ndarray], Lva: Optional[np.ndarray],
                          area: str) -> Tuple[np.ndarray, np.ndarray]:
    """Standardise the feature columns (and the log N column, if any) with TRAINING statistics; the log N column is
    appended last and multiplied by ``AREA_SCALE[area]`` (1 or 100)."""
    if area not in AREA_SCALE:
        raise ValueError(area)
    if AREA_SCALE[area] is None:
        if Ftr is None or Ftr.shape[1] == 0:
            raise ValueError("no feature column")
        return PL.standardize(Ftr, Fva)
    Ltr = np.asarray(Ltr, dtype=np.float64).reshape(-1, 1)
    Lva = np.asarray(Lva, dtype=np.float64).reshape(-1, 1)
    if Ftr is None or Ftr.shape[1] == 0:
        ztr, zva = PL.standardize(Ltr, Lva)
    else:
        ztr, zva = PL.standardize(np.concatenate([Ftr, Ltr], axis=1), np.concatenate([Fva, Lva], axis=1))
    s = AREA_SCALE[area]
    ztr, zva = ztr.copy(), zva.copy()
    ztr[:, -1] *= s
    zva[:, -1] *= s
    return ztr, zva


def standardization_params(Ftr: Optional[np.ndarray], Ltr: Optional[np.ndarray], area: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """The training statistics ``standardize_with_area`` uses: (mean, std with 0 -> 1, area scale) of the columns of
    ``[F, log N]`` (``log N`` last, if the area option has it).  Computed with the same calls on the same array, so they are
    bit-identical to the ones inside ``standardize_with_area``; saved with every head so that a saved model can be applied."""
    if area not in AREA_SCALE:
        raise ValueError(area)
    if AREA_SCALE[area] is None:
        if Ftr is None or Ftr.shape[1] == 0:
            raise ValueError("no feature column")
        M = Ftr
    else:
        L = np.asarray(Ltr, dtype=np.float64).reshape(-1, 1)
        M = L if Ftr is None or Ftr.shape[1] == 0 else np.concatenate([Ftr, L], axis=1)
    mu = M.mean(axis=0, dtype=np.float64)
    sd = M.std(axis=0, dtype=np.float64)
    return mu, np.where(sd > 0, sd, 1.0), float(AREA_SCALE[area] or 1.0)


def apply_standardization(F: Optional[np.ndarray], L: Optional[np.ndarray], mu: np.ndarray, sd: np.ndarray, area: str,
                          area_scale: float) -> np.ndarray:
    """Standardise rows with saved training statistics, exactly as ``standardize_with_area`` does for the validation rows."""
    if AREA_SCALE[area] is None:
        X = F
    else:
        L = np.asarray(L, dtype=np.float64).reshape(-1, 1)
        X = L if F is None or F.shape[1] == 0 else np.concatenate([F, L], axis=1)
    z = ((X.astype(np.float64) - mu) / sd).copy()
    if AREA_SCALE[area] is not None:
        z[:, -1] *= area_scale
    return z


# --------------------------------------------------------------------------------------------------------------------
# M5: bootstrap
# --------------------------------------------------------------------------------------------------------------------
SCHEMES = ("iid", "cluster", "tile", "block")


def group_bootstrap_counts(labels: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) draw counts of a GROUP bootstrap: the K distinct groups (clusters, tiles, sky blocks) are resampled with
    replacement (K draws, multinomial with equal probability) and every row gets the draw count of its group, so a group is
    always taken whole.  Rows of one group share one weight; a resample has a variable number of rows."""
    lab = np.asarray(labels)
    uniq, inv = np.unique(lab, return_inverse=True)
    K = len(uniq)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(K, np.full(K, 1.0 / K), size=n_boot)
    return counts[:, inv].astype(np.float64)


def bootstrap_weights(scheme: str, n: int, n_boot: int, seed: int, labels: Optional[np.ndarray] = None) -> np.ndarray:
    if scheme == "iid":
        return PL.bootstrap_counts(n, n_boot, seed)
    if labels is None:
        raise ValueError(f"scheme {scheme!r} needs group labels")
    if len(labels) != n:
        raise ValueError("labels do not match the rows")
    return group_bootstrap_counts(labels, n_boot, seed)


def weighted_metrics_safe(task: str, y: np.ndarray, pred: np.ndarray, W: np.ndarray) -> Dict[str, np.ndarray]:
    """``v2_metrics.weighted_metrics`` (``probe_lib_v1.weighted_metrics`` with the strict ``p > 0.5`` hard-label rule) with NaN
    (instead of inf / a misleading 0) for the metrics that need both classes in resamples that contain only one class (possible
    when few groups are resampled)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = M.weighted_metrics(task, y, pred, W)
    if TASK_KIND[task] == "clf":
        yb = np.asarray(y) > 0.5
        npos = W @ yb.astype(np.float64)
        nneg = W.sum(axis=1) - npos
        bad = (npos <= 0) | (nneg <= 0)
        for k in ("average_precision", "balanced_accuracy"):
            if k in out:
                out[k] = np.where(bad, np.nan, out[k])
    return out


def interval(v: np.ndarray, level: float = 0.95) -> Tuple[float, float]:
    """Percentile interval ignoring NaN resamples."""
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    lo, hi = np.quantile(v, [a, 1 - a])
    return float(lo), float(hi)


# --------------------------------------------------------------------------------------------------------------------
# configuration matrix
# --------------------------------------------------------------------------------------------------------------------
NETS = ("resnet18", "convnext_tiny")
FEATSETS = ("field", "field_target")
LN_MODES = ("none", "pooled", "map")
CONTROLS = ("bright_ell", "bright_field", "area_only")
AREAS = tuple(AREA_SCALE)
VARIANTS = ("v1", "allsub", "nosub")


@dataclass(frozen=True)
class Spec:
    sample: str
    buffer: int
    family: str          # "cnn" | "control"
    variant: str         # normalisation variant (cnn) / subtraction rule of the brightness features (control; "none" for area_only)
    rep: str             # representation plan (cnn); "" for controls
    net: str             # network (cnn) / control name (control)
    ln: str              # ConvNeXt LayerNorm mode (cnn); "none" otherwise
    featset: str         # field | field_target (cnn); "" for controls
    area: str            # none | logN | logN_free
    task: str

    def key(self) -> str:
        if self.family == "cnn":
            return f"{self.sample}__b{self.buffer}__{self.variant}__{self.rep}__{self.net}__{self.ln}__{self.featset}__{self.area}__{self.task}"
        return f"{self.sample}__b{self.buffer}__ctrl_{self.net}__{self.variant}__{self.area}__{self.task}"

    def config_key(self) -> str:
        """The key without the task."""
        return self.key().rsplit("__", 1)[0]

    def feature_file(self, part: str) -> str:
        """File name (relative to the features directory) of the field / target feature array of a cnn spec."""
        return f"b{self.buffer}/{self.sample}_{self.variant}_{self.rep}_{self.net}_{self.ln}_{part}.npy"

    def to_dict(self) -> dict:
        return asdict(self)


def enumerate_specs(cfg: dict, tiers: Optional[Sequence[str]] = None) -> List[Spec]:
    """All Specs of the chosen tiers (default: all) x tasks, controls included.  ``configs/rerun_config.json`` format."""
    tasks = cfg.get("tasks", list(TASKS))
    seen, out = set(), []
    for name, t in cfg["tiers"].items():
        if tiers is not None and name not in tiers:
            continue
        for S, b, task in itertools.product(t["samples"], t["buffers"], tasks):
            for v, rep, net, ln, fs, ar in itertools.product(t.get("variants", []), t.get("reps", []), t.get("nets", []),
                                                             t.get("ln", ["none"]), t.get("featsets", []), t.get("areas", ["none"])):
                if net != "convnext_tiny" and ln != "none":
                    continue
                s = Spec(S, int(b), "cnn", v, rep, net, ln, fs, ar, task)
                if s.key() not in seen:
                    seen.add(s.key())
                    out.append(s)
            for c, v, ar in itertools.product(t.get("controls", []), t.get("control_variants", []), t.get("control_areas", ["none"])):
                if c == "bright_ell" and ar != "none":
                    continue                      # the ellipse totals and peaks already encode the area
                if c == "area_only":
                    if ar == "none":
                        continue
                    s = Spec(S, int(b), "control", "none", "", c, "none", "", ar, task)
                else:
                    s = Spec(S, int(b), "control", v, "", c, "none", "", ar, task)
                if s.key() not in seen:
                    seen.add(s.key())
                    out.append(s)
    return out


def feature_files_needed(specs: Iterable[Spec]) -> List[str]:
    files = set()
    for s in specs:
        if s.family == "cnn":
            files.add(s.feature_file("field"))
            if s.featset == "field_target":
                files.add(s.feature_file("target"))
    return sorted(files)


def extraction_jobs(specs: Iterable[Spec]) -> List[dict]:
    """One job per (sample, buffer, variant, representation, network): the ConvNeXt LayerNorm modes needed (one forward pass
    gives all of them).  Sorted, so the order of a rerun is fixed."""
    jobs: Dict[tuple, set] = {}
    for s in specs:
        if s.family != "cnn":
            continue
        jobs.setdefault((s.sample, s.buffer, s.variant, s.rep, s.net), set()).add(s.ln)
    return [{"sample": k[0], "buffer": k[1], "variant": k[2], "rep": k[3], "net": k[4], "ln_modes": sorted(v)}
            for k, v in sorted(jobs.items())]


def load_config(path) -> dict:
    return json.loads(Path(path).read_text())
