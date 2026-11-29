#!/usr/bin/env python3
"""Saving (and reloading) the fitted probe heads of image probe v2, round 3.  numpy only (runs on pt10 next to ``fit_probe_v2.py``).

What a "model" is here.  The frozen CNN backbone (ResNet-18 / ConvNeXt-Tiny ImageNet weights) is external and hash-pinned: it is NOT
saved.  What is fitted, and saved, is the linear head on top of its frozen features: standardise the features (training mean / std),
then logistic regression (presence, binary class) or ridge / least squares (mean class) with penalty lambda.  Per configuration
(``Spec.key()``) one ``<key>.npz`` (no pickle: ``np.load(path, allow_pickle=False)``) and one ``<key>.json`` sidecar are written:

  npz   coef (k, p) float64, intercept (k,), lam (k,), sk_param (k,; NaN = unregularised), grid_index (k,), feature_mean (p,),
        feature_scale (p,), area, area_scale, has_area, classes, kind, task, penalty, feature_names (controls; empty for CNN features)
  json  spec, key, label_version and its receipt, primary_variant / is_primary_variant (2026-11-29; recorded only), n_train / n_val, n_features, the feature layout, which grid indices are saved and
        why (``roles``), the saving mode, solver settings, and SHA-256 of the inputs (features / brightness arrays, the export's labels
        and index files) and of the npz; ``seed``: none (lbfgs / least squares are deterministic)

Saving modes (``fit_probe_v2.py --save-heads``; default from ``configs/rerun_config.json``, ``model_saving.mode``):
  all       every penalty of the grid (19, or 20 with the unregularised option for the low-dimensional controls)
  selected  only the penalties the aggregation can select: the validation minimiser of the main metric over the full grid and over
            v1's 13-value sub-grid, for the clipped and (mean class) the unclipped scoring; the grid scores of every penalty are always
            in ``fits/<key>.json|npz`` (the raw validation prediction of every penalty), whatever the mode
  auto      ``all`` if the estimated total is at most ``all_heads_max_gb`` (2 GB), else ``selected``
  none      smoke runs only
``manifest.csv`` lists every file with its SHA-256.  A smoke run refuses any directory named ``Models``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import repr_plans as RP   # noqa: E402
import v2_lib as V        # noqa: E402

MODELS_REL = Path("Models") / "round3_post_antigravity" / "image_probe_v2"
DIM = {"resnet18": 512, "convnext_tiny": 768}          # feature width of the frozen backbones (run_all.py uses the same)
MODES = ("auto", "all", "selected", "none")
SCHEMA = 1


class ModelDirError(RuntimeError):
    pass


# ---- where -------------------------------------------------------------------------------------------------------------------
def is_models_path(path) -> bool:
    return any(part.lower() == "models" for part in Path(path).resolve().parts)


def default_run_id(label_version: str) -> str:
    return f"{HERE.parent.name}__label_{str(label_version).replace('.', '_')}"


def resolve_models_dir(explicit, *, smoke: bool, work: Path, run_id: str) -> Path:
    """Real run: ``<work>/Models/round3_post_antigravity/image_probe_v2/<run-id>`` (the same relative path as in the repository, so
    that it can be rsync'ed into ``Models/``); smoke run: ``<work>/saved_heads/<run-id>``, never below a ``Models`` directory."""
    d = Path(explicit) if explicit is not None else (Path(work) / "saved_heads" / run_id if smoke else Path(work) / MODELS_REL / run_id)
    if smoke and is_models_path(d):
        raise ModelDirError(f"a smoke run must not write below a 'Models' directory: {d}")
    return d


# ---- size estimate and mode -----------------------------------------------------------------------------------------------------
def n_features(spec: V.Spec) -> int:
    """Number of columns the head of a configuration is fitted on (features + the optional log N column)."""
    if spec.family == "control":
        base = {"bright_ell": 20, "bright_field": 10, "area_only": 0}[spec.net]
    else:
        base = RP.n_images(spec.rep) * DIM[spec.net] * (2 if spec.featset == "field_target" else 1)
    return base + (0 if spec.area == "none" else 1)


def heads_per_spec(spec: V.Spec, mode: str) -> int:
    p = n_features(spec)
    if mode == "all":
        return len(V.penalty_grid(V.is_low_dim(p)))
    if mode == "selected":
        return 2 if V.TASK_KIND[spec.task] == "clf" else 4          # full-grid and v1-sub-grid minimisers (x clipped / unclipped for the mean class)
    return 0


def estimate_bytes(specs: Iterable[V.Spec], mode: str) -> int:
    """Bytes of the npz files (float64 coefficients, intercepts, penalties and the standardisation of every configuration)."""
    tot = 0
    for s in specs:
        p, k = n_features(s), heads_per_spec(s, mode)
        tot += k * (p * 8 + 8 + 8 + 8 + 8) + 2 * p * 8 + 4096              # + sidecar and npz overhead (rounded)
    return int(tot)


def choose_mode(requested: str, specs: Sequence[V.Spec], max_all_gb: float = 2.0) -> dict:
    """Resolve ``auto``: ``all`` unless the estimated total of all heads exceeds ``max_all_gb`` GB.  Returns the decision and the numbers."""
    if requested not in MODES:
        raise ValueError(f"save-heads mode must be one of {MODES}")
    est = {m: estimate_bytes(specs, m) for m in ("all", "selected")}
    mode = requested
    if requested == "auto":
        mode = "all" if est["all"] <= max_all_gb * 1e9 else "selected"
    return {"requested": requested, "mode": mode, "all_heads_max_gb": max_all_gb, "n_configurations": len(list(specs)),
            "estimated_bytes_all": est["all"], "estimated_bytes_selected": est["selected"],
            "estimated_gb_all": round(est["all"] / 1e9, 4), "estimated_gb_selected": round(est["selected"] / 1e9, 4)}


def selected_indices(lam: np.ndarray, vals: np.ndarray, vals_unclipped: Optional[np.ndarray] = None) -> Dict[str, int]:
    """Grid indices the aggregation can select (``aggregate_v2``: smallest main metric, ties to the stronger penalty), as role -> index:
    the full-grid minimiser ('full_grid'), the minimiser over v1's 13-value sub-grid ('v1_subgrid'), and for the mean class the same on
    the unclipped scoring ('full_grid_unclipped', 'v1_subgrid_unclipped')."""
    lam = np.asarray(lam, dtype=np.float64)
    keep = np.flatnonzero((lam >= 1e-4 * (1 - 1e-9)) & (lam > 0))
    out = {"full_grid": V.select_best(vals), "v1_subgrid": int(keep[V.select_best(np.asarray(vals)[keep])])}
    if vals_unclipped is not None:
        out["full_grid_unclipped"] = V.select_best(vals_unclipped)
        out["v1_subgrid_unclipped"] = int(keep[V.select_best(np.asarray(vals_unclipped)[keep])])
    return out


# ---- hashing -----------------------------------------------------------------------------------------------------------------------
def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class HeadSaver:
    """Writes the heads of the configurations of one invocation; ``finish`` writes ``manifest.csv`` and ``saving.json``."""

    def __init__(self, dest, decision: dict, *, label_version: str, label_receipt: dict, run_id: str, smoke: bool, overwrite: bool = False,
                 primary_variant: Optional[str] = None):
        self.dest, self.decision, self.mode = Path(dest), decision, decision["mode"]
        self.label_version, self.label_receipt, self.run_id, self.smoke, self.overwrite = label_version, label_receipt, run_id, bool(smoke), overwrite
        self.primary_variant = primary_variant            # the config's primary background variant (recorded; it changes no head)
        self.n_saved = 0
        self._hash_cache: Dict[str, str] = {}
        if self.mode not in ("all", "selected"):
            raise ValueError("a HeadSaver needs mode 'all' or 'selected'")
        if smoke and is_models_path(self.dest):
            raise ModelDirError(f"a smoke run must not write below a 'Models' directory: {self.dest}")
        self.dest.mkdir(parents=True, exist_ok=True)

    def has(self, spec: V.Spec) -> bool:
        return (self.dest / f"{spec.key()}.npz").exists() and (self.dest / f"{spec.key()}.json").exists()

    def _hash(self, path: Path) -> str:
        k = str(path)
        if k not in self._hash_cache:
            self._hash_cache[k] = sha256_file(path)
        return self._hash_cache[k]

    def save(self, spec: V.Spec, *, coef: np.ndarray, intercept: np.ndarray, lam: np.ndarray, sk_param: Sequence[Optional[float]],
             std_mu: np.ndarray, std_sd: np.ndarray, area_scale: float, selected: Dict[str, int], n_train: int, n_val: int,
             max_iter: int, tol: float, input_files: Dict[str, Path], feature_names: Optional[Sequence[str]] = None) -> dict:
        """``coef`` (n_grid, p) and ``intercept`` (n_grid,) of ALL grid penalties; the mode decides which rows are written."""
        n_grid = len(lam)
        idx = list(range(n_grid)) if self.mode == "all" else sorted(set(selected.values()))
        kind = V.TASK_KIND[spec.task]
        arrays = {
            "coef": np.asarray(coef, dtype=np.float64)[idx], "intercept": np.asarray(intercept, dtype=np.float64)[idx],
            "lam": np.asarray(lam, dtype=np.float64)[idx], "grid_index": np.asarray(idx, dtype=np.int64),
            "sk_param": np.asarray([np.nan if sk_param[i] is None else sk_param[i] for i in idx], dtype=np.float64),
            "feature_mean": np.asarray(std_mu, dtype=np.float64), "feature_scale": np.asarray(std_sd, dtype=np.float64),
            "area": np.asarray(spec.area), "area_scale": np.asarray(float(area_scale)), "has_area": np.asarray(spec.area != "none"),
            "classes": np.asarray([0, 1], dtype=np.int64) if kind == "clf" else np.zeros(0, dtype=np.int64),
            "kind": np.asarray(kind), "task": np.asarray(spec.task), "penalty": np.asarray("l2"),
            "feature_names": np.asarray(list(feature_names) if feature_names else [], dtype="U48"),
        }
        npz, side = self.dest / f"{spec.key()}.npz", self.dest / f"{spec.key()}.json"
        for p in (npz, side):
            if p.exists() and not self.overwrite:
                raise FileExistsError(f"Refusing to overwrite {p}")
        tmp = npz.with_name(npz.name + ".part")
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        tmp.replace(npz)
        p = int(np.asarray(std_mu).shape[0])
        body = {"schema": SCHEMA, "run_id": self.run_id, "key": spec.key(), "config_key": spec.config_key(), "spec": spec.to_dict(),
                "smoke": self.smoke, "label_version": self.label_version, "label_receipt": self.label_receipt,
                "primary_variant": self.primary_variant,
                "is_primary_variant": (spec.variant == self.primary_variant) if self.primary_variant else None, "seed": None,
                "seed_note": "lbfgs logistic regression / least squares: deterministic, no random seed", "task": spec.task, "kind": kind,
                "n_train": int(n_train), "n_val": int(n_val), "n_features": p, "saving_mode": self.mode,
                "saved_grid_indices": idx, "saved_penalties": [float(lam[i]) for i in idx], "roles": {k: int(v) for k, v in selected.items()},
                "grid_penalties": [float(x) for x in lam], "solver": {"max_iter": max_iter, "tol": tol,
                                                                       "mapping": "primary (C = 1/(n lambda) for logistic, alpha = n lambda for ridge)"},
                "feature_layout": feature_layout(spec), "backbone": "frozen ImageNet weights, external, hash-pinned, NOT saved here"
                if spec.family == "cnn" else "none (brightness / area control)",
                "inputs_sha256": {name: self._hash(Path(path)) for name, path in input_files.items()},
                "npz_sha256": sha256_file(npz), "npz_bytes": npz.stat().st_size}
        side.write_text(json.dumps(body, indent=1) + "\n")
        self.n_saved += 1
        return body

    def finish(self) -> Path:
        """Write ``saving.json`` (the decision and the totals) and ``manifest.csv`` (SHA-256 of every file below the directory)."""
        total = sum(p.stat().st_size for p in self.dest.rglob("*") if p.is_file() and p.name not in ("manifest.csv", "saving.json"))
        (self.dest / "saving.json").write_text(json.dumps({**self.decision, "label_version": self.label_version, "primary_variant": self.primary_variant,
                                                           "run_id": self.run_id,
                                                           "smoke": self.smoke, "n_configurations_saved_this_invocation": self.n_saved,
                                                           "bytes_on_disk": int(total)}, indent=1) + "\n")
        return write_manifest(self.dest)


def feature_layout(spec: V.Spec) -> List[dict]:
    """How the columns of a head are laid out (the features are 5 / 2 images of ``dim`` values per clump, flattened in C order)."""
    if spec.family == "control":
        cols = {"bright_ell": "20 brightness features (ellipse + field totals and peaks), probe_lib_v1.brightness_feature_names()",
                "bright_field": "the 10 field-only brightness features", "area_only": "no feature column"}[spec.net]
        parts = [{"part": "brightness", "description": cols}]
    else:
        ni, d = RP.n_images(spec.rep), DIM[spec.net]
        parts = [{"part": "field", "n_images": ni, "dim": d, "order": "C: (image, dim)"}]
        if spec.featset == "field_target":
            parts.append({"part": "target", "n_images": ni, "dim": d, "order": "C: (image, dim)"})
    if spec.area != "none":
        parts.append({"part": "log_n_ellipse", "scale_after_standardisation": V.AREA_SCALE[spec.area]})
    return parts


def write_manifest(dest, name: str = "manifest.csv") -> Path:
    dest = Path(dest)
    rows = []
    for p in sorted(dest.rglob("*")):
        if not p.is_file() or p.name == name or p.name.endswith(".part") or p.name == ".DS_Store":
            continue
        rel = p.relative_to(dest).as_posix()
        kind = {".npz": "npz_arrays", ".json": "sidecar_json"}.get(p.suffix, "other")
        rows.append({"path": rel, "sha256": sha256_file(p), "bytes": p.stat().st_size, "kind": kind, "key": p.stem})
    out, tmp = dest / name, dest / (name + ".part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "sha256", "bytes", "kind", "key"])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    return out


# ---- reading ---------------------------------------------------------------------------------------------------------------------
class SavedHead:
    """A saved head.  ``predict_raw`` reproduces the raw validation prediction of the fit (probability for the classifiers, the unclipped
    value for the mean class), with the same numpy expressions scikit-learn uses (``X @ coef.T + intercept``)."""

    def __init__(self, npz_path, expected_sha256: Optional[str] = None):
        path = Path(npz_path)
        if expected_sha256 is not None and sha256_file(path) != expected_sha256:
            raise ModelDirError(f"{path}: sha256 differs from the recorded {expected_sha256}")
        with np.load(str(path), allow_pickle=False) as z:
            self.a = {k: z[k] for k in z.files}
        a = self.a
        self.kind, self.task, self.has_area = str(a["kind"]), str(a["task"]), bool(a["has_area"])
        self.coef, self.intercept, self.lam, self.grid_index = a["coef"], a["intercept"], a["lam"], a["grid_index"]

    def row_of_grid_index(self, grid_index: int) -> int:
        hit = np.flatnonzero(self.grid_index == grid_index)
        if len(hit) != 1:
            raise KeyError(f"grid index {grid_index} was not saved (saved: {self.grid_index.tolist()})")
        return int(hit[0])

    def standardize(self, F: Optional[np.ndarray], logn: Optional[np.ndarray]) -> np.ndarray:
        return V.apply_standardization(F, logn, self.a["feature_mean"], self.a["feature_scale"], str(self.a["area"]), float(self.a["area_scale"]))

    def predict_raw(self, F: Optional[np.ndarray], logn: Optional[np.ndarray], row: int) -> np.ndarray:
        z = self.standardize(F, logn)
        if self.kind == "clf":
            from scipy.special import expit
            return expit((z @ self.coef[row].reshape(1, -1).T + self.intercept[row]).ravel())
        return z @ self.coef[row] + self.intercept[row]


def check_sidecars(dest, label_version: Optional[str] = None) -> List[str]:
    """Problems of a saved-heads directory: a sidecar of another label version, a missing npz, an npz whose SHA-256 differs."""
    problems = []
    dest = Path(dest)
    for jp in sorted(dest.glob("*.json")):
        if jp.name == "saving.json":
            continue
        meta = json.loads(jp.read_text())
        if label_version is not None and meta.get("label_version") != label_version:
            problems.append(f"{jp.name}: label_version {meta.get('label_version')!r}, expected {label_version!r}")
        npz = dest / f"{jp.stem}.npz"
        if not npz.exists():
            problems.append(f"{jp.name}: {npz.name} is missing")
        elif sha256_file(npz) != meta.get("npz_sha256"):
            problems.append(f"{jp.name}: {npz.name} has a different SHA-256 than recorded")
    return problems


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Rewrite manifest.csv (SHA-256 of every file) of a saved-heads directory and check its sidecars.")
    ap.add_argument("--manifest", type=Path, required=True, metavar="DIR")
    ap.add_argument("--label-version", default=None)
    a = ap.parse_args()
    problems = check_sidecars(a.manifest, a.label_version)
    path = write_manifest(a.manifest)
    print(f"wrote {path}: {sum(1 for _ in csv.DictReader(open(path)))} files; problems: {problems or 'none'}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
