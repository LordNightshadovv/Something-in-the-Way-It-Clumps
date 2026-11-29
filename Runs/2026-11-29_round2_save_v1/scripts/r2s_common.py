#!/usr/bin/env python3
"""Shared helpers of the round-2 save-run (Runs/2026-11-29_round2_save_v1).

Authorship: Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; reasoning effort requested xhigh by the
supervisor, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session
0e292da3-fc25-47b4-8541-9c6bec4d61b9, 2026-11-29.

What this run is: it refits EXACTLY the models of round 2 (labels v3.1, frozen settings, seed 42) and SAVES them.  It changes no
setting and tunes nothing.  Train and validation partitions only: no test file is named, opened or copied by any script here
(``read_input_csv`` refuses a path with a ``test`` token; the partition names come from ``cr_common.PARTITIONS``).

This module imports the original round-2 helpers instead of copying them.  The originals are hash-recorded, so they are located
by path and their SHA-256 is checked against the pinned values below before they are executed.  Importable on the Mac and on pt10
(numpy and pandas only; pandas is imported lazily).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
# Repository root when this file lives in Runs/<run>/scripts/; on pt10 (a flat work directory) this is only a Path.
ROOT = Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else HERE

IN_REPO = (ROOT / "Runs").is_dir() and (ROOT / "Models").is_dir()      # False on pt10 (flat work directory): --out must then be explicit

RUN_NAME = "2026-11-29_round2_save_v1"
ROUND2_MODELS_REL = "Models/round2_shared_clumps_2026-11-27"
CATALOGUE_REL = ROUND2_MODELS_REL + "/catalogue"
PROBE_REL = ROUND2_MODELS_REL + "/image_probe_v1"
DEFAULT_CATALOGUE_DIR = ROOT / CATALOGUE_REL
DEFAULT_PROBE_DIR = ROOT / PROBE_REL

# ----------------------------------------------------------------------------------------------------------------------------
# Pinned SHA-256 of the originals this run imports or mirrors (recorded in the round-2 provenance.json files)
# ----------------------------------------------------------------------------------------------------------------------------
PINNED_CODE = {
    "frozen_model.py": "0ecb592471936ffcaa816d88e7520089f054cedff1fa44489ab679d07a3cfb4f",
    "cr_common.py": "a40f6516a61ec577451845c9dbf52707073f669e2354f908242c59e3e35480f9",
    "probe_lib.py": "f3934cb8657e545ab435d6d9858fa3ba77530044ced44d0c57b2c4986e8be360",
    "02_catalogue_fit.py": "0e5e8398288f3e4d491196b04b2a407f0588786d7436d5c3d859151e691152d6",
    "03_probe_refit.py": "e06eefdd171487cbf5613babe203e18215a77630653bd61f71d0aafe36f6b5a7",
    "fit_probe.py": "26725c3a4a6ccc119f956c99b91a16226fbe1a6d9033e6cf7018d0ce767d1433",
}
# inputs of the catalogue fits (Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/pt10_inputs/, as recorded in its provenance.json)
PINNED_CATALOGUE_INPUTS = {
    "catalogue_binary_class_train.csv": "7887973180cabe2e27a8e52711fdd09220405d841cff9888f4d63f2394d55d46",
    "catalogue_binary_class_validation.csv": "5cd66a62d3d9a3cf437bedb3e995489834586cf3746e01f2e4b023bd797b1669",
    "catalogue_mean_class_train.csv": "6751bab49a88faeb3ded9ecf3d14976957178873c2619efb2814b4ec26a09a15",
    "catalogue_mean_class_validation.csv": "0129911ebd7b64fb9fe361831bcc8dfb0654471c2a7c4c2c174316e81a9aca3d",
    "catalogue_presence_train.csv": "4dfaa92780b1ccdedbc99484b48ae332a512dd562b1213a2e4d576b30851e665",
    "catalogue_presence_validation.csv": "ac41566b7cf6d8ba124f11fde7eaeff2de1126794711a9050940742b45e2f201",
    "frozen_configs.json": "2277ca7e7aab3fa0f6e518170fcc7a56f170e73e5c31f942a7da878ef4900ec6",
    "membership.csv": "d265a7c4c769051d801ac28e38deb3fe7ec419ae7c4d69f5d5cbb2237759624b",
}
# the probe's Mac export files that live outside git (equal to export_sha256_mac.txt of Runs/2026-11-27_image_probe_v1)
PINNED_PROBE_EXPORT = {
    "A_brightness.npy": "6173f4618ac9ee92e639e345656d18ada527aeea0c0c7e78df0150bcac6113a4",
    "A_brightness_allsub.npy": "8699e4b8a969fb816d53cfcef4185cdb984dd3f4ee98ce42d67e594c27e8c185",
    "B_brightness.npy": "b03ee88accb84b31a645a971dfb0171686e78cc71fe1836b8b470e3c462ff4df",
    "B_brightness_allsub.npy": "60cfa580a51fe2a313c0080830a2e6d9fefeeb02f1b39f076d66d98308cfee6b",
    "B_validity.npy": "46567dd6af1cd9dd77aa6bb0905621eddf9cc72ffb4be3a6602466b0fae2466d",
    "A_index.csv": "5d41a2b639d4b434dafd3538014e3119a822d4d0b83aa28407ebb30369320b19",
    "A_labels.csv": "674e2da8d9c6804b788431db39e065ec2e6f7b31b04253e2e41c25f8f7c8a388",
    "B_index.csv": "44a29ab9248c5a63a33cc98f0e98413aadde730cad238f172db33e692ef21f53",
    "B_labels.csv": "700a933cece95ebee46f1ae9477823baf352518fb9a7116acadaba3bea220120",
}

# CNN feature files of image probe v1 (Runs/2026-11-27_image_probe_v1/outputs/provenance.json, "features"); not in git (1.3 GB)
PINNED_FEATURES = {
    "A_convnext_tiny_field.npy": "0f98ed4967cf6f99b977c5f594dfe87b3e5dd0a97a8b1e919e539d1a4eb1fa83",
    "A_convnext_tiny_target.npy": "d81930412ef48b089992ef3f91f7ce47a3c5af4386fd8e8987736beb36bd9697",
    "A_resnet18_field.npy": "195cbe247bcef409d1f833f30603349fba0bf9aa668606899b45c1cc75f6c67d",
    "A_resnet18_target.npy": "ec4eba0dfe33a08aa3fe75493379a39bcf853d940940574744afd7df3af31d30",
    "B_convnext_tiny_field.npy": "3eb4aa015dee9bd535650e6bfb1c79275a03bef2488eede45aef835c5fd6e612",
    "B_convnext_tiny_target.npy": "3d5223e9cbb3b6a50710ecd1c636e443f532318919576f5fa340209925f5eac4",
    "B_resnet18_field.npy": "d459fa0ff15c0bad0bc68ee596f1ff863308091f7a3954c0e964741e63d78ee3",
    "B_resnet18_target.npy": "03e61d8ff720c166b4a30d05d13b4f2dbab78bbf9ffe6d8f8367890f9897e9ce",
}

# where an original file may be found: the repository layout (Mac) or a flat directory next to the scripts (pt10, ``orig/``)
ORIGINAL_LOCATIONS = {
    "frozen_model.py": ["Runs/2026-11-21_week9_maruccia/scripts/model.py"],
    "cr_common.py": ["Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/cr_common.py"],
    "probe_lib.py": ["Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py"],
    "02_catalogue_fit.py": ["Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02_catalogue_fit.py"],
    "03_probe_refit.py": ["Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/03_probe_refit.py"],
    "fit_probe.py": ["Runs/2026-11-27_image_probe_v1/scripts/fit_probe.py"],
}

# tolerances of the comparison with the saved round-2 predictions (max absolute difference of the probability or prediction)
TOL_EXACT = 1e-9          # random forests and the linear probes: expected bit-identical
TOL_NEAR = 1e-6           # class-task LightGBM on the CUDA build: ~1e-8 run to run (cat_determinism.json), 100x headroom
# presence LightGBM on CUDA: identical runs differed by up to 0.12 in round 2 (cat_determinism.json) -> reported, never a failure

EXPECTED_STATUS = ("exact", "near", "reported")


# ----------------------------------------------------------------------------------------------------------------------------
# hashing, json
# ----------------------------------------------------------------------------------------------------------------------------
def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text_list(items: Iterable[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update(str(s).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path, obj) -> None:
    """Atomic json write (allow_nan False: a NaN in a record is a bug, not data)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False, default=_json_default) + "\n")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------------------------
# originals (hash-checked import by path)
# ----------------------------------------------------------------------------------------------------------------------------
def find_original(name: str, extra_dirs: Sequence[Path] = ()) -> Path:
    """Locate an original file; the first candidate whose SHA-256 equals the pinned value wins, anything else is an error."""
    cands: List[Path] = [Path(d) / Path(ORIGINAL_LOCATIONS[name][0]).name for d in extra_dirs]
    cands += [ROOT / rel for rel in ORIGINAL_LOCATIONS[name]]
    cands += [HERE / "orig" / Path(ORIGINAL_LOCATIONS[name][0]).name, HERE.parent / "orig" / Path(ORIGINAL_LOCATIONS[name][0]).name]
    seen = []
    for c in cands:
        if c.is_file():
            if sha256_file(c) == PINNED_CODE[name]:
                return c
            seen.append(f"{c} (hash {sha256_file(c)[:12]} != pinned {PINNED_CODE[name][:12]})")
    raise FileNotFoundError(f"original {name} not found with the pinned SHA-256 {PINNED_CODE[name][:12]}...; searched "
                            f"{[str(c) for c in cands]}; mismatching: {seen}")


def import_original(name: str, modname: str, extra_dirs: Sequence[Path] = ()):
    """Import a hash-checked original file as module ``modname`` (not added to sys.path, no bytecode)."""
    path = find_original(name, extra_dirs)
    spec = importlib.util.spec_from_file_location(modname, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    mod.__r2s_source__ = str(path)
    return mod


def cr_common(extra_dirs: Sequence[Path] = ()):
    return import_original("cr_common.py", "cr_common_original", extra_dirs)


def probe_lib(extra_dirs: Sequence[Path] = ()):
    return import_original("probe_lib.py", "probe_lib_original", extra_dirs)


def frozen_model(extra_dirs: Sequence[Path] = ()):
    """The frozen week-9 model.py (``fit_model``), unchanged; its SHA-256 is pinned."""
    return import_original("frozen_model.py", "model", extra_dirs)      # module name "model" so that pickles refer to ``model.FittedMaruccia``


# ----------------------------------------------------------------------------------------------------------------------------
# test-partition guards (round 2 is train / validation only)
# ----------------------------------------------------------------------------------------------------------------------------
_TEST_TOKEN = re.compile(r"(^|[^A-Za-z0-9])test([^A-Za-z0-9]|$)", re.IGNORECASE)


def partitions(extra_dirs: Sequence[Path] = ()) -> tuple:
    return tuple(cr_common(extra_dirs).PARTITIONS)


def assert_partition(name: str, allowed: Sequence[str] = ("train", "validation")) -> str:
    if name not in tuple(allowed):
        raise ValueError(f"partition {name!r} is not allowed here (only {tuple(allowed)}; the test partition is never opened)")
    return name


def refuse_test_path(path) -> Path:
    p = Path(path)
    if _TEST_TOKEN.search(p.name):
        raise ValueError(f"refusing to open {p}: its file name contains a 'test' token (round 2 is train / validation only)")
    return p


def read_input_csv(path, **kw):
    """pandas.read_csv with the test-name guard (every input of the save-run goes through this function)."""
    import pandas as pd
    return pd.read_csv(refuse_test_path(path), **kw)


def check_membership_partitions(members) -> None:
    got = set(members["partition"].unique())
    if not got <= {"train", "validation"}:
        raise ValueError(f"membership.csv holds partitions {sorted(got)}; only train and validation are allowed")


def verify_pinned(directory: Path, pins: Dict[str, str], *, required: Iterable[str]) -> Dict[str, str]:
    """SHA-256 of every ``required`` file under ``directory`` must equal its pin."""
    out = {}
    for name in required:
        p = Path(directory) / name
        if not p.is_file():
            raise FileNotFoundError(p)
        h = sha256_file(p)
        if h != pins[name]:
            raise ValueError(f"{p}: SHA-256 {h[:16]}... differs from the pinned {pins[name][:16]}...")
        out[name] = h
    return out


# ----------------------------------------------------------------------------------------------------------------------------
# npz without pickles
# ----------------------------------------------------------------------------------------------------------------------------
def save_npz_nopickle(path, **arrays) -> None:
    """np.savez of numeric arrays only (object / string arrays are refused so that ``np.load(allow_pickle=False)`` always works)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype.kind not in "biuf":
            raise TypeError(f"npz key {k!r} has dtype {a.dtype}: only numeric arrays are stored (strings go to the json sidecar)")
        clean[k] = a
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **clean)
    os.replace(tmp, path)


def load_npz_nopickle(path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def refuse_overwrite(paths: Iterable[Path], overwrite: bool) -> None:
    existing = [str(p) for p in paths if Path(p).exists()]
    if existing and not overwrite:
        raise FileExistsError("refusing to overwrite saved models (use --overwrite only for a deliberate redo): "
                              + ", ".join(existing[:5]) + (" ..." if len(existing) > 5 else ""))


# ----------------------------------------------------------------------------------------------------------------------------
# comparison with the saved round-2 predictions
# ----------------------------------------------------------------------------------------------------------------------------
def comparison_policy(family: str, task: str, device: str) -> str:
    """'exact' (<= TOL_EXACT), 'near' (<= TOL_NEAR) or 'reported' (no pass / fail)."""
    if family == "random_forest" or family.endswith("_probe") or family == "probe":
        return "exact"
    if family == "lightgbm":
        if device != "cuda":
            return "exact"                      # a CPU build (deterministic=True) is expected to match closely; not used in round 2
        return "reported" if task == "presence" else "near"
    raise ValueError(family)


def compare_arrays(new: np.ndarray, old: np.ndarray, policy: str) -> dict:
    new, old = np.asarray(new, dtype=np.float64), np.asarray(old, dtype=np.float64)
    if new.shape != old.shape:
        return {"status": "MISMATCH", "reason": f"shape {new.shape} vs {old.shape}", "policy": policy}
    d = np.abs(new - old)
    mx = float(d.max()) if d.size else 0.0
    out = {"policy": policy, "n": int(d.size), "max_abs_diff": mx, "mean_abs_diff": float(d.mean()) if d.size else 0.0,
           "bit_identical": bool(np.array_equal(new, old))}
    if policy == "exact":
        out["status"] = "ok" if mx <= TOL_EXACT else "MISMATCH"
        out["tolerance"] = TOL_EXACT
    elif policy == "near":
        out["status"] = "ok" if mx <= TOL_NEAR else "MISMATCH"
        out["tolerance"] = TOL_NEAR
    elif policy == "reported":
        out["status"] = "reported"
    else:
        raise ValueError(policy)
    return out


def log_loss(y, p, eps: float = 1e-15) -> float:
    """The probe's definition (probabilities clipped at 1e-15)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


# ----------------------------------------------------------------------------------------------------------------------------
# environment capture (versions only; never executes anything from a model file)
# ----------------------------------------------------------------------------------------------------------------------------
def capture_env() -> dict:
    import platform
    import subprocess
    import time
    from importlib.metadata import PackageNotFoundError, version

    def v(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    env = {"captured": time.strftime("%Y-%m-%d %H:%M:%S %z"), "python": sys.version, "executable": sys.executable,
           "platform": platform.platform(),
           **{k: v(k) for k in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib")},
           "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}
    try:
        import lightgbm
        so = Path(lightgbm.__file__).parent / "lib" / "lib_lightgbm.so"
        if so.is_file():
            env["lib_lightgbm_so_sha256"] = sha256_file(so)
    except Exception:       # pragma: no cover - lightgbm is optional on the Mac
        pass
    try:
        env["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=20).stdout.strip() or None
    except Exception:
        env["nvidia_smi"] = None
    return env
