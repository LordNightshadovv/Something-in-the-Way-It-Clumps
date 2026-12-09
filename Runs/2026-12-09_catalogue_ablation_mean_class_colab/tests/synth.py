"""Synthetic stand-in for the extracted input zip, so that every test except the one allowed real-data forest refit runs on invented rows.

The directory has the layout `P.load_inputs` expects (receipt.json, plan.json, data/, reference/, code/).  The plan is the real plan.json with the cohort
counts, the train mean and the gate references replaced by those of the synthetic data; the gate references are the RMSE / MAE of the full-set
seed-42 fits of this very code (stand-in LightGBM + real random forest), so a notebook run on the synthetic zip passes its gate by construction.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import abl_pipeline_mc as P
import abl_metrics_mc as R
from tfc_features import BASE_FEATURES

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
CODE = RUN / "code"
ZIP_DATE = (2026, 12, 9, 0, 0, 0)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()


def jbytes(o) -> bytes:
    return (json.dumps(o, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


def synthetic_frames(seed: int = 0, n_train: int = 300, n_val: int = 120) -> dict:
    """Invented train / validation rows with the columns of the real data tables (missing values where the real data have them)."""
    rng = np.random.default_rng(seed)
    frames = {}
    for part, n, lon_lo, lon_hi in (("train", n_train, 14.0, 17.0), ("validation", n_val, 10.0, 14.0)):
        mass = rng.lognormal(2.0, 1.0, n)
        temp = np.clip(rng.normal(20, 5, n), 6, None)
        l_bol = mass * rng.lognormal(0.5, 0.6, n)
        t_bol = temp * rng.lognormal(0.3, 0.2, n)
        lratio = rng.lognormal(0.0, 0.5, n)
        surf = rng.lognormal(-1, 0.8, n)
        f250 = rng.lognormal(1, 1, n)
        f350 = f250 * rng.lognormal(-0.3, 0.2, n)
        f500 = f350 * rng.lognormal(-0.3, 0.2, n)
        f160 = f250 * rng.lognormal(0.2, 0.3, n)
        f70 = f160 * rng.lognormal(0.3, 0.5, n)
        df = pd.DataFrame({"mass": mass, "temp": temp, "l_bol": l_bol, "t_bol": t_bol, "lratio": lratio, "surf_dens": surf, "l_bol_over_mass": l_bol / mass,
                           "f70_1kpc": f70, "f160_1kpc": f160, "f250_1kpc": f250, "f350_1kpc": f350, "f500_1kpc": f500,
                           "color_70_250": np.log10(f70 / f250), "color_250_350": np.log10(f250 / f350)})
        miss70 = rng.random(n) < 0.4
        df.loc[miss70, ["f70_1kpc", "color_70_250"]] = np.nan
        df.loc[rng.random(n) < 0.1, "f160_1kpc"] = np.nan
        df.loc[rng.random(n) < 0.1, "f500_1kpc"] = np.nan
        signal = 0.12 * np.tanh(np.log(surf) + 1) - 0.08 * (~miss70) + 0.05 * np.tanh((temp - 20) / 5)
        y = np.clip(1.45 + signal + rng.normal(0, 0.25, n), 1.0, 2.0)
        y[:3] = (1.0, 1.5, 2.0)
        comp = np.array([f"{part[0]}c{i // 2}" for i in range(n)])             # pairs of clumps share a component
        out = pd.DataFrame({"clump_id": [f"{part[0]}{i:04d}" for i in range(n)], "partition": part, "y": y, "component": comp})
        out = pd.concat([out, df[list(BASE_FEATURES)]], axis=1)
        out["pmw_glon_deg"] = rng.uniform(lon_lo, lon_hi, n)
        out["pmw_glat_deg"] = rng.uniform(-0.7, 0.8, n)
        frames[part] = out[list(P.DATA_COLUMNS)]
    return frames


def write_inputs_dir(root: Path, plan_template: dict, seed: int = 0, n_train: int = 300, n_val: int = 120, reference: dict = None,
                     ref_pred_cols: dict = None, plan_edits=None) -> Path:
    """Write the synthetic extracted-zip directory `root` (created) and return it.

    `reference` {model: {"rmse", "mae"}} overrides the plan's gate references (default: those of the real plan, i.e. NOT consistent with the synthetic data)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    (root / "reference").mkdir(exist_ok=True)
    (root / "code").mkdir(exist_ok=True)
    frames = synthetic_frames(seed, n_train, n_val)
    members = {}
    for part, df in frames.items():
        members[f"data/mean_class_{part}.csv"] = csv_bytes(df)
    back = {part: pd.read_csv(io.BytesIO(members[f"data/mean_class_{part}.csv"]), dtype={"clump_id": str, "component": str},
                              float_precision="round_trip") for part in frames}
    plan = copy.deepcopy(plan_template)
    plan["scope"]["cohort_rows"]["mean_class"] = {"train": n_train, "validation": n_val}
    plan["scope"]["cohort_checks"]["train_mean_y"] = float(back["train"]["y"].mean())
    if reference:
        for m, ref in reference.items():
            plan["reproduction_gate"]["reference"][m].update(ref)
    if plan_edits:
        plan_edits(plan)
    va = back["validation"]
    pred = pd.DataFrame({"clump_id": va["clump_id"], "y": va["y"]})
    rng = np.random.default_rng(seed + 1)
    for col in P.REF_PRED_COLUMNS.values():
        pred[col] = np.clip(1.45 + rng.normal(0, 0.1, len(va)), 1.0, 2.0)
    if ref_pred_cols:
        for col, v in ref_pred_cols.items():
            pred[col] = v
    members["reference/round2_full_validation_predictions.csv"] = csv_bytes(pred)
    members["reference/round2_reference.json"] = jbytes({"synthetic": True})
    members["plan.json"] = jbytes(plan)
    vendored = {}
    for p in sorted(CODE.glob("*.py")):
        members[f"code/{p.name}"] = p.read_bytes()
        vendored[f"code/{p.name}"] = {"upstream": "synthetic", "sha256": sha(p.read_bytes())}
    receipt = {"receipt_version": 1, "synthetic": True, "label_version": "synthetic", "sample": "B", "cell": "D", "buffer_arcmin": 0, "task": "mean_class",
               "partitions_present": ["train", "validation"], "plan_json_sha256": sha(members["plan.json"]), "plan_md_sha256": "0" * 64,
               "cohort": {f"mean_class/{part}": {"rows": len(df), "components": int(df["component"].nunique()), "positions_found": len(df)}
                          for part, df in frames.items()},
               "files": {n: {"sha256": sha(b), "bytes": len(b)} for n, b in sorted(members.items())}, "vendored_code": vendored, "upstream_sources": {}}
    members["receipt.json"] = jbytes(receipt)
    for n, b in members.items():
        (root / n).write_bytes(b)
    return root


def synthetic_inputs_dir(root: Path, plan_template: dict, seed: int = 0, n_train: int = 300, n_val: int = 120, consistent_reference: bool = True,
                         plan_edits=None) -> Path:
    """The synthetic directory with the gate references of this code's own full-set seed-42 fits (needs the stand-in `lightgbm` in sys.modules)."""
    write_inputs_dir(root, plan_template, seed, n_train, n_val, plan_edits=plan_edits)
    if not consistent_reference:
        return root
    inputs = P.load_inputs(root)
    va = inputs.frames["validation"]
    y = va["y"].to_numpy()
    ref = {}
    for model in ("lgbm_regressor", "rf_regressor"):
        p, _ = P.fit_predict(inputs, "full", model, 42, 2)
        ref[model] = {"rmse": R.rmse(y, p), "mae": R.mae(y, p)}
    write_inputs_dir(root, plan_template, seed, n_train, n_val, reference=ref, plan_edits=plan_edits)
    return root


def zip_dir(root: Path, out: Path) -> Path:
    """Zip the members of an inputs directory the way build_inputs does (sorted, fixed dates)."""
    names = sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file())
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            info = zipfile.ZipInfo(n, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (root / n).read_bytes())
    return out
