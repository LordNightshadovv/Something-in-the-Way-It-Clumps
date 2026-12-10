#!/usr/bin/env python3
"""Build the embedded catalogue/reference bundle of the class-task fusion notebook (binary class and mean class).

Authoring: Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), 2026-12-10; see README.md.

Mirrors `Runs/2026-12-06_fusion_colab/scripts/build_inputs.py` (presence).  Reads only train and validation files.  Writes
`week11_fusion_class_inputs.zip` (deterministic bytes: fixed member order and timestamps) and `provenance.json` into the run folder:

  class_rows.csv    one row per clump of the shared class cohort (sample B): clump_id, partition, component, y_binary_class, y_mean_class,
                    the 14 catalogue inputs, and per-row reference predictions (validation rows only; empty for train rows):
                    image_reference_{task}      saved frozen image-head prediction (probability / raw mean class)
                    catalogue_reference_{task}  existing catalogue LightGBM prediction (round-3 binary, round-2 mean class)
  head_binary_class.npz, head_mean_class.npz
                    the selected frozen image head per task: mean, scale (image standardisation), coef, bias, lam, grid_index
  receipt.json      reference scalars, counts, "synthetic": false
  provenance.json   SHA-256 of every source file, the feature list, descriptions

Run:  python3 Runs/2026-12-10_fusion_class_colab/scripts/build_inputs.py
The pure functions (`assemble`, `write_bundle`, `npz_bytes`) are also used by the tests with synthetic frames.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
BUNDLE_NAME = "week11_fusion_class_inputs.zip"
ZIP_DATE = (2026, 12, 10, 0, 0, 0)
TASKS = ["binary_class", "mean_class"]
FEATURES = [
    "mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass",
    "f70_1kpc", "f160_1kpc", "f250_1kpc", "f350_1kpc", "f500_1kpc", "color_70_250", "color_250_350",
]
N_LOG1P = 12                                   # signed log1p on the first 12 inputs (as presence)
HEAD_KEY = "B__b0__allsub__gray__convnext_tiny__none__field_target__none__"
SELECTED_INDEX = {"binary_class": 15, "mean_class": 17}     # penalty-grid index chosen by validation (refit_results_shared_train.csv)
HOOK_COLUMN = "allsub__convnext_tiny__field_target"
DROPPED_BINARY_VALIDATION_ID = 9049            # in the round-3 binary file, not in sample B / not in the embedding
PRESENCE_EMBEDDING_SHA256 = "639e03fe565b950f380444f9fdd8eab734a6432b5d9126fcb85c101d97486296"   # Runs/2026-12-06_fusion_colab settings.json

PRIOR = ROOT / "Runs/2026-11-28_tabular_fair_comparison_v1/outputs"
SOURCES = {
    "membership": PRIOR / "inputs_v3_2/membership.csv",
    "binary_train": PRIOR / "inputs_v3_2/catalogue_binary_class_train.csv",
    "binary_validation": PRIOR / "inputs_v3_2/catalogue_binary_class_validation.csv",
    "binary_lgbm_s42": PRIOR / "preds_v3_2/B__binary_class__full__p1-none__lgbm_frozen__native__s42.csv",
    "binary_lgbm_s17": PRIOR / "preds_v3_2/B__binary_class__full__p1-none__lgbm_frozen__native__s17.csv",
    "binary_lgbm_s103": PRIOR / "preds_v3_2/B__binary_class__full__p1-none__lgbm_frozen__native__s103.csv",
    "mean_zip": ROOT / "Runs/2026-12-09_catalogue_ablation_mean_class_colab/catalogue_mean_class_ablation_inputs.zip",
    "mean_lgbm_round2": ROOT / "Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/cat_preds/shared_B__mean_class__lightgbm.csv",
    "hook_binary": ROOT / "Runs/2026-11-29_round3_shared_train_followup_v1/outputs/external_hook_shared_train/image_probe_v2_shared_train__B_binary_class_validation.csv",
    "hook_mean": ROOT / "Runs/2026-11-29_round3_shared_train_followup_v1/outputs/external_hook_shared_train/image_probe_v2_shared_train__B_mean_class_validation.csv",
    "refit_results": ROOT / "Runs/2026-11-29_round3_shared_train_followup_v1/outputs/refit_results_shared_train.csv",
    "head_binary_npz": ROOT / f"Models/round3_post_antigravity/image_probe_v2_shared_train/2026-11-29_round3_shared_train_followup_v1__label_v3_2/{HEAD_KEY}binary_class.npz",
    "head_binary_json": ROOT / f"Models/round3_post_antigravity/image_probe_v2_shared_train/2026-11-29_round3_shared_train_followup_v1__label_v3_2/{HEAD_KEY}binary_class.json",
    "head_mean_npz": ROOT / f"Models/round3_post_antigravity/image_probe_v2_shared_train/2026-11-29_round3_shared_train_followup_v1__label_v3_2/{HEAD_KEY}mean_class.npz",
    "head_mean_json": ROOT / f"Models/round3_post_antigravity/image_probe_v2_shared_train/2026-11-29_round3_shared_train_followup_v1__label_v3_2/{HEAD_KEY}mean_class.json",
    "embedding": ROOT / "Runs/2026-12-06_last_block_colab/outputs/20261206T100444685357Z/frozen_fusion.npz",
}


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def npz_bytes(arrays: dict) -> bytes:
    """A deterministic ``.npz`` (fixed member timestamps), readable with ``np.load(..., allow_pickle=False)``."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for key in sorted(arrays):
            b = io.BytesIO()
            np.save(b, np.asarray(arrays[key]), allow_pickle=False)
            info = zipfile.ZipInfo(key + ".npy", date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_STORED
            z.writestr(info, b.getvalue())
    return buf.getvalue()


def make_head(npz, index: int) -> dict:
    """The saved head of grid index ``index``: image standardisation, coefficient row, intercept, penalty."""
    hit = np.flatnonzero(np.asarray(npz["grid_index"]) == index)
    assert len(hit) == 1, f"grid index {index} not saved"
    i = int(hit[0])
    return {
        "mean": np.asarray(npz["feature_mean"], dtype="float64"),
        "scale": np.asarray(npz["feature_scale"], dtype="float64"),
        "coef": np.asarray(npz["coef"][i], dtype="float64").reshape(-1),
        "bias": np.asarray(float(np.asarray(npz["intercept"])[i])),
        "lam": np.asarray(float(np.asarray(npz["lam"])[i])),
        "grid_index": np.asarray(int(index)),
    }


def _read_membership(membership: pd.DataFrame) -> dict:
    b = membership[(membership["sample"] == "B") & membership.task.isin(TASKS)]
    out = {}
    for t in TASKS:
        s = b[b.task == t]
        assert set(s.partition) == {"train", "validation"}, f"{t}: unexpected partitions {set(s.partition)}"
        assert s.clump_id.is_unique
        out[t] = {p: sorted(s[s.partition == p].clump_id.astype(int)) for p in ("train", "validation")}
    assert out["binary_class"] == out["mean_class"], "binary and mean-class cohorts differ"
    return out["binary_class"]


def assemble(src: dict, expected_counts=(2199, 436)) -> dict:
    """Join the class cohort and its references.  ``src`` holds DataFrames (see ``load_sources``).  Returns rows, heads, receipt pieces.

    Hard checks: counts, one row per clump, features/component equal between the binary and mean-class files, binary y == (mean y > 1.5),
    reference predictions only on validation rows and equal to their stated scalars where those are given.
    """
    members = _read_membership(src["membership"])
    assert (len(members["train"]), len(members["validation"])) == tuple(expected_counts), (len(members["train"]), len(members["validation"]))
    parts = []
    for part in ("train", "validation"):
        b = src["binary_" + part].copy()
        m = src["mean_" + part].copy()
        if part == "validation":
            extra = sorted(set(b.clump_id) - set(members["validation"]))
            assert extra == [DROPPED_BINARY_VALIDATION_ID] or extra == [], f"unexpected extra binary validation clumps {extra}"
            b = b[b.clump_id.isin(members["validation"])]
        assert sorted(b.clump_id) == members[part], f"binary {part} ids differ from membership"
        assert sorted(m.clump_id) == members[part], f"mean-class {part} ids differ from membership"
        assert set(m.partition) == {part}
        j = b.merge(m, on="clump_id", suffixes=("_b", "_m"), validate="one_to_one")
        assert len(j) == len(members[part])
        for f in FEATURES:
            assert np.array_equal(j[f + "_b"].to_numpy(dtype=float), j[f + "_m"].to_numpy(dtype=float), equal_nan=True), f"feature {f} differs ({part})"
        assert (j.component_b == j.component_m).all(), f"component differs ({part})"
        assert ((j.y_m > 1.5).astype(int) == j.y_b).all(), f"binary y != (mean y > 1.5) ({part})"
        assert set(j.y_b) <= {0, 1} and j.y_m.between(1, 2).all()
        d = pd.DataFrame({"clump_id": j.clump_id.astype(int), "partition": part, "component": j.component_b.astype(int),
                          "y_binary_class": j.y_b.astype(int), "y_mean_class": j.y_m.astype(float)})
        for f in FEATURES:
            d[f] = j[f + "_b"].to_numpy(dtype=float)
        parts.append(d.sort_values("clump_id"))
    rows = pd.concat(parts, ignore_index=True)
    assert rows.clump_id.is_unique
    # components never straddle the partitions (the spatial grouping the bootstrap resamples)
    assert not (set(rows[rows.partition == "train"].component) & set(rows[rows.partition == "validation"].component))

    seeds = src["binary_lgbm"]
    for s in ("s17", "s103"):
        assert np.array_equal(seeds["s42"].sort_values("clump_id").probability_class_1.to_numpy(), seeds[s].sort_values("clump_id").probability_class_1.to_numpy()), f"binary LightGBM {s} differs from s42"
    refs = {
        "image_reference_binary_class": src["hook_binary"].set_index("clump_id")[HOOK_COLUMN],
        "catalogue_reference_binary_class": seeds["s42"].set_index("clump_id").probability_class_1,
        "image_reference_mean_class": src["hook_mean"].set_index("clump_id")[HOOK_COLUMN],
        "catalogue_reference_mean_class": src["mean_lgbm"].set_index("clump_id").predicted,
    }
    val_ids = members["validation"]
    ylab = rows.set_index("clump_id")
    label_sources = {
        "image_reference_binary_class": (src["hook_binary"], "y", "y_binary_class"),
        "catalogue_reference_binary_class": (seeds["s42"], "y", "y_binary_class"),
        "image_reference_mean_class": (src["hook_mean"], "y", "y_mean_class"),
        "catalogue_reference_mean_class": (src["mean_lgbm"], "y", "y_mean_class"),
    }
    for col, ser in refs.items():
        ser = ser.copy()
        ser.index = ser.index.astype(int)
        assert ser.index.is_unique and sorted(ser.index) == val_ids, f"{col}: ids differ from the validation cohort"
        frame, ycol, mine = label_sources[col]
        lab = frame.assign(clump_id=frame.clump_id.astype(int)).set_index("clump_id")[ycol].reindex(val_ids).to_numpy(dtype=float)
        assert np.allclose(lab, ylab.loc[val_ids, mine].to_numpy(dtype=float), rtol=0, atol=5e-9), f"{col}: labels differ from the cohort's"
        rows[col] = rows.clump_id.map(ser)
        assert rows[col].notna().equals(rows.partition.eq("validation")), f"{col}: must be present exactly on validation rows"
    # train-only medians of the logged inputs must all be finite (the notebook asserts it)
    raw = rows[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
    logged = raw.copy()
    for k in FEATURES[:N_LOG1P]:
        logged[k] = np.sign(raw[k]) * np.log1p(np.abs(raw[k]))
    assert logged[rows.partition.eq("train")].median().notna().all(), "a catalogue input has no finite training value"
    return {"rows": rows, "n_train": len(members["train"]), "n_validation": len(members["validation"])}


def write_bundle(zip_path: Path, rows: pd.DataFrame, heads: dict, receipt: dict, provenance: dict) -> str:
    """Write the bundle with fixed member order and timestamps; returns its SHA-256."""
    members = [
        ("class_rows.csv", rows.to_csv(index=False, float_format="%.17g").encode()),
        ("head_binary_class.npz", npz_bytes(heads["binary_class"])),
        ("head_mean_class.npz", npz_bytes(heads["mean_class"])),
        ("receipt.json", (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()),
        ("provenance.json", (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode()),
    ]
    with zipfile.ZipFile(zip_path, "w") as z:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return sha256_file(zip_path)


def load_sources() -> dict:
    rd = lambda p, **kw: pd.read_csv(p, float_precision="round_trip", **kw)
    with zipfile.ZipFile(SOURCES["mean_zip"]) as z:
        mean_train = pd.read_csv(z.open("data/mean_class_train.csv"), float_precision="round_trip")
        mean_val = pd.read_csv(z.open("data/mean_class_validation.csv"), float_precision="round_trip")
        mean_ref = pd.read_csv(z.open("reference/round2_full_validation_predictions.csv"), float_precision="round_trip")
        mean_ref_json = json.loads(z.read("reference/round2_reference.json"))
    return {
        "membership": pd.read_csv(SOURCES["membership"]),
        "binary_train": rd(SOURCES["binary_train"]),
        "binary_validation": rd(SOURCES["binary_validation"]),
        "mean_train": mean_train,
        "mean_validation": mean_val,
        "binary_lgbm": {s: rd(SOURCES[f"binary_lgbm_{s}"]) for s in ("s42", "s17", "s103")},
        "mean_lgbm": rd(SOURCES["mean_lgbm_round2"]),
        "mean_ref": mean_ref,
        "mean_ref_json": mean_ref_json,
        "hook_binary": rd(SOURCES["hook_binary"]),
        "hook_mean": rd(SOURCES["hook_mean"]),
        "refit": pd.read_csv(SOURCES["refit_results"]),
    }


def main() -> None:
    src = load_sources()
    out = assemble(src)
    rows = out["rows"]
    val = rows[rows.partition == "validation"]

    # the round-2 reference predictions saved inside the ablation zip equal the round-2 file (same values)
    j = src["mean_ref"].merge(src["mean_lgbm"], on="clump_id", validate="one_to_one")
    assert len(j) == out["n_validation"] and np.array_equal(j.lgbm_regressor__round2_cuda.to_numpy(), j.predicted.to_numpy())

    # heads: selected index and penalty must be the ones the refit table says were chosen on validation
    heads, reference = {}, {}
    refit = src["refit"]
    for task, key in (("binary_class", "binary"), ("mean_class", "mean")):
        npz = np.load(SOURCES[f"head_{key}_npz"], allow_pickle=False)
        head = make_head(npz, SELECTED_INDEX[task])
        row = refit[refit.key == HEAD_KEY + task]
        assert len(row) == 1 and int(row.penalty_index.iloc[0]) == SELECTED_INDEX[task]
        assert abs(float(row.selected_lambda.iloc[0]) - float(head["lam"])) < 1e-6 * float(head["lam"]), (row.selected_lambda.iloc[0], head["lam"])
        assert int(row.n_train.iloc[0]) == out["n_train"] and int(row.n_val.iloc[0]) == out["n_validation"]
        heads[task] = head
    assert np.array_equal(heads["binary_class"]["mean"], heads["mean_class"]["mean"]) and np.array_equal(heads["binary_class"]["scale"], heads["mean_class"]["scale"])

    # reference scalars recomputed from the per-row references and compared with the stated values
    yb, ym = val.y_binary_class.to_numpy(), val.y_mean_class.to_numpy()
    p_img, p_cat = val.image_reference_binary_class.to_numpy(), val.catalogue_reference_binary_class.to_numpy()
    ll = lambda y, p: float(-np.mean(np.where(y == 1, np.log(p), np.log1p(-p))))
    rm = lambda y, p: float(np.sqrt(np.mean((np.clip(p, 1, 2) - y) ** 2)))
    ma = lambda y, p: float(np.mean(np.abs(np.clip(p, 1, 2) - y)))
    r_bin = refit[refit.key == HEAD_KEY + "binary_class"].iloc[0]
    r_mean = refit[refit.key == HEAD_KEY + "mean_class"].iloc[0]
    train_mean = float(rows[rows.partition == "train"].y_mean_class.mean())
    reference = {
        "binary_class": {"image_log_loss": ll(yb, p_img), "catalogue_log_loss": ll(yb, p_cat),
                         "stated_image_log_loss": float(r_bin.val_log_loss), "selected_lambda": float(heads["binary_class"]["lam"]), "grid_index": SELECTED_INDEX["binary_class"]},
        "mean_class": {"image_rmse": rm(ym, val.image_reference_mean_class.to_numpy()), "image_mae": ma(ym, val.image_reference_mean_class.to_numpy()),
                       "catalogue_rmse": rm(ym, val.catalogue_reference_mean_class.to_numpy()), "catalogue_mae": ma(ym, val.catalogue_reference_mean_class.to_numpy()),
                       "constant_rmse": rm(ym, np.full(len(ym), train_mean)), "train_mean": train_mean,
                       "stated_image_rmse": float(r_mean.val_rmse), "selected_lambda": float(heads["mean_class"]["lam"]), "grid_index": SELECTED_INDEX["mean_class"]},
    }
    assert abs(reference["binary_class"]["image_log_loss"] - reference["binary_class"]["stated_image_log_loss"]) < 1e-8
    assert abs(reference["mean_class"]["image_rmse"] - reference["mean_class"]["stated_image_rmse"]) < 1e-8
    st = src["mean_ref_json"]
    assert abs(reference["mean_class"]["catalogue_rmse"] - st["models"]["lgbm_regressor"]["rmse"]) < 1e-9
    assert abs(reference["mean_class"]["catalogue_mae"] - st["models"]["lgbm_regressor"]["mae"]) < 1e-9
    assert abs(reference["mean_class"]["constant_rmse"] - st["constant"]["rmse"]) < 1e-9
    assert abs(train_mean - st["constant"]["train_mean"]) < 1e-12

    # the embedding: ids/partitions must match the cohort (only these two arrays are read), and its hash is the one the presence run used
    emb = np.load(SOURCES["embedding"], allow_pickle=False)
    ids, part = emb["clump_id"], emb["partition"]
    assert str(emb["branch"]) == "frozen"
    assert set(np.unique(part)) == {"train", "validation"} and len(ids) == 12111
    emb_part = pd.Series(part, index=ids)
    assert (emb_part.reindex(rows.clump_id).to_numpy() == rows.partition.to_numpy()).all(), "cohort partitions differ from the embedding's"
    embedding_sha = sha256_file(SOURCES["embedding"])
    assert embedding_sha == PRESENCE_EMBEDDING_SHA256, "frozen embedding differs from the one the presence fusion run used"

    source_sha = {str(p.relative_to(ROOT)): sha256_file(p) for k, p in SOURCES.items() if k != "embedding"}
    source_sha[str(SOURCES["embedding"].relative_to(ROOT))] = embedding_sha
    provenance = {
        "source_sha256": source_sha,
        "features": FEATURES,
        "embedding_sha256": embedding_sha,
        "description": ("Sample B shared class cohort (2,199 train / 436 validation), binary class and mean class, label v3.2 "
                        "(mean-class labels are identical in v3.1). Catalogue references: round-3 binary LightGBM (lgbm_frozen, seed 42) and "
                        "round-2 mean-class LightGBM. Image references: the saved frozen ConvNeXt-Tiny allsub field+target heads refitted on the shared-train cohort. "
                        "No test rows."),
        "dropped": {"binary_validation_clump_id": DROPPED_BINARY_VALIDATION_ID,
                    "reason": "present in the round-3 binary validation file (437 rows) but not in sample B membership nor in the frozen embedding"},
        "catalogue_references": {"binary_class": "round-3 preds_v3_2 lgbm_frozen native seed 42 (no lgbm_logloss_optimal exists for binary class; seeds 17 and 103 are identical)",
                                 "mean_class": "round-2 LightGBM `shared_B__mean_class__lightgbm.csv`, column `predicted` (labels v3.1, identical to v3.2 for mean class)"},
        "synthetic": False,
    }
    receipt = {"synthetic": False, "n_train": out["n_train"], "n_validation": out["n_validation"], "reference": reference,
               "note": "Reference scalars recomputed from the per-row references in class_rows.csv at build time; the notebook recomputes them from the embedding and the shipped heads."}
    zip_path = RUN / BUNDLE_NAME
    digest = write_bundle(zip_path, rows, heads, receipt, provenance)
    (RUN / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    (RUN / "bundle_receipt.json").write_text(json.dumps({"bundle_sha256": digest, "bytes": zip_path.stat().st_size, **receipt}, indent=2, sort_keys=True) + "\n")
    print("rows", len(rows), rows.partition.value_counts().to_dict())
    print(json.dumps(reference, indent=1))
    print("bundle", zip_path.stat().st_size, digest)


if __name__ == "__main__":
    main()
