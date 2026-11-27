#!/usr/bin/env python3
"""Build the TRAIN + VALIDATION ONLY export for the image probe (Mac side; runs once).

Samples B (main) and A, buffer 0.  For each sample the export holds, for every train and validation clump (train rows
first, in the order of ``ids_train_buffer_0arcmin.csv``, then validation rows in the order of
``ids_validation_buffer_0arcmin.csv``):

  {S}_X.npy            (n, 5, 50, 50) float32  normalised bands from ``load_inputs`` (training-only constants of the
                       sample and buffer; nearest-valid fill, background subtraction, arcsinh, standardisation)
  {S}_ellipse.npy      (n, 50, 50) uint8       target ellipse mask
  {S}_filled.npy       (n, 5, 50, 50) uint8    1 where the pixel was filled (invalid in the source), per band
  {S}_index.csv        clump_id, partition, array_row, pmw_glon_deg
  {S}_labels.csv       clump_id and the cell-D labels / eligibility of the three tasks (train/validation y_ files only)
  {S}_brightness.npy   (n, 20) float64 brightness-only features (dataset convention: 70/160 um background removed)
  {S}_brightness_allsub.npy   same with the stored background removed in all five bands (variant control)
  B_validity.npy       (n,) float64 fraction of filled pixels over all bands (sample B only)
  export_manifest.json counts, hashes of every file, inputs, verification results

Test discipline: ``load_inputs`` is only called with partition in {train, validation} and never with allow_test; the y_
files read are exactly those two partitions (a guard refuses any other name), only cell-D columns; no diagnostics_ file
is opened.  The test partition is touched only through ``arrays/index.csv`` (clump_id, section, longitude), to prove that
no exported clump belongs to it.

Usage: python build_export.py --out <export_dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[1]
DATA_RUN = ROOT / "Runs/2026-11-27_image_cutouts_v2"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(DATA_RUN / "scripts"))

import probe_lib as PL                       # noqa: E402
from model_input_v2 import load_inputs, TASKS as LOADER_TASKS   # noqa: E402

PLAN = ROOT / "Policies/image_probe_plan_v1.md"
PLAN_SHA = "f042da4caec6eec7b37367512873c7710fff689f9ae6411f2a16c5ce348f6259"
PARTS = ("train", "validation")              # the ONLY partitions this script handles
BUFFER = 0
CELL = "D"
TEST_LON = 47.0


def y_file(sample: str, part: str) -> Path:
    if part not in PARTS:
        raise RuntimeError(f"refusing to open the y_ file of partition {part!r}")
    return DATA_RUN / "outputs/catalogue_inputs" / sample / f"y_{part}_buffer_{BUFFER}arcmin.csv"


def ids_file(sample: str, part: str) -> Path:
    if part not in PARTS:
        raise RuntimeError(f"refusing to open the ids file of partition {part!r}")
    return DATA_RUN / "outputs/catalogue_inputs" / sample / f"ids_{part}_buffer_{BUFFER}arcmin.csv"


def build_sample(sample: str, out: Path, index_all: pd.DataFrame) -> dict:
    t0 = time.time()
    arr = DATA_RUN / "outputs/arrays"
    Xs, ids_l, part_l, rows_l = [], [], [], []
    n_fill_px = 0
    for part in PARTS:
        li = load_inputs(sample, BUFFER, part, task=None, drop_ellipse=True, drop_validity=True)
        assert li.channels == [f"B{b}" for b in PL.BANDS], li.channels
        Xs.append(li.X)
        ids_l.append(li.ids)
        part_l.append(np.full(len(li.ids), part))
        rows_l.append(li.rows)
        n_fill_px += li.n_filled_pixels
    X = np.concatenate(Xs, axis=0)
    del Xs
    ids = np.concatenate(ids_l)
    part = np.concatenate(part_l)
    rows = np.concatenate(rows_l)
    assert len(set(ids.tolist())) == len(ids), "duplicate clump ids"

    # raw arrays, subset by row (export rows only)
    raw_mm = np.load(arr / "raw_bands.npy", mmap_mode="r")
    val_mm = np.load(arr / "valid.npy", mmap_mode="r")
    ell_mm = np.load(arr / "ellipse.npy", mmap_mode="r")
    bkg_all = np.load(arr / "background.npy")
    n = len(rows)
    ellipse = np.empty((n, 50, 50), dtype=np.uint8)
    filled = np.empty((n, 5, 50, 50), dtype=np.uint8)
    bright = np.empty((n, 20), dtype=np.float64)
    bright_all = np.empty((n, 20), dtype=np.float64)
    step = 1024
    for s0 in range(0, n, step):
        r = rows[s0:s0 + step]
        raw = np.asarray(raw_mm[r])
        val = np.asarray(val_mm[r])
        ell = np.asarray(ell_mm[r])
        ellipse[s0:s0 + len(r)] = ell
        filled[s0:s0 + len(r)] = (val == 0).astype(np.uint8)
        bright[s0:s0 + len(r)] = PL.brightness_features(raw, val, bkg_all[r], ell, subtract_bands=PL.SUBTRACT_BANDS)
        bright_all[s0:s0 + len(r)] = PL.brightness_features(raw, val, bkg_all[r], ell, subtract_bands=PL.BANDS)
    assert int(filled.sum()) == n_fill_px, (int(filled.sum()), n_fill_px)
    if sample == "A":
        assert filled.sum() == 0, "sample A must have no filled pixel"

    # index
    idx = index_all.set_index("clump_id").loc[ids]
    index_df = pd.DataFrame({"clump_id": ids, "partition": part, "array_row": rows,
                             "pmw_glon_deg": idx["pmw_glon_deg"].to_numpy()})

    # labels: train / validation y_ files only, cell D columns only
    lab_parts = []
    for p in PARTS:
        cols = ["clump_id"]
        for task, (col, mask) in LOADER_TASKS.items():
            cols += [f"cell_{CELL}__{col}", f"cell_{CELL}__{mask}"]
        ydf = pd.read_csv(y_file(sample, p), usecols=cols)
        ids_df = pd.read_csv(ids_file(sample, p))
        assert np.array_equal(ydf.clump_id.to_numpy(np.int64), ids_df.clump_id.to_numpy(np.int64)), "y/ids misaligned"
        lab_parts.append(ydf)
    lab = pd.concat(lab_parts, ignore_index=True)
    assert np.array_equal(lab.clump_id.to_numpy(np.int64), ids), "label rows do not follow the export order"
    labels = pd.DataFrame({"clump_id": ids})
    for task, (col, mask) in LOADER_TASKS.items():
        labels[task] = lab[f"cell_{CELL}__{col}"].to_numpy(float)
        labels[f"eligible_{task}"] = lab[f"cell_{CELL}__{mask}"].astype(bool).to_numpy()

    np.save(out / f"{sample}_X.npy", X)
    np.save(out / f"{sample}_ellipse.npy", ellipse)
    np.save(out / f"{sample}_filled.npy", filled)
    np.save(out / f"{sample}_brightness.npy", bright)
    np.save(out / f"{sample}_brightness_allsub.npy", bright_all)
    index_df.to_csv(out / f"{sample}_index.csv", index=False)
    labels.to_csv(out / f"{sample}_labels.csv", index=False)
    if sample == "B":
        validity = filled.reshape(n, -1).mean(axis=1)
        np.save(out / "B_validity.npy", validity.astype(np.float64))
    return {"sample": sample, "n": int(n), "n_train": int((part == "train").sum()),
            "n_validation": int((part == "validation").sum()), "n_filled_pixels": int(n_fill_px),
            "n_rows_with_fill": int(filled.reshape(n, -1).any(axis=1).sum()), "seconds": round(time.time() - t0, 1)}


def verify_export(out: Path, index_all: pd.DataFrame) -> dict:
    """Re-read the written export and prove: only train/validation, no test id, no test-section clump (l >= 47)."""
    test_ids = set(index_all.loc[index_all.section == "test", "clump_id"].astype(int))
    res = {"n_test_ids_in_dataset": len(test_ids)}
    for s in ("B", "A"):
        ix = pd.read_csv(out / f"{s}_index.csv")
        lab = pd.read_csv(out / f"{s}_labels.csv")
        ids = ix.clump_id.astype(int).to_numpy()
        res[s] = {
            "partitions": sorted(ix.partition.unique().tolist()),
            "n_ids_in_test_set": int(sum(i in test_ids for i in ids)),
            "max_glon_deg": float(ix.pmw_glon_deg.max()),
            "n_clumps_with_l_ge_47": int((ix.pmw_glon_deg >= TEST_LON).sum()),
            "sections_in_index_for_export_ids": sorted(index_all.set_index("clump_id").loc[ids, "section"].unique().tolist()),
            "labels_ids_equal_index_ids": bool(np.array_equal(lab.clump_id.to_numpy(), ids)),
            "lengths": {f: int(np.load(out / f"{s}_{f}.npy", mmap_mode="r").shape[0])
                        for f in ("X", "ellipse", "filled", "brightness", "brightness_allsub")},
        }
        assert res[s]["partitions"] == ["train", "validation"]
        assert res[s]["n_ids_in_test_set"] == 0
        assert res[s]["n_clumps_with_l_ge_47"] == 0
        assert res[s]["sections_in_index_for_export_ids"] == ["train", "validation"]
        assert res[s]["labels_ids_equal_index_ids"]
        assert len(set(res[s]["lengths"].values())) == 1 and res[s]["lengths"]["X"] == len(ids)
    ixB = pd.read_csv(out / "B_index.csv")
    ixA = pd.read_csv(out / "A_index.csv")
    res["A_subset_of_B"] = bool(set(ixA.clump_id).issubset(set(ixB.clump_id)))
    assert res["A_subset_of_B"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan_hash = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert plan_hash == PLAN_SHA, f"plan hash differs: {plan_hash}"
    index_all = pd.read_csv(DATA_RUN / "outputs/arrays/index.csv", usecols=["clump_id", "row", "section", "pmw_glon_deg"])
    info = {}
    for s in ("B", "A"):
        info[s] = build_sample(s, out, index_all)
        print(s, info[s], flush=True)
    ver = verify_export(out, index_all)
    print("verification", json.dumps(ver), flush=True)
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "export_manifest.json")
    hashes = {p.name: {"sha256": PL.sha256_file(p), "bytes": p.stat().st_size} for p in files}
    inputs = {
        "plan_sha256": plan_hash,
        "normalization_constants_json_sha256": PL.sha256_file(DATA_RUN / "outputs/normalization_constants.json"),
        "arrays_index_csv_sha256": PL.sha256_file(DATA_RUN / "outputs/arrays/index.csv"),
        "loader_sha256": PL.sha256_file(DATA_RUN / "scripts/model_input_v2.py"),
    }
    man = {"built": time.strftime("%Y-%m-%d %H:%M:%S %z"), "buffer": BUFFER, "cell": CELL, "partitions": list(PARTS),
           "samples": info, "verification": ver, "inputs": inputs, "files": hashes,
           "builder_sha256": PL.sha256_file(Path(__file__))}
    (out / "export_manifest.json").write_text(json.dumps(man, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
