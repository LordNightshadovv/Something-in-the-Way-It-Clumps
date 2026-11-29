#!/usr/bin/env python3
"""Build the TRAIN + VALIDATION ONLY export for image probe v2 (Mac side).  ``--dry-run`` writes only the small files and the
manifest (and checks the v1 variant against the original loader); the full export is a step of the later rerun.

For every (sample, buffer) pair, in ``<out>/b{buffer}/`` (train rows first, in the order of the ids file, then validation):

  {S}_X_{variant}.npy         (n, 5, 50, 50) float32  normalised bands of each variant (training-only constants of the variant,
                              sample and buffer from ``normalization_constants_v2.json``); variants v1, allsub and nosub
  {S}_ellipse.npy             (n, 50, 50) uint8
  {S}_brightness_v1.npy       (n, 20) float64   brightness features, stored background removed at 70 / 160 um (v1 control)
  {S}_brightness_allsub.npy   (n, 20) float64   same with the stored background removed in all five bands
  {S}_brightness_nosub.npy    (n, 20) float64   same with no stored background removed in any band
  {S}_index.csv               clump_id, partition, array_row, pmw_glon_deg, pmw_glat_deg, cluster_id (shared_entity_component_id),
                              tile (field_lon_250), tile_bands_agree, n_ellipse, log_n_ellipse, n_filled_px, filled_fraction
  {S}_labels.csv              cell-D labels and eligibility of the three tasks (train / validation label files only)
  export_manifest.json        counts, SHA-256 of every file, upstream pins, verification results

Test discipline: only ``v2_data`` is used to open data files; it refuses any partition but train / validation and drops the other
section's rows at read time (geometry only; no label, ids or per-partition file of that section is named anywhere).  The
verification below compares the v1 variant with the ORIGINAL loader ``load_inputs(partition in {train, validation})`` bit for bit.

Label version (round 3).  The presence / class labels of ``{S}_labels.csv`` come from the label files of ``label_version`` (config key of
``configs/rerun_config.json``: v3.2 by default, ``--label-version v3.1`` for the round-2 labels), through ``v2_data.DataSource`` (every
label file is checked against its receipt before it is read).  The manifest records the version and the receipt, and the SHA-256 of
each written ``{S}_labels.csv`` must equal the pin of that version in ``v2_labels.RECEIPTS`` (``--allow-unpinned`` only to learn a new
pin on a dry run).  Everything else of the export is label-independent and unchanged.  The export holds train and validation clumps only.

Usage: python build_export_v2.py --out <export_dir> [--dry-run] [--pairs B:0 A:0 B:1 B:5] [--variants v1 allsub] [--label-version v3.2]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib_v1 as PL    # noqa: E402
import v2_data as D          # noqa: E402
import v2_labels as LB       # noqa: E402
import v2_lib as V           # noqa: E402
import v2_norm as N          # noqa: E402
import v2_upstream as UP     # noqa: E402

RUN = HERE.parent
CHUNK = 1024
INDEX_COLS = ["clump_id", "partition", "array_row", "pmw_glon_deg", "pmw_glat_deg", "cluster_id", "tile", "tile_bands_agree",
              "n_ellipse", "log_n_ellipse", "n_filled_px", "filled_fraction"]
LABEL_COLS = ["clump_id", "presence", "eligible_presence", "binary_class", "eligible_binary_class", "mean_class",
              "eligible_mean_class"]
MAX_GLON_TRAIN_VAL = 47.0
NPY_HEADER = 128


def planned_bytes(shape, itemsize) -> int:
    return int(np.prod(shape)) * itemsize + NPY_HEADER


def build_pair(src: D.DataSource, sample: str, buffer: int, variants: Sequence[str], consts: dict, out: Path, index: pd.DataFrame,
               dry_run: bool, fill_fn, verify_loader: Optional[Sequence[str]] = None) -> dict:
    t0 = time.time()
    d = out / f"b{buffer}"
    d.mkdir(parents=True, exist_ok=True)
    tab = D.load_sample_table(src, sample, buffer, index, with_labels=True)
    rows = tab.array_row.to_numpy(np.int64)
    n = len(rows)
    raw_mm = np.load(src.arrays / "raw_bands.npy", mmap_mode="r")
    val_mm = np.load(src.arrays / "valid.npy", mmap_mode="r")
    ell_mm = np.load(src.arrays / "ellipse.npy", mmap_mode="r")
    bkg_all = np.load(src.arrays / "background.npy")
    const = {v: N.band_arrays(consts["variants"][v]["samples"][sample][str(buffer)]) for v in variants}
    ellipse = np.empty((n, 50, 50), dtype=np.uint8)
    n_filled = np.empty(n, dtype=np.int64)
    bright = {v: np.empty((n, 20)) for v in variants}
    Xs: Dict[str, np.ndarray] = {}
    for v in variants:
        if dry_run:
            Xs[v] = None            # not materialised in a dry run (checked on a partition below)
        else:
            Xs[v] = np.lib.format.open_memmap(d / f"{sample}_X_{v}.npy", mode="w+", dtype=np.float32, shape=(n, 5, 50, 50))
    # the dry run still needs v1 on the verified partition: collected below
    verify_parts = list(verify_loader or [])
    kept: Dict[str, np.ndarray] = {}
    part_arr = tab.partition.to_numpy()
    if dry_run and verify_parts:
        for p in verify_parts:
            kept[p] = np.empty((int((part_arr == p).sum()), 5, 50, 50), dtype=np.float32)
    kept_pos = {p: 0 for p in verify_parts}
    for s0 in range(0, n, CHUNK):
        r = rows[s0:s0 + CHUNK]
        rw, vl, el = np.asarray(raw_mm[r]), np.asarray(val_mm[r]), np.asarray(ell_mm[r])
        ellipse[s0:s0 + len(r)] = el
        n_filled[s0:s0 + len(r)] = (vl == 0).reshape(len(r), -1).sum(axis=1)
        for v in variants:
            bright[v][s0:s0 + len(r)] = PL.brightness_features(rw, vl, bkg_all[r], el, subtract_bands=N.subtract_set(v))
        for v in variants:
            z, filled = N.normalize_stack(rw, vl, bkg_all[r], const[v], N.subtract_set(v), fill_fn)
            if Xs[v] is not None:
                Xs[v][s0:s0 + len(r)] = z
            elif v == "v1" and verify_parts:
                for i in range(len(r)):
                    p = part_arr[s0 + i]
                    if p in kept:
                        kept[p][kept_pos[p]] = z[i]
                        kept_pos[p] += 1
    for v in variants:
        if Xs[v] is not None:
            Xs[v].flush()
    n_ell = ellipse.reshape(n, -1).astype(bool).sum(axis=1)
    idx = pd.DataFrame({"clump_id": tab.clump_id.to_numpy(np.int64), "partition": part_arr, "array_row": rows,
                        "pmw_glon_deg": tab.pmw_glon_deg.to_numpy(), "pmw_glat_deg": tab.pmw_glat_deg.to_numpy(),
                        "cluster_id": tab.cluster_id.to_numpy(np.int64), "tile": tab.tile.to_numpy(),
                        "tile_bands_agree": tab.tile_bands_agree.to_numpy(), "n_ellipse": n_ell,
                        "log_n_ellipse": V.log_n_ellipse(ellipse), "n_filled_px": n_filled,
                        "filled_fraction": n_filled / 12500.0})
    lab = tab[LABEL_COLS].copy()
    idx.to_csv(d / f"{sample}_index.csv", index=False, float_format="%.17g")
    lab.to_csv(d / f"{sample}_labels.csv", index=False)
    if not dry_run:
        np.save(d / f"{sample}_ellipse.npy", ellipse)           # 35 MB per pair: not written in a dry run
    for v in variants:
        np.save(d / f"{sample}_brightness_{v}.npy", bright[v])
    # verification against the ORIGINAL loader (v1 variant, bit for bit)
    parity = {}
    if verify_parts and "v1" in variants:
        loader = UP.load_cutouts_loader()
        for p in verify_parts:
            li = loader.load_inputs(sample, buffer, p, task=None, drop_ellipse=True, drop_validity=True, out_dir=src.out)
            mine = kept[p] if dry_run else np.asarray(Xs["v1"])[part_arr == p]
            ids_p = idx.clump_id.to_numpy()[part_arr == p]
            parity[p] = {"n": int(len(ids_p)), "ids_equal": bool(np.array_equal(li.ids, ids_p)),
                         "rows_equal": bool(np.array_equal(li.rows, rows[part_arr == p])),
                         "X_bitwise_equal_to_original_loader": bool(np.array_equal(li.X, mine)),
                         "max_abs_difference": float(np.max(np.abs(li.X.astype(np.float64) - mine.astype(np.float64)))) if li.X.size else 0.0}
            del li
    elig = {p: int((lab["eligible_presence"].to_numpy(bool) & (part_arr == p)).sum()) for p in ("train", "validation")}
    info = {"sample": sample, "buffer": buffer, "n": int(n), "presence_eligible": elig, "n_train": int((part_arr == "train").sum()),
            "n_validation": int((part_arr == "validation").sum()), "n_clusters": int(idx.cluster_id.nunique()),
            "n_tiles": int(idx.tile.nunique()), "max_glon_deg": float(idx.pmw_glon_deg.max()),
            "n_clumps_l_ge_47": int((idx.pmw_glon_deg >= MAX_GLON_TRAIN_VAL).sum()),
            "n_rows_with_filled_pixels": int((n_filled > 0).sum()), "n_filled_pixels": int(n_filled.sum()),
            "loader_parity_v1": parity, "seconds": round(time.time() - t0, 1),
            "planned_X_files": {v: {"path": f"b{buffer}/{sample}_X_{v}.npy", "shape": [int(n), 5, 50, 50], "dtype": "float32",
                                    "bytes": planned_bytes((n, 5, 50, 50), 4)} for v in variants}}
    assert info["n_clumps_l_ge_47"] == 0 and info["max_glon_deg"] < MAX_GLON_TRAIN_VAL
    assert set(idx.partition.unique()) == {"train", "validation"}
    assert idx.clump_id.is_unique
    for p, r in parity.items():
        assert r["ids_equal"] and r["rows_equal"] and r["X_bitwise_equal_to_original_loader"], (sample, buffer, p, r)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--constants", type=Path, default=RUN / "outputs/normalization_constants_v2.json")
    ap.add_argument("--pairs", nargs="+", default=["B:0", "A:0", "B:1", "B:5"], help="sample:buffer pairs")
    ap.add_argument("--variants", nargs="+", default=list(N.VARIANT_ORDER))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-parts", nargs="+", default=None, help="partitions compared with the original loader (default: validation in a dry run, train and validation otherwise)")
    ap.add_argument("--manifest-name", default="export_manifest.json")
    ap.add_argument("--label-version", choices=list(LB.VERSIONS), default=None,
                    help="default: the label_version key of configs/rerun_config.json (v3.2 in round 3)")
    ap.add_argument("--allow-unpinned", action="store_true", help="learn the pin of a new export (dry runs): do not require a pinned labels hash")
    a = ap.parse_args()
    t0 = time.time()
    version = LB.resolve_label_version(explicit=a.label_version)
    src = D.DataSource(labels=LB.LabelSource.for_version(version))
    print(f"label_version {version}: labels from {src.label_source.root}", flush=True)
    pins = {k: UP.verify(k) for k in ("Runs/2026-11-27_image_cutouts_v2/scripts/model_input_v2.py",
                                      "Runs/2026-11-27_image_cutouts_v2/outputs/arrays/index.csv",
                                      "Runs/2026-11-27_image_cutouts_v2/outputs/normalization_constants.json",
                                      "Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py")}
    consts = json.loads(a.constants.read_text())
    index = D.read_index(src)
    fill_fn = UP.load_cutouts_loader().nearest_valid_fill
    vparts = a.verify_parts or (["validation"] if a.dry_run else ["train", "validation"])
    pairs = [(p.split(":")[0], int(p.split(":")[1])) for p in a.pairs]
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if not a.dry_run:
        need = sum(planned_bytes((14100, 5, 50, 50), 4) * len(a.variants) for _ in pairs)
        free = shutil.disk_usage(out).free
        if free < 1.3 * need:
            raise SystemExit(f"not enough free disk space at {out}: {free / 1e9:.1f} GB free, about {need / 1e9:.1f} GB needed")
    infos = []
    for S, b in pairs:
        info = build_pair(src, S, b, a.variants, consts, out, index, a.dry_run, fill_fn, vparts)
        infos.append(info)
        print(f"[{time.strftime('%H:%M:%S')}] {S} buffer {b}: n={info['n']} (train {info['n_train']}, validation {info['n_validation']}), "
              f"clusters {info['n_clusters']}, tiles {info['n_tiles']}, max l {info['max_glon_deg']:.4f}, "
              f"loader parity {json.dumps({p: r['X_bitwise_equal_to_original_loader'] for p, r in info['loader_parity_v1'].items()})}", flush=True)
    sets = {(i["sample"], i["buffer"]): set(pd.read_csv(out / f"b{i['buffer']}" / f"{i['sample']}_index.csv").clump_id) for i in infos}
    nest = {}
    for b in {b for _, b in pairs}:
        if ("A", b) in sets and ("B", b) in sets:
            nest[f"A_subset_of_B_buffer_{b}"] = bool(sets[("A", b)] <= sets[("B", b)])
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != a.manifest_name)
    hashes = {str(p.relative_to(out)): {"sha256": PL.sha256_file(p), "bytes": p.stat().st_size} for p in files}
    pins = LB.RECEIPTS[version]["export_labels_sha256"]
    label_check = {}
    for S, b in pairs:                       # the labels file of every pair must be the one of the label version (fail closed)
        rel, key = f"b{b}/{S}_labels.csv", LB.export_pair_key(S, b)
        got, pin = hashes[rel]["sha256"], pins.get(key)
        label_check[key] = {"sha256": got, "pinned": pin, "equals_pin": (got == pin) if pin else None}
        if pin is None and not a.allow_unpinned:
            raise LB.LabelReceiptError(f"label_version {version}: no pinned labels hash for {key} (got {got}); run a dry run with --allow-unpinned, "
                                       f"check it, and record it in v2_labels.RECEIPTS")
        if pin is not None and got != pin:
            raise LB.LabelReceiptError(f"label_version {version}: {rel} has sha256 {got}, the receipt says {pin}")
    man = {"built": time.strftime("%Y-%m-%d %H:%M:%S %z"), "dry_run": bool(a.dry_run), "label_version": version,
           "label_receipt": src.label_source.describe(), "labels_check": label_check, "partitions": list(D.PARTS),
           "variants": list(a.variants), "pairs": a.pairs, "samples": infos, "nesting": nest,
           "test_discipline": {"partitions_opened": list(D.PARTS),
                               "max_glon_deg_over_export": max(i["max_glon_deg"] for i in infos),
                               "n_clumps_l_ge_47_in_export": sum(i["n_clumps_l_ge_47"] for i in infos),
                               "statement": "rows of the held-out section are dropped at read time (v2_data.read_nontest); "
                                            "no label, ids or per-partition file of that section is opened; the loader is called "
                                            "with partition in {train, validation} only"},
           "inputs": {"upstream_pins": pins, "normalization_constants_v2_sha256": UP.sha256_file(a.constants)},
           "files_written": hashes, "builder_sha256": UP.sha256_file(Path(__file__)),
           "seconds": round(time.time() - t0, 1)}
    (out / a.manifest_name).write_text(json.dumps(man, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
