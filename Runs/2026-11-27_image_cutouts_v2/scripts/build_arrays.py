#!/usr/bin/env python3
"""Step 2: consolidate the 17,596 FITS cutouts into model-ready arrays and verify them against the FITS.

Outputs in ``outputs/arrays`` (row i = i-th parent in ascending ``clump_id``; ``index.csv`` is the authority):
  index.csv               clump_id, row, section, flags (A/B/C, support, fill, background), geometry
  raw_bands.npy           (N, 5, 50, 50) float32  MJy/sr, unsubtracted, NaN where invalid; bands 70,160,250,350,500
  valid.npy               (N, 5, 50, 50) uint8    1 = valid (== isfinite(raw_bands))
  ellipse.npy             (N, 50, 50)    uint8    1 = pixel centre inside the target FWHM ellipse
  background.npy          (N, 5) float32          header BKGVAL (1.5x-mask clipped median); NaN when insufficient
  background_scatter.npy  (N, 5) float32          header BKGSIG (robust scatter of the kept background pixels); NaN if insufficient
  arrays_manifest.json    shapes, dtypes, sha256, build id, verification result

The arrays contain every parent including the test section (freeze: build all 17,596).  They are plain stored
pixels; nothing here normalises, fills or decides.  Load with ``np.load(path, mmap_mode='r')``.

Files are written under a temporary name and renamed; the step takes a few minutes and is simply re-run after an
interruption (a finished, verified set is detected and skipped).
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from astropy.io import fits

import cutouts_v2_lib as C

L, O = C.L, C.O
BANDS = C.BANDS
N = 17596
FILES = {"raw_bands.npy": ((N, 5, 50, 50), np.float32), "valid.npy": ((N, 5, 50, 50), np.uint8),
         "ellipse.npy": ((N, 50, 50), np.uint8), "background.npy": ((N, 5), np.float32),
         "background_scatter.npy": ((N, 5), np.float32)}
INDEX_COLS = ["clump_id", "row", "section", "section_support_pass", "incl_A", "incl_B", "incl_C", "sample", "status",
              "n_bands_filled", "max_filled_frac", "fill_gt5pct_any", "background_ok_70_160",
              "pmw_glon_deg", "pmw_glat_deg", "FWHMA", "FWHMB", "PA", "reason_A", "reason_B", "reason_C"]


def read_fits_arrays(path: str):
    """One FITS -> (raw (5,50,50) f32, valid (5,50,50) u8, ellipse (50,50) u8, bkg (5,) f32, scatter (5,) f32)."""
    with fits.open(path, memmap=False) as hd:
        raw = np.stack([np.asarray(hd[f"B{b}"].data, dtype=np.float32) for b in BANDS])
        val = np.stack([np.asarray(hd[f"M{b}"].data, dtype=np.uint8) for b in BANDS])
        ell = np.asarray(hd["ELLIPSE"].data, dtype=np.uint8)
        bk = np.array([np.nan if hd[f"B{b}"].header.get("BKGVAL") is None else hd[f"B{b}"].header["BKGVAL"]
                       for b in BANDS], dtype=np.float64).astype(np.float32)
        sg = np.array([np.nan if hd[f"B{b}"].header.get("BKGSIG") is None else hd[f"B{b}"].header["BKGSIG"]
                       for b in BANDS], dtype=np.float64).astype(np.float32)
    return raw, val, ell, bk, sg


def _read_chunk(args):
    start, paths = args
    out = [read_fits_arrays(p) for p in paths]
    return (start, np.stack([o[0] for o in out]), np.stack([o[1] for o in out]), np.stack([o[2] for o in out]),
            np.stack([o[3] for o in out]), np.stack([o[4] for o in out]))


def _verify_chunk(args):
    start, paths, arr_dir = args
    arr = {k: np.load(Path(arr_dir) / k, mmap_mode="r") for k in FILES}
    bad = []
    for k, p in enumerate(paths):
        raw, val, ell, bk, sg = read_fits_arrays(p)
        i = start + k
        ok = (np.asarray(arr["raw_bands.npy"][i]).tobytes() == raw.tobytes()
              and np.array_equal(arr["valid.npy"][i], val) and np.array_equal(arr["ellipse.npy"][i], ell)
              and np.asarray(arr["background.npy"][i]).tobytes() == bk.tobytes()
              and np.asarray(arr["background_scatter.npy"][i]).tobytes() == sg.tobytes()
              and np.array_equal(np.isfinite(raw), val.astype(bool)))
        if not ok:
            bad.append(i)
    return bad


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def build_index(man: pd.DataFrame) -> pd.DataFrame:
    idx = man[INDEX_COLS].copy()
    for b in BANDS:
        idx[f"n_filled_{b}"] = man[f"n_invalid_{b}"].to_numpy()
    return idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = args.out_dir
    arr_dir = out / "arrays"
    arr_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out / "progress" / "build_arrays.log", "a")
    log = lambda m: C.log_line(logf, m)  # noqa: E731
    t0 = time.time()
    man = pd.read_csv(out / "cutout_manifest.csv", float_precision="round_trip")   # exact float parse
    assert len(man) == N and (man.row.to_numpy() == np.arange(N)).all()
    paths = [str(out / m) for m in man.cutout_file.str.replace("outputs/", "", n=1)]
    index = build_index(man)
    ctx = mp.get_context("spawn")
    chunks = [(i, paths[i:i + args.chunk]) for i in range(0, N, args.chunk)]

    manifest_path = arr_dir / "arrays_manifest.json"
    done = (not args.force and manifest_path.exists() and all((arr_dir / k).exists() for k in FILES)
            and (arr_dir / "index.csv").exists())
    if done:
        import json
        prev = json.loads(manifest_path.read_text())
        done = bool(prev.get("verification", {}).get("passed")) and prev.get("manifest_sha256") == sha256_file(out / "cutout_manifest.csv")
    if not done:
        log(f"building arrays from {N} FITS files with {args.workers} workers")
        mm = {}
        for k, (shape, dt) in FILES.items():
            tmp = arr_dir / (k + ".tmp")
            mm[k] = np.lib.format.open_memmap(tmp, mode="w+", dtype=dt, shape=shape)
        with ctx.Pool(args.workers) as pool:
            for j, (s, raw, val, ell, bk, sg) in enumerate(pool.imap_unordered(_read_chunk, chunks), 1):
                e = s + raw.shape[0]
                mm["raw_bands.npy"][s:e], mm["valid.npy"][s:e], mm["ellipse.npy"][s:e] = raw, val, ell
                mm["background.npy"][s:e], mm["background_scatter.npy"][s:e] = bk, sg
                if j % 25 == 0 or j == len(chunks):
                    log(f"  {j}/{len(chunks)} chunks")
        for k in FILES:
            mm[k].flush()
        del mm
        for k in FILES:
            (arr_dir / (k + ".tmp")).replace(arr_dir / k)
        O.atomic_to_csv(index, arr_dir / "index.csv")
        log("arrays written; verifying against the FITS files (independent re-read)")
        bad = []
        with ctx.Pool(args.workers) as pool:
            for b in pool.imap_unordered(_verify_chunk, [(s, p, str(arr_dir)) for s, p in chunks]):
                bad.extend(b)
        arrays = {k: {"shape": list(FILES[k][0]), "dtype": np.dtype(FILES[k][1]).name, "sha256": sha256_file(arr_dir / k),
                      "bytes": (arr_dir / k).stat().st_size} for k in FILES}
        raw = np.load(arr_dir / "raw_bands.npy", mmap_mode="r")
        val = np.load(arr_dir / "valid.npy", mmap_mode="r")
        # whole-array consistency: valid == isfinite(raw), invalid pixels are NaN (never zero)
        mism = 0
        for s in range(0, N, 1000):
            r, v = np.asarray(raw[s:s + 1000]), np.asarray(val[s:s + 1000])
            mism += int((np.isfinite(r) != v.astype(bool)).sum())
        res = {"passed": (len(bad) == 0 and mism == 0), "rows_compared_with_fits": N, "rows_mismatching": len(bad),
               "mismatching_rows_first_20": bad[:20], "valid_ne_isfinite_cells": mism}
        C.atomic_write_json(manifest_path, {
            "n_rows": N, "build_id": C.code_fingerprint(), "manifest_sha256": sha256_file(out / "cutout_manifest.csv"),
            "index_csv_sha256": sha256_file(arr_dir / "index.csv"), "arrays": arrays, "verification": res,
            "row_order": "ascending clump_id over the 17,596 accepted parents",
            "band_order": list(BANDS), "elapsed_seconds": round(time.time() - t0, 1)})
        log(f"verification: {res}")
        if not res["passed"]:
            raise SystemExit("array verification FAILED")
    else:
        log("arrays already built and verified for this manifest; nothing to do")
    log(f"done in {time.time() - t0:.0f} s")
    logf.close()


if __name__ == "__main__":
    main()
