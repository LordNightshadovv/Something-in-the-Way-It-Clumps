#!/usr/bin/env python3
"""Step 1: extract all 17,596 accepted parents (150" x 150", 50 x 50 x 3", five bands, NaN kept) under the frozen
specification.  Restartable and idempotent.

* One FITS per clump in ``outputs/cutouts`` (pilot layout, see ``cutouts_v2_lib.write_v2_fits``), written to a
  temporary name and renamed.  A finished clump is skipped when its file verifies (opens, extension names,
  CLUMPID, BUILD fingerprint, policy hashes, CHECKSUM/DATASUM of every HDU) AND its manifest row is already in
  ``outputs/progress/manifest_rows.jsonl`` (append-only; a torn last line is ignored).
* The manifest ``outputs/cutout_manifest.csv`` is written (atomically) only when all 17,596 rows exist.
* Progress log: ``outputs/progress/build_cutouts.log`` (appended; fsync after every line).
* Policy hashes are verified at the start (v1 and v1.1 against the freeze record; the freeze record's own hash
  is recorded) and the run stops if v1 or v1.1 differ.
* Test-partition clumps (l >= 47) ARE extracted (freeze record, build all 17,596) but nothing here displays,
  summarises or decides on their pixels; they enter only the per-clump manifest columns.

Usage (from anywhere):
    python build_cutouts_v2.py --cache-dir <scratch>/full/cache [--workers 9] [--limit N] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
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

import cutouts_v2_lib as C

L, O = C.L, C.O

_CTX = None
_SUPPORT = None


def _init_worker(cache_dir: str, out_dir: str, max_open: int) -> None:
    global _CTX
    warnings.filterwarnings("ignore")
    _CTX = C.make_context(Path(cache_dir), Path(out_dir), max_open=max_open)


def _work(chunk: list) -> list:
    """chunk: list of (clump_id, have_row).  Returns [(cid, row_or_None, seconds, status)]."""
    ctx = _CTX
    cids = [c for c, _ in chunk]
    pidx = ctx.pidx
    lon = pidx.loc[cids, "pmw_glon_deg"].to_numpy(float)
    lat = pidx.loc[cids, "pmw_glat_deg"].to_numpy(float)
    sb = L.support_bounds(lon, lat)
    out = []
    for k, (cid, have_row) in enumerate(chunk):
        t0 = time.time()
        if have_row and C.verify_existing(C.fits_path(ctx.out_dir, cid), cid, ctx.build_id, ctx.shas):
            out.append((cid, None, time.time() - t0, "skipped"))
            continue
        support = (float(sb[0][k]), float(sb[1][k]), float(sb[2][k]), float(sb[3][k]))
        row = C.build_one(ctx, cid, support)
        out.append((cid, row, time.time() - t0, "built"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, required=True, help="tile-validity (+ exterior) cache, outside the run")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N clumps in longitude order")
    ap.add_argument("--max-open", type=int, default=8, help="source tiles kept in memory per worker")
    args = ap.parse_args()
    out = args.out_dir
    (out / "progress").mkdir(parents=True, exist_ok=True)
    (out / "cutouts").mkdir(parents=True, exist_ok=True)
    logf = open(out / "progress" / "build_cutouts.log", "a")
    log = lambda m: C.log_line(logf, m)  # noqa: E731
    t_start = time.time()
    shas = C.policy_hashes()          # raises PolicyHashError -> stop
    log(f"start; policy hashes verified: v1 {shas['v1'][:8]} v1.1 {shas['v1_1'][:8]} freeze {shas['v1_2_freeze'][:8]} "
        f"(freeze record not self-hashed; observed hash recorded)")
    C.atomic_write_json(out / "policy_hashes.json", {"sha256": shas, "expected_by_freeze_record": C.EXPECTED_POLICY_SHA,
                                                      "verified": True,
                                                      "note": "v1 and v1.1 equal the hashes in the freeze record and in the task brief; "
                                                              "the freeze record is not self-hashed, its observed hash is recorded"})
    # remove stale temporary files from an interrupted run
    for f in (out / "cutouts").glob("*.tmp"):
        f.unlink()
    parents = L.load_parents()
    index = L.load_v1().make_tile_index()
    if not L.tiles_share_frame(index):
        raise SystemExit("tile WCS frames differ")
    log("validating / filling the tile-validity cache (signatures are checked against the source files)")
    L.precompute_valid_masks(index, args.cache_dir, workers=args.workers)
    ext_store = O.ExteriorStore(args.cache_dir)
    for b in C.BANDS:
        for t in index[b]:
            ext_store.get(t, 8)       # serial, atomic: avoids concurrent first-writes in the workers
    log("exterior masks ready for all 130 tiles")
    build_id = C.code_fingerprint()
    log(f"build id (code fingerprint) {build_id}")

    jsonl = out / "progress" / "manifest_rows.jsonl"
    have = C.read_jsonl(jsonl)
    order = parents.sort_values(["pmw_glon_deg", "clump_id"]).clump_id.astype(int).tolist()
    if args.limit:
        order = order[: args.limit]
    chunks = [[(c, c in have) for c in order[i:i + args.chunk]] for i in range(0, len(order), args.chunk)]
    log(f"{len(order)} clumps, {len(have)} manifest rows already recorded, {len(chunks)} chunks, {args.workers} workers")
    n_built = n_skipped = 0
    t_loop = time.time()
    ctx = mp.get_context("spawn")
    with open(jsonl, "a") as jf, ctx.Pool(args.workers, initializer=_init_worker,
                                           initargs=(str(args.cache_dir), str(out), args.max_open)) as pool:
        for i, res in enumerate(pool.imap_unordered(_work, chunks), 1):
            for cid, row, sec, state in res:
                if state == "built":
                    jf.write(json.dumps(row) + "\n")
                    n_built += 1
                else:
                    n_skipped += 1
            jf.flush()
            if i % 20 == 0 or i == len(chunks):
                done = n_built + n_skipped
                rate = done / max(time.time() - t_loop, 1e-9)
                log(f"{i}/{len(chunks)} chunks; built {n_built}, skipped {n_skipped}; "
                    f"{rate:.1f} clumps/s; eta {(len(order) - done) / max(rate, 1e-9) / 60:.1f} min")
    rows = C.read_jsonl(jsonl)
    missing = [c for c in order if c not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} clumps have no manifest row (first: {missing[:5]})")
    if args.limit:
        log(f"--limit run: {len(order)} clumps done; full manifest not written")
        return
    man = pd.DataFrame([rows[c] for c in sorted(rows)]).sort_values("clump_id").reset_index(drop=True)
    assert len(man) == 17596 and man.clump_id.is_unique
    assert (man.row.to_numpy() == np.arange(len(man))).all()
    O.atomic_to_csv(man, out / "cutout_manifest.csv")
    summ = {
        "n_clumps": int(len(man)), "built_this_run": n_built, "skipped_this_run": n_skipped,
        "build_id": build_id, "policy_sha256": shas,
        "sample_counts_all_parents": {"A": int(man.incl_A.sum()), "B": int(man.incl_B.sum()), "C": int(man.incl_C.sum())},
        "by_section": {s: {"n": int((man.section == s).sum()), "A": int(man.incl_A[man.section == s].sum()),
                           "B": int(man.incl_B[man.section == s].sum()), "C": int(man.incl_C[man.section == s].sum())}
                       for s in ("validation", "train", "test")},
        "elapsed_seconds_this_run": round(time.time() - t_start, 1),
    }
    C.atomic_write_json(out / "build_summary.json", summ)
    log(f"manifest written: {json.dumps(summ['sample_counts_all_parents'])} "
        f"elapsed {summ['elapsed_seconds_this_run']} s")
    logf.close()


if __name__ == "__main__":
    main()
