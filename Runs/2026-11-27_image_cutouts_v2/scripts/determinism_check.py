#!/usr/bin/env python3
"""Step 6c: determinism check.  Rebuild 200 random clumps (seed 20261127, drawn from ALL 17,596 parents, so the test
section is included) in a scratch directory, in random order, with a different worker count and chunking from the
production build, and compare with the stored products:

* every HDU's data array, byte for byte (``tobytes``: NaN positions and payloads included);
* every header card (keyword and value), including the DATASUM values (data-unit checksums).  The CHECKSUM values are the one
  exception: astropy's HDU checksum covers the card text including its comment, which holds the write time
  ("HDU checksum updated <timestamp>"), so it differs between two writes of identical content by construction; each file's own
  CHECKSUM is verified separately (``verify_checksum``) and must be valid;
* the manifest row (exact, NaN-aware), against the append-only ``progress/manifest_rows.jsonl`` written during the build.

The production build ran with 9, 6 and 4 workers across restarts and in longitude order; this check uses ``--workers`` (default
3) in shuffled order, so a pass shows that neither the worker count nor the tile-cache history nor the order can change any
output byte.  Nothing is displayed or summarised from test pixels: only match / mismatch counts.
Writes ``outputs/determinism_check.json``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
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

L = C.L
_CTX = None


def _init(cache_dir: str, scratch: str) -> None:
    global _CTX
    warnings.filterwarnings("ignore")
    _CTX = C.make_context(Path(cache_dir), Path(scratch), max_open=4)


def _work(chunk: list) -> list:
    pidx = _CTX.pidx
    cids = list(chunk)
    sb = L.support_bounds(pidx.loc[cids, "pmw_glon_deg"].to_numpy(float), pidx.loc[cids, "pmw_glat_deg"].to_numpy(float))
    return [(cid, C.build_one(_CTX, cid, (float(sb[0][k]), float(sb[1][k]), float(sb[2][k]), float(sb[3][k]))))
            for k, cid in enumerate(cids)]


def rows_equal(a: dict, b: dict) -> list:
    bad = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if isinstance(x, float) or isinstance(y, float):
            if not (x == y or (x is not None and y is not None and np.isnan(x) and np.isnan(y))):
                bad.append(k)
        elif x != y:
            bad.append(k)
    return bad


def compare_fits(fa: Path, fb: Path) -> dict:
    bad_data, bad_cards = [], []
    with fits.open(fa, memmap=False) as a, fits.open(fb, memmap=False) as b:
        if [h.name for h in a] != [h.name for h in b]:
            return {"names": False, "bad_data": [], "bad_cards": []}
        for ha, hb in zip(a, b):
            if ha.data is not None and (ha.data.shape != hb.data.shape or ha.data.dtype != hb.data.dtype
                                        or ha.data.tobytes() != hb.data.tobytes()):
                bad_data.append(ha.name)
            ca = [(c.keyword, c.value) for c in ha.header.cards if c.keyword != "CHECKSUM"]
            cb = [(c.keyword, c.value) for c in hb.header.cards if c.keyword != "CHECKSUM"]
            if ca != cb:
                bad_cards.append(ha.name)
            if hb.verify_checksum() != 1 or hb.verify_datasum() != 1:
                bad_cards.append(ha.name + ":own_checksum_invalid")
    return {"names": True, "bad_data": bad_data, "bad_cards": bad_cards}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True, help="scratch directory (outside the run)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    out = args.out_dir
    t0 = time.time()
    man = pd.read_csv(out / "cutout_manifest.csv")
    rng = np.random.default_rng(C.SEED_SHEETS)
    ids = [int(c) for c in rng.choice(man.clump_id.to_numpy(), size=args.n, replace=False)]
    sec = man.set_index("clump_id").loc[ids, "section"].value_counts().to_dict()
    scratch = args.scratch / "determinism"
    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "cutouts").mkdir(parents=True)
    order = list(rng.permutation(ids))
    chunks = [[int(c) for c in order[i:i + 5]] for i in range(0, len(order), 5)]
    stored = C.read_jsonl(out / "progress" / "manifest_rows.jsonl")
    ctx = mp.get_context("spawn")
    new_rows = {}
    with ctx.Pool(args.workers, initializer=_init, initargs=(str(args.cache_dir), str(scratch))) as pool:
        for res in pool.imap_unordered(_work, chunks):
            for cid, row in res:
                new_rows[cid] = row
    bad_fits, bad_rows = {}, {}
    for cid in ids:
        cmp_ = compare_fits(C.fits_path(out, cid), C.fits_path(scratch, cid))
        if not cmp_["names"] or cmp_["bad_data"] or cmp_["bad_cards"]:
            bad_fits[cid] = cmp_
        diff = rows_equal(stored[cid], new_rows[cid])
        if diff:
            bad_rows[cid] = diff
    res = {"n_rebuilt": len(ids), "seed": C.SEED_SHEETS, "sections_of_rebuilt_clumps": sec, "workers": args.workers,
           "order": "shuffled, chunks of 5 (production: longitude order, chunks of 40, 9/6/4 workers across restarts)",
           "fits_bit_identical": len(ids) - len(bad_fits), "fits_not_identical": {str(k): v for k, v in bad_fits.items()},
           "manifest_rows_identical": len(ids) - len(bad_rows),
           "manifest_rows_not_identical": {str(k): v for k, v in bad_rows.items()},
           "passed": (not bad_fits and not bad_rows and len(ids) == args.n and sec.get("test", 0) > 0),
           "compared": "all HDU data (bytes), every header card keyword+value incl. DATASUM values (CHECKSUM values excluded: they embed the write time; own checksums verified), manifest row",
           "build_id": C.code_fingerprint(), "elapsed_seconds": round(time.time() - t0, 1)}
    C.atomic_write_json(out / "determinism_check.json", res)
    shutil.rmtree(scratch)
    print(json.dumps({k: v for k, v in res.items() if k != "fits_not_identical"}, indent=1)[:1500])
    if not res["passed"]:
        raise SystemExit("determinism check FAILED")


if __name__ == "__main__":
    main()
