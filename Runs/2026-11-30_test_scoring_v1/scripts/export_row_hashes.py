#!/usr/bin/env python3
"""Row-subset hashes of an export directory (dry-run comparison of a partition-only export with the train+validation export on pt10).
For every file of ``<export>/b0``: SHA-256 of the rows whose index partition equals ``--select`` (arrays: the raw bytes of the selected rows;
csv files: their csv text).  Run on both machines and diff the JSON.  Numpy / pandas only."""
import argparse, hashlib, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument("--export", type=Path, required=True)
ap.add_argument("--select", default="validation")
ap.add_argument("--samples", nargs="+", default=["A", "B"])
ap.add_argument("--buffer", type=int, default=0)
ap.add_argument("--out", type=Path, default=None)
a = ap.parse_args()
d = a.export / f"b{a.buffer}"
res = {}
for S in a.samples:
    ix = pd.read_csv(d / f"{S}_index.csv")
    m = (ix.partition == a.select).to_numpy()
    for f in sorted(d.glob(f"{S}_*")):
        if f.suffix == ".npy":
            arr = np.load(f, mmap_mode="r")
            h = hashlib.sha256()
            for s0 in range(0, len(arr), 512):
                h.update(np.ascontiguousarray(arr[s0:s0 + 512][m[s0:s0 + 512]]).tobytes())
            res[f.name] = {"sha256_selected_rows": h.hexdigest(), "n": int(m.sum()), "dtype": str(arr.dtype), "shape_tail": list(arr.shape[1:])}
        elif f.suffix == ".csv":
            df = pd.read_csv(f)[m].reset_index(drop=True)
            res[f.name] = {"sha256_selected_rows": hashlib.sha256(df.to_csv(index=False, float_format="%.17g").encode()).hexdigest(), "n": int(len(df))}
txt = json.dumps(res, indent=1, sort_keys=True)
if a.out:
    a.out.write_text(txt)
print(txt if not a.out else f"wrote {a.out} ({len(res)} files)")
