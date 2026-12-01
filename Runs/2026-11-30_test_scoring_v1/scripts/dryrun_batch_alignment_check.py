#!/usr/bin/env python3
"""Dry-run diagnostic (pt10, validation / train rows only): are the round-3 features reproducible bit for bit when the SAME rows are extracted
in the SAME batches?  Takes rows ``[start:]`` of the existing round-3 export (start a multiple of the batch size 25, so the batch boundaries
of the original extraction are reproduced), extracts them with ``extract_features_v2.run_job`` and compares with the existing features.
Needed because a validation-only export has different batch boundaries than the train + validation extraction (offset 10815 = 15 mod 25).
Usage: python -I -B dryrun_batch_alignment_check.py --export <existing export> --features <existing features> --out <dir> [--start 10800] [--sample A] [--net convnext_tiny]"""
import argparse, json, os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ts_common as ts
ap = argparse.ArgumentParser()
ap.add_argument("--export", type=Path, required=True); ap.add_argument("--features", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--start", type=int, default=10800); ap.add_argument("--sample", default="A"); ap.add_argument("--nets", nargs="+", default=["convnext_tiny", "resnet18"])
ap.add_argument("--variant", default="allsub"); ap.add_argument("--stop", type=int, default=None)
a = ap.parse_args()
assert a.start % 25 == 0
os.environ["PROBE_WORK_V2"] = str(a.out)
sys.path.insert(0, str(ts.IMG_V2 / "scripts"))
import torch, extract_features_v2 as EF, probe_torch_v2 as PT
d = a.out / "export" / "b0"; d.mkdir(parents=True, exist_ok=True)
X = np.load(a.export / "b0" / f"{a.sample}_X_{a.variant}.npy", mmap_mode="r"); E = np.load(a.export / "b0" / f"{a.sample}_ellipse.npy", mmap_mode="r")
stop = a.stop or len(X)
np.save(d / f"{a.sample}_X_{a.variant}.npy", np.asarray(X[a.start:stop])); np.save(d / f"{a.sample}_ellipse.npy", np.asarray(E[a.start:stop]))
EF.EXPORT, EF.FEAT, EF.OUT = a.out / "export", a.out / "features", a.out / "outputs"
EF.FEAT.mkdir(parents=True, exist_ok=True); EF.OUT.mkdir(parents=True, exist_ok=True)
PT.set_strict_fp32(); dev = torch.device("cuda"); res = {}
for net in a.nets:
    job = {"sample": a.sample, "buffer": 0, "variant": a.variant, "rep": "gray", "net": net, "ln_modes": ["none"]}
    EF.run_job(job, dev, {})
    for part in ("field", "target"):
        name = f"b0/{a.sample}_{a.variant}_gray_{net}_none_{part}.npy"
        new, old = np.load(EF.FEAT / name), np.asarray(np.load(a.features / name, mmap_mode="r")[a.start:stop])
        res[name] = {"n": int(len(new)), "bit_identical": bool(np.array_equal(new, old)), "max_abs_diff": float(np.max(np.abs(new.astype(np.float64) - old.astype(np.float64))))}
        print(name, res[name], flush=True)
(a.out / "batch_alignment_check.json").write_text(json.dumps({"start": a.start, "stop": stop, "results": res}, indent=1))
