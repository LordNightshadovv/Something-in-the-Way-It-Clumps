#!/usr/bin/env python3
"""Step 2 (pt10, GPU): frozen-CNN feature extraction of ONE exported partition, only the jobs the plan needs.

Wraps ``Runs/2026-11-28_image_probe_v2/scripts/extract_features_v2.py`` (``run_job``: batch 25, strict fp32, parameter-state hash before / after,
official ImageNet weight hashes re-checked before every use) without editing it.  Jobs, from the plan:
  round 3: variant allsub, representation gray, ln none, both networks, field + target, for each plan sample (buffer ``plan['buffer_arcmin']``);
  round 2: variant v1 (round-2 normalisation), gray, ln none, both networks, field + target.
Inputs: ``--export-dir`` = the ``export_v3_2`` directory written by ``01_export_test.py`` (``b0/{S}_X_{variant}.npy``, ``{S}_ellipse.npy``).
Output: ``<out>/features/b0/{S}_{variant}_gray_{net}_none_{field|target}.npy`` (the layout of the round-3 features) and ``<out>/outputs/extraction_summary.json``.

Test mode needs the guards of ``ts_common`` (on pt10, which has no git repository: ``--guard-receipt`` issued on the Mac).  This script names no
partition-specific file: it reads whatever ``--export-dir`` holds.

Dry run (validation): ``--jobs-filter`` limits the jobs; ``--compare-features DIR`` compares the new features, row by row, with an existing
feature directory (the round-3 features of train + validation) on the validation rows (needs that directory's index files via
``--compare-export``) and writes the SHA-256 comparison.
Usage (pt10): ~/astro-probe-20261127/venv/bin/python -I -B 02_extract.py --partition validation --export-dir <export_v3_2> --out <dir> [--samples A] [--nets resnet18 convnext_tiny]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ts_common as ts   # noqa: E402


def plan_jobs(plan: dict) -> list:
    """Extraction jobs of the plan (deduplicated, sorted)."""
    V = ts._v2lib()
    specs = [ts.spec_from_key(e["key"]) for e in ts.expand_image_round3(plan)]
    jobs = V.extraction_jobs([s for s in specs if s.family == "cnn"])
    have = {(j["sample"], j["buffer"], j["variant"], j["rep"], j["net"]) for j in jobs}
    for e in ts.expand_image_round2(plan):
        p = e["key"].split("__")                       # {S}__{net}__{featset}__none__{task}  (brightness keys need no extraction)
        if p[1] in ("resnet18", "convnext_tiny"):
            k = (p[0], int(plan["buffer_arcmin"]), "v1", "gray", p[1])
            if k not in have:
                have.add(k)
                jobs.append({"sample": k[0], "buffer": k[1], "variant": k[2], "rep": k[3], "net": k[4], "ln_modes": ["none"]})
    return sorted(jobs, key=lambda j: (j["sample"], j["variant"], j["net"]))


def file_sha(p) -> str:
    return ts.sha256_file(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ts.add_common_args(ap)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--samples", nargs="+", default=None, help="dry run: restrict the jobs (test mode: refused)")
    ap.add_argument("--variants", nargs="+", default=None, help="dry run: restrict the jobs (test mode: refused)")
    ap.add_argument("--nets", nargs="+", default=None, help="dry run: restrict the jobs (test mode: refused)")
    ap.add_argument("--list-jobs", action="store_true")
    ap.add_argument("--compare-features", type=Path, default=None, help="dry run: existing feature dir (b0/...) to compare on the rows of --compare-export")
    ap.add_argument("--compare-export", type=Path, default=None, help="dry run: export dir of the existing features (index csv with a partition column)")
    a = ap.parse_args()
    ctx = ts.start(a, "02_extract")
    if ctx.is_test and (a.samples or a.variants or a.nets or a.compare_features):
        raise ts.TestRefused("test mode runs every job of the plan: --samples/--variants/--nets/--compare-features are dry-run options")
    jobs = [j for j in plan_jobs(ctx.plan) if (not a.samples or j["sample"] in a.samples) and (not a.variants or j["variant"] in a.variants)
            and (not a.nets or j["net"] in a.nets)]
    print(f"{len(jobs)} jobs: " + ", ".join(f"{j['sample']}/{j['variant']}/{j['net']}" for j in jobs), flush=True)
    if a.list_jobs:
        return
    os.environ["PROBE_WORK_V2"] = str(ctx.out)
    sys.path.insert(0, str(ts.IMG_V2 / "scripts"))
    import torch                                    # noqa: E402
    import extract_features_v2 as EF                 # noqa: E402
    import probe_torch_v2 as PT                      # noqa: E402
    EF.EXPORT, EF.FEAT, EF.OUT = a.export_dir, ctx.out / "features", ctx.out / "outputs"
    EF.FEAT.mkdir(parents=True, exist_ok=True)
    EF.OUT.mkdir(parents=True, exist_ok=True)
    flags = PT.set_strict_fp32()
    device = torch.device("cuda")
    summary = {"_env": {"torch": torch.__version__, "device": torch.cuda.get_device_name(0), "flags": flags, "batch_clumps": EF.BATCH,
                        "started": time.strftime("%Y-%m-%d %H:%M:%S %z")}}
    t0 = time.time()
    for j in jobs:
        EF.run_job(j, device, summary)
    cmp = {}
    if a.compare_features is not None:
        import pandas as pd
        for j in jobs:
            ix = pd.read_csv(a.compare_export / f"b{j['buffer']}" / f"{j['sample']}_index.csv")
            m = (ix.partition == ctx.partition).to_numpy()
            for part in ("field", "target"):
                name = f"b{j['buffer']}/{j['sample']}_{j['variant']}_{j['rep']}_{j['net']}_none_{part}.npy"
                new, old = np.load(EF.FEAT / name), np.load(a.compare_features / name, mmap_mode="r")
                old = np.asarray(old[m])
                cmp[name] = {"n": int(len(new)), "shape_equal": new.shape == old.shape, "bit_identical": bool(new.shape == old.shape and np.array_equal(new, old)),
                             "sha256_new_rows": hashlib.sha256(np.ascontiguousarray(new).tobytes()).hexdigest(),
                             "sha256_old_rows": hashlib.sha256(np.ascontiguousarray(old).tobytes()).hexdigest(),
                             "max_abs_diff": float(np.max(np.abs(new.astype(np.float64) - old.astype(np.float64)))) if new.shape == old.shape else None}
                print(name, cmp[name]["bit_identical"], cmp[name]["max_abs_diff"], flush=True)
    ctx.hash_input("export_manifest", a.export_dir.parent / "export_manifest.json") if (a.export_dir.parent / "export_manifest.json").exists() else None
    ctx.write_json("extraction_summary.json", {"jobs": jobs, "per_job": summary, "feature_comparison_with_existing": cmp, "seconds": round(time.time() - t0, 1),
                                               "feature_files": {str(p.relative_to(ctx.out)): file_sha(p) for p in sorted((ctx.out / "features").glob("b*/*.npy"))}})
    print("done", flush=True)


if __name__ == "__main__":
    main()
