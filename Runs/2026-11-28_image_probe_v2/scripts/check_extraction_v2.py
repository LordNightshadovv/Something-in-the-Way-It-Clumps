#!/usr/bin/env python3
"""Checks of the round-3 feature extraction (pt10; reads only the extraction outputs, no torch, no held-out data).

Written and run on 2026-11-29 by the Claude Sonnet subagent that ran the round-3 training (see README, "Round 3 training run").

What it does, after ``extract_features_v2.py`` has finished:

  1. every job of the configuration has an entry in ``outputs/extraction_summary_v2.json`` with ``params_unchanged`` true and
     ``model_in_eval_mode`` true (PLAN check 3);
  2. every expected feature file exists, is float32, finite, and has the shape (n_clumps, images_per_clump, feature_dim) of its job;
  3. the SHA-256 of every feature file is recomputed from the disk and compared with the one recorded in the summary;
     ``outputs/features_manifest_v2.csv`` lists every file (path, bytes, shape, SHA-256), and the SHA-256 of that manifest is printed
     (the features stay on pt10: the manifest is what is recorded in the repository);
  4. v1 reproduction: the ``v1``-variant, ``gray``, LayerNorm-``none``, buffer-0 features of samples A and B (both networks) were
     extracted by image probe v1 on 2026-11-27 from the same arrays with the same batching on the same GPU; their SHA-256 are recorded
     in ``Runs/2026-11-27_image_probe_v1/outputs/extraction_summary.json`` (``--v1-summary``) and must be EQUAL (bit-identical features);
  5. optional (``--rerun-summary``): a second, independent extraction of some jobs (a scratch work directory, same code) whose feature
     SHA-256 must equal the first run's (determinism of the extraction across two runs).

Usage (pt10): python -I check_extraction_v2.py --work ~/astro-probe-20261128 --v1-summary V1_extraction_summary.json [--rerun-summary S.json]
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import repr_plans as RP   # noqa: E402
import v2_lib as V        # noqa: E402

FEATURE_DIM = {"resnet18": 512, "convnext_tiny": 768}


def sha256_file(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=HERE.parent / "configs/rerun_config.json")
    ap.add_argument("--v1-summary", type=Path, default=None, help="image probe v1's extraction_summary.json (SHA-256 of its features)")
    ap.add_argument("--rerun-summary", type=Path, default=None, help="extraction_summary_v2.json of an independent second run (scratch work dir)")
    ap.add_argument("--out", type=Path, default=None, help="default: <work>/outputs")
    a = ap.parse_args()
    out = a.out or a.work / "outputs"
    cfg = V.load_config(a.config)
    jobs = V.extraction_jobs(V.enumerate_specs(cfg, None))
    summ = json.loads((a.work / "outputs/extraction_summary_v2.json").read_text())
    rows, problems = [], []
    n_unchanged = 0
    for j in jobs:
        key = f"b{j['buffer']}_{j['sample']}_{j['variant']}_{j['rep']}_{j['net']}"
        r = summ.get(key)
        if r is None:
            problems.append(f"{key}: no entry in the extraction summary")
            continue
        if not (r["params_unchanged"] and r["model_in_eval_mode"] and r["param_state_sha256_before"] == r["param_state_sha256_after"]):
            problems.append(f"{key}: parameters changed or not in eval mode")
        else:
            n_unchanged += 1
        for m in j["ln_modes"]:
            for part in ("field", "target"):
                p = a.work / "features" / f"b{j['buffer']}" / f"{j['sample']}_{j['variant']}_{j['rep']}_{j['net']}_{m}_{part}.npy"
                if not p.exists():
                    problems.append(f"{key}: {p.name} missing")
                    continue
                arr = np.load(p, mmap_mode="r")
                k_img = RP.n_images(j["rep"])
                ok_shape = arr.shape == (r["n_clumps"], r["images_per_clump"], FEATURE_DIM[j["net"]]) and r["images_per_clump"] == k_img
                finite = bool(np.isfinite(np.asarray(arr)).all())
                sha = sha256_file(p)
                rec = r["feature_sha256"][f"{m}_{part}"]
                if not ok_shape or arr.dtype != np.float32 or not finite or sha != rec:
                    problems.append(f"{p.name}: shape {arr.shape} dtype {arr.dtype} finite {finite} sha_equal_to_summary {sha == rec}")
                rows.append({"path": str(p.relative_to(a.work)), "bytes": p.stat().st_size, "shape": "x".join(map(str, arr.shape)), "dtype": str(arr.dtype),
                             "finite": finite, "sha256": sha, "job": key, "ln": m, "part": part})
    # the manifest
    import csv
    mpath = out / "features_manifest_v2.csv"
    with open(mpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["path"]))
    res = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "n_jobs_configured": len(jobs), "n_jobs_in_summary_params_unchanged": n_unchanged,
           "n_feature_files": len(rows), "total_bytes": int(sum(r["bytes"] for r in rows)), "features_manifest_csv": "features_manifest_v2.csv",
           "features_manifest_sha256": sha256_file(mpath), "problems": problems,
           "env_of_extraction": summ.get("_env")}
    # v1 reproduction (bit-identical features)
    if a.v1_summary is not None:
        v1 = json.loads(a.v1_summary.read_text())
        cmp_rows = []
        for S in ("B", "A"):
            for net in ("resnet18", "convnext_tiny"):
                k1, k2 = f"{S}_{net}", f"b0_{S}_v1_gray_{net}"
                if k1 not in v1 or k2 not in summ:
                    continue
                for part in ("field", "target"):
                    h1, h2 = v1[k1][f"{part}_sha256"], summ[k2]["feature_sha256"][f"none_{part}"]
                    cmp_rows.append({"sample": S, "net": net, "part": part, "v1_sha256": h1, "v2_sha256": h2, "equal": h1 == h2,
                                     "n_clumps_v1": v1[k1]["n_clumps"], "n_clumps_v2": summ[k2]["n_clumps"]})
        res["v1_reproduction"] = {"n_compared": len(cmp_rows), "all_equal": all(r["equal"] for r in cmp_rows), "rows": cmp_rows}
        if not res["v1_reproduction"]["all_equal"]:
            problems.append("v1 reproduction: some feature SHA-256 differ from image probe v1's")
    # second independent extraction
    if a.rerun_summary is not None:
        s2 = json.loads(a.rerun_summary.read_text())
        rr = []
        for key, r2 in s2.items():
            if key.startswith("_"):
                continue
            r1 = summ.get(key)
            same = r1 is not None and r1["feature_sha256"] == r2["feature_sha256"]
            rr.append({"job": key, "equal_feature_sha256": same, "files": sorted(r2["feature_sha256"]), "params_unchanged_run2": r2["params_unchanged"]})
        res["rerun_determinism"] = {"n_jobs": len(rr), "all_equal": all(x["equal_feature_sha256"] for x in rr), "rows": rr,
                                    "env_of_second_run": s2.get("_env")}
        if not res["rerun_determinism"]["all_equal"]:
            problems.append("second extraction differs from the first")
    res["ok"] = not problems
    (out / "extraction_checks_v2.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("env_of_extraction",)}, indent=2)[:6000])
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
