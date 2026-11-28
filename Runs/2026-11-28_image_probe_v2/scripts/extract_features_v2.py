#!/usr/bin/env python3
"""Frozen-network feature extraction on pt10 (restartable).  NOT RUN in the 2026-11-28 session (needs torch + the GPU).

For every job of the chosen tiers of ``configs/rerun_config.json`` -- (sample, buffer, variant, representation, network) --
every train + validation clump of the export (``export/b{buffer}/{S}_X_{variant}.npy``) goes through the frozen network:
field features (n, k, C) and ellipse-weighted target features (n, k, C), float32, for each ConvNeXt LayerNorm mode the config
needs (one forward pass serves all modes).  Shards of 1,000 clumps are written atomically and skipped on restart.

Batch = 25 clumps, as v1 (so batch boundaries and therefore the floating-point results of a rerun of v1's configuration are
comparable).  Before and after each job the SHA-256 of all parameters and buffers is compared.  Weights: the files recorded by
``fetch_weights.py`` of image probe v1 (``PROBE_WEIGHTS_JSON``), re-hashed and compared with the pinned FULL SHA-256 of the
official torchvision IMAGENET1K_V1 files (S2) before every use.

Environment: ``PROBE_WORK_V2`` (default ~/astro-probe-20261128; holds ``export/``, ``features/``, ``outputs/``),
``PROBE_WEIGHTS_JSON`` (default ~/astro-probe-20261127/outputs/weights_hashes.json).
Usage: python -I extract_features_v2.py --config configs/rerun_config.json [--tiers core ln_ablation ...] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib_v1 as PL          # noqa: E402
import repr_plans as RP            # noqa: E402
import v2_lib as V                 # noqa: E402

WORK = Path(os.environ.get("PROBE_WORK_V2", Path.home() / "astro-probe-20261128"))
WEIGHTS_JSON = Path(os.environ.get("PROBE_WEIGHTS_JSON", Path.home() / "astro-probe-20261127/outputs/weights_hashes.json"))
EXPORT = WORK / "export"
FEAT = WORK / "features"
OUT = WORK / "outputs"
BATCH = 25
SHARD = 1000
# full SHA-256 of the official torchvision IMAGENET1K_V1 files (recorded by image probe v1, outputs/weights_hashes.json)
WEIGHT_SHA256 = {"resnet18": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
                 "convnext_tiny": "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_weights(net: str):
    import torch
    rec = json.loads(WEIGHTS_JSON.read_text())[net]
    p = Path(rec["file"])
    sha = PL.sha256_file(p)
    if sha != WEIGHT_SHA256[net]:
        raise RuntimeError(f"weights file {p} has SHA-256 {sha}, expected the official {WEIGHT_SHA256[net]}")
    return torch.load(p, map_location="cpu", weights_only=True)


def nvidia_smi_mem() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                                       text=True, timeout=20).strip()
    except Exception as e:  # pragma: no cover
        return f"unavailable: {e}"


def feature_path(job: dict, mode: str, part: str) -> Path:
    return FEAT / f"b{job['buffer']}" / f"{job['sample']}_{job['variant']}_{job['rep']}_{job['net']}_{mode}_{part}.npy"


def shard_ok(path: Path, n_rows: int, modes) -> bool:
    try:
        z = np.load(path)
        return z["seconds"].shape == () and all(z[f"field_{m}"].shape[0] == n_rows for m in modes) \
            and all(f"target_{m}" in z.files for m in modes)
    except Exception:
        return False


def run_job(job: dict, device, summary: dict) -> None:
    import torch
    import probe_torch_v2 as PT
    key = f"b{job['buffer']}_{job['sample']}_{job['variant']}_{job['rep']}_{job['net']}"
    modes = job["ln_modes"]
    if all(feature_path(job, m, p).exists() for m in modes for p in ("field", "target")):
        log(key, "all outputs present, skipped")
        return
    sdir = FEAT / "shards" / key
    sdir.mkdir(parents=True, exist_ok=True)
    edir = EXPORT / f"b{job['buffer']}"
    X = np.load(edir / f"{job['sample']}_X_{job['variant']}.npy", mmap_mode="r")
    E = np.load(edir / f"{job['sample']}_ellipse.npy", mmap_mode="r")
    n = X.shape[0]
    n_shards = (n + SHARD - 1) // SHARD
    model = PT.build_backbone(job["net"], load_weights(job["net"])).to(device)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    h0 = PT.state_hash(model)
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    for k in range(n_shards):
        f = sdir / f"shard_{k:04d}.npz"
        lo, hi = k * SHARD, min(n, (k + 1) * SHARD)
        if f.exists():
            if shard_ok(f, hi - lo, modes):
                log(f"{key} shard {k + 1}/{n_shards} present, skipped")
                continue
            f.unlink()
        acc = {m: ([], []) for m in modes}
        t0 = time.time()
        for b0 in range(lo, hi, BATCH):
            b1 = min(hi, b0 + BATCH)
            w = PL.ellipse_cell_weights(np.asarray(E[b0:b1]))
            res = PT.extract_v2(job["net"], model, np.asarray(X[b0:b1]), w, job["rep"], device, modes)
            for m in modes:
                acc[m][0].append(res[m][0])
                acc[m][1].append(res[m][1])
        torch.cuda.synchronize()
        dt = time.time() - t0
        arrs = {}
        for m in modes:
            arrs[f"field_{m}"] = np.concatenate(acc[m][0])
            arrs[f"target_{m}"] = np.concatenate(acc[m][1])
        tmp = sdir / f"shard_{k:04d}.tmp.npz"
        np.savez(tmp, seconds=np.array(dt), **arrs)
        os.replace(tmp, f)
        log(f"{key} shard {k + 1}/{n_shards} {hi - lo} clumps {dt:.1f}s")
    h1 = PT.state_hash(model)
    assert h0 == h1, "model parameters changed"
    kimg = RP.n_images(job["rep"])
    for m in modes:
        field = np.concatenate([np.load(sdir / f"shard_{k:04d}.npz")[f"field_{m}"] for k in range(n_shards)])
        target = np.concatenate([np.load(sdir / f"shard_{k:04d}.npz")[f"target_{m}"] for k in range(n_shards)])
        assert field.shape == (n, kimg, PT.FEATURE_DIM[job["net"]]) and field.dtype == np.float32, field.shape
        assert np.isfinite(field).all() and np.isfinite(target).all()
        feature_path(job, m, "field").parent.mkdir(parents=True, exist_ok=True)
        np.save(feature_path(job, m, "field"), field)
        np.save(feature_path(job, m, "target"), target)
    summary[key] = {"job": job, "n_clumps": int(n), "images_per_clump": int(kimg),
                    "seconds_wall_this_run": round(time.time() - t_start, 1),
                    "peak_gpu_memory_allocated_MiB": round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1),
                    "nvidia_smi_memory_used_total": nvidia_smi_mem(),
                    "param_state_sha256_before": h0, "param_state_sha256_after": h1, "params_unchanged": h0 == h1,
                    "model_in_eval_mode": not model.training,
                    "x_sha256": PL.sha256_file(edir / f"{job['sample']}_X_{job['variant']}.npy"),
                    "feature_sha256": {f"{m}_{p}": PL.sha256_file(feature_path(job, m, p)) for m in modes for p in ("field", "target")}}
    log(key, "done")
    del model
    torch.cuda.empty_cache()


def select_jobs(cfg: dict, a) -> list:
    specs = V.enumerate_specs(cfg, a.tiers)
    jobs = V.extraction_jobs(specs)
    def ok(j):
        return ((not a.samples or j["sample"] in a.samples) and (not a.buffers or j["buffer"] in a.buffers)
                and (not a.variants or j["variant"] in a.variants) and (not a.reps or j["rep"] in a.reps)
                and (not a.nets or j["net"] in a.nets))
    return [j for j in jobs if ok(j)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=HERE.parent / "configs/rerun_config.json")
    ap.add_argument("--tiers", nargs="+", default=None)
    ap.add_argument("--samples", nargs="+", default=None)
    ap.add_argument("--buffers", nargs="+", type=int, default=None)
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--reps", nargs="+", default=None)
    ap.add_argument("--nets", nargs="+", default=None)
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and exit (no torch needed)")
    a = ap.parse_args()
    cfg = V.load_config(a.config)
    jobs = select_jobs(cfg, a)
    if a.dry_run:
        for j in jobs:
            print(json.dumps(j))
        print(len(jobs), "jobs")
        return
    import torch
    import probe_torch_v2 as PT
    FEAT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    flags = PT.set_strict_fp32()
    device = torch.device("cuda")
    summ_path = OUT / "extraction_summary_v2.json"
    summary = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    summary["_env"] = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0), "flags": flags,
                       "batch_clumps": BATCH, "shard": SHARD, "started": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    for j in jobs:
        run_job(j, device, summary)
        summ_path.write_text(json.dumps(summary, indent=2))
    log("all done")


if __name__ == "__main__":
    main()
