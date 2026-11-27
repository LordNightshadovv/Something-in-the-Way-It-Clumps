#!/usr/bin/env python3
"""Frozen-network feature extraction on pt10 (restartable).  Plan: Policies/image_probe_plan_v1.md.

For each sample (B, A) and network (resnet18, convnext_tiny): every train + validation clump of the export, five bands,
-> field features (n, 5, C) and ellipse-weighted target features (n, 5, C), float32.  Shards of 1,000 clumps are written
atomically (tmp + rename) and skipped on restart; the assembled files are features/{S}_{net}_{field,target}.npy.

Batch = 25 clumps (125 images).  Shard size 1,000 = 40 batches, so batch boundaries are the same in every run.
Before and after each (sample, network) the SHA-256 of all parameters and buffers is compared.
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
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as PL          # noqa: E402
import probe_torch as PT        # noqa: E402

WORK = Path(os.environ.get("PROBE_WORK", Path.home() / "astro-probe-20261127"))
EXPORT = WORK / "export"
FEAT = WORK / "features"
OUT = WORK / "outputs"
BATCH = 25
SHARD = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_weights(net: str) -> dict:
    rec = json.loads((OUT / "weights_hashes.json").read_text())[net]
    p = Path(rec["file"])
    sha = PL.sha256_file(p)
    assert sha == rec["sha256"] and sha.startswith(rec["embedded_hash_prefix"]), f"weights file changed: {p}"
    return torch.load(p, map_location="cpu", weights_only=True)


def nvidia_smi_mem() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                                       text=True, timeout=20).strip()
    except Exception as e:  # pragma: no cover
        return f"unavailable: {e}"


def run_one(sample: str, net: str, device, summary: dict) -> None:
    key = f"{sample}_{net}"
    sdir = FEAT / "shards" / key
    sdir.mkdir(parents=True, exist_ok=True)
    X = np.load(EXPORT / f"{sample}_X.npy", mmap_mode="r")
    E = np.load(EXPORT / f"{sample}_ellipse.npy", mmap_mode="r")
    n = X.shape[0]
    n_shards = (n + SHARD - 1) // SHARD
    model = PT.build_backbone(net, load_weights(net)).to(device)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    h0 = PT.state_hash(model)
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    done = 0
    for k in range(n_shards):
        f = sdir / f"shard_{k:04d}.npz"
        lo, hi = k * SHARD, min(n, (k + 1) * SHARD)
        if f.exists():
            try:
                z = np.load(f)
                if z["field"].shape[0] == hi - lo and "seconds" in z.files:
                    done += hi - lo
                    log(f"{key} shard {k + 1}/{n_shards} present, skipped")
                    continue
            except Exception:
                pass
            f.unlink()
        fields, targets = [], []
        t0 = time.time()
        for b0 in range(lo, hi, BATCH):
            b1 = min(hi, b0 + BATCH)
            xb = np.asarray(X[b0:b1])
            w = PL.ellipse_cell_weights(np.asarray(E[b0:b1]))
            fl, tg = PT.extract(net, model, xb, w, device)
            fields.append(fl)
            targets.append(tg)
        torch.cuda.synchronize()
        dt = time.time() - t0
        tmp = sdir / f"shard_{k:04d}.tmp.npz"
        np.savez(tmp, field=np.concatenate(fields), target=np.concatenate(targets), seconds=np.array(dt))
        os.replace(tmp, f)
        done += hi - lo
        log(f"{key} shard {k + 1}/{n_shards} {hi - lo} clumps {dt:.1f}s ({(hi - lo) * 5 / dt:.0f} img/s)")
    h1 = PT.state_hash(model)
    assert h0 == h1, "model parameters changed"
    t_compute = float(sum(float(np.load(sdir / f"shard_{k:04d}.npz")["seconds"]) for k in range(n_shards)))
    # assemble
    field = np.concatenate([np.load(sdir / f"shard_{k:04d}.npz")["field"] for k in range(n_shards)])
    target = np.concatenate([np.load(sdir / f"shard_{k:04d}.npz")["target"] for k in range(n_shards)])
    assert field.shape == (n, 5, PT.FEATURE_DIM[net]) and field.dtype == np.float32
    assert np.isfinite(field).all() and np.isfinite(target).all()
    np.save(FEAT / f"{key}_field.npy", field)
    np.save(FEAT / f"{key}_target.npy", target)
    summary[key] = {
        "n_clumps": int(n), "n_images": int(n * 5), "feature_dim": int(field.shape[2]),
        "seconds_wall_this_run": round(time.time() - t_start, 1), "seconds_compute_all_shards_recorded": round(t_compute, 1),
        "peak_gpu_memory_allocated_MiB": round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1),
        "peak_gpu_memory_reserved_MiB": round(torch.cuda.max_memory_reserved(device) / 2 ** 20, 1),
        "nvidia_smi_memory_used_total": nvidia_smi_mem(),
        "param_state_sha256_before": h0, "param_state_sha256_after": h1, "params_unchanged": h0 == h1,
        "model_in_eval_mode": not model.training,
        "field_sha256": PL.sha256_file(FEAT / f"{key}_field.npy"), "target_sha256": PL.sha256_file(FEAT / f"{key}_target.npy"),
        "field_bytes": (FEAT / f"{key}_field.npy").stat().st_size,
    }
    log(key, json.dumps(summary[key]))
    del model
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", default=["B", "A"])
    ap.add_argument("--nets", nargs="+", default=list(PT.NETS))
    a = ap.parse_args()
    FEAT.mkdir(parents=True, exist_ok=True)
    flags = PT.set_strict_fp32()
    device = torch.device("cuda")
    summ_path = OUT / "extraction_summary.json"
    summary = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    summary["_env"] = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0), "flags": flags,
                       "batch_clumps": BATCH, "shard": SHARD, "started": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    for sample in a.samples:
        for net in a.nets:
            run_one(sample, net, device, summary)
            summ_path.write_text(json.dumps(summary, indent=2))
    log("all done")


if __name__ == "__main__":
    main()
