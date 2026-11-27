#!/usr/bin/env python3
"""GPU feature determinism check on pt10 (after extraction).  Plan sanity test: rerun 200 clumps.

For each sample (B, A) and network, 200 clumps = 8 randomly chosen production batches of 25 clumps (seed 20261127),
recomputed (a) with the identical batch composition as in production, (b) with batches of 7 clumps (different
composition: shows batch invariance).  Compared with the saved production features: maximum absolute difference, maximum
relative to the feature scale, fraction of bit-identical values.
"""
from __future__ import annotations

import json
import os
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
from extract_features import BATCH, EXPORT, FEAT, OUT, load_weights   # noqa: E402

SEED = 20261127


def stats(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    scale = float(np.abs(a).max())
    return {"max_abs_diff": float(d.max()), "max_abs_diff_over_max_abs_feature": float(d.max() / scale),
            "frac_bit_identical": float(np.mean(a == b)), "n_values": int(a.size), "feature_max_abs": scale}


def main() -> None:
    flags = PT.set_strict_fp32()
    dev = torch.device("cuda")
    res = {"seed": SEED, "flags": flags, "device": torch.cuda.get_device_name(0), "when": time.strftime("%Y-%m-%d %H:%M:%S %z"),
           "production_batch_clumps": BATCH, "n_clumps_per_case": 200}
    for sample in ("B", "A"):
        X = np.load(EXPORT / f"{sample}_X.npy", mmap_mode="r")
        E = np.load(EXPORT / f"{sample}_ellipse.npy", mmap_mode="r")
        n = X.shape[0]
        rng = np.random.default_rng(SEED)
        n_full = n // BATCH
        starts = np.sort(rng.choice(n_full, size=8, replace=False)) * BATCH
        idx = np.concatenate([np.arange(s, s + BATCH) for s in starts])
        assert len(idx) == 200
        for net in PT.NETS:
            model = PT.build_backbone(net, load_weights(net)).to(dev)
            h0 = PT.state_hash(model)
            fld = np.load(FEAT / f"{sample}_{net}_field.npy", mmap_mode="r")
            tgt = np.load(FEAT / f"{sample}_{net}_target.npy", mmap_mode="r")
            prod_f, prod_t = np.asarray(fld[idx]), np.asarray(tgt[idx])
            # (a) identical batch composition
            fa, ta = [], []
            for s in starts:
                f, t = PT.extract(net, model, np.asarray(X[s:s + BATCH]), PL.ellipse_cell_weights(np.asarray(E[s:s + BATCH])), dev)
                fa.append(f)
                ta.append(t)
            fa, ta = np.concatenate(fa), np.concatenate(ta)
            # (b) other batch composition (7 clumps per batch)
            fb, tb = [], []
            for b0 in range(0, 200, 7):
                ii = idx[b0:b0 + 7]
                f, t = PT.extract(net, model, np.asarray(X[ii]), PL.ellipse_cell_weights(np.asarray(E[ii])), dev)
                fb.append(f)
                tb.append(t)
            fb, tb = np.concatenate(fb), np.concatenate(tb)
            assert PT.state_hash(model) == h0
            res[f"{sample}_{net}"] = {
                "same_batches_field": stats(prod_f, fa), "same_batches_target": stats(prod_t, ta),
                "batches_of_7_field": stats(prod_f, fb), "batches_of_7_target": stats(prod_t, tb)}
            print(sample, net, json.dumps(res[f"{sample}_{net}"]), flush=True)
            del model
            torch.cuda.empty_cache()
    (OUT / "determinism_gpu.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
