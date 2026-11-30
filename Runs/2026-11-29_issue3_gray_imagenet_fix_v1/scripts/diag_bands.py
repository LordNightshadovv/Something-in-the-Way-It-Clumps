#!/usr/bin/env python3
"""Near-dead columns by band and part (field / target) for the gray_imagenet and neighbouring ResNet-18 representations.

Read-only diagnostic of issue A3 (2026-11-29), run on pt10 with the probe venv; reads the round-3 export (ids, labels) and features
of PROBE_WORK_V2 (default ~/astro-probe-20261128), TRAIN AND VALIDATION ROWS ONLY (the export holds no held-out clump).
Prints a table.
"""
import numpy as np, pandas as pd
from diag_common import W, rows, load
pd.set_option('display.width',300)
ix, tr, va, y = rows("binary_class")
out=[]
for variant, rep in [("v1","gray_imagenet"),("allsub","gray_imagenet"),("v1","gray"),("allsub","gray"),("v1","gray_clip"),("nosub","gray")]:
    F = load(variant, rep, "resnet18")[tr].astype(np.float64)
    sd = F.std(0); nz = (F>0).mean(0)
    for part in ("field","target"):
        for b,bn in enumerate((70,160,250,350,500)):
            j0 = (0 if part=="field" else 2560) + b*512
            s = sd[j0:j0+512]; z=nz[j0:j0+512]
            out.append(dict(variant=variant, rep=rep, part=part, band=bn, n_sd_lt_1e3=int((s<1e-3).sum()), n_sd_lt_1e2=int((s<1e-2).sum()), median_sd=np.median(s), frac_nonzero_mean=z.mean(), n_nz_lt_1pct=int((z<0.01).sum())))
d=pd.DataFrame(out)
print(d.to_string())
# mean pooled activation by band: mean across clumps and channels
for variant, rep in [("v1","gray_imagenet"),("allsub","gray_imagenet")]:
    F = load(variant, rep, "resnet18")[tr].astype(np.float64).reshape(len(tr), 2, 5, 512)
    print(variant, rep, "mean activation [field/target x band]:\n", F.mean((0,3)).round(3))
