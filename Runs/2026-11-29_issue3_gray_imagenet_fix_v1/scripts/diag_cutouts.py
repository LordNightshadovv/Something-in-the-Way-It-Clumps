#!/usr/bin/env python3
"""Raw normalised-cutout statistics of the offending clumps against the training distribution (v1 and allsub arrays).

Read-only diagnostic of issue A3 (2026-11-29), run on pt10 with the probe venv; reads the round-3 export (ids, labels) and features
of PROBE_WORK_V2 (default ~/astro-probe-20261128), TRAIN AND VALIDATION ROWS ONLY (the export holds no held-out clump).
Prints a table.
"""
import numpy as np, pandas as pd
from diag_common import *
pd.set_option('display.width',300); pd.set_option('display.max_columns',60)
ix, tr, va, y = rows("binary_class")
trall = np.flatnonzero((ix.partition=="train").to_numpy())
vaall = np.flatnonzero((ix.partition=="validation").to_numpy())
cid = ix.clump_id.to_numpy()
for variant in ["v1","allsub"]:
    X = np.load(W/"export"/"b0"/f"B_X_{variant}.npy", mmap_mode="r")
    print(variant, X.shape, X.dtype)
    # per-clump per-band stats
    sub = np.asarray(X[np.concatenate([tr, va])])   # (n,5,50,50) ~ 2869*12500*4 = 143MB
    ntr = len(tr)
    mn = sub.reshape(len(sub),5,-1).min(2); mx = sub.reshape(len(sub),5,-1).max(2); me = sub.reshape(len(sub),5,-1).mean(2)
    sdv = sub.reshape(len(sub),5,-1).std(2)
    frac_lo = (sub< -3).reshape(len(sub),5,-1).mean(2); frac_hi=(sub>5).reshape(len(sub),5,-1).mean(2)
    for cl in [7831, 6648, 5288, 6623, 8772]:
        k = np.flatnonzero(cid[np.concatenate([tr,va])]==cl)[0]
        print(variant, "clump", cl, "(validation)" if k>=ntr else "(train)")
        print(pd.DataFrame({"min":mn[k],"max":mx[k],"mean":me[k],"std":sdv[k],"frac<-3":frac_lo[k],"frac>5":frac_hi[k],
              "max_pct_in_train":[(mx[:ntr,b]<mx[k,b]).mean() for b in range(5)], "std_pct_in_train":[(sdv[:ntr,b]<sdv[k,b]).mean() for b in range(5)],
              "mean_pct_in_train":[(me[:ntr,b]<me[k,b]).mean() for b in range(5)]}, index=[70,160,250,350,500]).round(3).to_string())
    print("train percentiles of per-clump band mean/std/min/max (1, 50, 99, max):")
    for nm,arr in [("mean",me),("std",sdv),("min",mn),("max",mx)]:
        print(nm, np.round(np.percentile(arr[:ntr],[0.1,1,50,99,99.9],axis=0),2).tolist())
