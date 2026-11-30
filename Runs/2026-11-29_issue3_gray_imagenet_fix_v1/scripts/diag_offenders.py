#!/usr/bin/env python3
"""The validation clumps and feature columns that carry the huge z-scores (v1 / gray_imagenet / ResNet-18 and two neighbours; binary class).

Read-only diagnostic of issue A3 (2026-11-29), run on pt10 with the probe venv; reads the round-3 export (ids, labels) and features
of PROBE_WORK_V2 (default ~/astro-probe-20261128), TRAIN AND VALIDATION ROWS ONLY (the export holds no held-out clump).
Prints a table; run with the probe venv.
"""
import numpy as np, pandas as pd
from diag_common import *
pd.set_option('display.width',300); pd.set_option('display.max_columns',60)
for variant, rep, net, task in [("v1","gray_imagenet","resnet18","binary_class"),("v1","gray","resnet18","binary_class"),("allsub","gray_imagenet","resnet18","binary_class")]:
    o,(tr,va,ix,mu,sd,ztr,zva) = report(variant, rep, net, task)
    F = load(variant, rep, net).astype(np.float64)
    print("=====", variant, rep, net, task)
    # offenders: |zva|>100
    ii, jj = np.nonzero(np.abs(zva)>100)
    recs=[]
    for i,j in zip(ii,jj):
        col = F[tr, j]
        recs.append(dict(val_pos=i, clump_id=int(ix.clump_id.iloc[va[i]]), feat=j, band=(j%2560)//512, part=("field" if j<2560 else "target"), ch=j%512, raw=F[va[i],j], train_mu=mu[j], train_sd=sd[j],
                         n_train_nonzero=int((col>0).sum()), train_max=col.max(), z=zva[i,j]))
    print(pd.DataFrame(recs).sort_values('z', key=abs, ascending=False).head(30).to_string())
    # per-feature: how many near-dead (sd<1e-3) features, and how many have |z_va| > 50 among them
    dead = np.flatnonzero(sd<1e-3)
    nz = np.array([(F[tr,j]>0).sum() for j in dead])
    print("n features with train sd<1e-3:", len(dead), " n_train_nonzero distribution:", np.bincount(nz)[:10] if len(nz) else None)
    print("val rows with any nonzero in those:", int((F[va][:,dead]>0).any(1).sum()))
