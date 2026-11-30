#!/usr/bin/env python3
"""Scan of the probe standardisation over every feature file: near-dead columns and the largest validation z-score.

Read-only diagnostic of issue A3 (2026-11-29), run on pt10 with the probe venv; reads the round-3 export (ids, labels) and features
of PROBE_WORK_V2 (default ~/astro-probe-20261128), TRAIN AND VALIDATION ROWS ONLY (the export holds no held-out clump).
Writes scan_standardisation.csv to the current directory (288 rows: 48 feature pairs x 3 tasks x 2 feature sets).
"""
import numpy as np, pandas as pd, re, sys
from pathlib import Path
from diag_common import W, rows
out=[]
for buf in (0,1,5):
    d = W/"features"/f"b{buf}"
    for f in sorted(d.glob("*_field.npy")):
        m = re.match(r"([AB])_(v1|allsub|nosub)_(.+)_(resnet18|convnext_tiny)_(none|pooled|map)_field\.npy", f.name)
        if not m: print("skip", f.name); continue
        sample, variant, rep, net, ln = m.groups()
        t = d/f.name.replace("_field.npy","_target.npy")
        fl = np.load(f); tg = np.load(t); n = fl.shape[0]
        Fall = np.concatenate([fl.reshape(n,-1), tg.reshape(n,-1)], axis=1)
        half = fl.reshape(n,-1).shape[1]
        for task in ("presence","binary_class","mean_class"):
            ix, tr, va, y = rows(task, sample, buf)
            Ftr = Fall[tr].astype(np.float64); Fva = Fall[va].astype(np.float64)
            mu = Ftr.mean(0); sd = Ftr.std(0); sdu = np.where(sd>0, sd, 1.0)
            zva = (Fva-mu)/sdu
            for featset, sl in (("field", slice(0,half)), ("field_target", slice(0,Fall.shape[1]))):
                z = zva[:, sl]; s = sd[sl]
                absz = np.abs(z)
                rn = np.sqrt((z**2).sum(1))
                out.append(dict(sample=sample, buffer=buf, variant=variant, rep=rep, net=net, ln=ln, featset=featset, task=task, ntr=len(tr), nva=len(va), p=z.shape[1],
                    n_sd0=int((s==0).sum()), n_sd_lt_1e3=int((s<1e-3).sum()), n_sd_lt_1e2=int((s<1e-2).sum()),
                    zva_absmax=float(absz.max()), n_gt100=int((absz>100).sum()), n_gt1000=int((absz>1000).sum()), rows_gt100=int((absz.max(1)>100).sum()),
                    rownorm_max=float(rn.max()), rownorm_med=float(np.median(rn)), rownorm_ratio=float(rn.max()/np.median(rn))))
        print(buf, f.name, flush=True)
pd.DataFrame(out).to_csv("scan_standardisation.csv", index=False)
