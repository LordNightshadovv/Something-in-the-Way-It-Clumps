#!/usr/bin/env python3
"""Causal tests on the anomalous configuration: leave the offending clumps out of the evaluation, drop near-dead columns, floor the sd, clip z.

Read-only diagnostic of issue A3 (2026-11-29), run on pt10 with the probe venv; reads the round-3 export (ids, labels) and features
of PROBE_WORK_V2 (default ~/astro-probe-20261128), TRAIN AND VALIDATION ROWS ONLY (the export holds no held-out clump).
Prints validation log-loss curves over the 19-value penalty grid; uses the ORIGINAL fit code by path (PROBE_ORIG_SCRIPTS).
"""
import sys, os, numpy as np, pandas as pd, time
sys.path.insert(0, os.environ.get("PROBE_ORIG_SCRIPTS", os.path.expanduser("~/astro-probe-20261128/scripts")))
from diag_common import W, rows, load
import fit_probe_v2 as FP, v2_lib as V
import probe_lib_v1 as PL
task = "binary_class"; variant, rep, net = "v1","gray_imagenet","resnet18"
ix, tr, va, y = rows(task)
F = load(variant, rep, net)
Ftr, Fva = F[tr].astype(np.float64), F[va].astype(np.float64)
ytr, yva = y[tr], y[va]
cid = ix.clump_id.to_numpy()[va]
kind = V.TASK_KIND[task]; grid = V.penalty_grid(False)
mu = Ftr.mean(0); sd = Ftr.std(0)
def run(Xtr, Xva, label, keep=None):
    res = [FP.fit_predict_model(kind, lam, len(ytr), Xtr, ytr, Xva, 1000, 1e-4) for lam in grid]
    ll = []
    for lam,(pv,pt,nit,conv,sec,c,b) in zip(grid,res):
        ll.append(PL.log_loss(yva[keep] if keep is not None else yva, (pv[keep] if keep is not None else pv)))
    print(f"{label:55s}", " ".join(f"{v:.3f}" for v in ll), f"| best {min(ll):.4f} @ {grid[int(np.argmin(ll))]:.1e}", flush=True)
    return res
print("grid:", " ".join(f"{l:.0e}" for l in grid))
def std(floor=None, drop=None, clipz=None, sdmin=None):
    s = np.where(sd>0, sd, 1.0)
    if floor is not None: s = np.maximum(s, floor*np.median(sd))
    ztr = (Ftr-mu)/s; zva=(Fva-mu)/s
    if drop is not None:
        k = np.flatnonzero(drop); ztr=ztr[:,k]; zva=zva[:,k]
    if clipz is not None:
        ztr=np.clip(ztr,-clipz,clipz); zva=np.clip(zva,-clipz,clipz)
    return ztr, zva
print("median sd", np.median(sd), "mean sd", sd.mean())
base = run(*std(), "original standardisation")
# causal test A: leave out the top offending validation clumps from the evaluation only
ztr,zva = std()
rn = np.sqrt((zva**2).sum(1)); order = np.argsort(-rn)
print("top validation row norms:", [(int(cid[i]), round(float(rn[i]),0)) for i in order[:8]], " median", np.median(rn))
for k in (1,3,10):
    keep = np.ones(len(yva),bool); keep[order[:k]] = False
    # reuse predictions of baseline fits
    ll=[PL.log_loss(yva[keep], res[0][keep]) for res in base]
    print(f"{'original fits, evaluated without top-%d norm rows'%k:55s}", " ".join(f"{v:.3f}" for v in ll), f"| best {min(ll):.4f} @ {grid[int(np.argmin(ll))]:.1e}")
# test B: remove near-dead columns
for thr in (1e-3, 1e-2):
    run(*std(drop=sd>=thr), f"drop columns with train sd < {thr:g} ({int((sd<thr).sum())} cols)")
for f in (0.001, 0.01, 0.1):
    run(*std(floor=f), f"sd floor = {f} x median sd")
for c in (5, 10):
    run(*std(clipz=c), f"z clipped to +-{c}")
run(*std(floor=0.01, clipz=10), "floor 0.01 x med + clip 10")
