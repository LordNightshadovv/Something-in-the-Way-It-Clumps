#!/usr/bin/env python3
"""Shared helpers of the issue-A3 diagnostics: task rows (train / validation of the export), feature matrices, per-config statistics.

Read-only diagnostic of issue A3 (2026-11-29), run on pt10 with the probe venv; reads the round-3 export (ids, labels) and features
of PROBE_WORK_V2 (default ~/astro-probe-20261128), TRAIN AND VALIDATION ROWS ONLY (the export holds no held-out clump).
Not a script to run by itself.
"""
import os, sys, numpy as np, pandas as pd, json
from pathlib import Path
W = Path(os.environ.get("PROBE_WORK_V2", Path.home()/"astro-probe-20261128"))
def rows(task, sample="B", buf=0):
    d = W/"export"/f"b{buf}"
    ix = pd.read_csv(d/f"{sample}_index.csv"); lab = pd.read_csv(d/f"{sample}_labels.csv")
    elig = lab[f"eligible_{task}"].to_numpy(bool) & lab[task].notna().to_numpy()
    tr = np.flatnonzero((ix.partition=="train").to_numpy() & elig)
    va = np.flatnonzero((ix.partition=="validation").to_numpy() & elig)
    return ix, tr, va, lab[task].to_numpy(float)
def load(variant, rep, net, sample="B", buf=0):
    base = W/"features"/f"b{buf}"
    f = np.load(base/f"{sample}_{variant}_{rep}_{net}_none_field.npy")
    t = np.load(base/f"{sample}_{variant}_{rep}_{net}_none_target.npy")
    n = f.shape[0]
    return np.concatenate([f.reshape(n,-1), t.reshape(n,-1)], axis=1)
def report(variant, rep, net, task):
    ix, tr, va, y = rows(task)
    F = load(variant, rep, net)
    Ftr, Fva = F[tr].astype(np.float64), F[va].astype(np.float64)
    mu = Ftr.mean(0); sd = Ftr.std(0); sdu = np.where(sd>0, sd, 1.0)
    ztr = (Ftr-mu)/sdu; zva = (Fva-mu)/sdu
    allF = F[np.concatenate([tr,va])]
    out = dict(variant=variant, rep=rep, net=net, task=task, shape=F.shape, ntr=len(tr), nva=len(va),
        nan=int(np.isnan(F).sum()), inf=int(np.isinf(F).sum()),
        fmin=float(F.min()), fmax=float(F.max()), fmean=float(F.mean()),
        n_sd0=int((sd==0).sum()), n_sd_lt_1e3=int((sd<1e-3).sum()), n_sd_lt_1e2=int((sd<1e-2).sum()), min_sd_pos=float(sd[sd>0].min()),
        ztr_absmax=float(np.abs(ztr).max()), zva_absmax=float(np.abs(zva).max()),
        zva_n_gt10=int((np.abs(zva)>10).sum()), zva_n_gt100=int((np.abs(zva)>100).sum()), zva_n_gt1000=int((np.abs(zva)>1000).sum()),
        ztr_n_gt10=int((np.abs(ztr)>10).sum()),
        zva_rownorm_max=float(np.sqrt((zva**2).sum(1)).max()), zva_rownorm_med=float(np.median(np.sqrt((zva**2).sum(1)))),
        ztr_rownorm_max=float(np.sqrt((ztr**2).sum(1)).max()), ztr_rownorm_med=float(np.median(np.sqrt((ztr**2).sum(1)))))
    return out, (tr, va, ix, mu, sd, ztr, zva)
def main():
    rows_out=[]
    for variant, rep, net in [("v1","gray_imagenet","resnet18"),("allsub","gray_imagenet","resnet18"),("v1","gray","resnet18"),("v1","gray_clip","resnet18"),
                              ("v1","rgb2_imagenet","resnet18"),("v1","gray_imagenet","convnext_tiny"),("allsub","gray","resnet18"),("v1","rgb2","resnet18")]:
        for task in ["binary_class"]:
            o,_ = report(variant, rep, net, task)
            rows_out.append(o)
    df = pd.DataFrame(rows_out)
    pd.set_option('display.width',300); pd.set_option('display.max_columns',60)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
