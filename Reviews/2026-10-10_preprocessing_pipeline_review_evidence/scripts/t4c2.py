import sys; sys.dont_write_bytecode=True
from common import *
from ipac_fast import header_info, to_float
import numpy as np, pandas as pd, os
names, spans, off, W = header_info(ALLWISE_TBL)
n = (os.path.getsize(ALLWISE_TBL) - off)//W
mm = np.memmap(ALLWISE_TBL, dtype=np.uint8, mode="r", offset=off, shape=(n, W))
vals = {}
for c in ["designation", "dec", "sigra", "sigdec"]:
    a, b = spans[names.index(c)]; blk = np.ascontiguousarray(mm[:, a:b]).view(f"S{b-a}").ravel(); vals[c] = blk if c == "designation" else to_float(blk)
w = pd.DataFrame(vals).drop_duplicates("designation").dropna()
w["ratio"] = w.sigra/w.sigdec; w["cosdec"] = np.cos(np.radians(w.dec))
w["decbin"] = pd.cut(w.dec, [-70, -35, -25, -15, -5, 5, 15, 25, 40])
g = w.groupby("decbin", observed=True).agg(n=("dec", "size"), cosdec=("cosdec", "median"), med_ratio=("ratio", "median"))
g["med_ratio_times_cosdec"] = g.med_ratio*g.cosdec
print(g.round(4).to_string())
