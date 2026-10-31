import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from ipac_fast import header_info, to_float
import numpy as np, pandas as pd, os
pd.set_option("display.width", 250)

# (1) header text
for p, keys in [(GLIMPSE_TBL, ["dra", "ddec", "dl", "db", "ra", "dec"]), (ALLWISE_TBL, ["sigra", "sigdec", "sigradec", "ra", "dec"])]:
    print("====", p.name)
    with open(p, "r", errors="replace") as h:
        lines = []
        for line in h:
            if not line.startswith("\\"): break
            lines.append(line.rstrip("\n"))
    for i, ln in enumerate(lines):
        s = ln.strip("\\ ").strip()
        for k in keys:
            if s.startswith(k + " (") or s == k:
                print("  ", lines[i].strip(), "->", lines[i+1].strip())
    # header-type/unit rows of the columns
    names, spans, off, W = header_info(p)
    with open(p, "rb") as h:
        for _ in range(0): pass
    with open(p, "r", errors="replace") as h:
        hdr = [ln.rstrip("\n") for ln in h if ln.startswith("|")][:4]
    for k in keys:
        a, b = spans[names.index(k)]
        print(f"  column {k}: type={hdr[1][a:b].strip()} unit={hdr[2][a:b].strip()!r}")

# (2) GLIMPSE trace invariance test using the (l,b)<->(ra,dec) error pairs: dra^2+ddec^2 vs dl^2+db^2
names, spans, off, W = header_info(GLIMPSE_TBL)
size = os.path.getsize(GLIMPSE_TBL); n = (size - off)//W
mm = np.memmap(GLIMPSE_TBL, dtype=np.uint8, mode="r", offset=off, shape=(n, W))
idx = np.arange(0, n, 5)
cols = ["ra", "dec", "l", "b", "dl", "db", "dra", "ddec"]
vals = {}
for c in cols:
    a, b = spans[names.index(c)]
    blk = np.ascontiguousarray(mm[idx][:, a:b]).view(f"S{b-a}").ravel()
    vals[c] = to_float(blk)
d = pd.DataFrame(vals).dropna(); print("GLIMPSE rows used:", len(d), "of", n)
cd = np.cos(np.radians(d.dec)); cb = np.cos(np.radians(d.b))
B_onsky = (d.dl*cb)**2 + d.db**2
B_coord = d.dl**2 + d.db**2
A_onsky = d.dra**2 + d.ddec**2
A_coord = (d.dra*cd)**2 + d.ddec**2
d["r_dra_onsky"] = A_onsky/B_onsky; d["r_dra_coord"] = A_coord/B_onsky; d["r_both_coordinate_errors"] = (A_coord)/(B_onsky)
d["cosdec"] = cd
print(d[["r_dra_onsky", "r_dra_coord"]].describe(percentiles=[.05, .25, .5, .75, .95]).round(4))
d["decbin"] = pd.cut(d.dec, [-70, -50, -35, -20, -10, 0, 10, 20, 30, 40])
print(d.groupby("decbin", observed=True).agg(n=("dec", "size"), cosdec=("cosdec", "median"), ratio_if_dra_onsky=("r_dra_onsky", "median"), ratio_if_dra_is_coordinate_err=("r_dra_coord", "median")).round(4))
# also separately: is dl vs db consistent with dra/ddec rotated by eta?  (look at ratio of sums only)
print("median dra/ddec:", (d.dra/d.ddec).median(), "median dl/db:", (d.dl/d.db).median())
d.sample(200000, random_state=1).to_csv(OUT/"t4c_glimpse_error_sample.csv.gz", index=False) if len(d) > 200000 else d.to_csv(OUT/"t4c_glimpse_error_sample.csv.gz", index=False)

# (3) AllWISE: sigra/sigdec vs dec (weak test)
names, spans, off, W = header_info(ALLWISE_TBL)
size = os.path.getsize(ALLWISE_TBL); n = (size - off)//W
mm = np.memmap(ALLWISE_TBL, dtype=np.uint8, mode="r", offset=off, shape=(n, W))
vals = {}
for c in ["designation", "ra", "dec", "sigra", "sigdec", "sigradec"]:
    a, b = spans[names.index(c)]
    blk = np.ascontiguousarray(mm[:, a:b]).view(f"S{b-a}").ravel()
    vals[c] = blk if c == "designation" else to_float(blk)
w = pd.DataFrame(vals).drop_duplicates("designation").dropna(subset=["ra", "dec", "sigra", "sigdec"])
w["ratio"] = w.sigra/w.sigdec; w["cosdec"] = np.cos(np.radians(w.dec))
w["decbin"] = pd.cut(w.dec, [-70, -35, -20, -10, 0, 10, 20, 30, 40])
print("\nAllWISE unique sources:", len(w)); print(w.groupby("decbin", observed=True).agg(n=("dec", "size"), cosdec=("cosdec", "median"), median_sigra_over_sigdec=("ratio", "median"), median_sigra=("sigra", "median"), median_sigdec=("sigdec", "median")).round(4))
print("AllWISE sigradec/(sigra*sigdec) |co-sigma| summary:"); w["rho_like"] = w.sigradec/np.sqrt(np.abs(w.sigra*w.sigdec)); print(w.sigradec.describe().round(4))

# (4) cos(dec) range in the parent sample
par = pd.read_csv(PARENT)
c = np.cos(np.radians(par.pmw_dec))
print("\nparent sample pmw_dec range: %.3f .. %.3f deg; cos(dec) min/median/max = %.4f / %.4f / %.4f" % (par.pmw_dec.min(), par.pmw_dec.max(), c.min(), np.median(c), c.max()))
print("1/cos^2 inflation of chi2 RA-term (min/median/max): %.4f / %.4f / %.4f" % ((1/c**2).min(), np.median(1/c**2), (1/c**2).max()))
print("fraction of parents with cos(dec)<0.95: %.3f ; <0.90: %.3f" % ((c < 0.95).mean(), (c < 0.90).mean()))
