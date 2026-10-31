import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
import numpy as np, pandas as pd, pyarrow.parquet as pq
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
par = pd.read_csv(PARENT)
ids31 = [24454, 24471, 24476, 24493, 24510, 24515, 24516, 24520, 24523, 24526, 24527, 24541, 24544, 24560, 24569, 24583, 24589, 24600, 24603, 24609, 24612, 24616, 24618, 24624, 24625, 24627, 24647, 24668, 24671, 24674, 24678]
cl = pq.read_table(UKIDSS_PQ, columns=["clump_id"]).to_pandas().clump_id
raw_counts = pd.to_numeric(cl).astype(np.int64).value_counts()
par["n_raw_ukidss"] = par.clump_id.map(raw_counts).fillna(0).astype(int)
zero = par[par.n_raw_ukidss == 0]
print("parents with zero raw 65-arcsec UKIDSS pairings:", len(zero), " ; list equals the 31 IDs in the integrity report:", sorted(zero.clump_id) == sorted(ids31))
print("IDs only in my zero list:", sorted(set(zero.clump_id) - set(ids31)), " only in report:", sorted(set(ids31) - set(zero.clump_id)))
par["glon"] = par.pmw_glon_deg; par["glat"] = par.pmw_glat_deg
z = par[par.clump_id.isin(ids31)]
print(z[["clump_id", "glon", "glat", "n_raw_ukidss"]].sort_values("clump_id").round(4).to_string(index=False))
print("zero-match clumps: glon %.4f..%.4f (span %.4f deg), glat %.4f..%.4f; Elia id range %d..%d" % (z.glon.min(), z.glon.max(), z.glon.max()-z.glon.min(), z.glat.min(), z.glat.max(), z.clump_id.min(), z.clump_id.max()))
print("zero-match glon quantiles:", z.glon.quantile([0, .25, .5, .75, 1]).round(3).tolist())
# neighbourhood: all parents between glon min and max of zero set
lo, hi = z.glon.min(), z.glon.max()
box = par[(par.glon >= lo) & (par.glon <= hi)]
print("parents with glon in [%.3f, %.3f]: %d; of these zero-match: %d (%.1f%%)" % (lo, hi, len(box), (box.n_raw_ukidss == 0).sum(), 100*(box.n_raw_ukidss == 0).mean()))
# fine glon histogram for zero-match clumps
print(pd.cut(z.glon, np.arange(np.floor(lo*10)/10, hi+0.1, 0.1)).value_counts().sort_index().loc[lambda s: s > 0])
# nearest non-zero neighbours in glon for each zero clump  -> are they surrounded by covered clumps?
nz = par[par.n_raw_ukidss > 0].sort_values("glon")
for lab, sub in [("zero clumps' glat distribution", z.glat.describe().round(3).to_dict())]: print(lab, sub)
# Spatial clustering: for each zero clump, distance (deg) to nearest other zero clump vs to nearest covered clump
from scipy.spatial import cKDTree
xy = np.c_[par.glon, par.glat]; tz = cKDTree(np.c_[z.glon, z.glat]); tn = cKDTree(np.c_[nz.glon, nz.glat])
d_zero, _ = tz.query(np.c_[z.glon, z.glat], k=2); d_cov, _ = tn.query(np.c_[z.glon, z.glat], k=1)
print("median distance to nearest OTHER zero-match clump: %.3f deg; to nearest covered clump: %.4f deg" % (np.median(d_zero[:, 1]), np.median(d_cov)))
# random expectation: median NN distance among 31 random parents within same glon box
rng = np.random.default_rng(0); sims = []
for _ in range(500):
    s = box.sample(31, random_state=int(rng.integers(1e9))); t = cKDTree(np.c_[s.glon, s.glat]); dd, _ = t.query(np.c_[s.glon, s.glat], k=2); sims.append(np.median(dd[:, 1]))
print("expected median NN distance for 31 random parents in the same glon box: %.3f deg (5-95%%: %.3f-%.3f)" % (np.median(sims), *np.percentile(sims, [5, 95])))

# Coverage vs glon
par["inside_E0_ukidss"] = pd.read_csv(OUT/"t1c_UKIDSS_per_clump_counts.csv").set_index("clump_id").loc[par.clump_id, "n_E0"].values
par["inside_E0_glimpse"] = pd.read_csv(OUT/"t1c_GLIMPSE_per_clump_counts.csv").set_index("clump_id").loc[par.clump_id, "n_E0"].values
par["inside_E0_allwise"] = pd.read_csv(OUT/"t1c_AllWISE_per_clump_counts.csv").set_index("clump_id").loc[par.clump_id, "n_E0"].values
lt, ge = par[par.glon < 15], par[par.glon >= 15]
print("\nparents with glon<15: %d ; glon>=15: %d" % (len(lt), len(ge)))
for col, lab in [("n_raw_ukidss", "raw 65\" UKIDSS pairings/clump"), ("inside_E0_ukidss", "UKIDSS inside-ellipse (E0) /clump"), ("inside_E0_glimpse", "GLIMPSE inside-ellipse (E0)/clump"), ("inside_E0_allwise", "AllWISE inside-ellipse (E0)/clump")]:
    print(f"{lab}: median glon<15 = {lt[col].median():.1f} (mean {lt[col].mean():.1f}); glon>=15 = {ge[col].median():.1f} (mean {ge[col].mean():.1f})")
print("glon<15: fraction with 0 raw UKIDSS pairings %.4f; with 0 E0 UKIDSS members %.4f ; glon>=15: %.4f, %.4f" % ((lt.n_raw_ukidss == 0).mean(), (lt.inside_E0_ukidss == 0).mean(), (ge.n_raw_ukidss == 0).mean(), (ge.inside_E0_ukidss == 0).mean()))
bins = [10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 25, 30]
t = par.groupby(pd.cut(par.glon, bins, right=False), observed=True).agg(n=("clump_id", "size"), med_raw_ukidss=("n_raw_ukidss", "median"), frac_raw_zero=("n_raw_ukidss", lambda s: (s == 0).mean()), med_inside_E0=("inside_E0_ukidss", "median"), med_glimpse_E0=("inside_E0_glimpse", "median"))
print(t.round(3).to_string())
# the 35 UKIDSS clumps with zero inside-ellipse members
z35 = par[par.inside_E0_ukidss == 0]; print("\nclumps with zero UKIDSS inside-ellipse members (E0):", len(z35), "; of which raw-zero:", int((z35.n_raw_ukidss == 0).sum()), "; glon range of the other %d: %.3f..%.3f" % (len(z35) - (z35.n_raw_ukidss == 0).sum(), z35[z35.n_raw_ukidss > 0].glon.min(), z35[z35.n_raw_ukidss > 0].glon.max()))
par[["clump_id", "glon", "glat", "n_raw_ukidss", "inside_E0_ukidss", "inside_E0_glimpse", "inside_E0_allwise"]].to_csv(OUT/"t4d_per_clump_coverage.csv", index=False)
