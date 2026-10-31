import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from astropy.io import fits
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
rng = np.random.default_rng(2024)

el = pd.read_csv(ELIA, low_memory=False)
par = pd.read_csv(PARENT)
amb = pd.read_csv(NN/"ambiguous_provisional_candidates.csv", low_memory=False)
dis = pd.read_csv(NN/"distant_provisional_candidates.csv", low_memory=False)
fp = el[(el.glon >= 10) & (el.glon <= 60) & (el.glat.abs() <= 1)].copy()
print("footprint rows", len(fp))
acc_ids = set(par.elia_id); exc_ids = set(amb.elia_id) | set(dis.elia_id)
print("accepted", len(acc_ids), "excluded", len(exc_ids), "overlap", len(acc_ids & exc_ids), "footprint - (acc U exc):", len(set(fp.id) - acc_ids - exc_ids), " (acc U exc) - footprint:", len((acc_ids | exc_ids) - set(fp.id)))
assert set(fp.id) == acc_ids | exc_ids
fp["accepted"] = fp.id.isin(acc_ids)
fp = fp.merge(par[["elia_id", "match_method"]].rename(columns={"elia_id": "id"}), on="id", how="left")
nn = pd.concat([amb, dis]).rename(columns={"elia_id": "id"})[["id", "d1_arcsec", "d2_arcsec", "d2_over_d1", "d2_minus_d1_arcsec", "collision_flag", "provisional_category", "provisional_category_reason", "mutual_nearest"]]
fp = fp.merge(nn, on="id", how="left")

# ---- reasons for exclusion
ex = fp[~fp.accepted].copy()
def cat(r):
    if r.provisional_category == "distant": return "C: distant (d1>20 arcsec)"
    if r.d1_arcsec > 5: return "A: 5<d1<=20 arcsec"
    return "B: d1<=5 arcsec, near-tie/collision only"
ex["reason_group"] = ex.apply(cat, axis=1)
print(ex.reason_group.value_counts())
print("excluded, d1 summary:", ex.d1_arcsec.describe().round(2).to_dict())
tok = ex.provisional_category_reason.str.get_dummies(sep=";").sum().sort_values(ascending=False); print(tok)
ex.to_csv(OUT/"t2_excluded_with_reason.csv", index=False)
fp = fp.merge(ex[["id", "reason_group"]], on="id", how="left")
fp["reason_group"] = fp.reason_group.fillna("accepted")

# ---- crowding: neighbours within R of each footprint clump, from full Elia table and from full PMW (Molinari 350) table
def unit(l, b):
    l, b = np.radians(l), np.radians(b); return np.c_[np.cos(b)*np.cos(l), np.cos(b)*np.sin(l), np.sin(b)]
tree_el = cKDTree(unit(el.glon.values, el.glat.values))
f = fits.open(MOL/"J_A+A_591_A149_higalpmw.fits"); t = f[1].data
pm = pd.DataFrame({k: np.asarray(t[k]).astype(t[k].dtype.newbyteorder("=")) for k in ["GLON", "GLAT", "FWHMA", "FWHMB"]})
tree_pm = cKDTree(unit(pm.GLON.values, pm.GLAT.values))
P = unit(fp.glon.values, fp.glat.values)
def ch(arcsec): return 2*np.sin(np.radians(arcsec/3600)/2)
for R in [30, 60, 120]:
    fp[f"n_elia_{R}"] = np.array([len(x) for x in tree_el.query_ball_point(P, ch(R))]) - 1
    fp[f"n_pmw_{R}"] = np.array([len(x) for x in tree_pm.query_ball_point(P, ch(R))])

# ---- derived quantities
fp["log_mass"] = np.where(fp.mass > 0, np.log10(fp.mass.where(fp.mass > 0)), np.nan)
fp["log_lbol"] = np.where(fp.l_bol > 0, np.log10(fp.l_bol.where(fp.l_bol > 0)), np.nan)
fp["log_LM"] = np.where((fp.mass > 0) & (fp.l_bol > 0), np.log10(fp.l_bol.where(fp.l_bol > 0)/fp.mass.where(fp.mass > 0)), np.nan)
fp["log_surf_dens"] = np.where(fp.surf_dens > 0, np.log10(fp.surf_dens.where(fp.surf_dens > 0)), np.nan)
fp["log_lratio"] = np.where(fp.lratio > 0, np.log10(fp.lratio.where(fp.lratio > 0)), np.nan)
fp["f70_finite"] = fp.f70.notna().astype(float)
fp["dist_finite"] = fp.dist.notna().astype(float)
fp["mass_positive"] = (fp.mass > 0).astype(float)
fp["protostellar"] = (fp.evol_flag == 2).astype(float)   # code inferred; see report
fp.to_csv(OUT/"t2_footprint_table_with_flags.csv.gz", index=False)

A = fp[fp.accepted]; X = fp[~fp.accepted]
print("N accepted", len(A), "N excluded", len(X))
# ---- evol_flag
ct = pd.crosstab(fp.accepted, fp.evol_flag); print(ct); print((ct.div(ct.sum(axis=1), axis=0)*100).round(2))
chi2, p, dof, _ = stats.chi2_contingency(ct.values); print("chi2 evol_flag accepted vs excluded: chi2=%.2f dof=%d p=%.3g" % (chi2, dof, p))
def boot_prop_diff(a, b, nboot=5000):
    a = np.asarray(a); b = np.asarray(b)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(nboot)]
    return a.mean() - b.mean(), np.percentile(d, [2.5, 97.5])
d, ci = boot_prop_diff(X.protostellar, A.protostellar)
print("protostellar fraction (evol_flag==2): excluded %.4f accepted %.4f diff(excl-acc) = %.4f  95%% bootstrap CI [%.4f, %.4f]" % (X.protostellar.mean(), A.protostellar.mean(), d, ci[0], ci[1]))
ct2 = pd.crosstab(fp.accepted, fp.protostellar); print("Fisher/chi2 protostellar p =", stats.chi2_contingency(ct2.values)[1])
# subgroups
rows = []
sub = {"all excluded": X, **{k: v for k, v in X.groupby("reason_group")}}
for name, S in sub.items():
    d, ci = boot_prop_diff(S.protostellar, A.protostellar)
    r = dict(group=name, n=len(S), frac_evol0=(S.evol_flag == 0).mean(), frac_evol1=(S.evol_flag == 1).mean(), frac_evol2=(S.evol_flag == 2).mean(), diff_proto_vs_accepted=d, ci_lo=ci[0], ci_hi=ci[1])
    rows.append(r)
rows.insert(0, dict(group="accepted", n=len(A), frac_evol0=(A.evol_flag == 0).mean(), frac_evol1=(A.evol_flag == 1).mean(), frac_evol2=(A.evol_flag == 2).mean(), diff_proto_vs_accepted=0, ci_lo=np.nan, ci_hi=np.nan))
evtab = pd.DataFrame(rows); print(evtab.round(4).to_string(index=False)); evtab.to_csv(OUT/"t2_evol_flag_table.csv", index=False)

# ---- continuous properties
vars_ = ["log_mass", "log_lbol", "log_LM", "temp", "dist", "log_surf_dens", "t_bol", "log_lratio", "glon", "glat", "n_elia_30", "n_elia_60", "n_elia_120", "n_pmw_30", "n_pmw_60", "n_pmw_120", "f70_finite", "dist_finite", "mass_positive"]
def compare(S, base, name):
    out = []
    for v in vars_:
        a = base[v].dropna().values; b = S[v].dropna().values
        if len(a) < 20 or len(b) < 20: continue
        ks = stats.ks_2samp(a, b); mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        auc = mw.statistic/(len(a)*len(b))     # P(accepted > group) + 0.5 ties
        out.append(dict(group=name, var=v, n_acc=len(a), n_grp=len(b), median_acc=np.median(a), median_grp=np.median(b), mean_acc=a.mean(), mean_grp=b.mean(), median_diff_grp_minus_acc=np.median(b) - np.median(a),
                        ks_D=ks.statistic, ks_p=ks.pvalue, mw_p=mw.pvalue, auc_grp_gt_acc=1 - auc))
    return pd.DataFrame(out)
res = pd.concat([compare(S, A, n) for n, S in sub.items()], ignore_index=True)
res.to_csv(OUT/"t2_property_comparison.csv", index=False)
print(res[res.group == "all excluded"].round(4).to_string(index=False))
for g in [k for k in sub if k != "all excluded"]:
    print("\n", g); print(res[res.group == g][["var", "n_grp", "median_acc", "median_grp", "median_diff_grp_minus_acc", "ks_D", "mw_p", "auc_grp_gt_acc"]].round(4).to_string(index=False))

# ---- by evol_flag class: acceptance rate
print("\nacceptance rate by evol_flag:"); print(fp.groupby("evol_flag").accepted.agg(["mean", "size"]).round(4))
# by f70 presence
print(fp.groupby("f70_finite").accepted.agg(["mean", "size"]).round(4))
# acceptance rate by log_mass quartile, by crowding
fp["mass_bin"] = pd.qcut(fp.log_mass, 5, duplicates="drop"); print(fp.groupby("mass_bin").accepted.agg(["mean", "size"]).round(4))
fp["crowd_bin"] = pd.cut(fp.n_pmw_60, [-1, 0, 1, 2, 4, 100]); print(fp.groupby("crowd_bin").accepted.agg(["mean", "size"]).round(4))
print(fp.groupby(pd.cut(fp.glon, np.arange(10, 61, 10))).accepted.agg(["mean", "size"]).round(4))
# logistic regression (IRLS) of exclusion on standardized features
feats = ["log_mass", "temp", "n_pmw_60", "f70_finite", "log_lbol"]
D = fp.dropna(subset=feats).copy(); Xm = (D[feats] - D[feats].mean())/D[feats].std(); Xm.insert(0, "const", 1.0)
y = (~D.accepted).astype(float).values; beta = np.zeros(Xm.shape[1]); M = Xm.values
for _ in range(30):
    mu = 1/(1 + np.exp(-M @ beta)); W = mu*(1 - mu); H = M.T @ (M*W[:, None]); g = M.T @ (y - mu); beta += np.linalg.solve(H, g)
se = np.sqrt(np.diag(np.linalg.inv(H)))
print("\nlogistic regression P(excluded) ~ standardized features (n=%d)" % len(D)); print(pd.DataFrame(dict(coef=beta, se=se, z=beta/se), index=Xm.columns).round(3))
