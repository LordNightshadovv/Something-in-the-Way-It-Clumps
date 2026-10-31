"""T1b supplement 2: frame-discriminating test that does not depend on how the l-trend behaves.
Elongated fitted Gaussians tend to point at their (nearby) neighbours (blends/filament chains).  For each hypothesis H about the PA frame
we convert the catalog orientation to a true sky orientation, and measure the alignment with the direction to each neighbour computed
on the sky.  The hypothesis in which orientation and neighbour direction are expressed in the same true frame should give the largest
resultant length R of exp(2i(phi_sky - theta_neighbour))."""
import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from t1b_pa_convention import load, prepare
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
import astropy.units as u
pd.set_option("display.width", 250)

raw = load("pmw")
raw = raw[(raw.FWHMA > 0) & (raw.FWHMB > 0)].reset_index(drop=True)
sel = prepare(raw, ratio_min=1.3)
# neighbours: every source in the 350um catalog with finite coordinates
ra = np.radians(raw.RAJ2000.values); dec = np.radians(raw.DEJ2000.values)
xyz = np.c_[np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)]
tree = cKDTree(xyz)
# match selected rows to raw index
raw_key = pd.Series(np.arange(len(raw)), index=pd.MultiIndex.from_arrays([raw.RAJ2000.round(7), raw.DEJ2000.round(7), raw.PA.round(2)]))
sel_idx = raw_key.reindex(pd.MultiIndex.from_arrays([sel.RAJ2000.round(7), sel.DEJ2000.round(7), sel.PA.round(2)])).values
ok = ~np.isnan(sel_idx); sel = sel[ok].reset_index(drop=True); sel_idx = sel_idx[ok].astype(int)
print("selected subjects:", len(sel))
rmax = 120.0
rad = np.radians(rmax/3600.0)
chord = 2*np.sin(rad/2)
pairs = tree.query_ball_point(xyz[sel_idx], r=chord)
ii = np.repeat(np.arange(len(sel)), [len(p) for p in pairs]); jj = np.concatenate([np.array(p, dtype=int) for p in pairs])
j_raw = jj; i_raw = sel_idx[ii]
m = j_raw != i_raw
ii, j_raw, i_raw = ii[m], j_raw[m], i_raw[m]
c_i = SkyCoord(ra=raw.RAJ2000.values[i_raw]*u.deg, dec=raw.DEJ2000.values[i_raw]*u.deg)
c_j = SkyCoord(ra=raw.RAJ2000.values[j_raw]*u.deg, dec=raw.DEJ2000.values[j_raw]*u.deg)
sep = c_i.separation(c_j).arcsec
theta_eq = c_i.position_angle(c_j).deg                  # PA of neighbour, equatorial N->E
theta_gal = c_i.galactic.position_angle(c_j.galactic).deg   # PA of neighbour, Galactic N(+b)->+l
keep = sep >= 5.0
ii, sep, theta_eq, theta_gal = ii[keep], sep[keep], theta_eq[keep], theta_gal[keep]
print("pairs (sep>=5\"):", len(ii))
phi = sel.phi_A.values[ii]; phi_pa = sel.phi_PA.values[ii]; eta = sel.eta_raw.values[ii]
def R_of(delta_deg):
    z = np.exp(2j*np.radians(delta_deg)).mean(); return np.abs(z), (np.degrees(np.angle(z))/2) % 180
rows = []
for lab, (lo, hi) in {"5-25": (5, 25), "25-45": (25, 45), "45-70": (45, 70), "70-120": (70, 120), "5-120": (5, 120)}.items():
    s = (sep >= lo) & (sep < hi)
    for phidef, ph in [("phi_A", phi), ("phi_PA", phi_pa)]:
        hyp = {
            "H_G1 (PA from Gal N toward +l)": R_of((ph - theta_gal)[s]),
            "H_G2 (PA from +l toward +b)": R_of(((90 - ph) - theta_gal)[s]),
            "H_G3 (PA from -l toward +b)": R_of(((ph - 90) - theta_gal)[s]),
            "H_EQ  (equatorial N->E)": R_of((ph - theta_eq)[s]),
            "H_EQW (equatorial N->W)": R_of(((-ph) - (-theta_eq))[s]) if False else R_of((ph + theta_eq)[s]),
        }
        for k, (R, mean) in hyp.items():
            rows.append(dict(sep_arcsec=lab, phi_def=phidef, hypothesis=k, n_pairs=int(s.sum()), R=R, mean_delta_deg=mean, z=R*np.sqrt(2*s.sum())))
res = pd.DataFrame(rows)
res.to_csv(OUT/"t1b3_neighbor_alignment.csv", index=False)
print(res[res.phi_def == "phi_A"].pivot(index="hypothesis", columns="sep_arcsec", values="R").round(4))
print(res[res.phi_def == "phi_A"].pivot(index="hypothesis", columns="sep_arcsec", values="mean_delta_deg").round(1))
print("--- phi_PA definition (PA treated as the major-axis angle):")
print(res[res.phi_def == "phi_PA"].pivot(index="hypothesis", columns="sep_arcsec", values="R").round(4))
# region split for 5-120
lw = sel.lw.values[ii]
for name, mask in [("l<-10", lw < -10), ("l>=10", lw >= 10)]:
    s = (sep >= 5) & (sep < 120) & mask
    r = {"G1": R_of((phi - theta_gal)[s])[0], "G2": R_of(((90 - phi) - theta_gal)[s])[0], "G3": R_of(((phi - 90) - theta_gal)[s])[0], "EQ": R_of((phi - theta_eq)[s])[0], "EQW": R_of((phi + theta_eq)[s])[0]}
    print(name, int(s.sum()), {k: round(float(v), 4) for k, v in r.items()})

# ---- l-binned version (sep 5-60 arcsec): mean offset angle Delta between catalog axis-A and neighbour direction, in each hypothesis
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s0 = (sep >= 5) & (sep < 60)
edges = np.arange(-70, 71, 10.0)
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = s0 & (lw >= lo) & (lw < hi)
    if m.sum() < 500: continue
    r = {"l_lo": lo, "l_hi": hi, "n_pairs": int(m.sum()), "eta_mean": float(np.mean(eta[m]))}
    for k, d in [("G1", phi - theta_gal), ("G3", (phi - 90) - theta_gal), ("EQ", phi - theta_eq), ("G2", (90 - phi) - theta_gal), ("EQW", phi + theta_eq)]:
        R, mean = R_of(d[m]); r[f"R_{k}"] = R; r[f"meanDelta_{k}"] = mean; r[f"sigDelta_{k}"] = float(np.degrees(1/(R*np.sqrt(2*m.sum())))/2)
    rows.append(r)
tb = pd.DataFrame(rows); tb.to_csv(OUT/"t1b3_neighbor_alignment_by_l.csv", index=False)
print(tb.round(3).to_string(index=False))
fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
lm = (tb.l_lo + tb.l_hi)/2
def wrap90(x): return ((x + 90) % 180) - 90
ax[0].errorbar(lm, wrap90(tb.meanDelta_G3), yerr=tb.sigDelta_G3, fmt="o-", label="Galactic frame, PA from -l axis toward +b (G3)")
ax[0].errorbar(lm, wrap90(tb.meanDelta_G1 - 90 + 0), yerr=tb.sigDelta_G1, fmt="x--", color="C0", alpha=0.5, label="Galactic frame, PA from +b toward +l (G1), shifted by -90")
ax[0].errorbar(lm, wrap90(tb.meanDelta_EQ - 90), yerr=tb.sigDelta_EQ, fmt="s-", color="C3", label="equatorial N->E (E0), shifted by -90 to share the G1 zero")
ax[0].set_ylabel("mean angle between axis A and\ndirection to neighbour (deg, mod 180)"); ax[0].legend(fontsize=7); ax[0].axhline(0, color="k", lw=0.5)
ax[0].set_title("Hi-GAL 350um: orientation vs. neighbour direction, pairs 5-60 arcsec")
ax[1].plot(lm, tb.R_G1, "o-", label="R, Galactic (G1/G3)"); ax[1].plot(lm, tb.R_EQ, "s-", color="C3", label="R, equatorial N->E"); ax[1].plot(lm, tb.R_EQW, "^-", color="C2", label="R, equatorial N->W"); ax[1].plot(lm, tb.R_G2, "v-", color="C4", label="R, Galactic mirror sense (G2)")
ax[1].set_ylabel("resultant length R"); ax[1].set_xlabel("Galactic longitude l (deg)"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT/"t1b3_neighbor_alignment_vs_l.png", dpi=130); plt.close()

# ---- which axis aligns with neighbours?  split subjects by whether axis A is the major (A>=B) or minor (A<B) axis
A_ge_B = (sel.FWHMA.values >= sel.FWHMB.values)[ii]
print("fraction of selected subjects with FWHMA>=FWHMB:", float((sel.FWHMA.values >= sel.FWHMB.values).mean()))
phiA_raw = sel.PA.values[ii]            # the numeric PA itself (angle of axis A under every hypothesis)
rows = []
for lab, mask in [("A>=B (A is major)", A_ge_B), ("A<B (A is minor)", ~A_ge_B)]:
    for rng_lab, (lo, hi) in {"5-25": (5, 25), "25-60": (25, 60)}.items():
        m = mask & (sep >= lo) & (sep < hi)
        R, mean = R_of((phiA_raw - theta_gal)[m])      # angle of axis A (G1 labelling) relative to neighbour direction
        Rm, meanm = R_of((phiA_raw + (~A_ge_B)*90 - theta_gal)[m])  # angle of MAJOR axis (G1 labelling)
        rows.append(dict(subset=lab, sep=rng_lab, n=int(m.sum()), R_axisA=R, meanDelta_axisA_G1=mean, R_major=Rm, meanDelta_major_G1=meanm))
sub = pd.DataFrame(rows); sub.to_csv(OUT/"t1b3_axisA_vs_major.csv", index=False); print(sub.round(3).to_string(index=False))
# major-axis orientation relative to neighbours for ratio bins
for lo, hi in [(1.3, 1.6), (1.6, 2.0), (2.0, 10)]:
    ratio = (np.maximum(sel.FWHMA, sel.FWHMB)/np.minimum(sel.FWHMA, sel.FWHMB)).values[ii]
    m = (ratio >= lo) & (ratio < hi) & (sep >= 5) & (sep < 60)
    R, mean = R_of((phiA_raw + (~A_ge_B)*90 - theta_gal)[m]); print("axis ratio", lo, hi, "n", int(m.sum()), "R_major(G1 label)", round(float(R), 3), "mean offset of MAJOR axis from neighbour dir (G1-labelled PA)", round(float(mean), 1))
