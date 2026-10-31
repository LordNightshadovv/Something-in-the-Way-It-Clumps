import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from t1a_eta import eta_of
import numpy as np, pandas as pd
from astropy.io import fits
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def axial_mean(phi_deg, w=None):
    """Axial (period-180) circular mean of angles in deg; returns (mean in [0,180), R)."""
    z = np.exp(2j*np.radians(phi_deg))
    if w is None: s = z.mean()
    else: s = (z*w).sum()/w.sum()
    return (np.degrees(np.angle(s))/2) % 180, np.abs(s)

def load(band):
    f = fits.open(MOL/f"J_A+A_591_A149_higal{band}.fits")
    d = f[1].data
    df = pd.DataFrame({k: np.asarray(d[k]).astype(d[k].dtype.newbyteorder("=")) for k in
                       ["GLON","GLAT","RAJ2000","DEJ2000","FWHMA","FWHMB","PA","fitst","Constr"]})
    return df

def prepare(df, ratio_min=1.3, min_axis=None):
    ok = np.isfinite(df.FWHMA)&np.isfinite(df.FWHMB)&np.isfinite(df.PA)&(df.FWHMA>0)&(df.FWHMB>0)
    mx = np.maximum(df.FWHMA, df.FWHMB); mn = np.minimum(df.FWHMA, df.FWHMB)
    ok &= (mx/mn >= ratio_min)&(df.fitst==1)&(df.Constr<4)
    if min_axis is not None: ok &= (mn >= min_axis)
    d = df[ok].copy()
    d["lw"] = np.where(d.GLON>180, d.GLON-360, d.GLON)
    d["phi_A"] = np.where(d.FWHMA>=d.FWHMB, d.PA, d.PA+90) % 180        # task definition (PA along axis A)
    d["phi_PA"] = d.PA % 180                                              # alternative: PA along the major axis always
    _, _, eta, _ = eta_of(d.RAJ2000.values, d.DEJ2000.values)
    d["eta_raw"] = eta
    d["eta"] = ((eta - 100.0) % 360.0) + 100.0    # continuous branch [100,460): avoids the 0/360 wrap that corrupts non-integer s
    return d

def profile_s(phi, eta, svals):
    out = []
    for s in svals:
        _, R = axial_mean(phi - s*eta)
        out.append(R)
    return np.array(out)

def best_s(phi, eta, grid=np.linspace(-2.0, 3.0, 501)):
    R = profile_s(phi, eta, grid)
    return grid[np.argmax(R)], R, grid

def binned(d, phicol, edges):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d.lw>=lo)&(d.lw<hi)
        if m.sum() < 50: continue
        phi = d[phicol].values[m]; eta = d.eta.values[m]
        mg, Rg = axial_mean(phi)
        mr, Rr = axial_mean(phi - eta)          # equatorial N->E hypothesis: phi - eta stable
        mp, Rp = axial_mean(phi + eta)          # equatorial N->W hypothesis: phi + eta stable
        me = float(np.mean(eta))
        rows.append(dict(l_lo=lo, l_hi=hi, l_mid=(lo+hi)/2, n=int(m.sum()), eta_mean=me,
                         phi_mean=mg, phi_R=Rg, phi_minus_eta_mean=mr, phi_minus_eta_R=Rr, sig_phi_deg=float(np.degrees(1/(Rg*np.sqrt(2*m.sum())))/2), sig_phi_minus_eta_deg=float(np.degrees(1/(Rr*np.sqrt(2*m.sum())))/2), sig_phi_plus_eta_deg=float(np.degrees(1/(Rp*np.sqrt(2*m.sum())))/2),
                         phi_plus_eta_mean=mp, phi_plus_eta_R=Rp))
    return pd.DataFrame(rows)

def spread(vals, w=None):
    """Weighted circular (axial) std-like spread of the set of bin means: sqrt(-2 ln R)/2 in deg, and range"""
    m, R = axial_mean(np.asarray(vals), None if w is None else np.asarray(w, float))
    dev = ((np.asarray(vals) - m + 90) % 180) - 90
    return dict(mean=m, R_of_means=R, rms_dev_deg=float(np.sqrt(np.average(dev**2, weights=w))), peak_to_peak_deg=float(dev.max()-dev.min()))

def chi2_const(means, sigs, w=None):
    means=np.asarray(means); sigs=np.asarray(sigs)
    ww = 1/sigs**2
    m, _ = axial_mean(means, ww)
    dev = ((means - m + 90) % 180) - 90
    return float((ww*dev**2).sum()), len(means)-1

if __name__ == "__main__":
    rng = np.random.default_rng(12345)
    results = {}
    for band in ["pmw", "psw", "plw"]:
        raw = load(band)
        for label, kw in [("ratio>=1.3", dict(ratio_min=1.3)), ("ratio>=1.3 & minaxis>=30", dict(ratio_min=1.3, min_axis=30.0)), ("ratio>=1.6", dict(ratio_min=1.6))]:
            d = prepare(raw, **kw)
            edges = np.arange(-70, 71, 10.0)
            for phicol in ["phi_A", "phi_PA"]:
                tb = binned(d, phicol, edges)
                w = tb.n.values
                c2 = {k: chi2_const(tb[c], tb[sc]) for k, c, sc in [("phi","phi_mean","sig_phi_deg"),("phi_minus_eta","phi_minus_eta_mean","sig_phi_minus_eta_deg"),("phi_plus_eta","phi_plus_eta_mean","sig_phi_plus_eta_deg")]}
                sp_g = spread(tb.phi_mean, w); sp_e = spread(tb.phi_minus_eta_mean, w); sp_w = spread(tb.phi_plus_eta_mean, w)
                sg, Rg, grid = best_s(d[phicol].values, d.eta.values)
                # bootstrap s*
                boots = []
                phi = d[phicol].values; eta = d.eta.values
                do_boot = (band == "pmw" and phicol == "phi_A") or label == "ratio>=1.3"
                if do_boot:
                    coarse = np.linspace(-1.5, 2.5, 81)
                    z0 = np.exp(2j*np.radians(phi)); z1 = np.exp(-2j*np.radians(eta))
                    # R(s) = |mean(exp(2i(phi - s*eta)))|; precompute exp(-2i s eta) on grid for speed
                    E = np.exp(-2j*np.radians(eta)[:, None]*coarse[None, :])
                    M = z0[:, None]*E
                    for _ in range(100):
                        ii = rng.integers(0, len(d), len(d))
                        boots.append(coarse[np.argmax(np.abs(M[ii].mean(axis=0)))])
                    lo, hi = np.percentile(boots, [2.5, 97.5])
                else:
                    lo, hi = np.nan, np.nan
                results[(band, label, phicol)] = dict(N=len(d), eta_ptp_over_sample=float(np.ptp(((eta - np.median(eta)+180)%360)-180)),
                      spread_phi=sp_g, spread_phi_minus_eta=sp_e, spread_phi_plus_eta=sp_w,
                      s_best=float(sg), chi2=c2, s_ci=(float(lo), float(hi)), R_at_s0=float(profile_s(phi, eta, [0.0])[0]),
                      R_at_s1=float(profile_s(phi, eta, [1.0])[0]), R_at_sm1=float(profile_s(phi, eta, [-1.0])[0]), R_max=float(Rg.max()))
                if band == "pmw" and label == "ratio>=1.3" and phicol == "phi_A":
                    tb.to_csv(OUT/"t1b_pmw_binned_phiA.csv", index=False)
                    d.to_csv(OUT/"t1b_pmw_selected_sources.csv.gz", index=False)
                    # figure
                    fig, ax = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
                    ax[0].plot(tb.l_mid, tb.phi_mean, "o-", color="C0", label=r"axial mean of $\varphi$ (raw catalog frame)")
                    ax[0].plot(tb.l_mid, tb.phi_minus_eta_mean, "s-", color="C3", label=r"axial mean of $\varphi-\eta$ (if PA were equatorial N$\to$E)")
                    ax[0].plot(tb.l_mid, tb.phi_plus_eta_mean, "^-", color="C2", alpha=0.6, label=r"axial mean of $\varphi+\eta$ (if PA were equatorial N$\to$W)")
                    ax[0].set_ylabel("axial mean angle (deg, mod 180)")
                    ax[0].legend(fontsize=8); ax[0].set_title(f"Hi-GAL 350 um, N={len(d)} elongated well-fit sources, 10-deg l bins")
                    ax[1].plot(tb.l_mid, tb.phi_R, "o-", color="C0", label=r"R($\varphi$)")
                    ax[1].plot(tb.l_mid, tb.phi_minus_eta_R, "s-", color="C3", label=r"R($\varphi-\eta$)")
                    ax[1].plot(tb.l_mid, tb.phi_plus_eta_R, "^-", color="C2", alpha=0.6, label=r"R($\varphi+\eta$)")
                    ax[1].set_ylabel("resultant length R (doubled-angle)"); ax[1].legend(fontsize=8)
                    ax[2].plot(tb.l_mid, tb.eta_mean, "k.-")
                    ax[0].errorbar(tb.l_mid, tb.phi_mean, yerr=tb.sig_phi_deg, fmt="none", ecolor="C0", alpha=0.5); ax[2].set_ylabel(r"$\eta$: PA of Galactic north (deg E of N)")
                    ax[2].set_xlabel("Galactic longitude l (deg, wrapped to -180..180)")
                    plt.tight_layout(); plt.savefig(OUT/"t1b_pa_vs_l.png", dpi=130); plt.close()
                    # profile figure
                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.plot(grid, Rg); ax.axvline(0, color="C0", ls=":", label="s=0: PA in Galactic frame"); ax.axvline(1, color="C3", ls=":", label="s=1: PA in equatorial N->E frame"); ax.axvline(-1, color="C2", ls=":", label="s=-1: equatorial N->W")
                    ax.set_xlabel("s  (stability of  phi - s*eta)"); ax.set_ylabel("R of doubled-angle"); ax.legend(fontsize=8)
                    plt.tight_layout(); plt.savefig(OUT/"t1b_profile_s.png", dpi=130); plt.close()
    import json
    def fmt(x):
        return x
    rows = []
    for (band, label, phicol), r in results.items():
        rows.append(dict(band=band, selection=label, phi_def=phicol, N=r["N"],
                         rms_dev_phi=r["spread_phi"]["rms_dev_deg"], p2p_phi=r["spread_phi"]["peak_to_peak_deg"],
                         rms_dev_phi_minus_eta=r["spread_phi_minus_eta"]["rms_dev_deg"], p2p_phi_minus_eta=r["spread_phi_minus_eta"]["peak_to_peak_deg"],
                         rms_dev_phi_plus_eta=r["spread_phi_plus_eta"]["rms_dev_deg"], p2p_phi_plus_eta=r["spread_phi_plus_eta"]["peak_to_peak_deg"],
                         peak_phi=r["spread_phi"]["mean"], peak_phi_minus_eta=r["spread_phi_minus_eta"]["mean"],
                         chi2_phi=r["chi2"]["phi"][0], chi2_phi_minus_eta=r["chi2"]["phi_minus_eta"][0], chi2_phi_plus_eta=r["chi2"]["phi_plus_eta"][0], dof=r["chi2"]["phi"][1],
                         s_best=r["s_best"], s_lo=r["s_ci"][0], s_hi=r["s_ci"][1], R_s0=r["R_at_s0"], R_s1=r["R_at_s1"], R_sm1=r["R_at_sm1"], R_max=r["R_max"]))
    res = pd.DataFrame(rows)
    res.to_csv(OUT/"t1b_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(res.round(3).to_string(index=False))
