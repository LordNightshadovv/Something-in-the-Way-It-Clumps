"""T1b supplement: (i) restrict to the strong eta-gradient region and the flat-eta region, (ii) pixel-axis orientation per tile from Xpos/Ypos vs GLON/GLAT."""
import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from t1b_pa_convention import load, prepare, axial_mean, binned, chi2_const, profile_s
import numpy as np, pandas as pd
from astropy.io import fits
rng = np.random.default_rng(7)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

raw = load("pmw")
d = prepare(raw, ratio_min=1.3)
out = {}
for name, (lo, hi) in {"gradient l in [-70,-10)": (-70, -10), "flat-eta l in [10,68)": (10, 68), "all": (-70, 70)}.items():
    s = d[(d.lw >= lo) & (d.lw < hi)]
    edges = np.arange(lo, hi + 0.1, 5.0)
    tb = binned(s, "phi_A", edges)
    eta_span = float(s.eta.max() - s.eta.min())
    c2 = {k: chi2_const(tb[c], tb[sc]) for k, c, sc in [("phi", "phi_mean", "sig_phi_deg"), ("phi_minus_eta", "phi_minus_eta_mean", "sig_phi_minus_eta_deg"), ("phi_plus_eta", "phi_plus_eta_mean", "sig_phi_plus_eta_deg")]}
    # s profile with bootstrap
    grid = np.linspace(-2, 2, 161)
    phi = s.phi_A.values; eta = s.eta.values
    z0 = np.exp(2j*np.radians(phi)); M = z0[:, None]*np.exp(-2j*np.radians(eta)[:, None]*grid[None, :])
    R = np.abs(M.mean(axis=0)); sb = grid[np.argmax(R)]
    boots = [grid[np.argmax(np.abs(M[rng.integers(0, len(s), len(s))].mean(axis=0)))] for _ in range(100)]
    out[name] = dict(N=len(s), eta_median_span=eta_span, eta_5_95=(float(np.percentile(eta, 5)), float(np.percentile(eta, 95))), chi2=c2, s_best=float(sb), s_ci=[float(x) for x in np.percentile(boots, [2.5, 97.5])],
                     R_s0=float(R[np.argmin(np.abs(grid))]), R_s1=float(R[np.argmin(np.abs(grid-1))]), R_sm1=float(R[np.argmin(np.abs(grid+1))]), dof=len(tb)-1)
    print(name); print(tb[["l_mid", "n", "eta_mean", "phi_mean", "sig_phi_deg", "phi_R", "phi_minus_eta_mean", "phi_plus_eta_mean"]].round(2).to_string(index=False)); print(out[name])
    tb.to_csv(OUT/f"t1b2_binned_{lo}_{hi}.csv", index=False)

# per-bin linear regression slope in gradient region: phi_mean (unwrapped about 125) vs eta_mean
tb = pd.read_csv(OUT/"t1b2_binned_-70_-10.csv")
y = ((tb.phi_mean.values - 125 + 90) % 180) - 90 + 125
x = tb.eta_mean.values
w = 1/tb.sig_phi_deg.values**2
A_ = np.vstack([np.ones_like(x), x - x.mean()]).T
cov = np.linalg.inv(A_.T @ (A_ * w[:, None])); beta = cov @ (A_.T @ (w * y))
print("WLS slope dphi/deta in gradient region (bins):", beta[1], "+/-", np.sqrt(cov[1, 1]), " (scaled by sqrt(chi2/dof) if >1)")
res = y - A_ @ beta; chi2r = (w*res**2).sum()/(len(y)-2); print("reduced chi2 of linear fit", chi2r, "slope err scaled", np.sqrt(cov[1, 1]*max(chi2r, 1)))
out["gradient_region_WLS_slope"] = dict(slope=float(beta[1]), err=float(np.sqrt(cov[1, 1])), err_scaled=float(np.sqrt(cov[1, 1]*max(chi2r, 1))), chi2r=float(chi2r))

# ---- tiles: pixel axis orientation vs Galactic axes
f = fits.open(MOL/"J_A+A_591_A149_higalpmw.fits"); t = f[1].data
df = pd.DataFrame({k: np.asarray(t[k]).astype(t[k].dtype.newbyteorder("=")) for k in ["Image", "GLON", "GLAT", "Xpos", "Ypos"]})
df["Image"] = df.Image.astype(str).str.strip()
rows = []
for img, g in df.groupby("Image"):
    if len(g) < 200: continue
    l = np.where(g.GLON.values > 180, g.GLON.values-360, g.GLON.values); b = g.GLAT.values
    # local tangent-plane Galactic offsets (deg) relative to tile mean
    l0 = np.median(l); b0 = np.median(b)
    X = (l - l0)*np.cos(np.radians(b0)); Y = b - b0
    px = g.Xpos.values - g.Xpos.median(); py = g.Ypos.values - g.Ypos.median()
    # fit [X,Y] = M [px,py]
    Mx, *_ = np.linalg.lstsq(np.c_[px, py], np.c_[X, Y], rcond=None)   # 2x2: columns X,Y
    # pixel +x direction in (X=l*, Y=b) :
    vx = Mx[0, :]; vy = Mx[1, :]
    ang_x = np.degrees(np.arctan2(vx[1], vx[0]))     # angle of +x pixel axis measured from +l toward +b
    ang_y = np.degrees(np.arctan2(vy[1], vy[0]))
    det = Mx[0, 0]*Mx[1, 1] - Mx[0, 1]*Mx[1, 0]
    rows.append(dict(Image=img, n=len(g), l0=l0, b0=b0, pixscale_x_arcsec=np.hypot(*vx)*3600, pixscale_y_arcsec=np.hypot(*vy)*3600, ang_xaxis_from_plus_l_toward_plus_b=ang_x, ang_yaxis_from_plus_l_toward_plus_b=ang_y, det_sign=np.sign(det)))
tiles = pd.DataFrame(rows).sort_values("l0")
tiles.to_csv(OUT/"t1b2_tile_pixel_axes.csv", index=False)
print(tiles.describe().round(3).T)
print("x-axis angle from +l (deg): median", tiles.ang_xaxis_from_plus_l_toward_plus_b.median(), "IQR", tiles.ang_xaxis_from_plus_l_toward_plus_b.quantile([.25, .75]).values)
print("y-axis angle from +l (deg): median", tiles.ang_yaxis_from_plus_l_toward_plus_b.median())
print("det sign counts", tiles.det_sign.value_counts().to_dict())
import json; json.dump(out, open(OUT/"t1b2_summary.json", "w"), indent=1, default=float)
