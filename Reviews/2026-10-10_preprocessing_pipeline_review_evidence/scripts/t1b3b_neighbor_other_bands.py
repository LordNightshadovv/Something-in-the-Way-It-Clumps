import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from t1b_pa_convention import load, prepare
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
import astropy.units as u
def R_of(delta):
    z = np.exp(2j*np.radians(delta)).mean(); return float(np.abs(z)), float((np.degrees(np.angle(z))/2) % 180)
rows = []
for band in ["psw", "pmw", "plw"]:
    raw = load(band); raw = raw[(raw.FWHMA > 0) & (raw.FWHMB > 0)].reset_index(drop=True)
    sel = prepare(raw, ratio_min=1.3)
    ra = np.radians(raw.RAJ2000.values); dec = np.radians(raw.DEJ2000.values)
    xyz = np.c_[np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)]; tree = cKDTree(xyz)
    si = sel.index.values.astype(int); sel = sel.reset_index(drop=True)
    rmax = 60.0 if band == "pmw" else {"psw": 45.0, "plw": 90.0}[band]
    pairs = tree.query_ball_point(xyz[si], r=2*np.sin(np.radians(rmax/3600)/2))
    ii = np.repeat(np.arange(len(sel)), [len(p) for p in pairs]); jj = np.concatenate([np.array(p, dtype=int) for p in pairs])
    m = jj != si[ii]; ii, jj = ii[m], jj[m]
    ci = SkyCoord(ra=raw.RAJ2000.values[si[ii]]*u.deg, dec=raw.DEJ2000.values[si[ii]]*u.deg); cj = SkyCoord(ra=raw.RAJ2000.values[jj]*u.deg, dec=raw.DEJ2000.values[jj]*u.deg)
    sep = ci.separation(cj).arcsec; keep = sep >= 5.0
    ii = ii[keep]; teq = ci.position_angle(cj).deg[keep]; tg = ci.galactic.position_angle(cj.galactic).deg[keep]
    phi = sel.phi_A.values[ii]
    rows.append(dict(band=band, n_subject=len(sel), n_pairs=len(ii), sep_range=f"5-{rmax:.0f}\"",
        R_G1=R_of(phi - tg)[0], meanDelta_G1=R_of(phi - tg)[1], R_G2=R_of((90-phi) - tg)[0], R_EQ=R_of(phi - teq)[0], meanDelta_EQ=R_of(phi - teq)[1], R_EQW=R_of(phi + teq)[0]))
df = pd.DataFrame(rows); df.to_csv(OUT/"t1b3b_neighbor_other_bands.csv", index=False); print(df.round(3).to_string(index=False))
