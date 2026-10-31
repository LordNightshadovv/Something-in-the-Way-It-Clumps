import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
import numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

def eta_of(ra, dec, step_deg=0.01):
    """PA (E of N, equatorial) of local Galactic +b direction, plus +l direction; arrays in deg."""
    c = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame="icrs")
    g = c.galactic
    cb = np.cos(g.b.rad)
    nb = SkyCoord(l=g.l, b=g.b + step_deg*u.deg, frame="galactic").icrs
    nl = SkyCoord(l=g.l + (step_deg/cb)*u.deg, b=g.b, frame="galactic").icrs
    eta_b = c.position_angle(nb).deg
    eta_l = c.position_angle(nl).deg
    return g.l.deg, g.b.deg, eta_b, eta_l

if __name__ == "__main__":
    par = pd.read_csv(PARENT)
    l, b, eb, el = eta_of(par.pmw_ra.values, par.pmw_dec.values)
    _, _, eb2, el2 = eta_of(par.pmw_ra.values, par.pmw_dec.values, step_deg=0.001)
    d = ((el - eb) + 180) % 360 - 180
    print("n parents", len(par))
    print("handedness: (eta_l - eta_b) wrapped to [-180,180): min/median/max", d.min(), np.median(d), d.max())
    print("max |eta_b(step .01) - eta_b(step .001)| deg", np.abs(((eb-eb2)+180)%360-180).max())
    # compare with pmw_glon/glat columns in parent table
    dl = ((l - par.pmw_glon_deg.values) + 180) % 360 - 180
    print("max |l - pmw_glon_deg| arcsec", np.abs(dl*np.cos(np.radians(b))).max()*3600, " max |b - pmw_glat_deg| arcsec", np.abs(b-par.pmw_glat_deg.values).max()*3600)
    print("eta min/median/max", eb.min(), np.median(eb), eb.max())
    lw = np.where(l>180, l-360, l)
    print("glon range (wrapped)", lw.min(), lw.max(), " count l>180:", (l>180).sum())
    # table vs l bins
    bins = np.arange(-70, 80, 10)
    rows=[]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (lw>=lo)&(lw<hi)
        if m.sum()==0: continue
        rows.append(dict(l_lo=lo,l_hi=hi,n=int(m.sum()),eta_min=eb[m].min(),eta_med=np.median(eb[m]),eta_max=eb[m].max(),b_med=np.median(b[m])))
    t = pd.DataFrame(rows)
    print(t.round(2).to_string(index=False))
    t.to_csv(OUT/"t1a_eta_vs_l.csv", index=False)
    pd.DataFrame(dict(clump_id=par.clump_id, l=l, b=b, eta_deg=eb)).to_csv(OUT/"t1a_eta_per_parent.csv", index=False)
    # Analytic check: at the Galactic Centre-ish l=0,b=0
    l0, b0, e0, el0 = eta_of(np.array([266.4051]), np.array([-28.9362]))
    print("Sgr A* area: l,b", l0, b0, "eta_b", e0, "eta_l", el0)
