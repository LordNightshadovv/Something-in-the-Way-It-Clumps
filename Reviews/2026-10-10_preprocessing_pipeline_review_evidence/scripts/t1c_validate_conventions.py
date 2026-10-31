"""Independent validation of the G1/G2/G3 implementations in t1c_membership.py on the AllWISE raw pairings:
 (1) G1 (Galactic offsets, PA from Galactic north toward +l) must equal E0-style equatorial offsets with PA_eq = PA + eta (eta from t1a).
 (2) PA_eq = PA - eta (wrong handedness) is a negative control: it should NOT match G1.
 (3) G2 == G1 with PA' = 90-PA ; G3 == G1 with PA' = PA-90 (algebraic identities)."""
import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from ipac_fast import iter_columns, to_float, to_int
from t1a_eta import eta_of
import numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

par = pd.read_csv(PARENT).sort_values("clump_id").reset_index(drop=True)
l0, b0, eta, _ = eta_of(par.pmw_ra.values, par.pmw_dec.values)
ids = par.clump_id.values
rows = []
for s, c in iter_columns(ALLWISE_TBL, ["clump_id_01", "ra", "dec"], chunk_rows=500000):
    cid = to_int(c["clump_id_01"]); ra = to_float(c["ra"]); dec = to_float(c["dec"])
    rows.append(pd.DataFrame(dict(cid=cid, ra=ra, dec=dec)))
d = pd.concat(rows, ignore_index=True)
pos = np.searchsorted(ids, d.cid.values)
A = par.FWHMA.values[pos]/2; B = par.FWHMB.values[pos]/2; PA = np.deg2rad(par.PA.values[pos]); et = np.deg2rad(eta[pos])
cen = SkyCoord(ra=par.pmw_ra.values[pos]*u.deg, dec=par.pmw_dec.values[pos]*u.deg)
src = SkyCoord(ra=d.ra.values*u.deg, dec=d.dec.values*u.deg)
e, n = cen.spherical_offsets_to(src); E = e.arcsec; N = n.arcsec
cg = SkyCoord(l=l0[pos]*u.deg, b=b0[pos]*u.deg, frame="galactic")
dl, db = cg.spherical_offsets_to(src.galactic); X = dl.arcsec; Y = db.arcsec
def inside_eq(theta):
    a_ = E*np.sin(theta) + N*np.cos(theta); b_ = E*np.cos(theta) - N*np.sin(theta)
    return (a_/A)**2 + (b_/B)**2 <= 1
def inside_gal1(phi):
    a_ = X*np.sin(phi) + Y*np.cos(phi); b_ = X*np.cos(phi) - Y*np.sin(phi)
    return (a_/A)**2 + (b_/B)**2 <= 1
g1 = inside_gal1(PA)
g2 = (((X*np.cos(PA) + Y*np.sin(PA))/A)**2 + ((-X*np.sin(PA) + Y*np.cos(PA))/B)**2) <= 1
g3 = (((-X*np.cos(PA) + Y*np.sin(PA))/A)**2 + ((-X*np.sin(PA) - Y*np.cos(PA))/B)**2) <= 1
res = {
 "rows": len(d),
 "G1_inside": int(g1.sum()),
 "E0_with_PA_plus_eta_inside": int(inside_eq(PA+et).sum()),
 "G1_vs_E0(PA+eta)_rows_differing": int((g1 != inside_eq(PA+et)).sum()),
 "E0_with_PA_minus_eta_inside": int(inside_eq(PA-et).sum()),
 "G1_vs_E0(PA-eta)_rows_differing (negative control)": int((g1 != inside_eq(PA-et)).sum()),
 "G2_vs_G1(90-PA)_rows_differing": int((g2 != inside_gal1(np.pi/2-PA)).sum()),
 "G3_vs_G1(PA-90)_rows_differing": int((g3 != inside_gal1(PA-np.pi/2)).sum()),
 "plain E0_vs_G1_rows_differing": int((inside_eq(PA) != g1).sum()),
 "max|eta_mean_over_rows - eta| (deg)": float(np.degrees(np.abs(et - np.deg2rad(np.mean(eta)))).max()),
}
import json; print(json.dumps(res, indent=1)); json.dump(res, open(OUT/"t1c_validate_conventions.json", "w"), indent=1)
