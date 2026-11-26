"""Geometry helpers shared by the verification scripts: neighbours drawn from all accepted parents,
local-frame ellipse masks in the target tangent plane.  Own code (no pilot imports)."""
import numpy as np
import pandas as pd

import xlib as X

par = pd.read_csv(X.PARENTS)
PL = par.pmw_glon_deg.values
PB = par.pmw_glat_deg.values
PA_A = par.FWHMA.values.astype(float)
PB_B = par.FWHMB.values.astype(float)
PPA = par.PA.values.astype(float)
PID = par.clump_id.values
U_T, V_T = X.target_uv_arcsec()  # (50,50) arcsec west/north of target pixel centres


def local_axes(ln, bn, l0, b0):
    """Neighbour's local (west, north) unit vectors expressed in the target tangent plane (u,v)."""
    e0n, east_n, north_n = X.basis(ln, bn)
    eps = 1e-5
    p0 = np.array(X.vec_to_tangent(e0n, l0, b0)[:2])
    pw = np.array(X.vec_to_tangent(e0n - eps * east_n, l0, b0)[:2])
    pn = np.array(X.vec_to_tangent(e0n + eps * north_n, l0, b0)[:2])
    dw = (pw - p0)  # (xi_east, eta_north)
    dn = (pn - p0)
    w = np.array([-dw[0], dw[1]])
    n = np.array([-dn[0], dn[1]])
    return w / np.linalg.norm(w), n / np.linalg.norm(n)


def neighbours_for(cid, l0, b0):
    """All other parents that could touch the 150" field: returns dict arrays."""
    u, v, d = X.uv_of_points(PL, PB, l0, b0)
    r = np.hypot(u, v)
    cand = (PID != cid) & (d > 0) & (r < 106.1 + 1.0 * np.maximum(PA_A, PB_B) + 5.0)
    ii = np.where(cand)[0]
    return ii, u[ii], v[ii]


def ellipse_mask_local(ii, un, vn, l0, b0, scale, local_frame=True):
    """Union (bool 50x50) of the scale*FWHM ellipses of neighbours ii."""
    m = np.zeros((X.NPIX, X.NPIX), bool)
    for k, i in enumerate(ii):
        du = U_T - un[k]
        dv = V_T - vn[k]
        if local_frame:
            w, n = local_axes(PL[i], PB[i], l0, b0)
        else:
            w, n = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        th = np.radians(PPA[i])
        a = np.cos(th) * w + np.sin(th) * n
        b = -np.sin(th) * w + np.cos(th) * n
        pa_ = du * a[0] + dv * a[1]
        pb_ = du * b[0] + dv * b[1]
        r2 = (pa_ / (0.5 * scale * PA_A[i])) ** 2 + (pb_ / (0.5 * scale * PB_B[i])) ** 2
        m |= r2 <= 1.0
    return m


