"""Independent verification library for the 2026-11-25 Hi-GAL image-cutout pilot.

Author: Claude Code (Sonnet 5.5, claude-sonnet-5-5), independent verifier (v2 build check; library copied from the option-B evidence folder).
Written from the policy (Policies/image_cutout_policy_v1.md), the raw maps and the pilot output
files only.  Nothing in the pilot's scripts/ or tests/ directories, and nothing in
Runs/2026-11-15_spatial_datasets_v1/scripts/, was opened, imported or run.

All coordinate maths, the bilinear interpolation, the ellipse masks, the sigma clipping and the
coverage logic below are written here from first principles.  astropy is used only to read FITS
files, and (in clearly labelled cross-checks) to compare my WCS maths with astropy.wcs.
"""
import glob
import os
import re

import numpy as np

P = ("/Users/vold/Documents/Learning/Learning Center/Out of School/"
     "Academic Research & Brainstormed Topics/Astro x AI")
EVID = P + "/Reviews/2026-11-27_claude_image_cutouts_v2_evidence"
PILOT_OUT = P + "/Runs/2026-11-25_image_cutout_pilot_v1/outputs"
OPTB_OUT = P + "/Runs/2026-11-25_image_cutout_option_b_v1/outputs"
V2OUT = P + "/Runs/2026-11-27_image_cutouts_v2/outputs"
MAPDIR = P + "/Maps & Catalog/Map(DS9_Ready)"
PACS_FOOT = P + "/Maps & Catalog/Images/HiGAL_PACS_footprint"
SPIRE_FOOT = P + "/Maps & Catalog/Images/HiGAL_SPIRE_footprint"
PARENTS = (P + "/Maps & Catalog/Data Exploration and Visualization Scripts/"
           "Elia 2021 Molinari 2016 accepted parent clump table/higal_parent_clumps_v1.csv")
ELIA = P + "/Maps & Catalog/Catalogs/Hi-GAL 360º physical properties (Elia 2021)/higal-elia-2021.csv"
ASSEMBLY = P + "/Runs/2026-11-21_model_ready_assembly_v2/outputs"
V1OUT = P + "/Runs/2026-11-15_spatial_datasets_v1/outputs"
SCRATCH = ("/private/tmp/claude-502/-Users-vold-Documents-Learning-Learning-Center-Out-of-School-"
           "Academic-Research---Brainstormed-Topics-Astro-x-AI/06e09333-8e5a-477a-97e5-57579d667411/"
           "scratchpad/indep_v2")
CACHE = SCRATCH + "/cache"

BANDS = [70, 160, 250, 350, 500]
D2R = np.pi / 180.0
ARCSEC = 1.0 / 3600.0
NPIX = 50
SCALE_AS = 3.0
CRPIX_T = (NPIX + 1) / 2.0  # 25.5 (FITS 1-based, grid centre between pixels)
GUARD_AS = 29.698485  # interpolation guard stated in policy section 9 as "29.7 arcsec"

# ICRS -> Galactic rotation matrix (Hipparcos/ESA 1997 definition).  gal_vec = A_G @ icrs_vec
A_G = np.array([
    [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
    [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
    [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])


A_G_HIP = A_G.copy()
FRAME = "hip"


def _astropy_matrix(frame):
    """Numerical galactic->equatorial rotation as realised by astropy's Galactic definition.

    Used ONLY as the authority for the Galactic frame definition (the policy does not say which
    realisation of J2000 is meant); all coordinate maths still runs through my own code.
    Returns A with  gal_vec = A @ eq_vec.
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    M = np.zeros((3, 3))
    for i, (l, b) in enumerate([(0, 0), (90, 0), (0, 90)]):
        c = SkyCoord(l * u.deg, b * u.deg, frame="galactic").transform_to(frame)
        M[:, i] = [np.cos(c.dec.rad) * np.cos(c.ra.rad), np.cos(c.dec.rad) * np.sin(c.ra.rad),
                   np.sin(c.dec.rad)]
    return M.T


def set_frame(name):
    """name: 'hip' (Hipparcos ICRS matrix, own constants), 'icrs' or 'fk5' (astropy definition)."""
    global A_G, FRAME
    if name == "hip":
        A_G = A_G_HIP.copy()
    else:
        A_G = _astropy_matrix(name)
    FRAME = name


def lb2vec(l_deg, b_deg):
    l = np.asarray(l_deg, float) * D2R
    b = np.asarray(b_deg, float) * D2R
    return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], axis=-1)


def vec2lb(v):
    l = np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0
    b = np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))
    return l, b


def gal2eq_vec(vg):
    """Galactic unit vectors (...,3) -> ICRS/J2000 equatorial unit vectors."""
    return vg @ A_G  # row-vector form of  A_G^T @ vg


def eq2gal_vec(ve):
    return ve @ A_G.T


def basis(lon_deg, lat_deg):
    """Unit vectors (centre, east, north) at a point on the sphere for lon/lat in degrees."""
    l = np.asarray(lon_deg, float) * D2R
    b = np.asarray(lat_deg, float) * D2R
    e0 = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], axis=-1)
    east = np.stack([-np.sin(l), np.cos(l), np.zeros_like(l)], axis=-1)
    north = np.stack([-np.sin(b) * np.cos(l), -np.sin(b) * np.sin(l), np.cos(b)], axis=-1)
    return e0, east, north


def tangent_to_vec(xi, eta, lon0, lat0):
    """Gnomonic de-projection.  xi (east) and eta (north) are tangent-plane offsets in RADIANS."""
    e0, east, north = basis(lon0, lat0)
    v = e0 + xi[..., None] * east + eta[..., None] * north
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def vec_to_tangent(v, lon0, lat0):
    """Gnomonic projection of unit vectors onto the tangent plane at (lon0, lat0); radians."""
    e0, east, north = basis(lon0, lat0)
    d = v @ e0
    return (v @ east) / d, (v @ north) / d, d


def target_grid_tangent():
    """Tangent-plane offsets (radians) of the 50x50 target pixel centres.

    FITS pixel p (1-based) has intermediate coordinate x = (p-crpix)*cdelt.  CDELT1 = -3",
    CDELT2 = +3".  x is the east (increasing-l) direction, y the north direction.
    Returns xi_east[iy,ix], eta_north[iy,ix] with array index [row=iy, col=ix] 0-based.
    """
    idx = np.arange(NPIX) + 1.0
    xi = (idx - CRPIX_T) * (-SCALE_AS * ARCSEC) * D2R
    eta = (idx - CRPIX_T) * (+SCALE_AS * ARCSEC) * D2R
    XI, ETA = np.meshgrid(xi, eta)  # [iy, ix]
    return XI, ETA


def grid_eq_vectors(l0, b0):
    """Equatorial unit vectors of the 2500 target pixel centres for a clump at (l0,b0) deg."""
    XI, ETA = target_grid_tangent()
    vg = tangent_to_vec(XI, ETA, l0, b0)
    return gal2eq_vec(vg)  # (50,50,3)


# ---------------------------------------------------------------- source maps
def parse_lon_from_name(name):
    m = re.search(r"_l(\d+(?:\.\d+)?)_", os.path.basename(name))
    return float(m.group(1))


def build_map_index():
    """Return dict band -> sorted list of dict(lon, ds9, gz, instr) from the raw files."""
    idx = {b: [] for b in BANDS}
    # gz lookup: (instr, lon, band) -> path
    gz = {}
    for root, band_set in ((PACS_FOOT, "pacs"), (SPIRE_FOOT, "spire")):
        for f in glob.glob(root + "/l*/*.fits.gz"):
            d = os.path.basename(os.path.dirname(f))
            lon = float(re.match(r"l(\d+(?:\.\d+)?)_", d).group(1))
            nm = os.path.basename(f)
            if band_set == "pacs":
                band = 70 if "_blue_" in nm else 160
            else:
                band = {"psw": 250, "pmw": 350, "plw": 500}[re.search(r"hspire(p[slm]w)", nm).group(1)]
            key = (lon, band)
            assert key not in gz, key
            gz[key] = f
    for f in sorted(glob.glob(MAPDIR + "/HiGAL_l*_image.fits")):
        nm = os.path.basename(f)
        m = re.match(r"HiGAL_l(\d+(?:\.\d+)?)_(\d+)um_image\.fits", nm)
        lon = float(m.group(1))
        band = int(m.group(2))
        idx[band].append(dict(lon=lon, ds9=f, name=nm, gz=gz[(lon, band)]))
    for b in BANDS:
        idx[b].sort(key=lambda d: d["lon"])
    return idx


def cache_path(name):
    return CACHE + "/" + name.replace(".fits", "") + "_valid.npy"


class SrcMap:
    """A raw source map in MJy/sr with a per-pixel validity mask (finite and coverage>0)."""

    def __init__(self, entry, band, need_img=True):
        from astropy.io import fits
        self.entry = entry
        self.band = band
        self.name = entry["name"]
        self.lon = entry["lon"]
        with fits.open(entry["ds9"], memmap=True) as f:
            h = f[0].header
            self.hdr = {k: h.get(k) for k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CDELT1",
                                              "CDELT2", "CROTA2", "CTYPE1", "CTYPE2", "BUNIT",
                                              "EQUINOX", "NAXIS1", "NAXIS2")}
            for k in ("PC1_1", "PC1_2", "PC2_1", "PC2_2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"):
                assert k not in h, (self.name, k)
            assert h.get("CROTA2", 0.0) == 0.0, (self.name, h.get("CROTA2"))
            assert h["CTYPE1"] == "RA---TAN" and h["CTYPE2"] == "DEC--TAN"
            if need_img:
                raw = np.array(f[0].data, dtype=np.float64)
        self.crval1 = self.hdr["CRVAL1"]
        self.crval2 = self.hdr["CRVAL2"]
        self.crpix1 = self.hdr["CRPIX1"]
        self.crpix2 = self.hdr["CRPIX2"]
        self.cdelt1 = self.hdr["CDELT1"]
        self.cdelt2 = self.hdr["CDELT2"]
        self.W = self.hdr["NAXIS1"]
        self.H = self.hdr["NAXIS2"]
        # Jy/pixel -> MJy/sr for PACS: 1/(pixel solid angle [sr] * 1e6)
        if band in (70, 160):
            assert self.hdr["BUNIT"].strip() == "Jy/pixel"
            area_sr = abs(self.cdelt1 * self.cdelt2) * D2R ** 2  # |det| of the pixel matrix
            self.conv = 1.0 / (area_sr * 1e6)
        else:
            assert self.hdr["BUNIT"].strip() == "MJy/sr"
            self.conv = 1.0
        if need_img:
            self.img = raw * self.conv
        self.valid = np.unpackbits(np.load(cache_path(self.name)), axis=None)[: self.H * self.W]
        self.valid = self.valid.reshape(self.H, self.W).astype(bool)
        a0, d0 = np.radians(self.crval1), np.radians(self.crval2)
        self.e0 = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
        self.east = np.array([-np.sin(a0), np.cos(a0), 0.0])
        self.north = np.array([-np.sin(d0) * np.cos(a0), -np.sin(d0) * np.sin(a0), np.cos(d0)])

    def vec_to_pix0(self, v):
        """Equatorial unit vectors (...,3) -> 0-based (col,row) float pixel coords; nan if behind."""
        d = v @ self.e0
        xi = (v @ self.east) / d
        eta = (v @ self.north) / d
        x_deg = xi / D2R
        y_deg = eta / D2R
        px = self.crpix1 + x_deg / self.cdelt1  # FITS 1-based
        py = self.crpix2 + y_deg / self.cdelt2
        bad = d <= 0
        px = np.where(bad, np.nan, px)
        py = np.where(bad, np.nan, py)
        return px - 1.0, py - 1.0

    def pix0_to_eqvec(self, cx, cy):
        """0-based array pixel coords (col,row) -> equatorial unit vectors (inverse gnomonic)."""
        x = (np.asarray(cx, float) + 1 - self.crpix1) * self.cdelt1 * D2R
        y = (np.asarray(cy, float) + 1 - self.crpix2) * self.cdelt2 * D2R
        v = self.e0 + x[..., None] * self.east + y[..., None] * self.north
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def interp(self, v, with_value=True):
        """Explicit bilinear interpolation.

        Returns (value, wvalid, pix_x, pix_y) where wvalid is the summed bilinear weight carried by
        valid source pixels (0 if outside the array), value = sum(w*img over valid)/wvalid.
        A target pixel is 'valid' if wvalid >= 1-1e-6.
        """
        px, py = self.vec_to_pix0(v)
        ok = np.isfinite(px) & np.isfinite(py) & (px >= 0) & (px <= self.W - 1) & \
            (py >= 0) & (py <= self.H - 1)
        pxs = np.where(ok, px, 0.0)
        pys = np.where(ok, py, 0.0)
        x0 = np.floor(pxs).astype(np.int64)
        y0 = np.floor(pys).astype(np.int64)
        tx = pxs - x0
        ty = pys - y0
        x1 = np.minimum(x0 + 1, self.W - 1)
        y1 = np.minimum(y0 + 1, self.H - 1)
        w00 = (1 - tx) * (1 - ty)
        w10 = tx * (1 - ty)
        w01 = (1 - tx) * ty
        w11 = tx * ty
        v00 = self.valid[y0, x0]
        v10 = self.valid[y0, x1]
        v01 = self.valid[y1, x0]
        v11 = self.valid[y1, x1]
        wv = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11
        wv = np.where(ok, wv, 0.0)
        val = None
        if with_value:
            num = np.zeros_like(wv)
            den = np.zeros_like(wv)
            for w, vv, yy, xx in ((w00, v00, y0, x0), (w10, v10, y0, x1),
                                  (w01, v01, y1, x0), (w11, v11, y1, x1)):
                g = vv & ok
                iv = np.where(g, self.img[yy, xx], 0.0)
                num = num + np.where(g, w * iv, 0.0)
                den = den + np.where(g, w * np.abs(iv), 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                val = np.where(wv > 0, num / np.where(wv > 0, wv, 1.0), np.nan)
                self.last_den = np.where(wv > 0, den / np.where(wv > 0, wv, 1.0), np.nan)
        return val, wv, px, py


# ---------------------------------------------------------------- ellipses
def ellipse_inside(u_as, v_as, FWHMA, FWHMB, PA_deg, scale=1.0):
    """True where (u,v) is inside the ellipse with FULL axes scale*FWHMA, scale*FWHMB.

    (u, v) are offsets in arcsec toward Galactic WEST and NORTH.  The A axis lies at PA measured
    counter-clockwise from west toward north (G3 convention); semi-axes are FWHM/2.
    Returns the scaled radius too.
    """
    th = np.radians(PA_deg)
    ca, sa = np.cos(th), np.sin(th)
    pa_ = u_as * ca + v_as * sa
    pb_ = -u_as * sa + v_as * ca
    r2 = (pa_ / (0.5 * scale * FWHMA)) ** 2 + (pb_ / (0.5 * scale * FWHMB)) ** 2
    return r2 <= 1.0, np.sqrt(r2)


def target_uv_arcsec():
    """(u west, v north) offsets in arcsec of the 50x50 pixel centres, tangent plane."""
    XI, ETA = target_grid_tangent()
    asec = 1.0 / (D2R * ARCSEC)
    return -XI * asec, ETA * asec


def uv_of_points(l, b, l0, b0):
    """Tangent-plane (west, north) offsets in arcsec at centre (l0,b0) of points (l,b) deg."""
    v = lb2vec(l, b)
    xi, eta, d = vec_to_tangent(v, l0, b0)
    asec = 1.0 / (D2R * ARCSEC)
    return -xi * asec, eta * asec, d


# ---------------------------------------------------------------- background estimator
def clipped_median(x, nsig=3.0, maxiter=5, sigma_kind="std"):
    """3-sigma clipped median, at most maxiter clipping iterations.

    sigma_kind: 'std' (standard deviation of the surviving values) or 'mad' (1.4826*MAD about the
    median).  Returns (median, n_kept, robust_scatter_1.4826MAD_of_kept, n_iterations_used).
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n_it = 0
    for _ in range(maxiter):
        if x.size == 0:
            break
        c = np.median(x)
        if sigma_kind == "std":
            s = x.std()
        else:
            s = 1.4826 * np.median(np.abs(x - c))
        keep = np.abs(x - c) <= nsig * s
        n_it += 1
        if keep.all():
            break
        x = x[keep]
    if x.size == 0:
        return np.nan, 0, np.nan, n_it
    c = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - c))
    return float(c), int(x.size), float(mad), n_it
