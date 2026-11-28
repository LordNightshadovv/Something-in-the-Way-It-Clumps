"""P5 helpers: correct Galactic -> ICRS ellipse geometry and a corrected two-dimensional offset chi-square.

Pure NumPy; astropy is used only by the tests as an independent reference. Nothing in the frozen October
scripts is edited. The two defects this module corrects are documented exactly in the run README
("P5: what the frozen lines do") and summarised here.

1. Ellipse overlay (frozen `prepare_blinded_image_review.py` lines 87-88). The parent ellipse is defined in the
   GALACTIC frame (G3 convention, as used correctly by `Runs/2026-10-20_g3_v1/scripts/filter_catalogs_g3.py`):
   the stored axis A (semi-axis FWHMA/2) lies along the bearing PA - 90 deg and axis B (FWHMB/2) along the
   bearing PA, bearings measured from Galactic north through Galactic east. The overlay instead

       east  = a*cos(t)*cos(pa) - b*sin(t)*sin(pa);   north = a*cos(t)*sin(pa) + b*sin(t)*cos(pa)
       era   = pmw_ra  + east /(3600*cos(pmw_dec));   edec  = pmw_dec + north/3600

   applies the offsets along ICRS east/north (the Galactic-to-ICRS rotation angle, up to about 62 degrees, is
   ignored) and, in addition, treats PA as an angle counter-clockwise from east (axis A on the bearing
   90 - PA, axis B on the bearing -PA), which is a reflection of the G3 axes, not a rotation of them.

2. Offset chi-square (frozen `crossmatch_surveys_g3_v1.py` lines 372-380 with 391-399). The east offset
   `dra = (ra_r - ra_l) * cos(mean dec) * 3600` is already a tangent-plane (on-sky) quantity. The east sigma
   (`dra`/`sigra` columns, arcsec) is also an on-sky quantity per the audit finding P5, yet the frozen code
   multiplies it by cos(dec) again (`sx = sigma_east * cos(dec)`, and the correlation cross term by cos(dec)),
   which shrinks the east variance by cos^2(dec) and inflates chi-square wherever the offset has an east
   component. The corrected function below does not apply that factor. Whether a catalogue sigma column is
   on-sky or in coordinate-RA units must be confirmed from the catalogue documentation; the
   `sigma_east_in_ra_coordinate_units` switch exists for that case.
"""
from __future__ import annotations

import numpy as np

# IAU 1958 / J2000 Galactic frame definition (Blaauw et al.; Hipparcos vol. 1, section 1.5.3).
ALPHA_NGP_DEG = 192.85948
DELTA_NGP_DEG = 27.12825
L_NCP_DEG = 122.93192


def _unit(lon_deg, lat_deg) -> np.ndarray:
    lon, lat = np.deg2rad(np.asarray(lon_deg, dtype="float64")), np.deg2rad(np.asarray(lat_deg, dtype="float64"))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _lonlat(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vector = np.asarray(vector, dtype="float64")
    lon = np.rad2deg(np.arctan2(vector[..., 1], vector[..., 0])) % 360.0
    lat = np.rad2deg(np.arcsin(np.clip(vector[..., 2], -1.0, 1.0)))
    return lon, lat


def galactic_axes_in_icrs() -> np.ndarray:
    """Rows are the Galactic x, y, z axes expressed in ICRS Cartesian coordinates (so R @ v_icrs = v_gal)."""
    z = _unit(ALPHA_NGP_DEG, DELTA_NGP_DEG)
    # The north celestial pole has Galactic longitude L_NCP and latitude DELTA_NGP.
    p = _unit(L_NCP_DEG, DELTA_NGP_DEG)
    e_z = np.array([0.0, 0.0, 1.0])
    t = e_z - p[2] * z
    x = (p[0] * t - p[1] * np.cross(z, t)) / (p[0] ** 2 + p[1] ** 2)
    y = np.cross(z, x)
    return np.stack([x, y, z])


_R_ICRS_TO_GAL = galactic_axes_in_icrs()


def icrs_to_galactic(ra_deg, dec_deg) -> tuple[np.ndarray, np.ndarray]:
    return _lonlat(_unit(ra_deg, dec_deg) @ _R_ICRS_TO_GAL.T)


def galactic_to_icrs(l_deg, b_deg) -> tuple[np.ndarray, np.ndarray]:
    return _lonlat(_unit(l_deg, b_deg) @ _R_ICRS_TO_GAL)


def galactic_north_position_angle_in_icrs(ra_deg, dec_deg) -> np.ndarray:
    """Position angle of Galactic north at an ICRS position, degrees from ICRS north through ICRS east.

    A bearing measured from Galactic north through Galactic east at the same point becomes
    `bearing + this angle` when measured from ICRS north through ICRS east (both frames have east counter-
    clockwise on a north-up sky, so the sense of rotation is preserved). Undefined at the celestial poles.
    """
    ra, dec = np.deg2rad(np.asarray(ra_deg, dtype="float64")), np.deg2rad(np.asarray(dec_deg, dtype="float64"))
    a_g, d_g = np.deg2rad(ALPHA_NGP_DEG), np.deg2rad(DELTA_NGP_DEG)
    numerator = np.cos(d_g) * np.sin(a_g - ra)
    denominator = np.sin(d_g) * np.cos(dec) - np.cos(d_g) * np.sin(dec) * np.cos(a_g - ra)
    return np.rad2deg(np.arctan2(numerator, denominator)) % 360.0


def position_angle_galactic_to_icrs(pa_galactic_deg, ra_deg, dec_deg) -> np.ndarray:
    """Convert a position angle (north through east) in the Galactic frame to the ICRS frame at (ra, dec)."""
    return (np.asarray(pa_galactic_deg, dtype="float64") + galactic_north_position_angle_in_icrs(ra_deg, dec_deg)) % 360.0


def g3_axis_bearings(pa_deg) -> tuple[np.ndarray, np.ndarray]:
    """Bearings (north through east, Galactic frame) of the stored axes A and B in the G3 convention."""
    pa = np.asarray(pa_deg, dtype="float64")
    return (pa - 90.0) % 360.0, pa % 360.0


def _offset_to_galactic(l0_deg, b0_deg, east_arcsec, north_arcsec) -> tuple[np.ndarray, np.ndarray]:
    """Exact inverse of an astropy SkyOffsetFrame (rotation 0): tangent offsets (lon, lat) about (l0, b0)."""
    center = _unit(l0_deg, b0_deg)
    east_axis = np.array([-np.sin(np.deg2rad(l0_deg)), np.cos(np.deg2rad(l0_deg)), 0.0])
    north_axis = np.cross(center, east_axis)
    lon, lat = np.deg2rad(np.asarray(east_arcsec) / 3600.0), np.deg2rad(np.asarray(north_arcsec) / 3600.0)
    local = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    vector = local[..., :1] * center + local[..., 1:2] * east_axis + local[..., 2:3] * north_axis
    return _lonlat(vector)


def ellipse_outline_icrs(ra_deg: float, dec_deg: float, fwhma_arcsec: float, fwhmb_arcsec: float, pa_deg: float, n: int = 181):
    """ICRS (ra, dec) of the G3 parent ellipse outline, ready for `wcs.world_to_pixel_values`.

    Axis A (semi-axis FWHMA/2) is on the Galactic bearing PA - 90, axis B (FWHMB/2) on the bearing PA, as in
    `filter_catalogs_g3.py` (q = (x_A/a)^2 + (y_B/b)^2 with x_A = -E cos(PA) + N sin(PA), y_B = E sin(PA) + N cos(PA)).
    """
    a, b = fwhma_arcsec / 2.0, fwhmb_arcsec / 2.0
    pa = np.deg2rad(pa_deg)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    x_a, y_b = a * np.cos(t), b * np.sin(t)
    east = -x_a * np.cos(pa) + y_b * np.sin(pa)
    north = x_a * np.sin(pa) + y_b * np.cos(pa)
    l0, b0 = icrs_to_galactic(ra_deg, dec_deg)
    l, b_lat = _offset_to_galactic(float(l0), float(b0), east, north)
    return galactic_to_icrs(l, b_lat)


def frozen_october_overlay_outline(ra_deg: float, dec_deg: float, fwhma_arcsec: float, fwhmb_arcsec: float, pa_deg: float, n: int = 181):
    """What `prepare_blinded_image_review.py` lines 87-88 drew (kept only to document and regress the defect)."""
    a, b = fwhma_arcsec / 2.0, fwhmb_arcsec / 2.0
    pa = np.deg2rad(pa_deg)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    east = a * np.cos(t) * np.cos(pa) - b * np.sin(t) * np.sin(pa)
    north = a * np.cos(t) * np.sin(pa) + b * np.sin(t) * np.cos(pa)
    return ra_deg + east / (3600.0 * np.cos(np.deg2rad(dec_deg))), dec_deg + north / 3600.0


def galactic_ellipse_q(ra_deg, dec_deg, center_ra_deg: float, center_dec_deg: float, fwhma_arcsec: float, fwhmb_arcsec: float, pa_deg: float):
    """q = (x_A/a)^2 + (y_B/b)^2 for ICRS points about an ICRS-given ellipse centre, with offsets taken in the Galactic frame.

    This is the membership statistic of the production filter (q <= 1 inside). Offsets are the tangent-plane
    (east, north) coordinates in the Galactic frame about the ellipse centre.
    """
    l0, b0 = icrs_to_galactic(center_ra_deg, center_dec_deg)
    l, b_lat = icrs_to_galactic(ra_deg, dec_deg)
    point = _unit(l, b_lat)
    center = _unit(float(l0), float(b0))
    east_axis = np.array([-np.sin(np.deg2rad(float(l0))), np.cos(np.deg2rad(float(l0))), 0.0])
    north_axis = np.cross(center, east_axis)
    local = np.stack([point @ center, point @ east_axis, point @ north_axis], axis=-1)
    east = np.rad2deg(np.arctan2(local[..., 1], local[..., 0])) * 3600.0
    north = np.rad2deg(np.arcsin(np.clip(local[..., 2], -1.0, 1.0))) * 3600.0
    pa = np.deg2rad(pa_deg)
    x_a = -east * np.cos(pa) + north * np.sin(pa)
    y_b = east * np.sin(pa) + north * np.cos(pa)
    return (x_a / (fwhma_arcsec / 2.0)) ** 2 + (y_b / (fwhmb_arcsec / 2.0)) ** 2


# ------------------------------------------------------------------------------------ offset chi-square

def tangent_plane_offsets(ra_left, dec_left, ra_right, dec_right) -> tuple[np.ndarray, np.ndarray]:
    """East and north offsets (right minus left) in arcsec. The east offset already includes cos(mean dec)."""
    ra_l, dec_l = np.asarray(ra_left, dtype="float64"), np.asarray(dec_left, dtype="float64")
    ra_r, dec_r = np.asarray(ra_right, dtype="float64"), np.asarray(dec_right, dtype="float64")
    east = ((ra_r - ra_l + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad((dec_r + dec_l) / 2.0)) * 3600.0
    north = (dec_r - dec_l) * 3600.0
    return east, north


def covariance_terms(sigma_east, sigma_north, rho=None, rule: str = "correlation", dec_deg=None, sigma_east_in_ra_coordinate_units: bool = False):
    """(var_east, var_north, cov_en) in arcsec^2 for one catalogue.

    `sigma_east` and `sigma_north` are on-sky arcsec by default and are NOT multiplied by cos(dec). If a
    catalogue gives the east sigma in coordinate-RA units, set `sigma_east_in_ra_coordinate_units=True` and
    pass `dec_deg`; only then is cos(dec) applied (once). `rule` is "correlation" (cov = rho * sx * sy) or
    "sigradec_signed_square" (cov = rho * |rho|, the AllWISE convention in `matching_config_g3.yaml`).
    """
    sx = np.asarray(sigma_east, dtype="float64")
    sy = np.asarray(sigma_north, dtype="float64")
    scale = 1.0
    if sigma_east_in_ra_coordinate_units:
        if dec_deg is None:
            raise ValueError("dec_deg is required when the east sigma is in coordinate-RA units")
        scale = np.cos(np.deg2rad(np.asarray(dec_deg, dtype="float64")))
    sx = sx * scale
    if rho is None:
        cov = np.zeros_like(sx)
    else:
        rho = np.asarray(rho, dtype="float64")
        if rule == "sigradec_signed_square":
            cov = rho * np.abs(rho) * scale
        elif rule == "correlation":
            cov = rho * sx * sy
        else:
            raise ValueError(f"unknown covariance rule {rule!r}")
    return sx * sx, sy * sy, cov


def offset_chi2_2d(east_arcsec, north_arcsec, var_east, var_north, cov_en):
    """chi^2 = d^T C^-1 d for the summed covariance; NaN where C is not positive definite."""
    east, north, var_e, var_n, cov = np.broadcast_arrays(*(np.asarray(v, dtype="float64") for v in (east_arcsec, north_arcsec, var_east, var_north, cov_en)))
    det = var_e * var_n - cov * cov
    ok = (var_e > 0) & (var_n > 0) & (det > 0) & np.isfinite(det)
    chi2 = np.full(det.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        value = (var_n * east ** 2 + var_e * north ** 2 - 2.0 * cov * east * north) / det
    chi2[ok] = value[ok]
    return chi2


def frozen_october_offset_chi2_2d(east_arcsec, north_arcsec, sigma_east_pair, sigma_north_pair, dec_pair_deg, rho_pair=(None, None), rules=("correlation", "correlation")):
    """The frozen computation: each catalogue's east sigma and cross term are scaled by cos(its own dec).

    `sigma_*_pair`, `dec_pair_deg`, `rho_pair` and `rules` are (left, right) tuples. Kept only to document and
    regress the defect against `offset_chi2_2d`.
    """
    terms = [covariance_terms(se, sn, rho, rule, dec_deg=dec, sigma_east_in_ra_coordinate_units=True)
             for se, sn, rho, rule, dec in zip(sigma_east_pair, sigma_north_pair, rho_pair, rules, dec_pair_deg)]
    var_e = terms[0][0] + terms[1][0]
    var_n = terms[0][1] + terms[1][1]
    cov = terms[0][2] + terms[1][2]
    return offset_chi2_2d(east_arcsec, north_arcsec, var_e, var_n, cov)


def combined_offset_chi2_2d(east_arcsec, north_arcsec, sigma_east_pair, sigma_north_pair, rho_pair=(None, None), rules=("correlation", "correlation")):
    """Corrected chi^2 for a two-catalogue pair: sigmas are on-sky arcsec and are not scaled by cos(dec)."""
    terms = [covariance_terms(se, sn, rho, rule) for se, sn, rho, rule in zip(sigma_east_pair, sigma_north_pair, rho_pair, rules)]
    return offset_chi2_2d(east_arcsec, north_arcsec, terms[0][0] + terms[1][0], terms[0][1] + terms[1][1], terms[0][2] + terms[1][2])
