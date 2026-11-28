"""P5 geometry and chi-square tests. astropy is the independent reference for every frame transformation."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p5_geometry as g  # noqa: E402

astropy = pytest.importorskip("astropy")  # astropy 5.3.4 is installed here; the suite is run with no skips
import astropy.units as u  # noqa: E402
from astropy.coordinates import SkyCoord  # noqa: E402

RNG = np.random.default_rng(20261128)


def random_sky(n=400, dec_limit=85.0):
    ra = RNG.uniform(0, 360, n)
    dec = np.rad2deg(np.arcsin(RNG.uniform(np.sin(np.deg2rad(-dec_limit)), np.sin(np.deg2rad(dec_limit)), n)))
    return ra, dec


def test_the_astropy_reference_is_available():
    assert astropy.__version__


def test_icrs_galactic_rotation_matches_astropy_to_better_than_50_mas():
    ra, dec = random_sky()
    l, b = g.icrs_to_galactic(ra, dec)
    ref = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").galactic
    sep = SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic").separation(ref).arcsec
    assert sep.max() < 0.05  # ICRS-FK5 frame bias is ~20 mas, which astropy includes and the analytic rotation does not
    ra2, dec2 = g.galactic_to_icrs(l, b)
    back = SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg).separation(SkyCoord(ra=ra * u.deg, dec=dec * u.deg)).arcsec
    assert back.max() < 1e-6


def test_rotation_matrix_is_orthonormal_and_right_handed():
    r = g.galactic_axes_in_icrs()
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-14)
    assert np.isclose(np.linalg.det(r), 1.0)
    # The Galactic centre direction (l=b=0) in ICRS is RA ~ 266.405, Dec ~ -28.936.
    ra, dec = g.galactic_to_icrs(0.0, 0.0)
    assert abs(float(ra) - 266.40499) < 1e-3 and abs(float(dec) + 28.93617) < 1e-3


def test_galactic_north_position_angle_matches_astropy_position_angle():
    """Reference: PA from ICRS north through east of a point a small step toward Galactic north."""
    ra, dec = random_sky(300, dec_limit=80.0)
    centre = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    step = centre.galactic.directional_offset_by(0 * u.deg, 0.5 * u.arcsec)  # due Galactic north
    reference = centre.position_angle(step.icrs).deg % 360.0
    mine = g.galactic_north_position_angle_in_icrs(ra, dec)
    diff = (mine - reference + 180.0) % 360.0 - 180.0
    assert np.abs(diff).max() < 1e-3


def _angle_difference(a, b):
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def test_position_angle_analytic_cases():
    # Same meridian as the north Galactic pole and south of it: the pole is due north.
    assert _angle_difference(g.galactic_north_position_angle_in_icrs(g.ALPHA_NGP_DEG, 10.0), 0.0) < 1e-9
    # Same meridian but north of the pole's declination: the pole is due south.
    assert _angle_difference(g.galactic_north_position_angle_in_icrs(g.ALPHA_NGP_DEG, 60.0), 180.0) < 1e-9
    # Opposite meridian: the shorter arc to the pole runs over the celestial pole (north) when dec > -27.128 deg
    # (arc length 180 - dec - 27.128 < 180) and over the south celestial pole otherwise.
    opposite = (g.ALPHA_NGP_DEG + 180.0) % 360.0
    assert _angle_difference(g.galactic_north_position_angle_in_icrs(opposite, -10.0), 0.0) < 1e-9
    assert _angle_difference(g.galactic_north_position_angle_in_icrs(opposite, -40.0), 180.0) < 1e-9
    # At the Galactic centre the plane runs at position angle 31.4 degrees, so Galactic north (perpendicular) is
    # at 31.4 - 90 = -58.6 degrees, i.e. 58.6 degrees WEST of celestial north.
    ra, dec = g.galactic_to_icrs(0.0, 0.0)
    assert _angle_difference(g.galactic_north_position_angle_in_icrs(ra, dec), -58.5979) < 5e-3


def test_position_angle_conversion_adds_the_rotation_angle():
    ra, dec = random_sky(50, dec_limit=70.0)
    pa = RNG.uniform(0, 360, 50)
    expected = (pa + g.galactic_north_position_angle_in_icrs(ra, dec)) % 360.0
    assert np.allclose(g.position_angle_galactic_to_icrs(pa, ra, dec), expected)
    # An axis drawn with the converted ICRS bearing must point where the Galactic bearing points on the sky.
    centre = SkyCoord(l=30.0 * u.deg, b=0.2 * u.deg, frame="galactic")
    ic = centre.icrs
    target = centre.directional_offset_by(37.0 * u.deg, 60 * u.arcsec).icrs
    pa_icrs = float(g.position_angle_galactic_to_icrs(37.0, ic.ra.deg, ic.dec.deg))
    assert abs(((ic.position_angle(target).deg - pa_icrs) + 180.0) % 360.0 - 180.0) < 2e-3


@pytest.mark.parametrize("l0,b0,fa,fb,pa", [
    (0.0, 0.0, 40.0, 20.0, 0.0), (30.0, -0.3, 40.0, 20.0, 39.6), (359.999, 0.5, 20.0, 40.0, -35.0),
    (120.0, -30.0, 40.0, 20.0, 219.6), (47.0, 0.1, 72.0, 24.0, 90.0), (12.5, -0.8, 33.0, 31.0, 143.0),
])
def test_outline_lies_on_the_production_ellipse_in_the_galactic_frame(l0, b0, fa, fb, pa):
    """Every outline point must have q == 1 under the production filter's own recipe (astropy Galactic offsets)."""
    centre = SkyCoord(l=l0 * u.deg, b=b0 * u.deg, frame="galactic")
    ic = centre.icrs
    ra, dec = g.ellipse_outline_icrs(ic.ra.deg, ic.dec.deg, fa, fb, pa, n=73)
    points = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    east, north = centre.spherical_offsets_to(points.galactic)
    east, north = east.to_value(u.arcsec), north.to_value(u.arcsec)
    angle = np.deg2rad(pa)
    x_a = -east * np.cos(angle) + north * np.sin(angle)
    y_b = east * np.sin(angle) + north * np.cos(angle)
    q = (x_a / (fa / 2.0)) ** 2 + (y_b / (fb / 2.0)) ** 2
    assert np.abs(q - 1.0).max() < 5e-6  # sub-milliarcsecond: astropy's ICRS-FK5 bias enters only at ~1e-5 of the axis
    # And the library's own membership statistic agrees on the same points.
    q_lib = g.galactic_ellipse_q(ra, dec, ic.ra.deg, ic.dec.deg, fa, fb, pa)
    assert np.abs(q_lib - 1.0).max() < 5e-6


def test_axis_bearings_follow_the_g3_convention_against_astropy():
    centre = SkyCoord(l=25.0 * u.deg, b=0.1 * u.deg, frame="galactic")
    ic = centre.icrs
    pa, fa, fb = 52.0, 60.0, 24.0
    a_bearing, b_bearing = g.g3_axis_bearings(pa)
    ra, dec = g.ellipse_outline_icrs(ic.ra.deg, ic.dec.deg, fa, fb, pa, n=361)
    pts = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    separation = centre.separation(pts).arcsec
    # The farthest outline point lies on the longer semi-axis (A here), the nearest on the shorter one (B).
    far = pts[int(np.argmax(separation))]
    near = pts[int(np.argmin(separation))]
    bearing_far = centre.galactic.position_angle(far.galactic).deg % 360.0
    bearing_near = centre.galactic.position_angle(near.galactic).deg % 360.0
    d = lambda x, y: abs((x - y + 90.0) % 180.0 - 90.0)  # axes are bearings modulo 180
    assert d(bearing_far, a_bearing) < 0.5 and d(bearing_near, b_bearing) < 0.5
    assert abs(separation.max() - fa / 2.0) < 1e-3 and abs(separation.min() - fb / 2.0) < 1e-3


def test_frozen_october_overlay_is_not_the_production_ellipse():
    """Documents the defect: the same ellipse drawn the frozen way violates the production membership test."""
    worst = []
    for l0, b0, pa in [(30.0, -0.3, 39.6), (12.5, -0.8, 143.0), (47.0, 0.1, 90.0), (50.0, 0.2, 10.0)]:
        ic = SkyCoord(l=l0 * u.deg, b=b0 * u.deg, frame="galactic").icrs
        ra, dec = g.frozen_october_overlay_outline(ic.ra.deg, ic.dec.deg, 40.0, 20.0, pa, n=73)
        q = g.galactic_ellipse_q(ra, dec, ic.ra.deg, ic.dec.deg, 40.0, 20.0, pa)
        worst.append(np.abs(q - 1.0).max())
    assert min(worst) > 0.5  # every case is wrong by a large fraction of the ellipse size
    ic = SkyCoord(l=30.0 * u.deg, b=0.0 * u.deg, frame="galactic").icrs
    rotation = float(g.galactic_north_position_angle_in_icrs(ic.ra.deg, ic.dec.deg))
    wrapped = (rotation + 180.0) % 360.0 - 180.0
    assert -70.0 < wrapped < -55.0  # about -62.8 deg at l=30: the neglected Galactic-to-ICRS rotation in the inner Galaxy


def test_tangent_plane_offsets_agree_with_astropy_for_small_separations():
    ra, dec = random_sky(200, dec_limit=60.0)
    d_east, d_north = RNG.uniform(-2.5, 2.5, 200), RNG.uniform(-2.5, 2.5, 200)
    left = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    right = left.spherical_offsets_by(d_east * u.arcsec, d_north * u.arcsec)
    east, north = g.tangent_plane_offsets(left.ra.deg, left.dec.deg, right.ra.deg, right.dec.deg)
    assert np.abs(east - d_east).max() < 5e-4 and np.abs(north - d_north).max() < 5e-4


def test_chi2_matches_a_direct_mahalanobis_distance():
    n = 500
    east, north = RNG.normal(0, 1.2, n), RNG.normal(0, 1.2, n)
    sx, sy = RNG.uniform(0.1, 0.8, n), RNG.uniform(0.1, 0.8, n)
    rho = RNG.uniform(-0.8, 0.8, n)
    var_e, var_n, cov = sx * sx, sy * sy, rho * sx * sy
    chi2 = g.offset_chi2_2d(east, north, var_e, var_n, cov)
    expected = np.empty(n)
    for i in range(n):
        c = np.array([[var_e[i], cov[i]], [cov[i], var_n[i]]])
        d = np.array([east[i], north[i]])
        expected[i] = d @ np.linalg.solve(c, d)
    assert np.allclose(chi2, expected, rtol=1e-10)


def test_chi2_is_nan_for_non_positive_definite_covariance():
    assert np.isnan(g.offset_chi2_2d(1.0, 1.0, 1.0, 1.0, 1.0))
    assert np.isnan(g.offset_chi2_2d(1.0, 1.0, 0.0, 1.0, 0.0))


@pytest.mark.parametrize("dec", [-60.0, -25.0, 0.0, 30.0, 60.0])
def test_corrected_chi2_has_no_declination_dependence_and_frozen_one_does(dec):
    east, north = 0.8, 0.0
    corrected = g.combined_offset_chi2_2d(east, north, (0.3, 0.4), (0.3, 0.4))
    frozen = g.frozen_october_offset_chi2_2d(east, north, (0.3, 0.4), (0.3, 0.4), (dec, dec))
    assert np.isclose(corrected, east ** 2 / (0.3 ** 2 + 0.4 ** 2))  # pure on-sky east variance
    # The frozen east variance is cos^2(dec) times smaller, so chi-square for an eastward offset is larger by 1/cos^2(dec).
    assert np.isclose(frozen / corrected, 1.0 / np.cos(np.deg2rad(dec)) ** 2)
    # A purely northward offset is unaffected.
    assert np.isclose(g.combined_offset_chi2_2d(0.0, 0.9, (0.3, 0.4), (0.3, 0.4)),
                      g.frozen_october_offset_chi2_2d(0.0, 0.9, (0.3, 0.4), (0.3, 0.4), (dec, dec)))


def test_converting_a_coordinate_unit_sigma_applies_cos_dec_exactly_once():
    dec = 50.0
    var_e, _, _ = g.covariance_terms(0.5, 0.5, dec_deg=dec, sigma_east_in_ra_coordinate_units=True)
    assert np.isclose(var_e, (0.5 * np.cos(np.deg2rad(dec))) ** 2)
    var_e2, _, _ = g.covariance_terms(0.5, 0.5)
    assert np.isclose(var_e2, 0.25)
    with pytest.raises(ValueError):
        g.covariance_terms(0.5, 0.5, sigma_east_in_ra_coordinate_units=True)
    _, _, cov = g.covariance_terms(0.5, 0.5, rho=-0.3, rule="sigradec_signed_square")
    assert np.isclose(cov, -0.09)
