"""T4b: asymmetric left/right tests for crossmatch_surveys.search_candidates (index mapping with NaN coordinates mixed in)."""
import sys, importlib.util; sys.dont_write_bytecode=True
sys.path.insert(0, "/Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI")
import numpy as np, pandas as pd, unittest
from astropy.coordinates import SkyCoord
import astropy.units as u
import crossmatch_surveys as pl   # imported read-only (bytecode writing disabled)
SPEC = {"id": "source_id", "ra": "ra", "dec": "dec"}
AS = 1/3600.

def brute(left, right, radius):
    """independent brute-force expected set of (left_pos, right_pos, sep) using full-array astropy separations."""
    out = []
    for i in range(len(left)):
        for j in range(len(right)):
            lr, ld, rr, rd = left.ra.iloc[i], left.dec.iloc[i], right.ra.iloc[j], right.dec.iloc[j]
            if not np.all(np.isfinite([lr, ld, rr, rd])): continue
            s = SkyCoord(lr*u.deg, ld*u.deg).separation(SkyCoord(rr*u.deg, rd*u.deg)).arcsec
            if s <= radius: out.append((i, j, s))
    return out

def check(tc, left, right, radius):
    found = pl.search_candidates(left, right, SPEC, SPEC, radius)
    exp = brute(left, right, radius)
    got = sorted((int(a), int(b)) for a, b in zip(found.left_row, found.right_row))
    tc.assertEqual(got, sorted((i, j) for i, j, _ in exp), "left_row/right_row pairs differ from brute force")
    for r in found.itertuples():
        tc.assertEqual(r.left_source_id, left.source_id.iloc[r.left_row])
        tc.assertEqual(r.right_source_id, right.source_id.iloc[r.right_row])
        s = SkyCoord(left.ra.iloc[r.left_row]*u.deg, left.dec.iloc[r.left_row]*u.deg).separation(SkyCoord(right.ra.iloc[r.right_row]*u.deg, right.dec.iloc[r.right_row]*u.deg)).arcsec
        tc.assertAlmostEqual(r.separation_arcsec, s, places=6)
    return found, exp

class T(unittest.TestCase):
    def test_1_left_x_5_right_with_nan(self):
        left = pd.DataFrame({"source_id": ["L0"], "ra": [10.0], "dec": [5.0]})
        right = pd.DataFrame({"source_id": [f"R{i}" for i in range(5)],
                              "ra": [10.0 + 0.4*AS/np.cos(np.radians(5)), np.nan, 10.0 + 0.1*AS/np.cos(np.radians(5)), 10.0 + 0.2*AS/np.cos(np.radians(5)), 10.0 + 3.0*AS],
                              "dec": [5.0, 5.0, 5.0, np.nan, 5.0]})
        found, exp = check(self, left, right, 1.0)
        self.assertEqual(sorted(found.right_source_id), ["R0", "R2"])
        self.assertEqual(found.left_candidate_count.tolist(), [2, 2]); self.assertEqual(found.right_candidate_count.tolist(), [1, 1])
        self.assertEqual(found.sort_values("left_rank").right_source_id.tolist(), ["R2", "R0"])   # R2 is nearer (0.1") than R0 (0.4")
        self.assertEqual(found.sort_values("left_rank").mutual_nearest.tolist(), [True, False])

    def test_5_left_x_1_right_with_nan(self):
        right = pd.DataFrame({"source_id": ["R0"], "ra": [200.0], "dec": [-30.0]})
        c = np.cos(np.radians(-30))
        left = pd.DataFrame({"source_id": [f"L{i}" for i in range(5)],
                             "ra": [np.nan, 200.0 + 0.3*AS/c, 200.0 + 0.9*AS/c, np.nan, 200.0 + 0.5*AS/c],
                             "dec": [-30.0, -30.0, -30.0, -30.0, -30.0]})
        found, exp = check(self, left, right, 1.0)
        self.assertEqual(sorted(found.left_source_id), ["L1", "L2", "L4"])
        self.assertEqual(found.right_candidate_count.tolist(), [3, 3, 3]); self.assertEqual(found.left_candidate_count.tolist(), [1, 1, 1])
        d = found.set_index("left_source_id")
        self.assertEqual(d.loc["L1", "right_rank"], 1); self.assertEqual(d.loc["L4", "right_rank"], 2); self.assertEqual(d.loc["L2", "right_rank"], 3)
        self.assertEqual(d.mutual_nearest.to_dict(), {"L1": True, "L4": False, "L2": False})

    def test_unequal_random_with_nans_vs_bruteforce(self):
        rng = np.random.default_rng(1)
        for nl, nr in [(3, 4), (7, 40), (60, 5), (45, 130)]:
            for trial in range(3):
                cen_ra, cen_dec = rng.uniform(0, 360), rng.uniform(-60, 60)
                def mk(n, tag):
                    ra = cen_ra + rng.uniform(-10, 10, n)*AS/np.cos(np.radians(cen_dec)); dec = cen_dec + rng.uniform(-10, 10, n)*AS
                    ra = np.where(rng.random(n) < 0.25, np.nan, ra); dec = np.where(rng.random(n) < 0.15, np.nan, dec)
                    return pd.DataFrame({"source_id": [f"{tag}{i}" for i in range(n)], "ra": ra, "dec": dec})
                left, right = mk(nl, "L"), mk(nr, "R")
                check(self, left, right, 4.0)

    def test_non_default_index_is_irrelevant(self):
        # left/right frames with non-default index labels (as after .loc filtering in the pipeline)
        left = pd.DataFrame({"source_id": ["La", "Lb", "Lc"], "ra": [50.0, np.nan, 50.0 + 0.2*AS], "dec": [0.0, 0.0, 0.0]}, index=[10, 20, 30])
        right = pd.DataFrame({"source_id": ["Ra", "Rb"], "ra": [50.0 + 0.1*AS, 50.0 + 0.25*AS], "dec": [0.0, 0.0]}, index=[7, 3])
        found, exp = check(self, left, right, 1.0)
        self.assertEqual(sorted(zip(found.left_source_id, found.right_source_id)), [("La", "Ra"), ("La", "Rb"), ("Lc", "Ra"), ("Lc", "Rb")])

    def test_boundary_pair_candidates_asymmetric(self):
        # aux (candidate-only) frames of different length from primaries, NaN included
        lp = pd.DataFrame({"source_id": ["LP0", "LP1"], "ra": [30.0, 31.0], "dec": [0.0, 0.0]})
        la = pd.DataFrame({"source_id": ["LA0", "LA1", "LA2"], "ra": [np.nan, 31.0 + 0.2*AS, 40.0], "dec": [0.0, 0.0, 0.0]})
        rp = pd.DataFrame({"source_id": ["RP0"], "ra": [31.0 + 0.3*AS], "dec": [0.0]})
        ra_ = pd.DataFrame({"source_id": ["RA0", "RA1", "RA2", "RA3", "RA4"], "ra": [30.0 + 0.3*AS, np.nan, 30.0 + 0.5*AS, 99.0, 30.0 - 0.4*AS], "dec": [0.0, 0.0, np.nan, 0.0, 0.0]})
        found = pl.boundary_pair_candidates(lp, rp, la, ra_, SPEC, SPEC, 1.0)
        pairs = sorted(zip(found.left_source_id, found.right_source_id))
        # expected: LP0-RA0, LP0-RA4 (right aux) ; LA1-RP0 (left aux)
        self.assertEqual(pairs, [("LA1", "RP0"), ("LP0", "RA0"), ("LP0", "RA4")])
        for r in found.itertuples():
            lfr = pd.concat([lp, la]).set_index("source_id"); rfr = pd.concat([rp, ra_]).set_index("source_id")
            s = SkyCoord(lfr.loc[r.left_source_id, "ra"]*u.deg, lfr.loc[r.left_source_id, "dec"]*u.deg).separation(SkyCoord(rfr.loc[r.right_source_id, "ra"]*u.deg, rfr.loc[r.right_source_id, "dec"]*u.deg)).arcsec
            self.assertAlmostEqual(r.separation_arcsec, s, places=6)

if __name__ == "__main__":
    unittest.main(verbosity=2)
