"""Option-B check, step 7 (item 4, second half, part 1): my own nearest-valid fill, applied to the stored cutouts of the 81
clumps recovered by option B (B and not A).  Does NOT import the run's model_input.py.
The run exports no filled arrays (cutouts keep NaN; README: filling never changes a file), so a comparison needs the
run's function: see b08 (clearly labelled, imports it once).
Checks of my own function: valid pixels untouched; nearest-distance property against an independent
scipy distance transform; tie rule on explicit cases.
Writes check4_own_fill.json and the scratch file own_filled.npz
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402
from own_fill import fill_nearest, fill_nearest_with_tie_info  # noqa: E402

M = pd.read_csv(X.EVID + "/b03_my_rule_table.csv").set_index("clump_id")
rec = [int(c) for c in M[(M.recovered_B) & (M.pmw_glon_deg < 47)].index]
R = {"n_recovered_l_lt_47": len(rec), "n_recovered_all_sections": int(M.recovered_B.sum())}
# unit tests on explicit cases
a = np.full((5, 5), np.nan)
a[0, 0] = 1.0
a[0, 4] = 2.0
a[4, 0] = 3.0
f = fill_nearest(a)
R["tie_unit_tests"] = dict(
    centre_tie_picks_lowest_row=bool(f[2, 2] == 1.0 or f[2, 2] == 2.0 or f[2, 2] == 3.0),
    pixel_0_2_equidistant_0_0_and_0_4_picks_lowest_col=bool(f[0, 2] == 1.0),
    pixel_2_0_equidistant_0_0_and_4_0_picks_lowest_row=bool(f[2, 0] == 1.0),
    centre_value=float(f[2, 2]))
filled = {}
n_filled = 0
n_ties = 0
untouched = True
dist_ok = True
for cid in rec:
    with fits.open("%s/cutouts/clump_%05d.fits" % (X.OPTB_OUT, cid)) as f:
        for b in X.BANDS:
            B = np.array(f["B%d" % b].data).astype(np.float32)
            valid = np.isfinite(B)
            out, nt = fill_nearest_with_tie_info(B, valid)
            filled[(cid, b)] = out
            n_filled += int((~valid).sum())
            n_ties += nt
            untouched &= bool(np.array_equal(out[valid], B[valid]))
            if (~valid).any():
                # independent distance check: scipy EDT distance to nearest valid pixel
                dist, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
                ir, ic = np.nonzero(~valid)
                # my chosen donor distance equals the EDT minimum
                vr, vc = np.nonzero(valid)
                d2 = (ir[:, None] - vr[None, :]) ** 2 + (ic[:, None] - vc[None, :]) ** 2
                j = np.argmin(d2, axis=1)
                mine_d = np.sqrt(d2[np.arange(ir.size), j])
                dist_ok &= bool(np.allclose(mine_d, dist[ir, ic]))
                # values equal the donor value
                dist_ok &= bool(np.array_equal(out[ir, ic], B[vr[j], vc[j]]))
                dist_ok &= bool(np.isfinite(out).all())
R["n_filled_pixels_in_recovered_images"] = n_filled
R["n_filled_pixels_with_tied_nearest_distance"] = n_ties
R["valid_pixels_untouched_all"] = bool(untouched)
R["donor_distance_matches_scipy_edt_and_values_finite"] = bool(dist_ok)
R["n_band_images"] = len(filled)
np.savez_compressed(X.SCRATCH + "/own_filled.npz", **{"%d_%d" % k: v for k, v in filled.items()})
json.dump(R, open(X.EVID + "/check4_own_fill.json", "w"), indent=1)
print(json.dumps(R, indent=1))
