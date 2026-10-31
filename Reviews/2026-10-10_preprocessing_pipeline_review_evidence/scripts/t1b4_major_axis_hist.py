import sys; sys.dont_write_bytecode=True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from t1b_pa_convention import load, prepare, axial_mean
import numpy as np, pandas as pd
raw = load("pmw"); d = prepare(raw, ratio_min=1.3)
ratio = np.maximum(d.FWHMA, d.FWHMB)/np.minimum(d.FWHMA, d.FWHMB)
Amaj = (d.FWHMA >= d.FWHMB).values
phi_major = np.where(Amaj, d.PA.values, d.PA.values + 90) % 180        # catalog-numeric angle of the MAJOR axis (assuming PA is axis A)
phi_minor = (phi_major + 90) % 180
print("N", len(d), " fraction A>=B:", Amaj.mean())
bins = np.arange(0, 181, 15)
for lab, m in [("all", np.ones(len(d), bool)), ("ratio>=2", ratio.values >= 2), ("ratio>=2 & major FWHM>=60", (ratio.values >= 2) & (np.maximum(d.FWHMA, d.FWHMB).values >= 60)), ("ratio 1.3-1.6", (ratio.values < 1.6))]:
    h, _ = np.histogram(phi_major[m], bins); mean, R = axial_mean(phi_major[m])
    print(f"{lab:28s} n={m.sum():6d} axial-mean(major)={mean:6.1f} R={R:.3f}  hist(15deg bins from 0):", (h/m.sum()*100).round(1).tolist())
# restricted to |b|<0.3 and l ranges to check stability
for lab, m in [("l<-10", d.lw.values < -10), ("l>=10", d.lw.values >= 10), ("|b|<0.2", np.abs(d.GLAT.values) < 0.2), ("|b|>0.6", np.abs(d.GLAT.values) > 0.6)]:
    mean, R = axial_mean(phi_major[m]); print(f"{lab:12s} n={m.sum():6d} axial-mean(major)={mean:6.1f} R={R:.3f}")
# first/second harmonic content: fraction of major axes within +-22.5 of the 'plane' direction for G1 (90) and G3 (0) labelling
for lab, ref in [("G1 labelling: plane at 90", 90), ("G3 labelling: plane at 0", 0)]:
    dev = np.abs(((phi_major - ref + 90) % 180) - 90)
    print(lab, "fraction of major axes within 22.5 deg of the plane direction: %.3f (isotropic expectation 0.250); within 22.5 of perpendicular: %.3f" % ((dev <= 22.5).mean(), (dev >= 67.5).mean()))
