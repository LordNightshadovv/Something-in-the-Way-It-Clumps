"""Option-B check, step 1 (restartable): source-pixel connected components of the INVALID pixels of each of the
130 raw maps, for 8- and 4-connectivity.  A component is 'exterior' if it contains a pixel of the outermost
ring of the array (everything outside the array is exterior by definition); every other invalid component is
an 'interior hole'.  Own code (scipy.ndimage.label only for the component labelling).
Writes b01_map_components.json (evidence) and ext8/ext4 packed masks (scratch).
Run: python -B -I b01_exterior_masks.py
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402


def ext_path(name, conn):
    return X.CACHE + "/" + name.replace(".fits", "") + "_ext%d.npy" % conn


def work(args):
    band, e = args
    nm = e["name"]
    valid = np.unpackbits(np.load(X.cache_path(nm)), axis=None)
    # shape from the DS9 header
    from astropy.io import fits
    with fits.open(e["ds9"], memmap=True) as f:
        H, W = f[0].header["NAXIS2"], f[0].header["NAXIS1"]
    valid = valid[:H * W].reshape(H, W).astype(bool)
    inv = ~valid
    ring = np.zeros_like(inv)
    ring[0, :] = ring[-1, :] = True
    ring[:, 0] = ring[:, -1] = True
    out = dict(band=band, name=nm, H=H, W=W, n_invalid=int(inv.sum()))
    for conn, st in ((8, np.ones((3, 3), int)), (4, ndimage.generate_binary_structure(2, 1))):
        lab, n = ndimage.label(inv, structure=st)
        ring_labels = np.unique(lab[ring & inv])
        ext_lab = np.zeros(n + 1, bool)
        ext_lab[ring_labels[ring_labels > 0]] = True
        ext = ext_lab[lab]
        np.save(ext_path(nm, conn), np.packbits(ext.ravel()))
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        hole_sizes = sizes[1:][~ext_lab[1:]]
        out["conn%d" % conn] = dict(n_components=int(n), n_exterior_components=int(ext_lab.sum()),
                                    n_exterior_px=int(ext.sum()), n_interior_hole_components=int(hole_sizes.size),
                                    n_interior_hole_px=int(hole_sizes.sum()),
                                    largest_interior_hole_px=int(hole_sizes.max()) if hole_sizes.size else 0)
    return out


if __name__ == "__main__":
    idx = X.build_map_index()
    jobs = [(b, e) for b in X.BANDS for e in idx[b]
            if not (os.path.exists(ext_path(e["name"], 8)) and os.path.exists(ext_path(e["name"], 4)))]
    done = os.path.exists(X.EVID + "/b01_map_components.json")
    res = []
    if jobs:
        with mp.get_context("fork").Pool(6) as p:
            for r in p.imap_unordered(work, jobs):
                res.append(r)
                print(r["name"], r["conn8"]["n_interior_hole_components"], r["conn4"]["n_interior_hole_components"], flush=True)
    # (re)write the summary from whatever is cached, in a deterministic order
    allres = []
    for b in X.BANDS:
        for e in idx[b]:
            r = [x for x in res if x["name"] == e["name"]]
            if r:
                allres.append(r[0])
    if allres or not done:
        json.dump(allres, open(X.EVID + "/b01_map_components.json", "w"), indent=1)
    print("maps processed this run:", len(res))
