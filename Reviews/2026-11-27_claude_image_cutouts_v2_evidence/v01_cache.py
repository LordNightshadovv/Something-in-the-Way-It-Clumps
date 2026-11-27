"""v2 check, step 1 (restartable): tile-validity cache from the RAW maps (valid = isfinite(image) & coverage > 0, coverage read
from the gz files) and the exterior masks (8- and 4-connected invalid components touching the array ring).  <= 4 workers.
Writes v01_cache_summary.json (evidence); caches in scratch.   Run: python -B -I v01_cache.py
"""
import json, multiprocessing as mp, os, sys, time
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X


def ext_path(name, conn):
    return X.CACHE + "/" + name.replace(".fits", "") + "_ext%d.npy" % conn


def work(args):
    band, e = args
    nm = e["name"]
    if os.path.exists(X.cache_path(nm)) and os.path.exists(ext_path(nm, 8)) and os.path.exists(ext_path(nm, 4)):
        return None
    from astropy.io import fits
    with fits.open(e["ds9"], memmap=False) as f:
        raw = np.array(f[0].data, dtype=np.float64)
    with fits.open(e["gz"], memmap=False) as g:
        img = np.array(g["image"].data, dtype=np.float64)
        cov = np.array(g["coverage"].data, dtype=np.float64)
    fin = np.isfinite(raw)
    valid = fin & (cov > 0)
    out = dict(band=band, name=nm, equal=bool(np.array_equal(raw, img, equal_nan=True)), n_valid=int(valid.sum()), n=int(raw.size),
               n_nan_and_covpos=int((~fin & (cov > 0)).sum()), n_fin_cov0=int((fin & (cov == 0)).sum()))
    H, W = raw.shape
    np.save(X.cache_path(nm), np.packbits(valid.ravel()))
    inv = ~valid
    ring = np.zeros_like(inv); ring[0, :] = ring[-1, :] = True; ring[:, 0] = ring[:, -1] = True
    for conn, st in ((8, np.ones((3, 3), int)), (4, ndimage.generate_binary_structure(2, 1))):
        lab, n = ndimage.label(inv, structure=st)
        rl = np.unique(lab[ring & inv]); el = np.zeros(n + 1, bool); el[rl[rl > 0]] = True
        np.save(ext_path(nm, conn), np.packbits(el[lab].ravel()))
    return out


if __name__ == "__main__":
    t0 = time.time()
    idx = X.build_map_index()
    jobs = [(b, e) for b in X.BANDS for e in idx[b]]
    res = []
    with mp.get_context("fork").Pool(4) as p:
        for r in p.imap_unordered(work, jobs):
            if r:
                res.append(r)
    done = dict(n_maps=sum(len(idx[b]) for b in X.BANDS), n_built_now=len(res), all_ds9_equal_gz=all(r["equal"] for r in res) if res else None,
                nan_with_positive_coverage=int(sum(r["n_nan_and_covpos"] for r in res)), elapsed_s=round(time.time() - t0))
    if res or not os.path.exists(X.EVID + "/v01_cache_summary.json"):
        json.dump(dict(summary=done, maps=res), open(X.EVID + "/v01_cache_summary.json", "w"), indent=1)
    print(done)
