"""Step 1: inventory the 130 raw maps, tie each DS9 map to its gz source (image==primary), and cache
per-pixel validity = isfinite(image) & (coverage > 0) as packed bits in the scratch directory.

Writes: map_inventory.json (evidence dir).  Cache only in scratch.
Run: PYTHONDONTWRITEBYTECODE=1 python -I s01_build_cache.py
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402


def work(args):
    band, e = args
    from astropy.io import fits
    t = time.time()
    out = dict(band=band, name=e["name"], lon=e["lon"], gz=os.path.relpath(e["gz"], X.P))
    with fits.open(e["ds9"], memmap=False) as f:
        raw = np.array(f[0].data, dtype=np.float64)
        out["shape"] = list(raw.shape)
    with fits.open(e["gz"], memmap=False) as g:
        names = [h.name for h in g]
        img = np.array(g["image"].data, dtype=np.float64)
        cov = np.array(g["coverage"].data, dtype=np.float64)
    out["hdus"] = names[:4]
    out["ds9_equals_gz_image"] = bool(np.array_equal(raw, img, equal_nan=True))
    fin = np.isfinite(raw)
    out["n_pixels"] = int(raw.size)
    out["n_nan"] = int((~fin).sum())
    out["n_cov_nan"] = int(np.isnan(cov).sum())
    out["n_cov_zero"] = int((cov == 0).sum())
    out["n_cov_negative"] = int((cov < 0).sum())
    out["n_finite_and_cov0"] = int((fin & (cov == 0)).sum())
    out["n_nan_and_covpos"] = int((~fin & (cov > 0)).sum())
    z = raw[fin & (cov == 0)]
    out["finite_cov0_values_min"] = float(z.min()) if z.size else None
    out["finite_cov0_values_max"] = float(z.max()) if z.size else None
    out["n_finite_cov0_nonzero_value"] = int((z != 0).sum()) if z.size else 0
    valid = fin & (cov > 0)
    out["n_valid"] = int(valid.sum())
    out["n_finite_and_covpos_but_value_exactly0"] = int((raw[valid] == 0).sum())
    np.save(X.cache_path(e["name"]), np.packbits(valid.ravel()))
    out["seconds"] = round(time.time() - t, 1)
    return out


if __name__ == "__main__":
    os.makedirs(X.CACHE, exist_ok=True)
    idx = X.build_map_index()
    jobs = [(b, e) for b in X.BANDS for e in idx[b]]
    print("maps:", {b: len(idx[b]) for b in X.BANDS}, "total", len(jobs), flush=True)
    t0 = time.time()
    res = []
    with Pool(6) as p:
        for i, r in enumerate(p.imap_unordered(work, jobs)):
            res.append(r)
            print(i + 1, r["name"], r["seconds"], "s", "eq" if r["ds9_equals_gz_image"] else "DIFF",
                  "valid", r["n_valid"], "/", r["n_pixels"], flush=True)
    res.sort(key=lambda r: (r["band"], r["lon"]))
    summ = dict(
        n_maps=len(res),
        all_ds9_equal_gz_image=all(r["ds9_equals_gz_image"] for r in res),
        total_nan_and_covpos=sum(r["n_nan_and_covpos"] for r in res),
        total_finite_and_cov0_by_band={
            b: sum(r["n_finite_and_cov0"] for r in res if r["band"] == b) for b in X.BANDS},
        total_cov_nan=sum(r["n_cov_nan"] for r in res),
        total_cov_negative=sum(r["n_cov_negative"] for r in res),
        pacs_finite_cov0_nonzero_values=sum(
            r["n_finite_cov0_nonzero_value"] for r in res if r["band"] in (70, 160)),
        spire_finite_and_cov0=sum(r["n_finite_and_cov0"] for r in res if r["band"] >= 250),
        elapsed_s=round(time.time() - t0, 1))
    with open(X.EVID + "/map_inventory.json", "w") as f:
        json.dump(dict(summary=summ, maps=res), f, indent=1)
    print(json.dumps(summ, indent=1))
