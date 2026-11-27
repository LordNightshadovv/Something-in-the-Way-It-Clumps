"""My own construction of the normalised model inputs (v1.1 A.4 fill, background subtraction at 70/160, arcsinh, z-score with MY recomputed constants).
No import of the run's code.  Order: nearest-valid fill -> subtract BKGVAL (float32 array value) at 70 and 160 -> arcsinh(x/s) -> (y-mu)/sigma;
layers: five bands, ELLIPSE (0/1), and for samples B and C VALIDITY (0 where any band was filled)."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X
from own_fill import fill_nearest

A = X.V2OUT + "/arrays/"
BANDS = X.BANDS
SUB = {70: True, 160: True, 250: False, 350: False, 500: False}
_raw = _val = _ell = _bg = None
_NORM = None


def _load():
    global _raw, _val, _ell, _bg, _NORM
    if _raw is None:
        _raw = np.load(A + "raw_bands.npy", mmap_mode="r"); _val = np.load(A + "valid.npy", mmap_mode="r"); _ell = np.load(A + "ellipse.npy", mmap_mode="r")
        _bg = np.load(A + "background.npy").astype(np.float64)
        _NORM = json.load(open(X.EVID + "/v09_normalization.json"))


def constants(sample, buffer):
    _load()
    o = _NORM["samples"][sample][str(buffer)]
    return {b: (o[str(b)]["P"]["s"], o[str(b)]["P"]["mu"], o[str(b)]["P"]["sigma"]) for b in BANDS}


def build(sample, buffer, rows, drop_ellipse=False, drop_validity=False):
    """rows: array of arrays-row indices.  Returns (X float32 (n, C, 50, 50), channel names, n_filled per band (n,5))."""
    _load()
    k = constants(sample, buffer)
    n = len(rows)
    chans = ["B%d" % b for b in BANDS]
    layers = []
    nfill = np.zeros((n, 5), int)
    out = np.empty((n, 5, 50, 50), np.float32)
    for j in range(0, n, 500):
        r = rows[j:j + 500]
        for i, b in enumerate(BANDS):
            v = np.asarray(_raw[r, i]).astype(np.float64); m = np.asarray(_val[r, i]).astype(bool)
            nfill[j:j + len(r), i] = (~m).reshape(len(r), -1).sum(1)
            for q in np.where(~m.reshape(len(r), -1).all(1) & (~m).reshape(len(r), -1).any(1))[0]:
                v[q] = fill_nearest(np.where(m[q], v[q], np.nan), m[q])
            x = v - _bg[r, i][:, None, None] if SUB[b] else v
            s, mu, sg = k[b]
            out[j:j + len(r), i] = ((np.arcsinh(x / s) - mu) / sg).astype(np.float32)
    layers = [out]
    if not drop_ellipse:
        layers.append(np.asarray(_ell[rows]).astype(np.float32)[:, None]); chans.append("ELLIPSE")
    if sample in ("B", "C") and not drop_validity:
        layers.append((nfill.sum(1) == 0).astype(np.float32)[:, None, None, None] * np.ones((1, 1, 50, 50), np.float32))
        # validity is 0 on pixels where ANY band was filled, 1 elsewhere
        v_all = np.ones((n, 50, 50), np.float32)
        for j in range(0, n, 500):
            r = rows[j:j + 500]
            allv = np.asarray(_val[r]).astype(bool).all(axis=1)
            v_all[j:j + len(r)] = allv.astype(np.float32)
        layers[-1] = v_all[:, None]
        chans.append("VALIDITY")
    return np.concatenate(layers, axis=1), chans, nfill
