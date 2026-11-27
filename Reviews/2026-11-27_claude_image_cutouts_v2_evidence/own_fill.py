"""My own nearest-valid fill (policy v1.1 A.4), written from the policy text only.
Each invalid pixel takes the value of the nearest valid pixel of the same band in the 50x50 field; Euclidean distance in pixel
units; ties go to the lowest row, then the lowest column.  Valid pixels are never changed.  A band with no valid pixel raises."""
import numpy as np


def fill_nearest(img, valid=None):
    img = np.asarray(img)
    if valid is None:
        valid = np.isfinite(img)
    valid = np.asarray(valid, bool)
    if not valid.any():
        raise ValueError("no valid pixel in the band")
    out = img.copy()
    vr, vc = np.nonzero(valid)          # row-major order: lowest row first, then lowest column
    ir, ic = np.nonzero(~valid)
    if ir.size == 0:
        return out
    d2 = (ir[:, None] - vr[None, :]) ** 2 + (ic[:, None] - vc[None, :]) ** 2   # exact integers
    j = np.argmin(d2, axis=1)           # first minimum in row-major order == lowest row, then lowest column
    out[ir, ic] = img[vr[j], vc[j]]
    return out


def fill_nearest_with_tie_info(img, valid=None):
    """As fill_nearest, also returns the number of invalid pixels whose nearest-valid distance is attained by >1 pixel."""
    img = np.asarray(img)
    valid = np.isfinite(img) if valid is None else np.asarray(valid, bool)
    vr, vc = np.nonzero(valid)
    ir, ic = np.nonzero(~valid)
    if ir.size == 0:
        return img.copy(), 0
    d2 = (ir[:, None] - vr[None, :]) ** 2 + (ic[:, None] - vc[None, :]) ** 2
    mn = d2.min(axis=1)
    n_ties = int(((d2 == mn[:, None]).sum(axis=1) > 1).sum())
    return fill_nearest(img, valid), n_ties
