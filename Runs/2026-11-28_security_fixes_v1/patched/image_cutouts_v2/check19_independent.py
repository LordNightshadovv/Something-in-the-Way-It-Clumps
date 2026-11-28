"""Independent re-derivation of the map-edge / interior-hole split of invalid cutout pixels (remediation S4; NEW module).

Check #19 (``inclusion_rederived``) of ``run_checks_v2.py`` re-derived INCL_A / INCL_B / INCL_C "from the stored masks, ELLIPSE and
header edge counts".  The edge test of option B used ``bh["NEDGE"] > 0``, a number the builder wrote into its own FITS header, so a
wrong NEDGE (and a matching wrong INCL_B) would pass.  Here the edge / interior split is recomputed from the source-map validity and
the pixel geometry, with code that shares nothing with ``option_b_lib`` (own connected-component labelling, own stencil test):

* ``source_exterior``: invalid source pixels 8-connected to the border of the source array (spec v1.1 A.2; ``scipy.ndimage.label``).
* ``classify_grid``: for grid pixel centres at 0-based source coordinates (px, py), the bilinear validity weight (corners outside the
  array count as invalid); a grid pixel is valid iff weight >= 1 - 1e-6; an invalid grid pixel is EDGE iff any of its four stencil
  source pixels with weight > 1e-6 / 4 lies outside the array or in the exterior; otherwise INTERIOR (hole).
* ``inclusion_flags``: A / B / C and the sample label from per-band counts, written out from policy v1.1 (A: every band complete;
  B: in every band some valid pixel, no invalid pixel inside the ellipse, no edge pixel; C: some valid pixel in every band; each also
  needs section support).  The builder's NEDGE / NINTER cards are not an input.

``mask_necessary_bounds`` is a source-free consistency bound that uses only the stored 50 x 50 masks.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

WEIGHT_MIN = 1.0 - 1e-6
# An invalid grid pixel has invalid-corner weight mass > 1e-6, so at least one invalid stencil corner has weight > 1e-6 / 4.
CORNER_W_MIN = (1.0 - WEIGHT_MIN) / 4.0
STRUCT8 = np.ones((3, 3), dtype=int)


def unpack_validity(packed: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Bit-packed source validity (``np.packbits`` of the raveled mask) -> bool array of ``shape``."""
    return np.unpackbits(np.asarray(packed), count=int(np.prod(shape))).reshape(tuple(int(s) for s in shape)).astype(bool)


def source_exterior(valid: np.ndarray) -> np.ndarray:
    """True for invalid source pixels whose 8-connected invalid component contains a pixel of the array border."""
    invalid = ~np.asarray(valid, bool)
    labels, n = ndi.label(invalid, structure=STRUCT8)
    if n == 0:
        return np.zeros(invalid.shape, bool)
    border = np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    on_border = np.zeros(n + 1, bool)
    on_border[np.unique(border[border > 0])] = True
    return on_border[labels]


def classify_grid(px: np.ndarray, py: np.ndarray, valid: np.ndarray, exterior: Optional[np.ndarray] = None
                  ) -> Dict[str, np.ndarray]:
    """Return {"good", "edge", "interior", "weight"} (bool / float arrays shaped like ``px``) for 0-based source coords."""
    valid = np.asarray(valid, bool)
    ny, nx = valid.shape
    if exterior is None:
        exterior = source_exterior(valid)
    px = np.asarray(px, float)
    py = np.asarray(py, float)
    x0, y0 = np.floor(px), np.floor(py)
    fx, fy = px - x0, py - y0
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    weight = np.zeros(px.shape)
    touches_exterior = np.zeros(px.shape, bool)
    for dx in (0, 1):
        for dy in (0, 1):
            w = (fx if dx else 1.0 - fx) * (fy if dy else 1.0 - fy)
            xi, yi = x0 + dx, y0 + dy
            inside = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
            v = np.zeros(px.shape, bool)
            v[inside] = valid[yi[inside], xi[inside]]
            weight += w * v
            ext = np.ones(px.shape, bool)                      # outside the array counts as exterior
            ext[inside] = exterior[yi[inside], xi[inside]]
            touches_exterior |= (w > CORNER_W_MIN) & ext
    good = weight >= WEIGHT_MIN
    edge = ~good & touches_exterior
    interior = ~good & ~edge
    return {"good": good, "edge": edge, "interior": interior, "weight": weight}


def band_counts(good: np.ndarray, edge: np.ndarray, interior: np.ndarray, ellipse: np.ndarray) -> Dict[str, int]:
    good, ellipse = np.asarray(good, bool), np.asarray(ellipse, bool)
    return {"n_valid": int(good.sum()), "n_invalid": int((~good).sum()), "n_invalid_ellipse": int((~good & ellipse).sum()),
            "n_edge": int(np.asarray(edge).sum()), "n_interior": int(np.asarray(interior).sum())}


def inclusion_flags(per_band: Sequence[Dict[str, int]], section_support_pass: bool) -> Dict[str, object]:
    """INCL_A / INCL_B / INCL_C and SAMPLE from five per-band count dicts (keys n_valid, n_invalid, n_invalid_ellipse, n_edge)."""
    has_valid = [c["n_valid"] > 0 for c in per_band]
    full = [c["n_invalid"] == 0 for c in per_band]
    hole_ell = [c["n_invalid_ellipse"] > 0 and hv for c, hv in zip(per_band, has_valid)]
    edge = [c["n_edge"] > 0 and hv for c, hv in zip(per_band, has_valid)]
    a = all(full) and section_support_pass
    b = all(hv and not he and not ed for hv, he, ed in zip(has_valid, hole_ell, edge)) and section_support_pass
    c = all(has_valid) and section_support_pass
    return {"A": bool(a), "B": bool(b), "C": bool(c), "sample": "A" if a else "B" if b else "C" if c else "none",
            "nested": bool((not a or b) and (not b or c))}


def compare_with_header(flags: Dict[str, object], header: Dict[str, object]) -> Tuple[bool, str]:
    """Compare independently derived flags with header INCL_A/B/C, SAMPLE.  Returns (ok, message)."""
    ok = (header["INCL_A"] == flags["A"] and header["INCL_B"] == flags["B"] and header["INCL_C"] == flags["C"]
          and header["SAMPLE"] == flags["sample"] and flags["nested"])
    return bool(ok), (f"A {flags['A']}/{header['INCL_A']} B {flags['B']}/{header['INCL_B']} C {flags['C']}/{header['INCL_C']} "
                      f"sample {flags['sample']}/{header['SAMPLE']}")


def mask_necessary_bounds(mask: np.ndarray) -> Dict[str, int]:
    """Source-free bounds from one stored 50 x 50 validity mask.

    An edge pixel's 8-connected invalid component in the cutout must reach the cutout border (the exterior continues beyond the
    window), so ``edge_upper`` = number of invalid pixels in border-touching invalid components is an upper bound of NEDGE, and
    ``interior_lower`` = invalid pixels in components that do not touch the border is a lower bound of NINTER (they are holes).
    """
    invalid = ~np.asarray(mask, bool)
    labels, n = ndi.label(invalid, structure=STRUCT8)
    if n == 0:
        return {"edge_upper": 0, "interior_lower": 0}
    border = np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    touch = np.zeros(n + 1, bool)
    touch[np.unique(border[border > 0])] = True
    edge_upper = int((touch[labels] & invalid).sum())
    return {"edge_upper": edge_upper, "interior_lower": int(invalid.sum()) - edge_upper}
