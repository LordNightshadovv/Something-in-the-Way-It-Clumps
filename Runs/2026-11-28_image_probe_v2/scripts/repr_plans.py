#!/usr/bin/env python3
"""Input representations of the frozen-network probe (M3d), pure numpy: importable and unit-tested on the Mac.

A representation turns the five normalised 50 x 50 bands of a clump (z, (m, 5, 50, 50) float32) into ``k`` three-channel
50 x 50 images per clump; ``probe_torch_v2`` then enlarges each to 224 x 224 (bilinear) and runs the network.

  gray           v1: one image per band, [z, z, z], values exactly as normalised (range roughly -3 ... +7.4).  k = 5.
  gray_clip      as ``gray`` with z clipped to the ImageNet normalised range [-2.1179, 2.6400] (the range of
                 (x - mean) / std for x in [0, 1] over the three ImageNet channels).  k = 5.
  gray_imagenet  one image per band; u = clip((z - (-3)) / (5 - (-3)), 0, 1) (a FIXED window, not fitted), then the standard
                 ImageNet colour normalisation (u - mean_c) / std_c per channel.  k = 5.
  rgb2           multi-band stacking: two images per clump, (R, G, B) = (350, 160, 70 um) and (500, 350, 250 um), z as normalised.  k = 2.
  rgb2_clip, rgb2_imagenet   the two stacks with the clip / ImageNet range handling above.  k = 2.

Range handling is applied to the 50 x 50 pixels BEFORE the (linear) bilinear enlargement, so the enlarged image stays inside the
range.  The windows are declared here, before any result, and are not tuned.
"""
from __future__ import annotations

import sys
from typing import Dict, Tuple

sys.dont_write_bytecode = True

import numpy as np

BANDS: Tuple[int, ...] = (70, 160, 250, 350, 500)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float64)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float64)
IMAGENET_Z_LO = float(np.min((0.0 - IMAGENET_MEAN) / IMAGENET_STD))     # -2.1179
IMAGENET_Z_HI = float(np.max((1.0 - IMAGENET_MEAN) / IMAGENET_STD))     # +2.6400
Z_WINDOW: Tuple[float, float] = (-3.0, 5.0)
STACKS: Tuple[Tuple[int, int, int], ...] = ((350, 160, 70), (500, 350, 250))      # (R, G, B) in um

REPS: Dict[str, dict] = {
    "gray": {"layout": "gray", "range": "none"},
    "gray_clip": {"layout": "gray", "range": "clip"},
    "gray_imagenet": {"layout": "gray", "range": "imagenet"},
    "rgb2": {"layout": "rgb", "range": "none"},
    "rgb2_clip": {"layout": "rgb", "range": "clip"},
    "rgb2_imagenet": {"layout": "rgb", "range": "imagenet"},
}


def n_images(rep: str) -> int:
    """Number of images per clump of a representation (5 for ``gray*``, 2 for ``rgb2*``)."""
    lay = REPS[rep]["layout"]
    return len(BANDS) if lay == "gray" else len(STACKS)


def apply_range(z: np.ndarray, mode: str, channel: int) -> np.ndarray:
    """Range handling of one channel (0 = R, 1 = G, 2 = B)."""
    z = np.asarray(z, dtype=np.float64)
    if mode == "none":
        return z
    if mode == "clip":
        return np.clip(z, IMAGENET_Z_LO, IMAGENET_Z_HI)
    if mode == "imagenet":
        u = np.clip((z - Z_WINDOW[0]) / (Z_WINDOW[1] - Z_WINDOW[0]), 0.0, 1.0)
        return (u - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]
    raise ValueError(mode)


def build_images(z: np.ndarray, rep: str) -> np.ndarray:
    """(m, 5, 50, 50) normalised bands -> (m, k, 3, 50, 50) float32 images of the representation (image order: band order for
    ``gray*``; stack order for ``rgb2*``)."""
    if rep not in REPS:
        raise ValueError(f"unknown representation {rep!r}; choose from {list(REPS)}")
    z = np.asarray(z)
    if z.ndim != 4 or z.shape[1] != len(BANDS):
        raise ValueError("z must be (m, 5, h, w)")
    mode = REPS[rep]["range"]
    m, _, h, w = z.shape
    if REPS[rep]["layout"] == "gray":
        out = np.empty((m, len(BANDS), 3, h, w), dtype=np.float32)
        for j in range(len(BANDS)):
            for c in range(3):
                out[:, j, c] = apply_range(z[:, j], mode, c)
        return out
    out = np.empty((m, len(STACKS), 3, h, w), dtype=np.float32)
    for s, stack in enumerate(STACKS):
        for c, band in enumerate(stack):
            out[:, s, c] = apply_range(z[:, BANDS.index(band)], mode, c)
    return out
