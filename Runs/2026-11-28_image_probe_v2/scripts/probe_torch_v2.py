#!/usr/bin/env python3
"""Torch side of image probe v2 (frozen ImageNet networks as fixed feature extractors).  Imported ONLY when extracting.

Adds to ``Runs/2026-11-27_image_probe_v1/scripts/probe_torch.py`` (SHA-256 72693d85...; ``set_strict_fp32``, ``freeze``,
``feature_map``, ``pool_features`` and ``state_hash`` are copied from it unchanged; the file is not edited):

  * representation plans (``repr_plans``): the images are built in numpy at 50 x 50 and enlarged to 224 x 224 here (bilinear,
    ``align_corners=False``, no antialiasing, as v1).  ``gray`` reproduces v1 exactly (the three channels of a band image are
    identical in v1; here they are built explicitly and enlarged together, which gives the same values).
  * ConvNeXt-Tiny LayerNorm modes (M3d).  ``features`` is the network's final 768 x 7 x 7 map; torchvision's head is
        avgpool -> classifier[0] (LayerNorm2d(768)) -> flatten -> linear.
        ``none``    pooled features of the map (v1)
        ``pooled``  the head's own LayerNorm2d applied to the pooled 768-vector (the network's own order: pool, then normalise)
        ``map``     LayerNorm2d applied to every cell of the 7 x 7 map, then pooled (per-location normalisation)
    all three come from ONE forward pass.
  * ``torchvision`` is imported lazily (``build_backbone`` only), so the pooling / layer-norm / image logic can be exercised
    with stand-in backbones.
"""
from __future__ import annotations

import hashlib
import sys
from typing import Dict, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F

import repr_plans as RP

IMG = 224
NETS = ("resnet18", "convnext_tiny")
FEATURE_DIM = {"resnet18": 512, "convnext_tiny": 768}
LN_MODES_OF = {"resnet18": ("none",), "convnext_tiny": ("none", "pooled", "map")}


def set_strict_fp32() -> dict:
    """Plain fp32 everywhere (no TF32), no cudnn autotuning, deterministic cudnn algorithms where available (copied from v1)."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {"cudnn.allow_tf32": False, "cuda.matmul.allow_tf32": False, "cudnn.benchmark": False,
            "cudnn.deterministic": True}


def freeze(m: torch.nn.Module) -> torch.nn.Module:
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def build_backbone(name: str, state_dict: dict) -> torch.nn.Module:
    import torchvision                                  # lazy: only extraction needs it
    if name == "resnet18":
        m = torchvision.models.resnet18(weights=None)
    elif name == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=None)
    else:
        raise ValueError(name)
    m.load_state_dict(state_dict)
    return freeze(m)


def images_tensor(z: np.ndarray, rep: str, device) -> torch.Tensor:
    """(m, 5, 50, 50) normalised bands -> (m * k, 3, 224, 224).  Image index = clump * k + image (band, or stack)."""
    imgs = torch.from_numpy(np.ascontiguousarray(RP.build_images(z, rep), dtype=np.float32)).to(device)   # (m, k, 3, 50, 50)
    m, k = imgs.shape[0], imgs.shape[1]
    x = imgs.reshape(m * k, 3, imgs.shape[3], imgs.shape[4])
    return F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False).contiguous()


def feature_map(name: str, model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Final feature map (N, C, 7, 7) for 224 x 224 input (copied from v1)."""
    if name == "resnet18":
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        return model.layer4(x)
    if name == "convnext_tiny":
        return model.features(x)
    raise ValueError(name)


def pool_features(fmap: torch.Tensor, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """fmap (N, C, h, w), w (N, h, w) weights summing to 1 -> (field (N, C), target (N, C)) (copied from v1)."""
    field = fmap.mean(dim=(2, 3))
    target = (fmap * w.unsqueeze(1)).sum(dim=(2, 3))
    return field, target


def pooled_layer_norm(ln: torch.nn.Module, pooled: torch.Tensor) -> torch.Tensor:
    """The head's LayerNorm2d applied to pooled (N, C) vectors (as a 1 x 1 map) -> (N, C)."""
    return ln(pooled[:, :, None, None]).flatten(1)


def ln_pool(model: torch.nn.Module, fmap: torch.Tensor, w: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Field and target features for a ConvNeXt LayerNorm mode (``none``, ``pooled``, ``map``)."""
    if mode == "none":
        return pool_features(fmap, w)
    ln = model.classifier[0]
    if mode == "pooled":
        field, target = pool_features(fmap, w)
        return pooled_layer_norm(ln, field), pooled_layer_norm(ln, target)
    if mode == "map":
        return pool_features(ln(fmap), w)
    raise ValueError(mode)


def extract_v2(name: str, model: torch.nn.Module, z: np.ndarray, wcell: np.ndarray, rep: str, device,
               ln_modes: Sequence[str] = ("none",)) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """z (m, 5, 50, 50) float32 normalised bands, wcell (m, 7, 7) ellipse cell weights -> {mode: (field, target)}, each
    (m, k, C) float32.  Eval mode, no_grad, no parameter touched."""
    assert not model.training, "model must be in eval mode"
    for mode in ln_modes:
        if mode not in LN_MODES_OF[name]:
            raise ValueError(f"LayerNorm mode {mode!r} is not defined for {name}")
    m = z.shape[0]
    k = RP.n_images(rep)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with torch.no_grad():
        x = images_tensor(z, rep, device)
        fmap = feature_map(name, model, x)
        w = torch.from_numpy(np.ascontiguousarray(wcell, dtype=np.float32)).to(device)
        w = w.unsqueeze(1).expand(-1, k, -1, -1).reshape(m * k, w.shape[1], w.shape[2])
        for mode in ln_modes:
            field, target = ln_pool(model, fmap, w, mode)
            C = field.shape[1]
            out[mode] = (field.reshape(m, k, C).float().cpu().numpy(), target.reshape(m, k, C).float().cpu().numpy())
    return out


def state_hash(model: torch.nn.Module) -> str:
    """SHA-256 over names, dtypes, shapes and bytes of all parameters and buffers (sorted by name) (copied from v1)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()
