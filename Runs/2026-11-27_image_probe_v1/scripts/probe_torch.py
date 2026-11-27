#!/usr/bin/env python3
"""Torch side of the image probe (frozen ImageNet networks as fixed feature extractors).

Plan: Policies/image_probe_plan_v1.md.

  * ``band_images``: each normalised band (50 x 50) is enlarged to 224 x 224 by bilinear interpolation and copied into
    all three colour channels.  No ImageNet colour normalisation.  One image per (clump, band).
  * ``feature_map``: the final feature map before global pooling: ResNet-18 ``layer4`` output (512 x 7 x 7);
    ConvNeXt-Tiny ``features`` output (768 x 7 x 7, before the classifier's LayerNorm2d).
  * ``pool_features``: field = mean over the 7 x 7 map; target = mean weighted by the ellipse area in each cell.
  * ``extract``: eval mode, torch.no_grad, no parameter touched.
  * ``state_hash``: SHA-256 over every parameter and buffer (to prove the weights did not change).
"""
from __future__ import annotations

import hashlib
import sys
from typing import Tuple

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

IMG = 224
FIELD = 50
NB = 5
NETS = ("resnet18", "convnext_tiny")
FEATURE_DIM = {"resnet18": 512, "convnext_tiny": 768}


def set_strict_fp32() -> dict:
    """Plain fp32 everywhere (no TF32), no cudnn autotuning, deterministic cudnn algorithms where available."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {"cudnn.allow_tf32": False, "cuda.matmul.allow_tf32": False, "cudnn.benchmark": False,
            "cudnn.deterministic": True}


def band_images(xb: torch.Tensor) -> torch.Tensor:
    """(m, 5, 50, 50) normalised bands -> (m*5, 3, 224, 224).  Image index = clump * 5 + band.

    Bilinear enlargement with align_corners=False (pixel-centre convention), no antialiasing (upsampling), the
    single channel is repeated into the three colour channels."""
    m = xb.shape[0]
    x = xb.reshape(m * xb.shape[1], 1, xb.shape[2], xb.shape[3])
    x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)
    return x.expand(-1, 3, -1, -1).contiguous()


def build_backbone(name: str, state_dict: dict) -> torch.nn.Module:
    if name == "resnet18":
        m = torchvision.models.resnet18(weights=None)
    elif name == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=None)
    else:
        raise ValueError(name)
    m.load_state_dict(state_dict)
    return freeze(m)


def freeze(m: torch.nn.Module) -> torch.nn.Module:
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def feature_map(name: str, model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Final feature map (N, C, 7, 7) for 224 x 224 input."""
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
    """fmap (N, C, h, w), w (N, h, w) weights summing to 1 -> (field (N, C), target (N, C))."""
    field = fmap.mean(dim=(2, 3))
    target = (fmap * w.unsqueeze(1)).sum(dim=(2, 3))
    return field, target


def extract(name: str, model: torch.nn.Module, X: np.ndarray, wcell: np.ndarray, device) -> Tuple[np.ndarray, np.ndarray]:
    """X (m, 5, 50, 50) float32 normalised bands, wcell (m, 7, 7) float weights -> field, target (m, 5, C) float32."""
    assert not model.training, "model must be in eval mode"
    m = X.shape[0]
    with torch.no_grad():
        xb = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device)
        imgs = band_images(xb)
        fmap = feature_map(name, model, imgs)
        w = torch.from_numpy(np.ascontiguousarray(wcell, dtype=np.float32)).to(device)
        w = w.unsqueeze(1).expand(-1, xb.shape[1], -1, -1).reshape(m * xb.shape[1], w.shape[1], w.shape[2])
        field, target = pool_features(fmap, w)
        C = field.shape[1]
        return (field.reshape(m, xb.shape[1], C).float().cpu().numpy(),
                target.reshape(m, xb.shape[1], C).float().cpu().numpy())


def state_hash(model: torch.nn.Module) -> str:
    """SHA-256 over names, dtypes, shapes and bytes of all parameters and buffers (sorted by name)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()
