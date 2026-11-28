"""Torch-dependent tests of ``probe_torch_v2`` (run on pt10, with torch + torchvision; NOT part of the Mac test count).

    cd ~/astro-probe-20261128 && python -I -m pytest tests_gpu -p no:cacheprovider -q

Two groups.  ``*_fake`` tests use small stand-in backbones (a stride-32 convolution with a torchvision-style LayerNorm2d head) and only
need torch; they check the image construction, the pooling and the three LayerNorm modes exactly.  The others build the real
torchvision networks with RANDOM weights (no download) and check shapes, the head consistency of the LayerNorm modes, determinism,
that no parameter changes, and that the ``gray`` representation reproduces image probe v1's extraction.  Devices: cpu, plus cuda when present.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(RUN / "scripts"))

import probe_lib_v1 as PL       # noqa: E402
import probe_torch_v2 as PT     # noqa: E402
import repr_plans as RP         # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
C_FAKE = 16


class LayerNorm2d(nn.LayerNorm):
    """torchvision's LayerNorm2d (channels-first input), restated so that the fake tests need no torchvision."""
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class FakeConvNeXt(nn.Module):
    """features: 224 -> 7 x 7 map with C_FAKE channels; head = LayerNorm2d, Flatten, Linear (torchvision's ConvNeXt layout)."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.features = nn.Sequential(nn.Conv2d(3, C_FAKE, kernel_size=32, stride=32), nn.GELU())
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(LayerNorm2d(C_FAKE, eps=1e-6), nn.Flatten(1), nn.Linear(C_FAKE, 5))
        with torch.no_grad():
            self.classifier[0].weight.normal_(1.0, 0.3)
            self.classifier[0].bias.normal_(0.0, 0.3)


def _fake_model(device):
    return PT.freeze(FakeConvNeXt()).to(device)


def _z(m=3, seed=0):
    return np.random.default_rng(seed).normal(0, 1.5, (m, 5, 50, 50)).astype(np.float32)


def _full_w(m):
    return np.full((m, 7, 7), 1.0 / 49, dtype=np.float32)


def _cell_w(m, i=2, j=5):
    w = np.zeros((m, 7, 7), dtype=np.float32)
    w[:, i, j] = 1.0
    return w


def _up(a: torch.Tensor) -> torch.Tensor:
    return F.interpolate(a, size=(224, 224), mode="bilinear", align_corners=False)


# ------------------------------------------------------------------------------------------------ images
@pytest.mark.parametrize("device", DEVICES)
def test_gray_images_equal_v1_band_images_fake(device):
    """v1: each band enlarged as ONE channel and copied three times; here the three identical channels are enlarged together."""
    z = _z()
    got = PT.images_tensor(z, "gray", device)
    xb = torch.from_numpy(z).to(device)
    v1 = _up(xb.reshape(-1, 1, 50, 50)).expand(-1, 3, -1, -1)
    assert got.shape == (15, 3, 224, 224) and torch.equal(got, v1.contiguous())          # image index = clump * 5 + band
    assert torch.equal(got[7, 0], got[7, 2])                                             # clump 1, band 2


@pytest.mark.parametrize("device", DEVICES)
def test_rgb2_images_are_the_declared_stacks_fake(device):
    z = _z()
    got = PT.images_tensor(z, "rgb2", device)
    assert got.shape == (6, 3, 224, 224)
    zt = torch.from_numpy(z).to(device)
    B = RP.BANDS
    for clump in range(3):
        for s, stack in enumerate(RP.STACKS):
            for c, band in enumerate(stack):
                ref = _up(zt[clump, B.index(band)][None, None])[0, 0]
                assert torch.equal(got[clump * 2 + s, c], ref)


def test_clip_and_imagenet_images_stay_in_range_fake():
    z = _z() * 3
    for rep in ("gray_clip", "gray_imagenet", "rgb2_clip", "rgb2_imagenet"):
        im = PT.images_tensor(z, rep, "cpu")
        assert float(im.min()) >= RP.IMAGENET_Z_LO - 1e-4 and float(im.max()) <= RP.IMAGENET_Z_HI + 1e-4, rep


# ------------------------------------------------------------------------------------------------ pooling and LayerNorm modes
@pytest.mark.parametrize("device", DEVICES)
def test_extract_modes_follow_the_torchvision_head_fake(device):
    model = _fake_model(device)
    z, w = _z(), np.random.default_rng(1).dirichlet(np.ones(49), size=3).reshape(3, 7, 7).astype(np.float32)
    res = PT.extract_v2("convnext_tiny", model, z, w, "gray", device, ("none", "pooled", "map"))
    with torch.no_grad():
        x = PT.images_tensor(z, "gray", device)
        fmap = PT.feature_map("convnext_tiny", model, x)
        ww = torch.from_numpy(w).to(device).unsqueeze(1).expand(-1, 5, -1, -1).reshape(15, 7, 7)
        field0, target0 = PT.pool_features(fmap, ww)
        head_field = model.classifier[:2](field0[:, :, None, None])                    # LayerNorm2d then Flatten, as in the network's head
        head_target = model.classifier[:2](target0[:, :, None, None])
        ln_map = model.classifier[0](fmap)
        map_field, map_target = PT.pool_features(ln_map, ww)
    for mode, (f_ref, t_ref) in (("none", (field0, target0)), ("pooled", (head_field, head_target)), ("map", (map_field, map_target))):
        f, t = res[mode]
        assert f.shape == (3, 5, C_FAKE) and f.dtype == np.float32
        assert np.allclose(f, f_ref.cpu().numpy().reshape(3, 5, C_FAKE), atol=1e-6), mode
        assert np.allclose(t, t_ref.cpu().numpy().reshape(3, 5, C_FAKE), atol=1e-6), mode
    assert not np.allclose(res["none"][0], res["pooled"][0]) and not np.allclose(res["pooled"][0], res["map"][0])


@pytest.mark.parametrize("device", DEVICES)
def test_full_mask_target_equals_field_and_one_cell_mask_agrees_between_pooled_and_map_fake(device):
    model = _fake_model(device)
    z = _z(2, seed=3)
    full = PT.extract_v2("convnext_tiny", model, z, _full_w(2), "gray", device, ("none", "pooled", "map"))
    for m in full:
        assert np.allclose(full[m][0], full[m][1], atol=1e-6), m
    one = PT.extract_v2("convnext_tiny", model, z, _cell_w(2), "gray", device, ("none", "pooled", "map"))
    assert np.allclose(one["pooled"][1], one["map"][1], atol=1e-6)                  # LayerNorm of a single cell's vector either way
    assert not np.allclose(one["none"][1], one["map"][1])


@pytest.mark.parametrize("device", DEVICES)
def test_extract_is_deterministic_eval_only_and_leaves_parameters_unchanged_fake(device):
    model = _fake_model(device)
    h0 = PT.state_hash(model)
    z = _z()
    a = PT.extract_v2("convnext_tiny", model, z, _full_w(3), "rgb2", device, ("none", "map"))
    b = PT.extract_v2("convnext_tiny", model, z, _full_w(3), "rgb2", device, ("none", "map"))
    for m in a:
        assert np.array_equal(a[m][0], b[m][0]) and np.array_equal(a[m][1], b[m][1]) and a[m][0].shape == (3, 2, C_FAKE)
    assert PT.state_hash(model) == h0 and not model.training and not any(p.requires_grad for p in model.parameters())
    model.train()
    with pytest.raises(AssertionError):
        PT.extract_v2("convnext_tiny", model, z, _full_w(3), "gray", device, ("none",))


def test_unknown_layer_norm_mode_is_rejected_fake():
    model = _fake_model("cpu")
    with pytest.raises(ValueError):
        PT.extract_v2("convnext_tiny", model, _z(), _full_w(3), "gray", "cpu", ("sideways",))
    assert PT.LN_MODES_OF["resnet18"] == ("none",) and PT.LN_MODES_OF["convnext_tiny"] == ("none", "pooled", "map")
    with pytest.raises(ValueError):
        PT.extract_v2("resnet18", model, _z(), _full_w(3), "gray", "cpu", ("pooled",))


# ------------------------------------------------------------------------------------------------ real torchvision networks (random weights)
def _real(name, device):
    import torchvision
    torch.manual_seed(0)
    m = (torchvision.models.resnet18(weights=None) if name == "resnet18" else torchvision.models.convnext_tiny(weights=None))
    return PT.build_backbone(name, m.state_dict()).to(device)


def _v1_torch_module():
    for p in (RUN.parents[1] / "Runs/2026-11-27_image_probe_v1/scripts/probe_torch.py", Path.home() / "astro-probe-20261127/scripts/probe_torch.py"):
        if p.exists():
            spec = importlib.util.spec_from_file_location("probe_torch_v1_for_test", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("probe_torch.py of image probe v1 not found")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", PT.NETS)
def test_real_networks_gray_features_reproduce_v1_extraction(name, device):
    v1 = _v1_torch_module()
    model = _real(name, device)
    z = _z(4, seed=5)
    w = PL.ellipse_cell_weights(np.pad(np.ones((4, 20, 20), np.uint8), ((0, 0), (15, 15), (15, 15))))
    f1, t1 = v1.extract(name, model, z, w, device)
    res = PT.extract_v2(name, model, z, w, "gray", device, ("none",))
    scale = max(float(np.abs(f1).max()), 1e-6)
    assert np.abs(res["none"][0] - f1).max() < 1e-4 * scale and np.abs(res["none"][1] - t1).max() < 1e-4 * scale
    assert res["none"][0].shape == (4, 5, PT.FEATURE_DIM[name])


@pytest.mark.parametrize("device", DEVICES)
def test_real_convnext_pooled_mode_is_the_networks_own_head_normalisation(device):
    model = _real("convnext_tiny", device)
    with torch.no_grad():
        model.classifier[0].weight.normal_(1.0, 0.2)
        model.classifier[0].bias.normal_(0.0, 0.2)
    z = _z(2, seed=6)
    w = _full_w(2)
    res = PT.extract_v2("convnext_tiny", model, z, w, "gray", device, ("none", "pooled"))
    with torch.no_grad():
        fmap = PT.feature_map("convnext_tiny", model, PT.images_tensor(z, "gray", device))
        pooled = model.avgpool(fmap)                                                  # (N, 768, 1, 1)
        head = model.classifier[:2](pooled)                                           # LayerNorm2d + Flatten
    assert np.allclose(res["pooled"][0].reshape(10, 768), head.cpu().numpy(), atol=1e-5)
    # the classifier's full forward gives the same logits as the head on the unnormalised features
    with torch.no_grad():
        logits = model.classifier(pooled)
        logits2 = model.classifier[2](torch.from_numpy(res["pooled"][0].reshape(10, 768)).to(device))
    assert torch.allclose(logits, logits2, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", PT.NETS)
def test_real_networks_all_representations_run_and_leave_the_weights_alone(name, device):
    model = _real(name, device)
    h0 = PT.state_hash(model)
    z = _z(2, seed=7)
    modes = PT.LN_MODES_OF[name]
    for rep in RP.REPS:
        res = PT.extract_v2(name, model, z, _full_w(2), rep, device, modes)
        for m in modes:
            f, t = res[m]
            assert f.shape == (2, RP.n_images(rep), PT.FEATURE_DIM[name]) and np.isfinite(f).all() and np.isfinite(t).all()
    assert PT.state_hash(model) == h0 and not model.training


@pytest.mark.parametrize("name", PT.NETS)
def test_real_networks_feature_determinism_on_one_device(name):
    PT.set_strict_fp32()
    dev = DEVICES[-1]
    model = _real(name, dev)
    z = _z(3, seed=8)
    a = PT.extract_v2(name, model, z, _full_w(3), "gray", dev, ("none",))["none"]
    b = PT.extract_v2(name, model, z, _full_w(3), "gray", dev, ("none",))["none"]
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
