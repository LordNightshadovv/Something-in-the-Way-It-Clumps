"""Sanity tests of the torch side (run on pt10; needs torch + torchvision, not the real weights, not the data).

Random-initialised torchvision models stand in for the pretrained ones: every property tested here (shapes, pooling,
frozen state, determinism) does not depend on the weight values.  The real weights are checked separately by the
extraction script (hash of the files, parameter hash before and after).
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F   # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import probe_lib as PL            # noqa: E402
import probe_torch as PT          # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def rand_model(name, seed=0):
    torch.manual_seed(seed)
    import torchvision
    m = torchvision.models.resnet18(weights=None) if name == "resnet18" else torchvision.models.convnext_tiny(weights=None)
    if name == "resnet18":
        # non-trivial BN statistics so that "eval mode" matters
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.3)
                mod.running_var.uniform_(0.5, 1.5)
    return PT.freeze(m)


def np_bilinear_upsample(img, out=224):
    """Independent numpy implementation of half-pixel-centre bilinear resizing (align_corners=False)."""
    h, w = img.shape
    ys = (np.arange(out) + 0.5) * h / out - 0.5
    xs = (np.arange(out) + 0.5) * w / out - 0.5
    ys = np.clip(ys, 0, h - 1)
    xs = np.clip(xs, 0, w - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    return ((1 - wy) * (1 - wx) * img[np.ix_(y0, x0)] + (1 - wy) * wx * img[np.ix_(y0, x1)]
            + wy * (1 - wx) * img[np.ix_(y1, x0)] + wy * wx * img[np.ix_(y1, x1)])


# ---------------------------------------------------------------------------------------------------- band images
def test_band_images_shape_replication_and_order():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3, 5, 50, 50)).astype(np.float32)
    im = PT.band_images(torch.from_numpy(X))
    assert im.shape == (15, 3, 224, 224) and im.dtype == torch.float32
    assert torch.equal(im[:, 0], im[:, 1]) and torch.equal(im[:, 0], im[:, 2]), "three channels must be identical"
    for c in range(3):
        for b in range(5):
            ref = np_bilinear_upsample(X[c, b].astype(np.float64))
            # torch does the interpolation weights in float32; adjacent random pixels differ by O(2), so 5e-5 is a
            # float32-rounding bound, not a loose one (a wrong band or clump index would differ by O(1))
            assert np.abs(im[c * 5 + b, 0].numpy() - ref).max() < 5e-5, "image index must be clump * 5 + band"


def test_band_images_no_colour_normalisation_and_range_kept():
    X = np.random.default_rng(2).normal(3.0, 2.0, size=(2, 5, 50, 50)).astype(np.float32)
    im = PT.band_images(torch.from_numpy(X)).numpy()
    for c in range(2):
        for b in range(5):
            lo, hi = X[c, b].min(), X[c, b].max()
            assert im[c * 5 + b].min() >= lo - 1e-5 and im[c * 5 + b].max() <= hi + 1e-5  # bilinear = convex combination
    # a constant image stays exactly constant: no mean/std shift of ImageNet is applied
    C = np.full((1, 5, 50, 50), 1.2345, dtype=np.float32)
    assert np.allclose(PT.band_images(torch.from_numpy(C)).numpy(), 1.2345, atol=1e-6)


def test_band_images_pixel_to_block_geometry():
    """A single bright 50 x 50 pixel lands inside the matching 224-pixel block (centre of pixel k at (k+.5)*224/50)."""
    X = np.zeros((1, 5, 50, 50), dtype=np.float32)
    X[0, 2, 10, 20] = 1.0
    im = PT.band_images(torch.from_numpy(X))[2, 0].numpy()
    y, x = np.unravel_index(np.argmax(im), im.shape)
    assert abs((y + 0.5) * 50 / 224 - 10.5) < 0.5 and abs((x + 0.5) * 50 / 224 - 20.5) < 0.5
    assert PT.band_images(torch.from_numpy(X))[[0, 1, 3, 4]].abs().max() == 0


# ---------------------------------------------------------------------------------------------------- ellipse weights
def test_cell_overlap_matrix_rows_cover_the_field():
    P = PL.cell_overlap_matrix()
    assert P.shape == (7, 50)
    assert np.allclose(P.sum(axis=0), 1.0)                     # every pixel is fully distributed over the cells
    assert np.allclose(P.sum(axis=1), 50 / 7)                  # every cell covers 50/7 pixels


def test_ellipse_downsampling_matches_independent_block_sum():
    """Replicate each pixel 7 x 7 times (350 x 350 grid): a map cell is exactly a 50 x 50 block of that grid."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        e = (rng.random((50, 50)) < 0.3).astype(np.uint8)
        e[25, 25] = 1
        fine = np.kron(e, np.ones((7, 7)))
        ref = fine.reshape(7, 50, 7, 50).sum(axis=(1, 3))
        ref = ref / ref.sum()
        w = PL.ellipse_cell_weights(e[None])[0]
        assert np.abs(w - ref).max() < 1e-12


def test_ellipse_weights_sum_to_one_and_full_mask_is_uniform():
    rng = np.random.default_rng(4)
    E = (rng.random((20, 50, 50)) < 0.2).astype(np.uint8)
    E[:, 0, 0] = 1
    W = PL.ellipse_cell_weights(E)
    assert W.shape == (20, 7, 7) and np.allclose(W.sum(axis=(1, 2)), 1.0, atol=1e-12) and (W >= 0).all()
    full = PL.ellipse_cell_weights(np.ones((1, 50, 50), dtype=np.uint8))[0]
    assert np.allclose(full, 1 / 49, atol=1e-15)


def test_ellipse_weights_localisation_and_empty_mask_rejected():
    e = np.zeros((1, 50, 50), dtype=np.uint8)
    e[0, :7, :7] = 1                       # inside the first cell (cell 0 spans pixels [0, 7.14))
    w = PL.ellipse_cell_weights(e)[0]
    assert w[0, 0] == pytest.approx(1.0)
    e2 = np.zeros((1, 50, 50), dtype=np.uint8)
    e2[0, 49, 49] = 1                      # last pixel: last cell only
    assert PL.ellipse_cell_weights(e2)[0][6, 6] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        PL.ellipse_cell_weights(np.zeros((1, 50, 50), dtype=np.uint8))


# ---------------------------------------------------------------------------------------------------- pooling
@pytest.mark.parametrize("dev", DEVICES)
def test_pooling_full_mask_equals_plain_mean_and_weights_normalised(dev):
    torch.manual_seed(0)
    f = torch.randn(10, 12, 7, 7, device=dev)
    w = torch.from_numpy(PL.ellipse_cell_weights(np.ones((10, 50, 50), dtype=np.uint8)).astype(np.float32)).to(dev)
    assert torch.allclose(w.sum(dim=(1, 2)), torch.ones(10, device=dev), atol=1e-6)
    field, target = PT.pool_features(f, w)
    assert torch.allclose(field, target, atol=1e-6)
    assert torch.allclose(field, f.mean(dim=(2, 3)), atol=1e-6)
    # one-hot weights pick the cell
    w1 = torch.zeros(10, 7, 7, device=dev)
    w1[:, 3, 4] = 1
    _, t1 = PT.pool_features(f, w1)
    assert torch.allclose(t1, f[:, :, 3, 4], atol=1e-7)


# ---------------------------------------------------------------------------------------------------- the right tensor is tapped
@pytest.mark.parametrize("name", PT.NETS)
def test_feature_map_shape_and_head_consistency(name):
    m = rand_model(name)
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        fmap = PT.feature_map(name, m, x)
        assert fmap.shape == (4, PT.FEATURE_DIM[name], 7, 7)
        full = m(x)
        if name == "resnet18":
            head = m.fc(torch.flatten(m.avgpool(fmap), 1))      # field pooling = the network's own global average
        else:
            head = m.classifier(m.avgpool(fmap))
        assert torch.allclose(full, head, atol=1e-4, rtol=1e-4)
        field, _ = PT.pool_features(fmap, torch.full((4, 7, 7), 1 / 49))
        assert torch.allclose(field, m.avgpool(fmap).flatten(1), atol=1e-5)


@pytest.mark.parametrize("name", PT.NETS)
def test_extract_shapes_and_band_independence(name):
    m = rand_model(name)
    rng = np.random.default_rng(5)
    X = rng.normal(size=(3, 5, 50, 50)).astype(np.float32)
    E = (rng.random((3, 50, 50)) < 0.25).astype(np.uint8)
    E[:, 25, 25] = 1
    W = PL.ellipse_cell_weights(E)
    f, t = PT.extract(name, m, X, W, "cpu")
    assert f.shape == (3, 5, PT.FEATURE_DIM[name]) and t.shape == f.shape and f.dtype == np.float32
    # eval mode: a clump's features do not depend on the other clumps in the batch
    f1, t1 = PT.extract(name, m, X[1:2], W[1:2], "cpu")
    assert np.allclose(f[1:2], f1, atol=2e-4) and np.allclose(t[1:2], t1, atol=2e-4)
    # changing one band changes only that band's features
    X2 = X.copy()
    X2[0, 3] += 1.0
    f2, _ = PT.extract(name, m, X2, W, "cpu")
    changed = np.abs(f2 - f).max(axis=2)
    assert changed[0, 3] > 1e-4 and np.all(changed[0, [0, 1, 2, 4]] < 2e-4) and np.all(changed[1:] < 2e-4)


# ---------------------------------------------------------------------------------------------------- frozen network
@pytest.mark.parametrize("name", PT.NETS)
def test_no_weight_update_eval_mode_no_grad(name):
    m = rand_model(name)
    assert not m.training and not any(mod.training for mod in m.modules())
    assert not any(p.requires_grad for p in m.parameters())
    h0 = PT.state_hash(m)
    rng = np.random.default_rng(6)
    X = rng.normal(size=(4, 5, 50, 50)).astype(np.float32)
    E = np.ones((4, 50, 50), dtype=np.uint8)
    W = PL.ellipse_cell_weights(E)
    for _ in range(3):
        f, t = PT.extract(name, m, X, W, "cpu")
    assert PT.state_hash(m) == h0, "parameters or BN buffers changed"
    assert not m.training
    # even a hostile call pattern does not train: the extraction runs under no_grad (outputs carry no graph)
    with torch.no_grad():
        out = PT.feature_map(name, m, PT.band_images(torch.from_numpy(X)))
    assert not out.requires_grad and out.grad_fn is None


def test_extract_refuses_training_mode():
    m = rand_model("resnet18")
    m.train()
    X = np.zeros((1, 5, 50, 50), dtype=np.float32)
    with pytest.raises(AssertionError):
        PT.extract("resnet18", m, X, PL.ellipse_cell_weights(np.ones((1, 50, 50), np.uint8)), "cpu")


def test_state_hash_detects_changes():
    m = rand_model("resnet18")
    h0 = PT.state_hash(m)
    with torch.no_grad():
        next(m.parameters()).view(-1)[0] += 1e-7
    assert PT.state_hash(m) != h0
    m2 = rand_model("resnet18")
    m2.bn1.running_mean[0] += 1e-6
    assert PT.state_hash(m2) != h0


# ---------------------------------------------------------------------------------------------------- determinism
@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", PT.NETS)
def test_feature_determinism_same_batch(name, dev):
    PT.set_strict_fp32()
    m = rand_model(name).to(dev)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(5, 5, 50, 50)).astype(np.float32)
    E = np.zeros((5, 50, 50), dtype=np.uint8)
    E[:, 20:30, 15:35] = 1
    W = PL.ellipse_cell_weights(E)
    a = PT.extract(name, m, X, W, dev)
    b = PT.extract(name, m, X, W, dev)
    d = max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max())
    scale = max(np.abs(a[0]).max(), 1e-12)
    assert d <= 1e-6 * scale, f"max abs difference {d} (scale {scale})"
