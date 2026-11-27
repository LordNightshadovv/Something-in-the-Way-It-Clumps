"""Independent check of the SAVED production features on pt10 (real weights, real export, CPU):

Recompute a few clumps through a different code path (numpy bilinear resize, torchvision model run end to end with a
forward hook on the final feature map, ellipse weights from a 7x-replicated mask block sum, float64 pooling) and compare
with the saved features.  Also: shapes, finiteness, ResNet-18 features non-negative (post-ReLU), field = target for none.
Skipped where the export or the features are absent.
"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torchvision   # noqa: E402

WORK = Path(os.environ.get("PROBE_WORK", Path.home() / "astro-probe-20261127"))
EXPORT, FEAT, OUT = WORK / "export", WORK / "features", WORK / "outputs"
need = pytest.mark.skipif(not (FEAT / "B_resnet18_field.npy").exists() or not (OUT / "weights_hashes.json").exists(),
                          reason="features / weights not present")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def np_bilinear_upsample(img, out=224):
    h, w = img.shape
    ys = np.clip((np.arange(out) + 0.5) * h / out - 0.5, 0, h - 1)
    xs = np.clip((np.arange(out) + 0.5) * w / out - 0.5, 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    return ((1 - wy) * (1 - wx) * img[np.ix_(y0, x0)] + (1 - wy) * wx * img[np.ix_(y0, x1)]
            + wy * (1 - wx) * img[np.ix_(y1, x0)] + wy * wx * img[np.ix_(y1, x1)])


def block_weights(ell):
    fine = np.kron(ell.astype(np.float64), np.ones((7, 7)))
    w = fine.reshape(7, 50, 7, 50).sum(axis=(1, 3))
    return w / w.sum()


def model_with_weights(name):
    rec = json.loads((OUT / "weights_hashes.json").read_text())[name]
    sd = torch.load(rec["file"], map_location="cpu", weights_only=True)
    m = torchvision.models.resnet18() if name == "resnet18" else torchvision.models.convnext_tiny()
    m.load_state_dict(sd)
    return m.eval()


@need
@pytest.mark.parametrize("sample", ["B", "A"])
@pytest.mark.parametrize("name", ["resnet18", "convnext_tiny"])
def test_saved_features_equal_independent_recomputation(sample, name):
    X = np.load(EXPORT / f"{sample}_X.npy", mmap_mode="r")
    E = np.load(EXPORT / f"{sample}_ellipse.npy", mmap_mode="r")
    fld = np.load(FEAT / f"{sample}_{name}_field.npy", mmap_mode="r")
    tgt = np.load(FEAT / f"{sample}_{name}_target.npy", mmap_mode="r")
    n = X.shape[0]
    assert fld.shape == (n, 5, 512 if name == "resnet18" else 768) and tgt.shape == fld.shape
    assert fld.dtype == np.float32 and tgt.dtype == np.float32
    pick = [0, 1, 777, n // 2, n - 1]
    if sample == "B":
        filled = np.load(EXPORT / "B_filled.npy", mmap_mode="r")
        has = np.flatnonzero(np.asarray(filled.reshape(n, -1).max(axis=1)))
        pick += [int(has[0]), int(has[-1])]
    m = model_with_weights(name)
    tap = m.layer4 if name == "resnet18" else m.features
    grab = {}
    h = tap.register_forward_hook(lambda mod, i, o: grab.__setitem__("fmap", o.detach()))
    for i in pick:
        imgs = np.stack([np.repeat(np_bilinear_upsample(np.asarray(X[i, b], dtype=np.float64))[None], 3, axis=0)
                         for b in range(5)]).astype(np.float32)
        with torch.no_grad():
            m(torch.from_numpy(imgs))
        fm = grab["fmap"].double().numpy()                       # (5, C, 7, 7)
        assert fm.shape[2:] == (7, 7)
        ref_field = fm.mean(axis=(2, 3))
        ref_target = np.einsum("bcij,ij->bc", fm, block_weights(np.asarray(E[i])))
        for ref, saved in ((ref_field, fld[i]), (ref_target, tgt[i])):
            scale = np.abs(ref).max()
            assert np.abs(ref - np.asarray(saved, dtype=np.float64)).max() < 2e-4 * scale, (sample, name, i)
    h.remove()


@need
@pytest.mark.parametrize("sample", ["B", "A"])
@pytest.mark.parametrize("name", ["resnet18", "convnext_tiny"])
def test_saved_features_are_finite_and_sane(sample, name):
    fld = np.load(FEAT / f"{sample}_{name}_field.npy", mmap_mode="r")
    tgt = np.load(FEAT / f"{sample}_{name}_target.npy", mmap_mode="r")
    assert np.isfinite(np.asarray(fld)).all() and np.isfinite(np.asarray(tgt)).all()
    if name == "resnet18":
        assert np.asarray(fld).min() >= 0 and np.asarray(tgt).min() >= 0       # post-ReLU, averaged
    assert not np.array_equal(np.asarray(fld[:50]), np.asarray(tgt[:50]))      # target pooling is not the plain mean
    assert np.asarray(fld).std(axis=0).min() >= 0
    # the five bands of a clump give different features (bands are processed one at a time)
    assert not np.allclose(fld[0, 0], fld[0, 4])
