"""Checks of the notebook's neural code, shared by the stand-in plumbing test (numpy + stand-in torch) and the real-torch test (`real_torch/`).

numpy / stdlib only.  Each check takes a namespace built by `make_ns` (the notebook's own `scoring` and `mlp` definition cells executed with the given torch module)."""
import contextlib
import copy
import io
import random
from pathlib import Path

import numpy as np

import nbtools


def make_ns(nb, torch, out_dir, n=300, nv=90, d=10, seed=0, y_mean_level=1.45):
    rs = np.random.RandomState(seed)
    X = rs.normal(size=(n + nv, d)).astype("float32")
    latent = X[:, 0] + 0.5 * X[:, 1]
    ymean = np.clip(y_mean_level + 0.3 * np.tanh(latent) + 0.1 * rs.normal(size=n + nv), 1.0, 2.0)
    ybin = (ymean > 1.5).astype(int)
    out = {t: Path(out_dir) / t for t in ("binary_class", "mean_class")}
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
    ns = {
        "np": np, "torch": torch, "nn": torch.nn, "random": random, "copy": copy, "TASKS": ["binary_class", "mean_class"],
        "MLP": nbtools.constant(nb, "MLP"), "y": {"binary_class": ybin, "mean_class": ymean},
        "tr": np.arange(n), "va": np.arange(n, n + nv), "out": out,
        # names the scoring definitions refer to inside function bodies only
        "pd": None, "log_loss": None, "average_precision_score": None, "brier_score_loss": None, "roc_auc_score": None,
    }
    exec(compile(nbtools.defs_source(nb, "scoring"), "<scoring defs>", "exec"), ns)
    exec(compile(nbtools.defs_source(nb, "mlp"), "<mlp defs>", "exec"), ns)
    ns["X"] = X
    return ns


def forward(state, x):
    """numpy forward pass of the saved Linear-ReLU-Linear state dict."""
    g = lambda k: np.asarray(state[k].detach().cpu().numpy(), dtype="float64")
    h = np.maximum(x.astype("float64") @ g("0.weight").T + g("0.bias"), 0)
    return (h @ g("2.weight").T + g("2.bias")).reshape(-1)


def run(ns, torch, task, seed=42, **mlp_overrides):
    saved = dict(ns["MLP"])
    ns["MLP"].update(mlp_overrides)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            p, best_epoch = ns["train_mlp"](task, "image", ns["X"], seed)
    finally:
        ns["MLP"].clear()
        ns["MLP"].update(saved)
    state = torch.load(ns["out"][task] / f"image_mlp_seed{seed}.pt")
    return p, best_epoch, state, buf.getvalue()


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def check_mean_class_target_is_centred_and_prediction_adds_the_offset_back(ns, torch):
    ns["histories"]["mean_class"].clear()
    p, best_epoch, state, text = run(ns, torch, "mean_class", lr=0.0)           # lr = 0: the network stays at its initial weights
    tr, va, y = ns["tr"], ns["va"], ns["y"]["mean_class"]
    offset = float(y[tr].mean())
    net_tr, net_va = forward(state, ns["X"][tr]), forward(state, ns["X"][va])
    # returned prediction = network output + training mean (unclipped)
    np.testing.assert_allclose(p, net_va + offset, atol=1e-5)
    h = ns["histories"]["mean_class"][0]
    # epoch-1 training loss is the MSE against the CENTRED target (an uncentred target would give about (1.45 - out)^2, far larger)
    np.testing.assert_allclose(h["train_loss"], np.mean((net_tr - (y[tr] - offset)) ** 2), rtol=1e-4)
    uncentred = np.mean((net_tr - y[tr]) ** 2)
    assert h["train_loss"] < 0.5 * uncentred
    # selection metric: validation MSE of predictions clipped to [1, 2]; the record also carries its square root
    pred = np.clip(net_va + offset, 1.0, 2.0)
    np.testing.assert_allclose(h["val_loss"], np.mean((pred - y[va]) ** 2), rtol=1e-4)
    np.testing.assert_allclose(h["val_rmse"], np.sqrt(h["val_loss"]), rtol=1e-12)
    assert set(h) == {"task", "modality", "seed", "epoch", "train_loss", "val_rmse", "val_loss"}
    assert best_epoch == 1


def check_the_offset_uses_training_labels_only(ns, torch):
    y = ns["y"]["mean_class"].copy()
    a, _, _, _ = run(ns, torch, "mean_class", lr=0.0)
    ns["y"]["mean_class"][ns["va"]] += 0.3                                           # change validation labels only
    b, _, _, _ = run(ns, torch, "mean_class", lr=0.0)
    ns["y"]["mean_class"][:] = y
    np.testing.assert_allclose(a, b, atol=1e-6)                                      # same offset, same network, same predictions


def check_binary_class_uses_bce_with_logits_and_returns_probabilities(ns, torch):
    ns["histories"]["binary_class"].clear()
    p, best_epoch, state, _ = run(ns, torch, "binary_class", lr=0.0)
    tr, va, y = ns["tr"], ns["va"], ns["y"]["binary_class"]
    z_tr, z_va = forward(state, ns["X"][tr]), forward(state, ns["X"][va])
    bce = lambda z, t: np.mean(np.maximum(z, 0) - z * t + np.log1p(np.exp(-np.abs(z))))
    h = ns["histories"]["binary_class"][0]
    np.testing.assert_allclose(h["train_loss"], bce(z_tr, y[tr]), rtol=1e-4)
    np.testing.assert_allclose(h["val_loss"], bce(z_va, y[va]), rtol=1e-4)
    np.testing.assert_allclose(p, sigmoid(z_va), atol=1e-5)
    assert ((p > 0) & (p < 1)).all() and "val_rmse" not in h and best_epoch == 1


def check_patience_stops_six_epochs_after_the_best_and_max_epoch_warns(ns, torch):
    for t in ns["histories"]:
        ns["histories"][t].clear()
    _, best_epoch, _, text = run(ns, torch, "binary_class", lr=0.0)                  # no improvement after epoch 1: best 1, stop at 7
    assert best_epoch == 1 and [r["epoch"] for r in ns["histories"]["binary_class"]] == list(range(1, 8))
    assert "WARNING" not in text
    ns["histories"]["mean_class"].clear()
    _, best_epoch, _, text = run(ns, torch, "mean_class", max_epochs=1)             # best epoch == max epochs: warn
    assert best_epoch == 1 and "WARNING: mean_class image seed 42: best epoch is the maximum (1)" in text
    assert ns["MLP"]["max_epochs"] == 50 and ns["MLP"]["patience"] == 6 and ns["MLP"]["batch_size"] == 256


def check_epoch_permutation_seeding_and_determinism(ns, torch, monkeypatch):
    seen = []
    real = np.random.default_rng

    def spy(seed=None):
        seen.append(seed)
        return real(seed)

    monkeypatch.setattr(np.random, "default_rng", spy)
    run(ns, torch, "binary_class", seed=17, max_epochs=3, lr=0.0, patience=99)
    monkeypatch.setattr(np.random, "default_rng", real)
    assert seen == [18, 19, 20], seen                                                # permutation seed = seed + epoch, as in the presence notebook
    a, _, _, _ = run(ns, torch, "mean_class", seed=42, max_epochs=3)
    b, _, _, _ = run(ns, torch, "mean_class", seed=42, max_epochs=3)
    c, _, _, _ = run(ns, torch, "mean_class", seed=17, max_epochs=3)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def check_checkpoint_is_the_best_epoch_not_the_last(ns, torch):
    ns["histories"]["mean_class"].clear()
    p, best_epoch, state, _ = run(ns, torch, "mean_class", max_epochs=40, lr=0.02, patience=3)      # large step: validation MSE is noisy, so best != last is likely
    hist = ns["histories"]["mean_class"]
    vals = [r["val_loss"] for r in hist]
    best = int(np.argmin(vals)) + 1
    first_best = next(i + 1 for i, v in enumerate(vals) if v <= min(vals) + 1e-6)
    assert best_epoch in (best, first_best)
    net_va = forward(state, ns["X"][ns["va"]])
    pred = np.clip(net_va + float(ns["y"]["mean_class"][ns["tr"]].mean()), 1.0, 2.0)
    np.testing.assert_allclose(np.mean((pred - ns["y"]["mean_class"][ns["va"]]) ** 2), min(vals), rtol=1e-3)     # the returned/saved model IS the best checkpoint
    assert hist[-1]["epoch"] == len(hist)
