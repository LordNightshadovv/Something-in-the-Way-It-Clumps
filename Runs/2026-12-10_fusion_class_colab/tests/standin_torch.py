"""A numpy stand-in for the small part of PyTorch the fusion notebook uses.  PLUMBING TESTS ONLY.

torch is not installed in the Python environment of this Mac that has numpy/pandas/scikit-learn (the one environment that has torch lacks
pandas, scikit-learn and scipy).  As the sibling run `Runs/2026-12-09_catalogue_ablation_mean_class_colab/tests/standin_lightgbm.py` does for LightGBM,
this module provides just enough of `torch`, `torch.nn`, `torch.nn.functional`, `torch.optim` and `torch.cuda` to execute the notebook's neural
cells: tensors with a tiny reverse-mode autograd, `nn.Linear` / `nn.ReLU` / `nn.Sequential`, the two losses, Adam with L2 weight decay (PyTorch's
formulation), `from_numpy`, `sigmoid`, `no_grad`, `save` / `load`.

It is NOT PyTorch: the default weight initialisation differs (so seeded runs differ from real runs).  `tests/real_torch/` checks, against a golden file written by
real torch, that with identical initial weights and batches this stand-in follows the same Adam / BCE / MSE trajectory to float32 precision; the notebook's own
neural code is exercised with real torch by `tests/real_torch/` (run in the torch environment).  Any statement about the stand-in is a statement about plumbing.
"""
from __future__ import annotations

import pickle
import sys
import types
from collections import OrderedDict

import numpy as np

__version__ = "0.0-numpy-standin"
_state = {"rs": np.random.RandomState(0)}


def _acc(t, g):
    if t.requires_grad:
        t.grad = g if t.grad is None else t.grad + g


class Tensor:
    def __init__(self, data, requires_grad=False, parents=(), backward=None):
        self.data = np.asarray(data)
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self._parents = tuple(parents)
        self._backward = backward

    # --- views and conversions -------------------------------------------------------------------------------------------
    def __getitem__(self, idx):
        return Tensor(self.data[idx])

    def to(self, *a, **k):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def detach(self):
        return Tensor(self.data)

    def __float__(self):
        return float(self.data)

    def __len__(self):
        return len(self.data)

    @property
    def shape(self):
        return self.data.shape

    def flatten(self):
        shape = self.data.shape
        parent = self

        def bw():
            _acc(parent, out.grad.reshape(shape))

        out = Tensor(self.data.reshape(-1), self.requires_grad, (self,), bw)
        return out

    def copy_(self, other):
        self.data[...] = other.data
        return self

    # --- autograd ------------------------------------------------------------------------------------------------------------
    def backward(self):
        topo, seen = [], set()

        def visit(t):
            if id(t) in seen:
                return
            seen.add(id(t))
            for p in t._parents:
                visit(p)
            topo.append(t)

        visit(self)
        self.grad = np.ones_like(self.data)
        for t in reversed(topo):
            if t._backward is not None and t.grad is not None:
                t._backward()


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def no_grad():
    return _NoGrad()


def from_numpy(a):
    return Tensor(np.asarray(a))


def manual_seed(seed):
    _state["rs"] = np.random.RandomState(int(seed))


def sigmoid(t):
    return Tensor((1.0 / (1.0 + np.exp(-t.data))).astype(t.data.dtype))


class device:
    def __init__(self, kind="cpu"):
        self.kind = kind

    def __str__(self):
        return self.kind

    __repr__ = __str__


def save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load(path, **kwargs):
    with open(path, "rb") as f:
        return pickle.load(f)


# --- torch.nn ----------------------------------------------------------------------------------------------------------------
class Module:
    def to(self, *a, **k):
        return self

    def train(self, mode=True):
        return self

    def eval(self):
        return self

    def __call__(self, x):
        return self.forward(x)


class Linear(Module):
    def __init__(self, n_in, n_out):
        bound = 1.0 / np.sqrt(n_in)
        rs = _state["rs"]
        self.weight = Tensor(rs.uniform(-bound, bound, (n_out, n_in)).astype("float32"), True)
        self.bias = Tensor(rs.uniform(-bound, bound, (n_out,)).astype("float32"), True)

    def forward(self, x):
        w, b = self.weight, self.bias

        def bw():
            g = out.grad
            _acc(w, (g.T @ x.data).astype("float32"))
            _acc(b, g.sum(axis=0).astype("float32"))
            if x.requires_grad:
                _acc(x, (g @ w.data).astype("float32"))

        out = Tensor(x.data @ w.data.T + b.data, True, (x, w, b), bw)
        return out

    def parameters(self):
        return [self.weight, self.bias]

    def named(self, prefix):
        return [(prefix + "weight", self.weight), (prefix + "bias", self.bias)]


class ReLU(Module):
    def forward(self, x):
        def bw():
            _acc(x, out.grad * (x.data > 0))

        out = Tensor(np.maximum(x.data, 0), x.requires_grad, (x,), bw)
        return out

    def parameters(self):
        return []

    def named(self, prefix):
        return []


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def __getitem__(self, i):
        return self.layers[i]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def state_dict(self):
        sd = OrderedDict()
        for i, layer in enumerate(self.layers):
            for name, p in layer.named(f"{i}."):
                sd[name] = Tensor(p.data.copy())
        return sd

    def load_state_dict(self, sd):
        for i, layer in enumerate(self.layers):
            for name, p in layer.named(f"{i}."):
                p.data[...] = sd[name].data


def _bce_with_logits(z, y):
    zd, yd = z.data, y.data.astype(z.data.dtype)
    val = np.mean(np.maximum(zd, 0) - zd * yd + np.log1p(np.exp(-np.abs(zd))))

    def bw():
        _acc(z, ((1.0 / (1.0 + np.exp(-zd)) - yd) / zd.size * out.grad).astype(zd.dtype))

    out = Tensor(np.asarray(val, dtype=zd.dtype), True, (z,), bw)
    return out


def _mse_loss(z, y):
    zd, yd = z.data, y.data.astype(z.data.dtype)
    val = np.mean((zd - yd) ** 2)

    def bw():
        _acc(z, (2.0 * (zd - yd) / zd.size * out.grad).astype(zd.dtype))

    out = Tensor(np.asarray(val, dtype=zd.dtype), True, (z,), bw)
    return out


# --- torch.optim -------------------------------------------------------------------------------------------------------------
class Adam:
    """PyTorch's Adam: L2 weight decay added to the gradient, bias-corrected moments, eps added after the square root."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params = list(params)
        self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        bc1, bc2 = 1 - b1**self.t, 1 - b2**self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad + self.wd * p.data if self.wd else p.grad
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            denom = np.sqrt(v) / np.sqrt(bc2) + self.eps
            p.data -= ((self.lr / bc1) * m / denom).astype(p.data.dtype)


def install():
    """Put the stand-in modules into ``sys.modules`` (``import torch``, ``from torch import nn``, ``torch.nn.functional``, ``torch.optim``, ``torch.cuda``)."""
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")
    functional = types.ModuleType("torch.nn.functional")
    optim = types.ModuleType("torch.optim")
    cuda = types.ModuleType("torch.cuda")
    functional.binary_cross_entropy_with_logits = _bce_with_logits
    functional.mse_loss = _mse_loss
    nn.Linear, nn.ReLU, nn.Sequential, nn.Module, nn.functional = Linear, ReLU, Sequential, Module, functional
    optim.Adam = Adam
    cuda.is_available = lambda: False
    cuda.manual_seed_all = lambda seed: None
    for name, obj in dict(Tensor=Tensor, no_grad=no_grad, from_numpy=from_numpy, manual_seed=manual_seed, sigmoid=sigmoid, device=device, save=save, load=load,
                          nn=nn, optim=optim, cuda=cuda, __version__=__version__, STANDIN=True).items():
        setattr(torch, name, obj)
    sys.modules.update({"torch": torch, "torch.nn": nn, "torch.nn.functional": functional, "torch.optim": optim, "torch.cuda": cuda})
    return torch


def uninstall():
    if getattr(sys.modules.get("torch"), "STANDIN", False):
        for name in ("torch", "torch.nn", "torch.nn.functional", "torch.optim", "torch.cuda"):
            sys.modules.pop(name, None)
