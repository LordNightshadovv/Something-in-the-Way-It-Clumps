"""A short, fully specified training trajectory used to cross-check `standin_torch.py` against real PyTorch.  numpy only; takes the `torch` module as an argument.

`run(torch, spec)` builds Linear(d, 16) - ReLU - Linear(16, 1) with the given initial weights (copied in), runs `n_steps` Adam steps (lr, weight decay as the notebook) over
fixed mini-batches, and returns the loss of every step and the weights at the end, for a BCE-with-logits and an MSE problem.  `make_spec()` is the deterministic
specification.  Run with real torch it produces `tests/golden/mlp_trajectory.npz` (see `tests/real_torch/make_golden.py`); `test_standin_matches_golden.py` runs the
stand-in on the same spec and compares.
"""
from __future__ import annotations

import numpy as np


def make_spec(seed: int = 7, n: int = 40, d: int = 12, hidden: int = 16, n_steps: int = 25, batch: int = 16) -> dict:
    rs = np.random.RandomState(seed)
    x = rs.normal(size=(n, d)).astype("float32")
    yb = (rs.uniform(size=n) < 0.4).astype("float32")
    ym = (1.45 + 0.4 * np.tanh(x[:, 0] + 0.5 * x[:, 1]) + 0.1 * rs.normal(size=n)).astype("float32")
    spec = {
        "x": x, "y_binary": yb, "y_mean_centred": (ym - ym.mean()).astype("float32"),
        "w1": (rs.uniform(-1, 1, size=(hidden, d)) / np.sqrt(d)).astype("float32"), "b1": (rs.uniform(-1, 1, size=hidden) / np.sqrt(d)).astype("float32"),
        "w2": (rs.uniform(-1, 1, size=(1, hidden)) / np.sqrt(hidden)).astype("float32"), "b2": (rs.uniform(-1, 1, size=1) / np.sqrt(hidden)).astype("float32"),
        "n_steps": n_steps, "batch": batch, "lr": 0.001, "weight_decay": 0.0001,
    }
    spec["orders"] = np.stack([np.random.default_rng(100 + s).permutation(n) for s in range(n_steps)])
    return spec


def run(torch, spec: dict, task: str) -> dict:
    nn = torch.nn
    model = nn.Sequential(nn.Linear(spec["x"].shape[1], spec["w1"].shape[0]), nn.ReLU(), nn.Linear(spec["w1"].shape[0], 1))
    with torch.no_grad():
        model[0].weight.copy_(torch.from_numpy(spec["w1"]))
        model[0].bias.copy_(torch.from_numpy(spec["b1"]))
        model[2].weight.copy_(torch.from_numpy(spec["w2"]))
        model[2].bias.copy_(torch.from_numpy(spec["b2"]))
    opt = torch.optim.Adam(model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
    loss_fn = nn.functional.binary_cross_entropy_with_logits if task == "binary" else nn.functional.mse_loss
    xt = torch.from_numpy(spec["x"])
    yt = torch.from_numpy(spec["y_binary"] if task == "binary" else spec["y_mean_centred"])
    losses = []
    for step in range(spec["n_steps"]):
        idx = spec["orders"][step][: spec["batch"]]
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xt[idx]).flatten(), yt[idx])
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        final_out = model(xt).flatten().detach().cpu().numpy().astype("float64")
    sd = model.state_dict()
    return {
        "losses": np.asarray(losses, dtype="float64"), "final_output": final_out,
        "w1": np.asarray(sd["0.weight"].detach().cpu().numpy(), dtype="float64"), "b1": np.asarray(sd["0.bias"].detach().cpu().numpy(), dtype="float64"),
        "w2": np.asarray(sd["2.weight"].detach().cpu().numpy(), dtype="float64"), "b2": np.asarray(sd["2.bias"].detach().cpu().numpy(), dtype="float64"),
    }
