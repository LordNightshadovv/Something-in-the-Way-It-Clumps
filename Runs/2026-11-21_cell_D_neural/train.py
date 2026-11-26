"""Cell D tabular neural sweep; run from the benchmark project root."""
import argparse
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "Runs/2026-11-21_week9_maruccia/scripts"))
from data import load_split

OUT = Path(__file__).resolve().parent
SEEDS = [42, 17, 103]
CONFIGS = list(itertools.product([0.0003, 0.001, 0.003], [0., 0.01], SEEDS))
DEVICE = "cuda"


def sweep_width(task, width, train, valid, vy):
    x, y = train
    layers = []
    for lr, decay, seed in CONFIGS:
        torch.manual_seed(seed)
        layers.append(nn.Sequential(nn.Linear(x.shape[1], width), nn.ReLU(), nn.Linear(width, 1)))
    # Batch independent networks along the first dimension. Their losses and Adam
    # moments stay independent; equal seeds get equal initial weights.
    weights = [nn.Parameter(torch.stack(p).to(DEVICE)) for p in zip(*(m.parameters() for m in layers))]
    w, b, v, a = weights

    def forward(features):
        h = torch.relu(features @ w.transpose(1, 2) + b[:, None, :])
        return (h @ v.transpose(1, 2)).squeeze(-1) + a

    # AdamW with unit learning rate, followed by per-network step scaling.
    opt = torch.optim.AdamW(weights, lr=1., weight_decay=0., fused=True, capturable=True)
    for p in weights:
        opt.state[p].update(step=torch.zeros((), device=DEVICE), exp_avg=torch.zeros_like(p),
                            exp_avg_sq=torch.zeros_like(p))
    rate = torch.tensor([c[0] for c in CONFIGS], device=DEVICE)
    decay = torch.tensor([c[1] for c in CONFIGS], device=DEVICE)

    def step(batch, target):
        opt.zero_grad(set_to_none=True)
        logits = forward(batch)
        losses = (F.binary_cross_entropy_with_logits(logits, target.expand_as(logits), reduction="none")
                  if task != "regression" else (1 + logits.sigmoid() - target).square())
        losses.mean(dim=1).sum().backward()
        with torch.no_grad():
            old = [p.clone() for p in weights]
            opt.step()
            for p, before in zip(weights, old):
                shape = [-1] + [1] * (p.ndim - 1)
                p.copy_(before + rate.view(shape) * ((p - before) - decay.view(shape) * before))

    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Initialize CUDA library handles before capture; leave optimizer untouched.
        for n in sorted({64, len(x) % 64} - {0}):
            forward(x[:n]).sum().backward()
    torch.cuda.current_stream().wait_stream(stream)
    for size in sorted({64, len(x) % 64} - {0}):
        batch = torch.zeros_like(x[:size])
        target = torch.zeros_like(y[:size])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step(batch, target)
        graphs[size] = (graph, batch, target)

    best = np.full(len(CONFIGS), np.inf)
    epochs = np.zeros(len(CONFIGS), dtype=int)
    active = np.ones(len(CONFIGS), dtype=bool)
    snapshots = [torch.empty_like(p) for p in weights]
    order_rng = torch.Generator(device=DEVICE).manual_seed(2026)
    for epoch in range(1, 301):
        order = torch.randperm(len(x), generator=order_rng, device=DEVICE)
        for idx in order.split(64):
            graph, batch, target = graphs[len(idx)]
            batch.copy_(x[idx])
            target.copy_(y[idx])
            graph.replay()
        with torch.no_grad():
            logits = forward(valid)
            scores = (F.binary_cross_entropy_with_logits(logits, vy.expand_as(logits), reduction="none").mean(1)
                      if task != "regression" else (1 + logits.sigmoid() - vy).square().mean(1).sqrt())
            scores = scores.cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite validation score")
            improved = active & (scores < best)
            best[improved] = scores[improved]
            epochs[improved] = epoch
            mask = torch.tensor(improved, device=DEVICE)
            for dest, p in zip(snapshots, weights):
                dest[mask] = p[mask]
            active &= epoch - epochs < 25
            if not active.any():
                break
    records = []
    for i, (lr, decay_value, seed) in enumerate(CONFIGS):
        records.append(dict(width=width, lr=lr, decay=decay_value, seed=seed, epoch=epochs[i], score=best[i]))
    return records, [p.cpu().numpy() for p in snapshots]


def run(task):
    def load(part):
        return load_split(ROOT, part, "D", 0, task=task)[:2]
    x, y = load("train")
    valid, vy = load("validation")
    median = x.median()
    filled = x.fillna(median)
    center, scale = filled.mean(), filled.std(ddof=0).replace(0, 1)
    def tensor(values):
        return torch.tensor(values.to_numpy(), dtype=torch.float32, device=DEVICE)
    train = tensor((filled-center)/scale), tensor(y)
    validation = tensor((valid.fillna(median)-center)/scale), tensor(vy)
    results, snapshots = [], {}
    for width in [4, 8, 16]:
        rows, snapshots[width] = sweep_width(task, width, train, *validation)
        results.extend(rows)
        print(task, width, "finished", flush=True)
    trials = pd.DataFrame(results)
    trials.to_csv(OUT / f"{task}_trials.csv", index=False)
    winner = trials.groupby(["width", "lr", "decay"]).score.mean().idxmin()
    width, lr, decay = winner
    indices = [CONFIGS.index((lr, decay, seed)) for seed in SEEDS]
    np.savez(OUT / f"{task}_winner.npz", columns=x.columns.to_numpy(dtype=str), median=median,
             center=center, scale=scale, **dict(zip(["w","b","v","a"], [p[indices] for p in snapshots[width]])))
    print(task, winner, flush=True)


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", choices=["regression", "presence", "classification"],
                        default=["regression", "presence"])
    for task in parser.parse_args().tasks:
        run(task)
