"""Phase C2: does the noncommutative (matrix-algebra) net help beyond extra capacity?

d related tasks: classify 8x8 digits (scikit-learn) rotated by 0, 90, 180 and 270 degrees,
with few training images per task. Models (all MatrixAlgebraMLP, one hidden layer):

  indep-h         diagonal structure, hidden h         (d independent MLPs)
  nc-full-h       full structure, hidden h, beta = 0   (Hataya & Hashimoto 2023)
  nc-full-h-pen   full structure, hidden h, beta > 0   (off-diagonal penalty)
  indep-dh        diagonal structure, hidden d*h       (same parameter count as nc-full-h)
  pooled          one MLP of hidden d*h trained on all tasks together

Because each column of the full-structure net uses all d*d blocks of the middle weights,
a sub-model there has in effect d*h hidden units; indep-dh controls for that.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits

from cstarnet import MatrixAlgebraMLP


def make_tasks(seed: int, n_train: int, d: int = 4):
    x, y = load_digits(return_X_y=True)
    x = torch.tensor(x / 16.0, dtype=torch.float32).reshape(-1, 8, 8)
    y = torch.tensor(y)
    g = torch.Generator().manual_seed(seed)
    tr, te = [], []
    for k in range(d):
        xr = torch.rot90(x, k, dims=(1, 2)).reshape(-1, 64)
        perm = torch.randperm(len(x), generator=g)
        tr.append((xr[perm[:n_train]], y[perm[:n_train]]))
        te.append((xr[perm[n_train:n_train + 500]], y[perm[n_train:n_train + 500]]))
    xtr = torch.stack([a for a, _ in tr], 1)          # (n_train, d, 64)
    ytr = torch.stack([b for _, b in tr], 1)          # (n_train, d)
    xte = torch.stack([a for a, _ in te], 1)
    yte = torch.stack([b for _, b in te], 1)
    return xtr, ytr, xte, yte


def run(model: str, seed: int, n_train: int, h: int = 16, d: int = 4, beta: float = 0.1,
        steps: int = 600, lr: float = 1e-2, weight_decay: float = 1e-4) -> dict:
    xtr, ytr, xte, yte = make_tasks(seed, n_train, d)
    torch.manual_seed(seed)
    if model == "pooled":
        net = torch.nn.Sequential(torch.nn.Linear(64, d * h), torch.nn.LeakyReLU(),
                                  torch.nn.Linear(d * h, 10))
        fwd = lambda x: (net(x), torch.zeros(()))   # noqa: E731  (x: batch, d, 64)
        params = sum(p.numel() for p in net.parameters())
    else:
        structure, width, pen = {"indep-h": ("diagonal", h, 0.0),
                                 "nc-full-h": ("full", h, 0.0),
                                 "nc-full-h-pen": ("full", h, beta),
                                 "indep-dh": ("diagonal", d * h, 0.0)}[model]
        net = MatrixAlgebraMLP([64, width, 10], d=d, structure=structure)
        fwd = net
        params = net.parameter_count()
        beta = pen
    if model == "pooled":
        beta = 0.0
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    ce = torch.nn.functional.cross_entropy
    for _ in range(steps):
        opt.zero_grad()
        out, off = fwd(xtr)
        loss = ce(out.reshape(-1, 10), ytr.reshape(-1)) + beta * off
        loss.backward()
        opt.step()
    with torch.no_grad():
        out, _ = fwd(xte)
        acc = (out.argmax(-1) == yte).float().mean(0)          # per task
    return {"acc": float(acc.mean()), "acc_per_task": acc.tolist(), "params": int(params)}


if __name__ == "__main__":
    for m in ["indep-h", "nc-full-h", "nc-full-h-pen", "indep-dh", "pooled"]:
        r = run(m, 0, 30, steps=100)
        print(m, r["params"], round(r["acc"], 3), np.round(r["acc_per_task"], 3))
