"""Noncommutative C*-net over d x d matrices, with the comparison it needs.

d = 3 related classification tasks are learned by one MatrixAlgebraMLP. Because the full
structure gives each sub-network d times the hidden width of the diagonal one, it is compared
both with same-width independent networks and with width-matched ones.

Run:  python examples/noncommutative.py
"""
from __future__ import annotations

import torch

from cstarnet import MatrixAlgebraMLP


def make_tasks(d: int = 3, n: int = 60, dim: int = 10, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    w_shared = torch.randn(dim, generator=g)
    xs, ys = [], []
    for _ in range(d):
        w = w_shared + 0.5 * torch.randn(dim, generator=g)    # related, not identical
        x = torch.randn(2 * n, dim, generator=g)
        xs.append(x)
        ys.append((x @ w > 0).long())
    x = torch.stack(xs, 1)                                     # (2n, d, dim)
    y = torch.stack(ys, 1)                                     # (2n, d)
    return x[:n], y[:n], x[n:], y[n:]


def accuracy(structure: str, width: int, steps: int = 500, seed: int = 0) -> tuple[float, int]:
    xtr, ytr, xte, yte = make_tasks(seed=seed)
    torch.manual_seed(seed)
    net = MatrixAlgebraMLP([10, width, 2], d=3, structure=structure)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        out, offdiag = net(xtr)                                # (n, d, 2), off-diagonal penalty
        loss = torch.nn.functional.cross_entropy(out.reshape(-1, 2), ytr.reshape(-1)) + 0.1 * offdiag
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((net(xte)[0].argmax(-1) == yte).float().mean())
    return acc, net.parameter_count()


if __name__ == "__main__":
    for name, structure, width in [("independent, h=8", "diagonal", 8),
                                   ("noncommutative full, h=8", "full", 8),
                                   ("independent, h=24 (same parameters)", "diagonal", 24)]:
        acc, n_params = accuracy(structure, width)
        print(f"{name:38s} accuracy {acc:.3f}  parameters {n_params}")
