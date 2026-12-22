"""Noncommutative C*-net over d x d matrices, with the comparisons it needs.

d = 3 related classification tasks are learned by one MatrixAlgebraMLP. The full structure changes
two things at once: sub-networks share weights (only between hidden layers, so at least two hidden
layers are needed), and each sub-network gets extra hidden units. The net is therefore compared with
its ``unshared()`` control, which has the same architecture and shares nothing, and with separate
networks of the same width.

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


def accuracy(model: str, width: int, steps: int = 500, seed: int = 0) -> tuple[float, int]:
    """Test accuracy and number of shared parameters; model is "full", "unshared" or "diagonal"."""
    xtr, ytr, xte, yte = make_tasks(seed=seed)
    torch.manual_seed(seed)
    structure = "diagonal" if model == "diagonal" else "full"
    net = MatrixAlgebraMLP([10, width, width, 2], d=3, structure=structure)
    shared = net.shared_parameter_count()
    if model == "unshared":
        net, shared = net.unshared(), 0
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        out, _ = net(xtr)                                      # (n, d, 2), off-diagonal penalty (unused)
        loss = torch.nn.functional.cross_entropy(out.reshape(-1, 2), ytr.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((net(xte)[0].argmax(-1) == yte).float().mean())
    return acc, shared


if __name__ == "__main__":
    for name, model in [("separate networks", "diagonal"), ("noncommutative net", "full"),
                        ("same architecture, nothing shared", "unshared")]:
        runs = [accuracy(model, 8, seed=s) for s in range(5)]
        print(f"{name:35s} accuracy {sum(r[0] for r in runs) / 5:.3f}  shared parameters {runs[0][1]}")
