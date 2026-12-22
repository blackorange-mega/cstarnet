"""Quickstart: one regression model per group, sharing what the groups have in common.

Five groups (say, five hospitals) each have only 20 noisy samples of a curve whose shape
changes smoothly from group to group. We compare five separate models with a C*-net over
C(Z), where group k sits at z = k and the coupling lets neighbouring groups share data.

Run:  python examples/quickstart.py
"""
from __future__ import annotations

import torch
from torch import nn

from cstarnet import CStarNet, KernelBasis


def make_data(n_groups: int = 5, n: int = 20, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    z = torch.arange(n_groups, dtype=torch.float32)
    x = torch.rand(n_groups, n, 1, generator=g) * 6 - 3
    shift = 0.3 * z[:, None, None]                         # the curve drifts with z
    y = torch.sin(x + shift) + 0.3 * torch.randn(x.shape, generator=g)
    x_test = torch.linspace(-3, 3, 200)[None, :, None].expand(n_groups, -1, -1)
    y_test = torch.sin(x_test + shift)
    return z[:, None], x, y, x_test, y_test


def train(coupling: float | None, steps: int = 2000, seed: int = 0) -> float:
    """Test MSE averaged over groups; coupling=None means separate models."""
    z, x, y, x_test, y_test = make_data(seed=seed)
    torch.manual_seed(seed)
    base = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))
    basis = (KernelBasis(z.double(), mu=0.0) if coupling is None
             else KernelBasis.with_coupling(z.double(), coupling, mu=0.1))
    net = CStarNet(base, basis)                            # one copy of `base` per group
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        pred = net(per_node=(x,))                          # (groups, n, 1): each group its own data
        loss = ((pred - y) ** 2).mean(dim=(1, 2))          # one loss per group
        opt.zero_grad()
        net.backward(loss)                                 # C(Z)-valued gradient
        opt.step()
    with torch.no_grad():
        return float(((net(per_node=(x_test,)) - y_test) ** 2).mean())


if __name__ == "__main__":
    print(f"separate models      test MSE {train(None):.4f}")
    for c in (0.3, 0.7, 0.95):
        print(f"C*-net coupling {c:.2f} test MSE {train(c):.4f}")
