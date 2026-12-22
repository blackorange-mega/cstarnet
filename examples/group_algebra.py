"""Predictions that do not depend on the order of the inputs, with a net over a group C*-algebra.

The target is the largest of three numbers, so the order of the numbers is irrelevant. An MLP has to
learn that from data. A net over C*(S_3) is built to know it: the three numbers become a function on
the six permutations, the layers are group convolutions, and the mean over the group is invariant.

Run:  python examples/group_algebra.py
"""
from __future__ import annotations

import torch
from torch import nn

from cstarnet import FiniteGroup, GroupAlgebraMLP


class Invariant(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.group = FiniteGroup.symmetric(3)
        self.net = GroupAlgebraMLP([3, width, width, 1], self.group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # x: (batch, 3)
        return self.net(GroupAlgebraMLP.orbit(x[..., None], self.group)).mean(-1)


def train(model: nn.Module, n: int = 50, steps: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Test error, and the largest change of a prediction when the inputs are reordered."""
    g = torch.Generator().manual_seed(seed)
    x, xt = torch.randn(n, 3, generator=g), torch.randn(500, 3, generator=g)
    y, yt = x.max(1, keepdim=True).values, xt.max(1, keepdim=True).values
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        ((model(x) - y) ** 2).mean().backward()
        opt.step()
    with torch.no_grad():
        error = float(((model(xt) - yt) ** 2).mean())
        change = float((model(xt) - model(xt[:, [2, 0, 1]])).abs().max())
    return error, change


if __name__ == "__main__":
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(3, 40), nn.LeakyReLU(), nn.Linear(40, 40), nn.LeakyReLU(), nn.Linear(40, 1))
    for name, model in (("MLP", mlp), ("group C*-algebra net", Invariant())):
        error, change = train(model)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{name:22s} test MSE {error:.4f}  change under reordering {change:.1e}  parameters {n_params}")
