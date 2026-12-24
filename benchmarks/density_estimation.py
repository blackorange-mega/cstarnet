"""Small-scale re-run of the density-estimation experiment (Sec. 5.1 of the paper).

A masked autoregressive flow (MAF) is trained on 100 samples of a 2-D dataset
(swiss roll or two circles) and scored by the negative log-likelihood (NLL) of
900 held-out samples. Three methods, as in the paper:

    standard : one flow, base N(0, I)                       (l = 1)
    discrete : nine flows, base N(z_i, I), trained apart     (l = 9, mu = lam = 0)
    ours     : the same nine flows as a C*-algebra net       (l = 9, mu = 0.1, lam = 0.3)

The density of the nine-flow methods is the average of the nine node densities.
Here ``lam`` is the paper's lambda divided by the learning rate (see CStarNet), so its 0.3 is
lam = 300 at rate 0.001; results/ABLATION.md has both. The paper does not give its data scaling,
flow size or batch size, so the numbers here are not expected to match its Fig. 4; the comparison
between the three methods is the point.
"""
from __future__ import annotations

import math

import torch
from sklearn.datasets import make_circles, make_swiss_roll
from torch import nn

from cstarnet import CStarNet, KernelBasis


# ----------------------------------------------------------------------- data
def load_data(name: str, n: int = 1000, seed: int = 0) -> torch.Tensor:
    if name == "swiss_roll":
        x, _ = make_swiss_roll(n, noise=0.5, random_state=seed)
        x = x[:, [0, 2]] / 3.0
    elif name == "circles":
        x, _ = make_circles(n, factor=0.5, noise=0.08, random_state=seed)
        x = x * 3.0
    else:
        raise ValueError(name)
    return torch.as_tensor(x, dtype=torch.float32)


# ----------------------------------------------------------------------- flow
class MaskedLinear(nn.Linear):
    def __init__(self, n_in, n_out, mask):
        super().__init__(n_in, n_out)
        self.register_buffer("mask", mask)

    def forward(self, x):
        return nn.functional.linear(x, self.weight * self.mask, self.bias)


class MADE(nn.Module):
    """Autoregressive network giving shift m and log-scale a for each dimension."""

    def __init__(self, d: int = 2, hidden: int = 32, n_hidden: int = 2):
        super().__init__()
        deg_in = torch.arange(1, d + 1)
        degs = [deg_in]
        for _ in range(n_hidden):
            degs.append(torch.arange(hidden) % max(d - 1, 1) + 1)
        layers = []
        for a, b in zip(degs[:-1], degs[1:]):
            layers += [MaskedLinear(len(a), len(b), (b[:, None] >= a[None, :]).float()), nn.Tanh()]
        out_deg = torch.cat([deg_in, deg_in])
        layers.append(MaskedLinear(len(degs[-1]), 2 * d, (out_deg[:, None] > degs[-1][None, :]).float()))
        self.net = nn.Sequential(*layers)
        self.d = d

    def forward(self, x):
        m, a = self.net(x).chunk(2, dim=-1)
        return m, torch.tanh(a)  # bounded log-scale for stability


class MAF(nn.Module):
    def __init__(self, d: int = 2, n_layers: int = 5, hidden: int = 32):
        super().__init__()
        self.layers = nn.ModuleList([MADE(d, hidden) for _ in range(n_layers)])
        self.d = d

    def log_prob(self, x, mean):
        """log p(x) with base N(mean, I); ``mean`` has shape (d,)."""
        logdet = torch.zeros(x.shape[0], dtype=x.dtype)
        u = x
        for i, made in enumerate(self.layers):
            m, a = made(u)
            u = (u - m) * torch.exp(-a)
            logdet = logdet - a.sum(-1)
            if i < len(self.layers) - 1:
                u = u.flip(-1)
        base = -0.5 * ((u - mean) ** 2).sum(-1) - 0.5 * self.d * math.log(2 * math.pi)
        return base + logdet


# ---------------------------------------------------------------- experiment
def paper_nodes() -> torch.Tensor:
    """The nine centres of Sec. 5.1.3: the origin, radius 2 on the axes, radius 3 on the diagonals."""
    pts = [[0.0, 0.0]]
    for i in (0, 1):
        r = 2 + i
        for j in range(1, 5):
            t = 2 * math.pi * (j - 1 + 0.5 * i) / 4
            pts.append([r * math.sin(t), r * math.cos(t)])
    return torch.tensor(pts)


def run(dataset: str, method: str, seed: int, epochs: int = 3000,
        checkpoints=(2000, 2500, 3000), n_train: int = 100,
        mu: float = None, lam: float = None, gamma: float = 10.0,
        storage: str = "values", model: str = "cstar") -> dict:
    """Train one configuration and return {epoch: test NLL}.

    ``method`` sets the defaults ("standard", "discrete", "ours", or "custom");
    ``mu``, ``lam``, ``gamma``, ``storage`` and ``model`` ("cstar" or "hyper")
    override them for ablations.
    """
    from cstarnet import HyperNet

    torch.manual_seed(seed)
    x = load_data(dataset, seed=seed)
    perm = torch.randperm(len(x))
    train, test = x[perm[:n_train]], x[perm[n_train:]]

    defaults = {"standard": (torch.zeros(1, 2), 0.0, 0.0),
                "discrete": (paper_nodes(), 0.0, 0.0),
                "ours": (paper_nodes(), 0.1, 0.3),
                "custom": (paper_nodes(), 0.0, 0.0)}
    if method not in defaults:
        raise ValueError(method)
    nodes, mu0, lam0 = defaults[method]
    mu = mu0 if mu is None else mu
    lam = lam0 if lam is None else lam

    torch.manual_seed(seed)
    if model == "cstar":
        basis = KernelBasis(nodes.double(), gamma=gamma, mu=mu)
        net = CStarNet(MAF(), basis, lam=lam, init="copy", storage=storage)
    elif model == "hyper":
        net = HyperNet(MAF(), nodes.float())
    else:
        raise ValueError(model)
    means = nodes.float()                                  # base mean of node k is z_k
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=epochs, power=0.5)

    def test_nll():
        with torch.no_grad():
            lp = net.call("log_prob", test, per_node=(means,))   # (l, n_test)
            mix = torch.logsumexp(lp, dim=0) - math.log(lp.shape[0])
            return float(-mix.mean())

    out = {}
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        per_node = -net.call("log_prob", train, per_node=(means,)).mean(dim=1)
        if model == "cstar":
            net.backward(per_node)
        else:
            per_node.sum().backward()
        opt.step()
        sched.step()
        if epoch in checkpoints:
            out[epoch] = test_nll()
    return out
