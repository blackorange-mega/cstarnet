"""What does the coupling of a C(Z)-net do? Numerical checks of the implicit-bias results.

Everything runs through ``cstarnet.CStarNet`` with plain gradient descent on squared loss.

  convex   more samples than features: the coupled and the separate nets reach the same solution,
           whatever the coupling and lambda; only the path differs.
  decay    with weight decay in the optimiser the coupling does change the solution: training
           converges to the minimiser of  loss + (wd / 2) (sum_k |theta_k|^2 + mu |theta|_H^2).
  bias     fewer samples than features: gradient descent reaches the interpolating solution that
           minimises  sum_k |D_k|^2 + mu |D|_H^2,  D = theta - theta_0  (H: RKHS of the kernel).
  dial     the same solution moves from the separate minimum-norm solutions to the pooled one as
           the coupling goes from 0 to 1; test error against coupling for tasks of known similarity.
  network  a one-hidden-layer network of growing width: distance between the trained C*-net's
           predictions and those of kernel regression with the kernel P_jk * NTK(x, x').

Usage: python benchmarks/implicit_bias.py [OUT_DIR]
"""
from __future__ import annotations

import csv
import os
import sys

import torch
from torch import nn
from torch.func import functional_call, jacrev

from cstarnet import CStarNet, KernelBasis

NODES = torch.tensor([[0.0], [1.0], [2.0]])
COUPLINGS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)


def make_basis(coupling: float, mu: float = 0.1) -> KernelBasis:
    return KernelBasis(NODES, mu=0.0) if coupling == 0 else KernelBasis.with_coupling(NODES, coupling, mu)


def descend(x: torch.Tensor, y: torch.Tensor, basis: KernelBasis, lam: float = 0.0, init=None,
            record=(), max_steps: int = 200_000, tol: float = 1e-11):
    """Gradient descent on (1/2)|X_k theta_k - y_k|^2 summed over nodes; returns (l, p) and iterates."""
    l, _, p = x.shape
    base = nn.Linear(p, 1, bias=False)
    with torch.no_grad():
        base.weight.zero_() if init is None else base.weight.copy_(init[None])
    net = CStarNet(base, basis, lam=lam, vectorize=False)
    a = torch.block_diag(*x)
    m = (torch.eye(l) + lam * torch.ones(l, 1) @ basis.weights[None]) @ basis.projector
    top = torch.linalg.eigvals(a @ torch.kron(m, torch.eye(p)) @ a.T).abs().max()
    opt = torch.optim.SGD(net.parameters(), lr=1.0 / float(top))
    path = {}
    for t in range(1, max_steps + 1):
        opt.zero_grad()
        net.backward(0.5 * (net(per_node=(x,))[..., 0] - y).pow(2).sum(1))
        opt.step()
        if t in record:
            path[t] = net.node_values["weight"].detach()[:, 0].clone()
        if t % 50 == 0 and float(net.node_values["weight"].grad.abs().max()) < tol:
            break
    return net.node_values["weight"].detach()[:, 0].clone(), path


def predicted(x: torch.Tensor, y: torch.Tensor, basis: KernelBasis, init=None) -> torch.Tensor:
    """The interpolating solution of Theorem 1, in closed form."""
    l, _, p = x.shape
    start = torch.zeros(l, p) if init is None else init.expand(l, p)
    a = torch.block_diag(*x)
    k = torch.kron(basis.projector, torch.eye(p))
    r = y.reshape(-1) - a @ start.reshape(-1)
    return start + (k @ a.T @ torch.linalg.solve(a @ k @ a.T, r)).reshape(l, p)


def tasks(seed: int, n: int, p: int, similarity: float, noise: float = 0.0):
    """Three linear tasks: theta_k = sqrt(s) common + sqrt(1 - s) own; unit-variance features."""
    g = torch.Generator().manual_seed(seed)
    common, own = torch.randn(1, p, generator=g), torch.randn(3, p, generator=g)
    theta = (similarity ** 0.5 * common + (1 - similarity) ** 0.5 * own) / p ** 0.5
    x = torch.randn(3, n, p, generator=g)
    y = torch.einsum("knp,kp->kn", x, theta) + noise * torch.randn(3, n, generator=g)
    return x, y, theta


def convex(write) -> None:
    x, y, _ = tasks(0, 40, 10, 0.5, noise=0.5)
    record = (3, 10, 30, 100, 300)
    ols = torch.stack([torch.linalg.lstsq(x[k], y[k]).solution for k in range(3)])
    for c, lam in ((0.0, 0.0), (0.7, 0.0), (0.95, 0.0), (0.7, 1.0)):
        theta, path = descend(x, y, make_basis(c), lam, record=record)
        write("convex", coupling=c, lam=lam, quantity="max|theta - separate least squares|",
              value=float((theta - ols).abs().max()))
        for t, v in path.items():
            write("convex", coupling=c, lam=lam, step=t, quantity="distance to separate least squares",
                  value=float((v - ols).norm()))


def decay(write) -> None:
    x, y, _ = tasks(0, 40, 10, 0.5, noise=0.5)
    a, wd = torch.block_diag(*x), 5.0
    for c in (0.0, 0.7, 0.95):
        b = make_basis(c)
        net = CStarNet(nn.Linear(10, 1, bias=False), b, vectorize=False)
        opt = torch.optim.SGD(net.parameters(), lr=2e-3, weight_decay=wd)
        for _ in range(60_000):
            opt.zero_grad()
            net.backward(0.5 * (net(per_node=(x,))[..., 0] - y).pow(2).sum(1))
            opt.step()
        theta = net.node_values["weight"].detach()[:, 0]
        ridge = torch.kron(torch.linalg.inv(b.projector).contiguous(), torch.eye(10))
        want = torch.linalg.solve(a.T @ a + wd * ridge, a.T @ y.reshape(-1)).reshape(3, 10)
        alone = torch.linalg.solve(a.T @ a + wd * torch.eye(30), a.T @ y.reshape(-1)).reshape(3, 10)
        write("decay", coupling=c, quantity="max|GD - penalised solution|",
              value=float((theta - want).abs().max()))
        write("decay", coupling=c, quantity="max|GD - separate ridge|",
              value=float((theta - alone).abs().max()))


def bias(write) -> None:
    for seed in range(5):
        x, y, _ = tasks(seed, 10, 60, 0.5)
        init = torch.randn(60, generator=torch.Generator().manual_seed(100 + seed)) / 60 ** 0.5
        alone = predicted(x, y, make_basis(0.0), init)
        for c in (0.3, 0.7, 0.95):
            b = make_basis(c)
            theta, _ = descend(x, y, b, init=init)
            write("bias", seed=seed, coupling=c, quantity="max|GD - Theorem 1|",
                  value=float((theta - predicted(x, y, b, init)).abs().max()))
            write("bias", seed=seed, coupling=c, quantity="max|GD - separate|",
                  value=float((theta - alone).abs().max()))
            pinv = torch.linalg.inv(b.projector)
            d = theta - init
            rkhs = torch.einsum("jp,jk,kp->", d, torch.linalg.inv(b.gram), d)
            write("bias", seed=seed, coupling=c, quantity="|tr D'P^-1 D - (|D|^2 + mu |D|_H^2)| / value",
                  value=float((torch.einsum("jp,jk,kp->", d, pinv, d) - d.pow(2).sum() - b.mu * rkhs).abs()
                              / torch.einsum("jp,jk,kp->", d, pinv, d)))


def dial(write) -> None:
    n, p = 10, 60
    for seed in range(20):
        for s in (0.0, 0.5, 0.9, 1.0):
            x, y, truth = tasks(1000 + seed, n, p, s)
            alone = predicted(x, y, make_basis(0.0))
            flat = x.reshape(-1, p)
            pooled = (flat.T @ torch.linalg.solve(flat @ flat.T, y.reshape(-1))).expand(3, p)
            for c in COUPLINGS:
                th = predicted(x, y, make_basis(c))
                write("dial", seed=seed, similarity=s, coupling=c, quantity="test risk",
                      value=float((th - truth).pow(2).sum(1).mean()))
                write("dial", seed=seed, similarity=s, coupling=c, quantity="|theta - separate|",
                      value=float((th - alone).norm()))
                write("dial", seed=seed, similarity=s, coupling=c, quantity="|theta - pooled|",
                      value=float((th - pooled).norm()))
            write("dial", seed=seed, similarity=s, quantity="test risk, pooled",
                  value=float((pooled - truth).pow(2).sum(1).mean()))


class Shallow(nn.Module):
    """f(x) = (a . tanh(W x)) / sqrt(width)."""

    def __init__(self, p: int, width: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(width, p))
        self.a = nn.Parameter(torch.randn(width))

    def forward(self, x):
        return torch.tanh(x @ self.w.T / x.shape[-1] ** 0.5) @ self.a / self.a.numel() ** 0.5


def features(base: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Gradient of the network's output with respect to its weights, one row per input."""
    params = {k: v.detach() for k, v in base.named_parameters()}
    jac = jacrev(lambda q: functional_call(base, q, (x,)))(params)
    return torch.cat([v.flatten(1) for v in jac.values()], 1)


def network(write) -> None:
    n, p, n_test = 8, 5, 50
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        x, xt = torch.randn(3, n, p, generator=g), torch.randn(n_test, p, generator=g)
        shift = torch.tensor([0.0, 0.3, 0.6])[:, None]
        y = torch.sin(x[..., 0] + shift)
        for width in (32, 128, 512, 2048):
            torch.manual_seed(seed)
            base = Shallow(p, width)
            ph, pt = features(base, x.reshape(-1, p)), features(base, xt)
            for c in (0.0, 0.7):
                b = make_basis(c)
                net = CStarNet(base, b)
                start, start_t = net(per_node=(x,)).detach(), net(xt).detach()
                k = torch.kron(b.projector, torch.ones(n, n)) * (ph @ ph.T)
                alpha = torch.linalg.solve(k, (y - start).reshape(-1))
                kernel = start_t + torch.einsum("jk,tkn,kn->jt", b.projector,
                                                (pt @ ph.T).reshape(n_test, 3, n), alpha.reshape(3, n))
                opt = torch.optim.SGD(net.parameters(), lr=1.0 / float(torch.linalg.eigvalsh(k).max()))
                for t in range(60_000):
                    opt.zero_grad()
                    loss = 0.5 * (net(per_node=(x,)) - y).pow(2).sum(1)
                    net.backward(loss)
                    opt.step()
                    if t % 200 == 0 and float(loss.detach().sum()) < 1e-10:
                        break
                trained = net(xt).detach()
                found = {"rms gap to kernel regression": (trained - kernel).pow(2).mean().sqrt(),
                         "rms change from start": (trained - start_t).pow(2).mean().sqrt(),
                         "final training loss": loss.detach().sum()}
                for quantity, v in found.items():
                    write("network", seed=seed, coupling=c, width=width, quantity=quantity, value=float(v))


def main() -> None:
    torch.set_default_dtype(torch.float64)
    global NODES
    NODES = NODES.double()
    out = sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results"
    cols = ["part", "seed", "similarity", "coupling", "lam", "width", "step", "quantity", "value"]
    with open(os.path.join(out, "implicit_bias_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()

        def write(part, **kw):
            w.writerow({"part": part, **kw, "value": f"{kw['value']:.8g}"})
            f.flush()

        for part in (convex, decay, bias, dial, network):
            part(write)
            print(part.__name__, "done", flush=True)


if __name__ == "__main__":
    main()
