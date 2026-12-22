"""Phase C4: a continuous z, and models for values of z never trained on.

A C*-net over C(Z) is a function z -> network, so it can produce a network for a z between (or
beyond) the training nodes. Here z is an acquisition setting: the noise level of the image, a
stand-in for radiation dose in CT (lower dose, more noise). Training data come at five noise
levels; test data at those levels, at four levels in between, and at one beyond.

Data: OrganAMNIST (axial abdominal CT, 28x28, 11 organs), MedMNIST+ v3.0. Images are scaled to
[0, 1] and Gaussian noise of standard deviation sigma is added (no clipping). z = sigma / 0.1, so
the training nodes are z = 0, 1, 2, 3, 4 (sigma = 0 to 0.4); test z adds 0.5, 1.5, 2.5, 3.5
(between nodes) and 5 (beyond).

Methods (base: MLP 784 -> 64 -> 11):
  nearest      separate model per node; at a test z, the model of the nearest node
  pooled       one model trained on all noise levels
  cstar-near   C*-net, the trained model of the nearest node
  cstar        C*-net, the network theta(z) at the test z itself (kernel ridge through the nodes)
  cstar-clamp  as cstar, with z clipped to the range of the nodes (module_at(..., clamp=True))
  cstar-center as cstar, tending to the mean network away from the nodes (center=True)
  hyper        hypernetwork theta(z) = theta_0 + g(z), at the test z itself
"""
from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

from cstarnet import CStarNet, HyperNet, KernelBasis

NODES = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
TEST_Z = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
SIGMA_PER_Z = 0.1


def load(data_dir: str, seed: int, n_train: int, n_test: int = 1000):
    """Per node n_train noisy training images (disjoint draws); clean test images and the rng."""
    with np.load(os.path.join(data_dir, "organamnist.npz")) as f:
        xi, yi = f["train_images"], f["train_labels"].reshape(-1)
        xt, yt = f["test_images"], f["test_labels"].reshape(-1)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(xi))[: n_train * len(NODES)].reshape(len(NODES), n_train)
    xtr = xi[idx].reshape(len(NODES), n_train, -1) / 255.0
    xtr = xtr + rng.normal(size=xtr.shape) * (NODES * SIGMA_PER_Z)[:, None, None]
    tdx = rng.permutation(len(xt))[:n_test]
    return (torch.tensor(xtr, dtype=torch.float32), torch.tensor(yi[idx]),
            xt[tdx].reshape(n_test, -1) / 255.0, yt[tdx], rng)


def noisy_test(xt_clean, rng, z):
    return torch.tensor(xt_clean + rng.normal(size=xt_clean.shape) * z * SIGMA_PER_Z, dtype=torch.float32)


def mlp(h: int = 64) -> nn.Module:
    return nn.Sequential(nn.Linear(784, h), nn.LeakyReLU(), nn.Linear(h, 11))


def run(method: str, seed: int, n_train: int, data_dir: str, coupling: float = 0.7, mu: float = 0.1,
        storage: str = "values",
        steps: int = 1500, lr: float = 1e-3) -> dict:
    """Train one method; return test accuracy at every z in TEST_Z."""
    xtr, ytr, xt_clean, yt, rng = load(data_dir, seed, n_train)
    torch.manual_seed(seed)
    ce = nn.functional.cross_entropy
    nodes = torch.tensor(NODES)[:, None]
    l = len(NODES)

    if method in ("nearest", "cstar", "cstar-near", "cstar-clamp", "cstar-center"):
        basis = (KernelBasis(nodes, mu=0.0) if method == "nearest"
                 else KernelBasis.with_coupling(nodes, coupling, mu=mu))
        net = CStarNet(mlp(), basis, lam=0.0, init="copy", storage=storage)
        def train_logits(x):
            return net(per_node=(x,))
        def step(loss):
            net.backward(loss)
    elif method == "hyper":
        net = HyperNet(mlp(), nodes.float())
        def train_logits(x):
            return net(per_node=(x,))
        def step(loss):
            loss.sum().backward()
    elif method == "pooled":
        net = mlp()
        def train_logits(x):
            return net(x.reshape(-1, 784)).reshape(l, -1, 11)
        def step(loss):
            loss.sum().backward()
    else:
        raise ValueError(method)

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        out = train_logits(xtr)
        step(torch.stack([ce(out[k], ytr[k]) for k in range(l)]))
        opt.step()

    yt_t = torch.tensor(yt)
    acc = {}
    with torch.no_grad():
        for z in TEST_Z:
            x = noisy_test(xt_clean, rng, z)
            if method == "pooled":
                model = net
            elif method in ("nearest", "cstar-near"):
                model = net.module_at_node(int(np.argmin(np.abs(NODES - z))))
            elif method in ("cstar-clamp", "cstar-center"):
                model = net.module_at(torch.tensor([float(z)]), **{method[6:]: True})
            else:                                   # cstar, hyper: the network at z itself
                model = net.module_at(torch.tensor([float(z)]))
            acc[float(z)] = float((model(x).argmax(-1) == yt_t).float().mean())
    return acc


if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else "data"
    for m in ("nearest", "pooled", "cstar-near", "cstar", "hyper"):
        print(m, run(m, 0, 25, d, steps=100))
