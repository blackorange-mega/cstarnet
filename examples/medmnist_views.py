"""Phase C3: organ CT slices seen from three planes (OrganAMNIST, OrganCMNIST, OrganSMNIST).

The three MedMNIST datasets hold the same 11 abdominal organs, cut along the axial (A),
coronal (C) and sagittal (S) planes. The viewing plane is the variable z: three related tasks
with the same labels. With few labelled images per plane, a model that shares what the planes
have in common should beat three separate models, and a model that keeps them apart should
beat one pooled model. This is the setting C*-algebra nets are meant for.

Data: put organamnist.npz, organcmnist.npz and organsmnist.npz (MedMNIST v2/v3, 28x28,
https://doi.org/10.5281/zenodo.10519652) in one folder and pass it as ``data_dir``.

Methods (base network: MLP 784 -> h -> 11):
  independent   CStarNet with mu = lam = 0 (three separate models)
  pooled        one model trained on all planes
  cstar         CStarNet, nodes z = 0, 1, 2, with coupling (mu, lam, gamma)
  hyper         HyperNet, theta(z) = theta_0 + g(z)
  nc-full       MatrixAlgebraMLP d = 3, full structure, hidden h
  indep-wide    MatrixAlgebraMLP d = 3, diagonal, hidden 3h (capacity-matched to nc-full)
"""
from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

from cstarnet import CStarNet, HyperNet, KernelBasis, MatrixAlgebraMLP

PLANES = ("organamnist", "organcmnist", "organsmnist")


def _read_plane(data: str, name: str):
    """Arrays of one plane, from a folder of MedMNIST files or from one combined subset file."""
    if data.endswith(".npz"):                       # keys like organamnist_train_images
        with np.load(data) as f:
            return (f[f"{name}_train_images"], f[f"{name}_train_labels"].reshape(-1),
                    f[f"{name}_test_images"], f[f"{name}_test_labels"].reshape(-1))
    with np.load(os.path.join(data, f"{name}.npz")) as f:
        return (f["train_images"], f["train_labels"].reshape(-1),
                f["test_images"], f["test_labels"].reshape(-1))


def load_planes(data_dir: str, seed: int, n_train: int, n_test: int = 2000):
    """Per plane: n_train random training images and up to n_test test images.

    ``data_dir`` is a folder holding organ{a,c,s}mnist.npz, or one .npz with keys
    ``<plane>_{train,test}_{images,labels}`` (a fixed subset of those files).
    """
    rng = np.random.default_rng(seed)
    xtr, ytr, xte, yte = [], [], [], []
    for name in PLANES:
        xi, yi, xt, yt = _read_plane(data_dir, name)
        idx = rng.permutation(len(xi))[:n_train]
        tdx = rng.permutation(len(xt))[:n_test]
        xtr.append(xi[idx].reshape(len(idx), -1) / 255.0)
        ytr.append(yi[idx])
        xte.append(xt[tdx].reshape(len(tdx), -1) / 255.0)
        yte.append(yt[tdx])
    f32 = lambda a: torch.tensor(np.stack(a), dtype=torch.float32)  # noqa: E731
    i64 = lambda a: torch.tensor(np.stack(a), dtype=torch.long)     # noqa: E731
    return f32(xtr), i64(ytr), f32(xte), i64(yte)    # (3, n, 784), (3, n)


def mlp(h: int) -> nn.Module:
    return nn.Sequential(nn.Linear(784, h), nn.LeakyReLU(), nn.Linear(h, 11))


def run(method: str, seed: int, n_train: int, data_dir: str, h: int = 64, steps: int = 1500,
        lr: float = 1e-3, mu: float = 0.1, lam: float = 0.3, gamma: float = 0.1) -> dict:
    xtr, ytr, xte, yte = load_planes(data_dir, seed, n_train)
    torch.manual_seed(seed)
    ce = nn.functional.cross_entropy
    nodes = torch.tensor([[0.0], [1.0], [2.0]])

    if method in ("independent", "cstar"):
        m, l_ = (0.0, 0.0) if method == "independent" else (mu, lam)
        net = CStarNet(mlp(h), KernelBasis(nodes.double(), gamma=gamma, mu=m), lam=l_, init="copy")
        def logits(x):
            return net(per_node=(x,))                          # (3, n, 11)
        def step(loss_per_node):
            net.backward(loss_per_node)
    elif method == "hyper":
        net = HyperNet(mlp(h), nodes)
        def logits(x):
            return net(per_node=(x,))
        def step(loss_per_node):
            loss_per_node.sum().backward()
    elif method == "pooled":
        net = mlp(h)
        def logits(x):
            return net(x)                                      # broadcasts over the plane axis
        def step(loss_per_node):
            loss_per_node.sum().backward()
    elif method in ("nc-full", "indep-wide"):
        structure, width = ("full", h) if method == "nc-full" else ("diagonal", 3 * h)
        net = MatrixAlgebraMLP([784, width, 11], d=3, structure=structure)
        def logits(x):
            return net(x.transpose(0, 1))[0].transpose(0, 1)   # (3, n, 11)
        def step(loss_per_node):
            loss_per_node.sum().backward()
    else:
        raise ValueError(method)

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        out = logits(xtr)
        per_node = torch.stack([ce(out[k], ytr[k]) for k in range(3)])
        step(per_node)
        opt.step()
    with torch.no_grad():
        acc = (logits(xte).argmax(-1) == yte).float().mean(1)
    if isinstance(net, MatrixAlgebraMLP):
        n_params = net.parameter_count()                       # masked-out entries not counted
    else:
        n_params = sum(p.numel() for p in net.parameters())
    return {"acc": float(acc.mean()), "acc_per_plane": acc.tolist(), "params": int(n_params)}


if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else "data"
    for m in ("independent", "pooled", "cstar", "hyper", "nc-full", "indep-wide"):
        print(m, run(m, 0, 100, d, steps=200))
