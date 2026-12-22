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
  shared-trunk  multi-task baseline: shared layers, one output layer per plane
  finetune      multi-task baseline: pooled training for half the steps, then per-plane fine-tuning
  cstar-warm    as finetune, but the second half trains a C*-net (coupled fine-tuning)
  soft          multi-task baseline: explicit penalty rho * sum_k |theta_k - mean theta|^2 on the
                three models (regularised multi-task learning, Evgeniou & Pontil 2004)
"""
from __future__ import annotations

import copy
import functools
import os

import numpy as np
import torch
from torch import nn

from cstarnet import CStarNet, HyperNet, KernelBasis, MatrixAlgebraMLP

PLANES = ("organamnist", "organcmnist", "organsmnist")


@functools.lru_cache(maxsize=None)
def _read_plane(data: str, name: str, split: str):
    """(images, labels) of one plane and split, from a folder of MedMNIST files or a subset file."""
    if data.endswith(".npz"):                       # keys like organamnist_train_images
        with np.load(data) as f:
            return f[f"{name}_{split}_images"], f[f"{name}_{split}_labels"].reshape(-1)
    with np.load(os.path.join(data, f"{name}.npz")) as f:
        return f[f"{split}_images"], f[f"{split}_labels"].reshape(-1)


def load_planes(data_dir: str, seed: int, n_train: int, n_test: int = 2000, n_val: int = 0):
    """Per plane: n_train random training images, up to n_test random test images and,
    if n_val > 0, n_val random images from the official validation split.

    ``data_dir`` is a folder holding organ{a,c,s}mnist.npz, or one .npz with keys
    ``<plane>_{train,test}_{images,labels}`` (a fixed subset of those files; no validation split).
    Returns tensors of shape (3, n, 784) and (3, n): train, test and (if asked) validation.
    The draws for train and test do not depend on n_val.
    """
    rng = np.random.default_rng(seed)
    out = {"train": ([], []), "test": ([], []), "val": ([], [])}
    for name in PLANES:
        xi, yi = _read_plane(data_dir, name, "train")
        xt, yt = _read_plane(data_dir, name, "test")
        idx = rng.permutation(len(xi))[:n_train]
        tdx = rng.permutation(len(xt))[:n_test]
        for split, x, y, ix in (("train", xi, yi, idx), ("test", xt, yt, tdx)):
            out[split][0].append(x[ix].reshape(len(ix), -1) / 255.0)
            out[split][1].append(y[ix])
    if n_val > 0:
        vrng = np.random.default_rng(seed + 10_000)
        for name in PLANES:
            xv, yv = _read_plane(data_dir, name, "val")
            vdx = vrng.permutation(len(xv))[:n_val]
            out["val"][0].append(xv[vdx].reshape(len(vdx), -1) / 255.0)
            out["val"][1].append(yv[vdx])
    f32 = lambda a: torch.tensor(np.stack(a), dtype=torch.float32)  # noqa: E731
    i64 = lambda a: torch.tensor(np.stack(a), dtype=torch.long)     # noqa: E731
    res = [f32(out["train"][0]), i64(out["train"][1]), f32(out["test"][0]), i64(out["test"][1])]
    if n_val > 0:
        res += [f32(out["val"][0]), i64(out["val"][1])]
    return tuple(res)


def mlp(h: int) -> nn.Module:
    return nn.Sequential(nn.Linear(784, h), nn.LeakyReLU(), nn.Linear(h, 11))


def cnn(h: int = 16) -> nn.Module:
    """Small CNN on 28x28: two conv blocks (h and 2h channels) and a linear head."""
    return nn.Sequential(nn.Unflatten(1, (1, 28, 28)),
                         nn.Conv2d(1, h, 3, padding=1), nn.LeakyReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(h, 2 * h, 3, padding=1), nn.LeakyReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(2 * h * 7 * 7, 11))


def run(method: str, seed: int, n_train: int, data_dir: str, h: int = 64, steps: int = 1500,
        lr: float = 1e-3, mu: float = 0.1, lam: float = 0.3, gamma: float = 0.1,
        base: str = "mlp", n_test: int = 2000, n_val: int = 0, coupling: float = None,
        rho: float = 1e-3, checkpoints: tuple = ()) -> dict:
    """Train one method; return mean test accuracy over planes (and validation accuracy if n_val > 0).

    ``base``: "mlp" (784 -> h -> 11) or "cnn" (``cnn(h)``; NC methods need "mlp").
    ``coupling`` sets the coupling of the C*-net directly and overrides ``gamma``; ``rho`` is the
    weight of the explicit penalty of "soft"; ``checkpoints`` lists steps at which the test
    accuracy is recorded as well.
    """
    data = load_planes(data_dir, seed, n_train, n_test=n_test, n_val=n_val)
    xtr, ytr, xte, yte = data[:4]
    torch.manual_seed(seed)
    ce = nn.functional.cross_entropy
    nodes = torch.tensor([[0.0], [1.0], [2.0]])
    make = {"mlp": mlp, "cnn": cnn}[base]

    def cstar_basis():
        if coupling is None:
            return KernelBasis(nodes, gamma=gamma, mu=mu)
        return KernelBasis.with_coupling(nodes, coupling, mu=mu)

    offset = 0                                              # steps done before the main loop
    if method in ("independent", "cstar"):
        basis = KernelBasis(nodes, mu=0.0) if method == "independent" else cstar_basis()
        net = CStarNet(make(h), basis, lam=0.0 if method == "independent" else lam, init="copy")
        def logits(x):
            return net(per_node=(x,))                          # (3, n, 11)
        def step(loss_per_node):
            net.backward(loss_per_node)
    elif method == "soft":
        net = CStarNet(make(h), KernelBasis(nodes, mu=0.0), init="copy")
        def logits(x):
            return net(per_node=(x,))
        def step(loss_per_node):
            pull = sum((p - p.mean(0, keepdim=True)).pow(2).sum() for p in net.parameters())
            (loss_per_node.sum() + rho * pull).backward()
    elif method == "hyper":
        net = HyperNet(make(h), nodes)
        def logits(x):
            return net(per_node=(x,))
        def step(loss_per_node):
            loss_per_node.sum().backward()
    elif method == "pooled":
        net = make(h)
        def logits(x):
            return net(x.reshape(-1, x.shape[-1])).reshape(x.shape[0], x.shape[1], -1)
        def step(loss_per_node):
            loss_per_node.sum().backward()
    elif method == "shared-trunk":
        # hard parameter sharing: one trunk (all layers but the last), one linear head per plane
        full = make(h)
        layers = list(full.children())
        heads = []
        for _ in range(3):
            head = copy.deepcopy(layers[-1])
            head.reset_parameters()
            heads.append(head)
        net = nn.ModuleDict({"trunk": nn.Sequential(*layers[:-1]), "heads": nn.ModuleList(heads)})
        def logits(x):
            f = net["trunk"](x.reshape(-1, x.shape[-1])).reshape(x.shape[0], x.shape[1], -1)
            return torch.stack([net["heads"][k](f[k]) for k in range(x.shape[0])])
        def step(loss_per_node):
            loss_per_node.sum().backward()
    elif method in ("finetune", "cstar-warm"):
        # pooled training for half the steps, then each plane fine-tunes its own copy, alone or coupled
        pooled = make(h)
        opt0 = torch.optim.Adam(pooled.parameters(), lr=lr)
        for _ in range(steps // 2):
            opt0.zero_grad()
            out = pooled(xtr.reshape(-1, xtr.shape[-1])).reshape(xtr.shape[0], xtr.shape[1], -1)
            torch.stack([ce(out[k], ytr[k]) for k in range(3)]).sum().backward()
            opt0.step()
        offset = steps // 2
        steps = steps - offset
        basis = KernelBasis(nodes, mu=0.0) if method == "finetune" else cstar_basis()
        net = CStarNet(pooled, basis, init="copy")
        def logits(x):
            return net(per_node=(x,))
        def step(loss_per_node):
            net.backward(loss_per_node)
    elif method in ("nc-full", "indep-wide"):
        if base != "mlp":
            raise ValueError("NC methods are built on the MLP base")
        structure, width = ("full", h) if method == "nc-full" else ("diagonal", 3 * h)
        net = MatrixAlgebraMLP([784, width, 11], d=3, structure=structure)
        def logits(x):
            return net(x.transpose(0, 1))[0].transpose(0, 1)   # (3, n, 11)
        def step(loss_per_node):
            loss_per_node.sum().backward()
    else:
        raise ValueError(method)

    def accuracy(x, y):
        with torch.no_grad():
            preds = torch.cat([logits(x[:, i:i + 1000]).argmax(-1) for i in range(0, x.shape[1], 1000)], 1)
        return (preds == y).float().mean(1)

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    curve = {}
    for t in range(offset + 1, offset + steps + 1):
        opt.zero_grad()
        out = logits(xtr)
        per_node = torch.stack([ce(out[k], ytr[k]) for k in range(3)])
        step(per_node)
        opt.step()
        if t in checkpoints:
            curve[t] = {"acc": float(accuracy(xte, yte).mean()), "loss": float(per_node.detach().mean())}

    acc = accuracy(xte, yte)
    if isinstance(net, MatrixAlgebraMLP):
        n_params = net.parameter_count()                       # masked-out entries not counted
    else:
        n_params = sum(p.numel() for p in net.parameters())
    res = {"acc": float(acc.mean()), "acc_per_plane": acc.tolist(), "params": int(n_params)}
    if checkpoints:
        res["curve"] = curve
    if n_val > 0:
        res["val_acc"] = float(accuracy(*data[4:]).mean())
    return res


if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else "data"
    for m in ("independent", "pooled", "cstar", "hyper", "nc-full", "indep-wide"):
        print(m, run(m, 0, 100, d, steps=200))
