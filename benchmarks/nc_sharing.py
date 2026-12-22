"""Does sharing parameters help the noncommutative net, once there is something to share?

``nc_capacity.py`` used one hidden layer. In that architecture no parameter is used by two
sub-models (``MatrixAlgebraMLP.shared_parameter_count() == 0``), so it could not test interaction.
Here the nets have three hidden layers, as in the experiments of Hataya & Hashimoto (2023), and a
control separates interaction from architecture.

Tasks (scikit-learn 8x8 digits, d = 4 sub-models, n training images each, disjoint draws):
  same   every sub-model learns the same task from its own images (the setting of their Table 1)
  rot    sub-model k sees the images rotated by k * 90 degrees

Models:
  indep-h        diagonal structure, hidden h                       d separate MLPs
  full           full structure, hidden h                           the noncommutative net
  unshared-full  d copies of `full`, sub-model j read from copy j   same architecture, no sharing
  indep-matched  diagonal, hidden width giving about as many parameters as `full`
  indep-dh       diagonal, hidden d * h

Usage: python benchmarks/nc_sharing.py OUT.csv [--seeds 0-19] [--part 0/1]
"""
from __future__ import annotations

import argparse
import csv
import os

import torch
from sklearn.datasets import load_digits

from cstarnet import MatrixAlgebraMLP

D, H, LAYERS = 4, 16, 3
MODELS = ("indep-h", "full", "unshared-full", "indep-matched", "indep-dh")


def sizes(width: int) -> list:
    return [64] + [width] * LAYERS + [10]


def make_data(kind: str, seed: int, n: int):
    x, y = load_digits(return_X_y=True)
    x, y = torch.tensor(x / 16.0, dtype=torch.float32), torch.tensor(y)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    test = perm[-500:]
    parts = []
    for k in range(D):
        xk = torch.rot90(x.reshape(-1, 8, 8), k, (1, 2)).reshape(-1, 64) if kind == "rot" else x
        train = perm[k * n:(k + 1) * n]
        parts.append((xk[train], y[train], xk[test], y[test]))
    return [torch.stack(p, 1) for p in zip(*parts)]


def matched_width() -> int:
    def count(width, structure):
        return MatrixAlgebraMLP(sizes(width), D, structure).parameter_count()
    return min(range(8, 80), key=lambda w: abs(count(w, "diagonal") - count(H, "full")))


def run(model: str, kind: str, seed: int, n: int, steps: int = 600, lr: float = 3e-3) -> float:
    """Mean test accuracy over the sub-models."""
    x, y, xt, yt = make_data(kind, seed, n)
    width = {"full": H, "unshared-full": H, "indep-h": H, "indep-dh": D * H}.get(model) or matched_width()
    torch.manual_seed(seed)
    net = MatrixAlgebraMLP(sizes(width), D, "full" if model.endswith("full") else "diagonal")
    if model == "unshared-full":
        net = net.unshared()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(x)[0].reshape(-1, 10), y.reshape(-1)).backward()
        opt.step()
    with torch.no_grad():
        return float((net(xt)[0].argmax(-1) == yt).float().mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    i, k = map(int, a.part.split("/"))
    jobs = [(s, kind, n, m) for s in range(lo, hi + 1) for kind in ("same", "rot") for n in (10, 30, 100)
            for m in MODELS]
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["kind", "layers", "n", "seed", "model", "acc"])
        for s, kind, n, m in jobs[i::k]:
            w.writerow([kind, LAYERS, n, s, m, f"{run(m, kind, s, n):.4f}"])
            f.flush()


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
