"""One coupling for all pairs of groups, or a whole matrix?

    python benchmarks/relatedness_matrix.py [results folder]                 the simulation
    python benchmarks/relatedness_matrix.py [results folder] [data folder]   organ CT and skin images

  simulation  six linear tasks, 100 features, no noise, whose parameters have a given covariance B. Test
              risk of the net of Theorem 1, with P proportional to: the identity (separate), all ones
              (pooled), the single coupling of choose_coupling, the matrix of estimate_relatedness, and B.
  real        the kernel machine and the data of coupling_choice.py (organ CT in three planes, skin images
              of six centres), with the single coupling and with the matrix. Class means are added back.

Fixed before the runs reported here (23 December 2026): the default strength l + 1 of the prior, set on
other draws of the simulation (seeds 0-19); all settings below; and the comparison matrix - single in
accuracy, averaged over groups and paired by draw, as the primary outcome on the real data.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

from cstarnet import estimate_relatedness

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coupling_choice import load_ct, load_skin, ntk  # noqa: E402

T975 = {20: 2.093, 50: 2.010}


def covariances(l=6):
    eye, half = np.eye(l), np.arange(l) // (l // 2)
    same = half[:, None] == half[None]
    outsider = 0.1 * eye
    outsider[1:, 1:] += 0.9
    outsider[0, 0] = 1
    chain = 0.8 ** np.abs(np.arange(l)[:, None] - np.arange(l)[None])
    return {"two clusters, 0.9 and 0": np.where(same, 0.9, 0.0) + 0.1 * eye,
            "two clusters, 0.9 and 0.5": np.where(same, 0.9, 0.5) + 0.1 * eye,
            "chain, 0.8 to the distance": chain,
            "one outsider, 0.9 and 0": outsider,
            "equal, 0.5": 0.5 + 0.5 * eye,
            "unrelated": eye}


def simulation(out, draws=50, p=100):
    rows = []
    for name, b in covariances().items():
        l, root = len(b), np.linalg.cholesky(b)
        for n in (10, 20, 40):
            g = np.repeat(np.arange(l), n)
            for seed in range(1000, 1000 + draws):
                r = np.random.default_rng(seed)
                theta = root @ r.normal(size=(l, p)) / p ** 0.5
                x = r.normal(size=(l * n, p))
                y = (x * theta[g]).sum(1)
                k = x @ x.T
                e = estimate_relatedness(None, torch.tensor(y), torch.tensor(g), gram=torch.tensor(k))
                c = e.single.coupling
                for method, q in (("separate", np.eye(l)), ("pooled", np.ones((l, l))),
                                  ("single", (1 - c) * np.eye(l) + c), ("matrix", e.relatedness.numpy()),
                                  ("true", b)):
                    a = np.linalg.solve(q[np.ix_(g, g)] * k + 1e-6 * np.eye(l * n), y)
                    risk = ((q[:, g] * a @ x - theta) ** 2).sum(1).mean()
                    rows.append(dict(setting=name, n=n, seed=seed, method=method, risk=risk, coupling=c,
                                     gain=e.gain))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "relatedness_matrix_sim_runs.csv"), index=False)
    w = d.pivot_table(index=["setting", "n", "seed"], columns="method", values="risk")
    for key, q in w.groupby(level=[0, 1], sort=False):
        e = q["matrix"] - q["single"]
        print(*key, q.mean().round(3).to_dict(), f"matrix - single {e.mean():+.3f} +- "
              f"{T975[draws] * e.std() / draws ** 0.5:.3f} ({int((e < 0).sum())}/{draws})", flush=True)


def real(out, folder, draws=20):
    rows = []
    for name, load, ns in (("organ CT", load_ct, (25, 50, 100)), ("skin", load_skin, (25, 50, 100, 200))):
        data, k, l = load(folder)
        (x, y, g), (xt, yt, gt) = data["train"], data["test"]
        for n in ns:
            for seed in range(draws):
                r = np.random.default_rng(7000 + seed)                 # the draws of coupling_choice.py
                i = np.concatenate([r.choice(np.flatnonzero(g == c), n, replace=False) for c in range(l)])
                own = [np.flatnonzero(gt == c) for c in range(l)]
                j = np.concatenate([r.choice(q, min(len(q), 500), replace=False) for q in own])
                t, tt, truth = g[i], gt[j], yt[j]
                mean, sd = x[i].mean(0), x[i].std()
                size = (x.shape[1] + 1) ** 0.5
                a, b = (np.c_[(q - mean) / sd, np.ones(len(q))] / size for q in (x[i], xt[j]))
                kk, kt = ntk(a, a), ntk(b, a)
                scale = np.trace(kk) / len(kk)
                z = np.eye(k)[y[i]]
                e = estimate_relatedness(None, torch.tensor(z), torch.tensor(t), gram=torch.tensor(kk))
                c = e.single.coupling
                corr = e.relatedness.numpy() / np.sqrt(np.outer(*[np.diag(e.relatedness.numpy())] * 2))
                for method, q, ridge in (("single", (1 - c) * np.eye(l) + c, e.single.ridge),
                                         ("matrix", e.relatedness.numpy(), e.ridge)):
                    f = np.linalg.solve(q[np.ix_(t, t)] * kk / scale + ridge * np.eye(len(t)), z - z.mean(0))
                    ok = ((q[np.ix_(tt, t)] * kt / scale) @ f + z.mean(0)).argmax(1) == truth
                    bal = [np.mean([ok[(tt == h) & (truth == m)].mean() for m in np.unique(truth[tt == h])])
                           for h in range(l)]
                    rows.append(dict(data=name, n=n, seed=seed, method=method, coupling=c, gain=e.gain,
                                     ridge=ridge, acc=np.mean([ok[tt == h].mean() for h in range(l)]),
                                     bacc=np.mean(bal),
                                     corr=" ".join(f"{v:.3f}" for v in corr[np.triu_indices(l, 1)])))
            d = pd.DataFrame(rows)
            d.to_csv(os.path.join(out, "relatedness_matrix_real_runs.csv"), index=False)
            q = d[(d.data == name) & (d.n == n)]
            line = f"{name} n={n} c {q.coupling.mean():.2f} gain {q.gain[q.method == 'matrix'].mean():.1f}"
            for me in ("acc", "bacc"):
                v = q.pivot_table(index="seed", columns="method", values=me) * 100
                f = v["matrix"] - v["single"]
                line += (f" | {me} single {v['single'].mean():.1f} matrix {v['matrix'].mean():.1f} "
                         f"diff {f.mean():+.2f}+-{T975[draws] * f.std() / draws ** 0.5:.2f} "
                         f"({int((f > 0).sum())}/{draws})")
            print(line, flush=True)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results"
    if len(sys.argv) > 2:
        real(target, sys.argv[2])
    else:
        simulation(target)
