"""How strong should the coupling be, and can the training data tell?

  curve   test risk against the coupling for linear tasks of known correlation, equidistant nodes
  choice  the coupling chosen from the training data (likelihood, leave-one-out) against the best one
  margin  cross-entropy: coupled gradient descent converges to the coupled maximum-margin solution
  real    closed-form version of a coupled one-hidden-layer network (its neural tangent kernel) on organ
          CT from three planes and on skin images from six centres, coupling chosen by likelihood

NumPy and SciPy only; ``cstarnet.choose_coupling`` computes the same likelihood.

Usage: python benchmarks/coupling_choice.py OUT_DIR [DATA_DIR]
DATA_DIR holds organ{a,c,s}mnist.npz (MedMNIST) and the two parquet files of flwrlabs/fed-isic2019 (needs
pyarrow and pillow); without it, ``real`` is skipped.
"""
import hashlib
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

GRID = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999])


def corr(l, c):
    return (1 - c) * np.eye(l) + c


def linear(seed, sizes, p, s, noise, ridge, couplings=GRID):
    """One draw of linear tasks with correlation s: risk, leave-one-out error and likelihood per coupling."""
    r, l = np.random.default_rng(seed), len(sizes)
    common = r.normal(size=p)
    w = (np.sqrt(s) * common + np.sqrt(1 - s) * r.normal(size=(l, p))) / p ** 0.5
    t = np.repeat(np.arange(l), sizes)
    x = r.normal(size=(len(t), p))
    y = (x * w[t]).sum(1) + noise * r.normal(size=len(t))
    gram, n, out = x @ x.T / p, len(t), []
    for c in couplings:
        b = corr(l, c)
        k = b[np.ix_(t, t)] * gram + (ridge + 1e-10) * np.eye(n)
        inv = np.linalg.inv(k)
        a = inv @ y
        loo = a / np.diag(inv)
        out.append((((b[:, t] * a) @ x / p - w) ** 2).sum(1).mean())
        out.append(np.mean([np.mean(loo[t == j] ** 2) for j in range(l)]))
        out.append(-0.5 * n * np.log(y @ a / n) - np.log(np.diag(np.linalg.cholesky(k))).sum())
    return np.array(out).reshape(-1, 3)


def curve(out):
    grid, rows = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]), []
    for s in (0, 0.3, 0.5, 0.7, 0.9):
        for seed in range(200):
            risk = linear(50_000 + seed, [50] * 3, 200, s, 0, 0, grid)[:, 0]
            rows += [dict(similarity=s, seed=seed, coupling=c, risk=v) for c, v in zip(grid, risk)]
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "coupling_curve_runs.csv"), index=False)
    print(d.groupby(["similarity", "coupling"]).risk.mean().unstack(0).round(4))


def choice(out):
    rows = []
    for sizes, name in (([10] * 3, "3 tasks, 10 each"), ([50] * 3, "3 tasks, 50 each"),
                        ([80, 40, 30, 20, 10, 5], "6 tasks, 80 to 5")):
        for noise, ridge in ((0, 0), (0.5, 0.25)):
            for s in (0, 0.3, 0.5, 0.7, 0.9, 1.0):
                for seed in range(100):
                    risk, loo, ll = linear(10_000 + seed, sizes, 200, s, noise, ridge).T
                    rows.append(dict(setting=name, noise=noise, similarity=s, seed=seed, separate=risk[0],
                                     pooled=risk[-1], best=risk.min(),
                                     at_similarity=risk[np.abs(GRID - s).argmin()],
                                     likelihood=risk[ll.argmax()], c_likelihood=GRID[ll.argmax()],
                                     loo=risk[loo.argmin()], c_loo=GRID[loo.argmin()]))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "coupling_choice_runs.csv"), index=False)
    mean = d.groupby(["setting", "noise", "similarity"]).mean(numeric_only=True).drop(columns="seed")
    print(mean.round(3).to_string())


def max_margin(k, m):
    """argmin v' K^-1 v / 2 subject to M v >= 1, by its dual."""
    q = m @ k @ m.T
    r = minimize(lambda a: (0.5 * a @ q @ a - a.sum(), q @ a - 1), np.full(len(m), 0.1), jac=True,
                 method="L-BFGS-B", bounds=[(0, None)] * len(m),
                 options=dict(maxiter=50_000, maxfun=200_000, ftol=1e-16, gtol=1e-12))
    return k @ m.T @ r.x


def margin(out, l=3, n=8, p=20, steps=100_000):
    rows = []
    for c in (0, 0.5, 0.9):
        for seed in range(5):
            r = np.random.default_rng(seed)
            common = r.normal(size=p)
            w = np.sqrt(0.7) * common + np.sqrt(0.3) * r.normal(size=(l, p))
            x = r.normal(size=(l, n, p))
            m = np.zeros((l * n, l * p))
            for j in range(l):
                m[j * n:(j + 1) * n, j * p:(j + 1) * p] = x[j] * np.sign(x[j] @ w[j])[:, None]
            k = np.kron(corr(l, c), np.eye(p))
            want, alone = max_margin(k, m), max_margin(np.eye(l * p), m)
            v, eta = np.zeros(l * p), 1 / np.linalg.eigvalsh(m @ k @ m.T).max()
            for t in range(1, steps + 1):
                f = m @ v                        # step divided by the loss: same direction, sooner
                v += eta * k @ (m.T @ np.exp(-np.logaddexp(0, f))) / np.logaddexp(0, -f).sum()
                if t in (100, 1000, 10_000, steps):
                    gap = [1 - v @ u / np.linalg.norm(v) / np.linalg.norm(u) for u in (want, alone)]
                    rows.append(dict(coupling=c, seed=seed, step=t, gap_coupled=gap[0], gap_separate=gap[1]))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "max_margin_runs.csv"), index=False)
    print(d.groupby(["coupling", "step"]).agg(gap_coupled=("gap_coupled", "max"),
                                              gap_separate=("gap_separate", "min")))


def load_ct(folder):
    out = {}
    for s in ("train", "test"):
        z = [np.load(os.path.join(folder, f"organ{v}mnist.npz")) for v in "acs"]
        out[s] = (np.concatenate([q[s + "_images"].reshape(len(q[s + "_images"]), -1) for q in z]) / 255.0,
                  np.concatenate([q[s + "_labels"].ravel() for q in z]),
                  np.repeat(range(3), [len(q[s + "_labels"]) for q in z]))
    return out, 11, 3


def load_skin(folder):
    """28 x 28 images; training images that also occur in the test split, and repeats, are left out."""
    import pyarrow.parquet as pq
    from PIL import Image
    out, seen = {}, set()
    for s in ("test", "train"):
        xs, ys, cs = [], [], []
        file = pq.ParquetFile(os.path.join(folder, f"{s}-00000-of-00001.parquet"))
        for b in file.iter_batches(batch_size=512):
            for r, y, c in zip(*(b.column(k).to_pylist() for k in ("image", "label", "center"))):
                h = hashlib.md5(r["bytes"]).hexdigest()
                if h not in seen:
                    seen.add(h)
                    im = Image.open(io.BytesIO(r["bytes"])).convert("RGB").resize((28, 28), Image.BOX)
                    xs.append(np.asarray(im).ravel())
                    ys.append(y)
                    cs.append(c)
        out[s] = np.array(xs, np.float64) / 255, np.array(ys), np.array(cs)
    return out, 8, 6


def ntk(a, b):
    """Neural tangent kernel of a wide network with one hidden ReLU layer."""
    na, nb = np.linalg.norm(a, axis=1)[:, None], np.linalg.norm(b, axis=1)[None]
    u = np.clip(a @ b.T / (na * nb), -1, 1)
    th = np.pi - np.arccos(u)
    return (u * th / np.pi + (u * th + np.sqrt(1 - u * u)) / np.pi) * na * nb


def kernel_run(train, test, k, l, n, seed, add_mean=False):
    """Labels are one-hot and centred. By default the class means are not added back to the scores, which
    favours rare classes; add_mean=True adds them, as least squares with an intercept does."""
    r = np.random.default_rng(seed)
    (x, y, g), (xt, yt, gt) = train, test
    i = np.concatenate([r.choice(np.flatnonzero(g == c), n, replace=False) for c in range(l)])
    own = [np.flatnonzero(gt == c) for c in range(l)]
    j = np.concatenate([r.choice(q, min(len(q), 500), replace=False) for q in own])
    t, tt, truth = g[i], gt[j], yt[j]
    mean, sd = x[i].mean(0), x[i].std()
    a, b = (np.c_[(q - mean) / sd, np.ones(len(q))] / (x.shape[1] + 1) ** 0.5 for q in (x[i], xt[j]))
    kk, kt = ntk(a, a), ntk(b, a)
    scale = np.trace(kk) / len(kk)
    z = np.eye(k)[y[i]]
    mean_z, m, rows = z.mean(0), len(t), []
    z = z - mean_z
    for c in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
        p = corr(l, c)
        w, v = np.linalg.eigh(p[np.ix_(t, t)] * kk / scale)
        vz = v.T @ z
        for ridge in (1e-3, 1e-2, 1e-1, 1.0):
            e = w + ridge
            ll = -0.5 * k * (m * np.log((vz ** 2 / e[:, None]).sum() / (m * k)) + np.log(e).sum())
            score = (p[np.ix_(tt, t)] * kt / scale) @ (v @ (vz / e[:, None]))
            ok = (score + add_mean * mean_z).argmax(1) == truth
            acc = np.mean([ok[tt == q].mean() for q in range(l)])
            bal = np.mean([np.mean([ok[(tt == q) & (truth == h)].mean() for h in np.unique(truth[tt == q])])
                           for q in range(l)])
            rows.append(dict(coupling=c, ridge=ridge, loglik=ll, acc=acc, bacc=bal))
    return rows


def real(out, folder, add_mean=False):
    rows = []
    for name, load, ns in (("organ CT", load_ct, (25, 50, 100)), ("skin", load_skin, (25, 50, 100, 200))):
        d, k, l = load(folder)
        for n in ns:
            for seed in range(20):
                rows += [dict(data=name, n=n, seed=seed, **r)
                         for r in kernel_run(d["train"], d["test"], k, l, n, 7000 + seed, add_mean)]
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, f"kernel_real{'_mean' if add_mean else ''}_runs.csv"), index=False)
    summarize_real(d)


def summarize_real(d):
    """Every method picks its ridge (and the coupled one its coupling) by likelihood."""
    pick = {m: q.loc[q.groupby(["data", "n", "seed"]).loglik.idxmax()].set_index(["data", "n", "seed"])
            for m, q in (("separate", d[d.coupling == 0]), ("pooled", d[d.coupling == 0.99]), ("chosen", d))}
    for (name, n), _ in d.groupby(["data", "n"]):
        q = {m: v.loc[(name, n)] for m, v in pick.items()}
        line = f"{name} n={n} coupling {q['chosen'].coupling.mean():.2f}"
        for me in ("acc", "bacc"):
            line += f" | {me} " + " ".join(f"{m} {100 * v[me].mean():.1f}" for m, v in q.items())
            for o in ("separate", "pooled"):
                e = 100 * (q["chosen"][me] - q[o][me])
                line += f" -{o} {e.mean():+.1f}+-{2.093 * e.std() / 20 ** 0.5:.1f} ({int((e > 0).sum())}/20)"
        print(line)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results"
    curve(folder)
    choice(folder)
    margin(folder)
    if len(sys.argv) > 2:
        real(folder, sys.argv[2])
        real(folder, sys.argv[2], add_mean=True)
