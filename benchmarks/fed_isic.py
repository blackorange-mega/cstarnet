# ruff: noqa: E401, E501, I001  (kept as it was run)
"""Six hospitals, skin lesions (Fed-ISIC2019): coupled fine-tuning of a pretrained ResNet-18.

Fixed before any result was seen (22 December 2026):
  data       official test split; training images that also occur in the test split are dropped;
             n images per centre (50 and 200), drawn anew for every seed; 8 classes.
  budget     every method gets the same labelled images, 400 Adam steps of 16 images per centre,
             learning rate 1e-4, flips as augmentation, ImageNet batch-norm statistics kept fixed.
  C*-net     centres have no order, so the nodes are equidistant. Coupling 0.5, and a coupling
             chosen from the training images alone by the likelihood of a linear model on frozen features.
  baselines  separate, pooled, pooled then fine-tuned (200 + 200 steps), shared trunk with one output layer
             per centre (FedPer), penalty on the distance from the mean, Ditto. The weight of the last two is
             chosen on development draws (seeds 900, 901) scored on training images that are not used otherwise.
  outcome    mean over centres of balanced accuracy (primary) and of accuracy; differences paired by seed.

Every finished run is appended to runs.csv, so the script can be stopped and started again.
"""
import argparse, csv, glob, hashlib, io, json, os, time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torchvision

from cstarnet import CStarNet, KernelBasis

L, K = 6, 8
RHO = (1e-4, 1e-3, 1e-2, 1e-1)


def load(folder, side):
    """Images as uint8 tensors; test first, so that copies of test images leave the training set."""
    import pyarrow.parquet as pq
    from PIL import Image
    out, seen, dropped = {}, set(), 0
    for split in ("test", "train"):
        files = sorted(glob.glob(f"{folder}/**/{split}-*.parquet", recursive=True))
        assert files, f"no {split} file in {folder}"
        xs, ys, cs = [], [], []
        for file in files:
            for b in pq.ParquetFile(file).iter_batches(batch_size=256):
                for r, y, c in zip(*(b.column(k).to_pylist() for k in ("image", "label", "center"))):
                    h = hashlib.md5(r["bytes"]).hexdigest()
                    if h in seen:
                        dropped += 1
                        continue
                    seen.add(h)
                    im = Image.open(io.BytesIO(r["bytes"])).convert("RGB")
                    xs.append(np.asarray(im.resize((side, side), Image.BILINEAR) if im.size != (side, side) else im))
                    ys.append(y)
                    cs.append(c)
        out[split] = (torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2), torch.tensor(ys), torch.tensor(cs))
        print(split, tuple(out[split][0].shape), "per centre", out[split][2].bincount().tolist(), flush=True)
    print("dropped duplicates:", dropped)
    return out


def backbone(weights):
    m = torchvision.models.resnet18(weights=weights)
    m.fc = nn.Linear(512, K)
    nn.init.zeros_(m.fc.weight)
    nn.init.zeros_(m.fc.bias)
    return m.eval()                              # batch-norm statistics stay those of ImageNet


MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def prep(x, dev):
    return (x.to(dev, non_blocking=True).float() / 255 - MEAN.to(dev)) / STD.to(dev)


@torch.no_grad()
def features(m, x, dev):
    trunk = nn.Sequential(*list(m.children())[:-1]).to(dev)
    out = []
    for i in range(0, len(x), 256):
        with torch.autocast(dev, enabled=dev == "cuda"):
            out.append(trunk(prep(x[i:i + 256], dev)).flatten(1).float().cpu())
    return torch.cat(out)


def choose_coupling(phi, y, node):
    """Coupling and ridge with the highest marginal likelihood of a linear model, training data only."""
    phi = phi.double()
    phi = torch.cat([phi - phi.mean(0), phi.new_ones(len(phi), 1) * phi.std()], 1)
    g = phi @ phi.T
    g = g / g.diagonal().mean()
    z = F.one_hot(y, K).double()
    z = z - z.mean(0)
    n, best = len(y), (-float("inf"), 0.0, 0.0)
    for c in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
        p = (1 - c) * torch.eye(L, dtype=torch.double) + c
        w, v = torch.linalg.eigh(p[node][:, node] * g)
        vz = (v.T @ z).pow(2).sum(1)
        for ridge in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
            e = w.clamp_min(0) + ridge
            ll = -0.5 * K * (n * torch.log((vz / e).sum() / (n * K)) + e.log().sum())
            best = max(best, (float(ll), c, ridge))
    return best[1], best[2]


def batches(idx, steps, gen, b=16):
    """Index tensors (steps, L, b): every centre is shuffled and reused epoch by epoch."""
    cols = []
    for i in idx:
        order = torch.cat([i[torch.randperm(len(i), generator=gen)] for _ in range(steps * b // len(i) + 1)])
        cols.append(order[:steps * b].reshape(steps, b))
    return torch.stack(cols, 1)


def basis(c):
    return KernelBasis(torch.eye(L), mu=0.0) if c == 0 else KernelBasis.with_coupling(torch.eye(L), c)


def train(method, x, y, idx, seed, steps, dev, weights, c=0.0, rho=0.0, lr=1e-4):
    """Train one method; returns a list with one network per centre."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    plan = batches(idx, steps, gen)
    flips = torch.rand(steps, L * 16, 2, generator=gen) < 0.5
    amp = dict(device_type=dev, enabled=dev == "cuda")
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    base = backbone(weights).to(dev)

    def batch(t):
        i = plan[t].reshape(-1)
        a = prep(x[i], dev)
        for d, col in ((3, 0), (2, 1)):
            m = flips[t, :, col].to(dev)
            a = torch.where(m[:, None, None, None], a.flip(d), a)
        return a, y[i].to(dev)

    def fit_pooled(net, ts):
        opt = torch.optim.Adam(net.parameters(), lr)
        for t in ts:
            a, b = batch(t)
            with torch.autocast(**amp):
                loss = F.cross_entropy(net(a).float(), b)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        return float(loss.detach())

    def fit_family(net, ts, anchor=None):
        opt = torch.optim.Adam(net.parameters(), lr)
        opt_w = torch.optim.Adam(anchor.parameters(), lr) if anchor is not None else None
        for t in ts:
            a, b = batch(t)
            if anchor is not None:               # Ditto: the global model is trained alongside
                with torch.autocast(**amp):
                    lw = F.cross_entropy(anchor(a).float(), b)
                opt_w.zero_grad()
                scaler.scale(lw).backward()
                scaler.step(opt_w)
            with torch.autocast(**amp):
                o = net(per_node=(a.reshape(L, 16, *a.shape[1:]),)).float()
                loss = F.cross_entropy(o.reshape(-1, K), b, reduction="none").reshape(L, 16).mean(1)
            opt.zero_grad()
            net.backward(scaler.scale(loss))     # the transform is linear, so the loss scale passes through
            if rho > 0:                          # gradient of rho * |theta_k - reference|^2
                ref = dict(anchor.named_parameters()) if anchor is not None else {}
                for name, p in net.stored().items():
                    r = ref[name].detach()[None] if ref else p.detach().mean(0, keepdim=True)
                    p.grad.add_(2 * rho * scaler.get_scale() * (p.detach() - r))
            scaler.step(opt)
            scaler.update()
        return float(loss.detach().mean())

    if method == "pooled":
        last = fit_pooled(base, range(steps))
        return [base] * L, last
    if method == "trunk":
        class Trunk(nn.Module):
            def __init__(self):
                super().__init__()
                self.body, self.heads = base, nn.ModuleList(nn.Linear(512, K) for _ in range(L))
                self.body.fc = nn.Identity()
                for h in self.heads:
                    nn.init.zeros_(h.weight)
                    nn.init.zeros_(h.bias)

            def forward(self, a):
                return torch.cat([h(f) for h, f in zip(self.heads, self.body(a).chunk(L))])
        net = Trunk().to(dev)
        last = fit_pooled(net, range(steps))
        return [nn.Sequential(net.body, h) for h in net.heads], last
    if method == "finetune":
        fit_pooled(base, range(steps // 2))
        net = CStarNet(base, basis(0), vectorize=False)
        last = fit_family(net, range(steps // 2, steps))
    else:                                        # separate, cstar, penalty, ditto
        net = CStarNet(base, basis(c), vectorize=False)
        last = fit_family(net, range(steps), base if method == "ditto" else None)
    return [net.module_at_node(k) for k in range(L)], last


@torch.no_grad()
def confusion(nets, x, y, node, dev):
    out, ll = torch.zeros(L, K, K, dtype=torch.long), []
    for k, net in enumerate(nets):
        i = (node == k).nonzero()[:, 0]
        for j in i.split(256):
            with torch.autocast(dev, enabled=dev == "cuda"):
                o = net.eval()(prep(x[j], dev)).float().cpu()
            ll.append(F.cross_entropy(o, y[j], reduction="none"))
            out[k].index_put_((y[j], o.argmax(1)), torch.ones(len(j), dtype=torch.long), accumulate=True)
    return out, float(torch.cat(ll).mean())


def scores(m):
    m = m.double()
    n = m.sum(2)
    recall = m.diagonal(dim1=1, dim2=2) / n.clamp_min(1)
    bal = (recall.sum(1) / (n > 0).sum(1))
    return float(bal.mean()), float((m.diagonal(dim1=1, dim2=2).sum(1) / n.sum(1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n", type=int, nargs="+", default=[50, 200])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--side", type=int, default=128)
    ap.add_argument("--hours", type=float, default=10.5)
    ap.add_argument("--no-weights", action="store_true", help="random initial weights, for testing the script only")
    a = ap.parse_args()
    start, dev = time.time(), "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    weights = None if a.no_weights else torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    data = load(a.data, a.side)
    (x, y, node), (xt, yt, nt) = data["train"], data["test"]
    fpath = os.path.join(a.out, "resnet18_features.npz")
    if not os.path.exists(fpath):
        torch.manual_seed(0)
        m = backbone(weights)
        f, ft = features(m, x, dev), features(m, xt, dev)
        np.savez_compressed(fpath, train=f.numpy().astype(np.float16), y=y, center=node,
                            test=ft.numpy().astype(np.float16), y_test=yt, center_test=nt, side=a.side)
    phi = torch.from_numpy(np.load(fpath)["train"].astype(np.float32))
    path = os.path.join(a.out, "runs.csv")
    cols = ["stage", "n", "seed", "method", "coupling", "rho", "bacc", "acc", "logloss", "train_loss", "seconds", "confusion"]
    done = {}
    if os.path.exists(path):
        done = {(r["stage"], int(r["n"]), int(r["seed"]), r["method"], float(r["coupling"]), float(r["rho"])): r
                for r in csv.DictReader(open(path))}
    else:
        csv.writer(open(path, "w", newline="")).writerow(cols)

    def draw(n, seed, extra=0):
        g = torch.Generator().manual_seed(10_000 + seed)
        parts = [i[torch.randperm(len(i), generator=g)] for i in ((node == k).nonzero()[:, 0] for k in range(L))]
        return [p[:n] for p in parts], [p[n:n + extra] for p in parts]

    def run(stage, n, seed, method, idx, test, c=0.0, rho=0.0):
        key = (stage, n, seed, method, float(c), float(rho))
        if key in done:
            return done[key]
        if time.time() - start > a.hours * 3600:
            raise SystemExit("time limit reached; start the script again to go on")
        t0 = time.time()
        nets, last = train(method.split("-")[0], x, y, idx, seed, a.steps, dev, weights, c, rho)
        m, ll = confusion(nets, *test, dev)
        b, acc = scores(m)
        r = dict(stage=stage, n=n, seed=seed, method=method, coupling=c, rho=rho, bacc=b, acc=acc, logloss=ll,
                 train_loss=last, seconds=round(time.time() - t0, 1), confusion=json.dumps(m.tolist(), separators=(",", ":")))
        with open(path, "a", newline="") as fh:
            csv.DictWriter(fh, cols).writerow(r)
        done[key] = r
        print(f"{(time.time() - start) / 3600:5.2f} h {stage} n={n} seed={seed} {method:12s} c={c} rho={rho} "
              f"bacc={b:.3f} acc={acc:.3f} loss={last:.3f} {r['seconds']} s", flush=True)
        return r

    best = {}
    for n in a.n:                                # weights of the two penalties, on development draws
        for method in ("penalty", "ditto"):
            tot = {}
            for rho in RHO:
                for seed in (900, 901):
                    idx, held = draw(n, seed, 150)
                    h = torch.cat(held)
                    tot[rho] = tot.get(rho, 0) + float(run("dev", n, seed, method, idx, (x[h], y[h], node[h]), rho=rho)["bacc"])
            best[n, method] = max(tot, key=tot.get)
    print("chosen penalty weights", best, flush=True)
    test = (xt, yt, nt)
    for seed in range(a.seeds):
        for n in a.n:
            idx, _ = draw(n, seed)
            i = torch.cat(idx)
            c, ridge = choose_coupling(phi[i], y[i], node[i])
            for method, kw in (("separate", {}), ("pooled", {}), ("finetune", {}), ("trunk", {}),
                               ("penalty", dict(rho=best[n, "penalty"])), ("ditto", dict(rho=best[n, "ditto"])),
                               ("cstar-fixed", dict(c=0.5)), ("cstar-chosen", dict(c=c))):
                run("test", n, seed, method, idx, test, **kw)
    print("finished")


if __name__ == "__main__":
    main()
