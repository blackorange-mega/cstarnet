# ruff: noqa: E401, E501, I001  (kept as it was run)
"""How strong should the coupling be? A pretrained network and groups whose relatedness is known.

Fixed before any result was seen (22 December 2026):
  data       CIFAR-10 (10 classes) and PathMNIST (9 tissue classes); 20,000 training and 2,000 test images drawn once;
             six groups with 50 labelled images each (disjoint, drawn anew for every seed), images enlarged to 96 x 96.
  dial       every group solves the same problem with its own names for the classes: m classes, the same for all groups,
             are renamed by a random permutation per group. The label maps then have a correlation of
             (matches - 1) / (classes - 1) on average over pairs of groups; m = 0, 3, 5, 7, all gives about
             1, 0.76, 0.53, 0.29, 0. The images do not differ between groups: this is a test of the coupling, not a
             model of hospitals, and a shared trunk with separate output layers fits this shift by construction.
  budget     ResNet-18 pretrained on ImageNet, 400 Adam steps of 16 images per group, learning rate 1e-4, flips,
             batch-norm statistics of ImageNet, same images, batches and flips for every method.
  C*-net     equidistant nodes; couplings 0, 0.25, 0.5, 0.75, 0.95, and the coupling of highest likelihood for a
             linear model on the frozen features of the training images (no validation images).
  baselines  coupling 0 is separate networks; one pooled network; shared trunk with one output layer per group.
  outcome    accuracy averaged over groups, 10 seeds, differences paired by seed.
             Primary: chosen minus fixed 0.5, averaged over the five levels, for each data set.
             Then: the chosen coupling against the correlation of the label maps; chosen minus separate, pooled and
             shared trunk at each level; chosen minus the best fixed coupling in hindsight.

Every finished run is appended to a csv file, so the script can be stopped and started again.
"""
import argparse, csv, json, os, time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torchvision

from cstarnet import CStarNet, KernelBasis

L, B = 6, 16
FIXED = (0.0, 0.25, 0.5, 0.75, 0.95)
COUPLINGS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def load(name, folder):
    """uint8 images (N, 3, s, s) and labels of a fixed subset of the official training and test images."""
    if name == "cifar10":
        sets = [torchvision.datasets.CIFAR10(folder, train=t, download=True) for t in (True, False)]
        raw = [(s.data, np.asarray(s.targets)) for s in sets]
    elif name == "pathmnist":
        from medmnist import PathMNIST
        sets = [PathMNIST(split=s, download=True, root=folder) for s in ("train", "test")]
        raw = [(s.imgs, s.labels.reshape(-1)) for s in sets]
    else:                                        # small, for testing the script
        from sklearn.datasets import load_digits
        x, y = load_digits(return_X_y=True)
        x = np.repeat((x.reshape(-1, 8, 8, 1) * 15.9).astype(np.uint8), 3, 3)
        raw = [(x[:1200], y[:1200]), (x[1200:], y[1200:])]
    out = []
    for (x, y), size in zip(raw, (20_000, 2_000)):
        i = np.random.default_rng(0).permutation(len(y))[:size]
        out += [torch.from_numpy(x[i]).permute(0, 3, 1, 2), torch.from_numpy(y[i].astype(np.int64))]
    return out


def prep(x, dev, side):
    x = F.interpolate(x.to(dev).float() / 255, size=(side, side), mode="bilinear", align_corners=False)
    return (x - MEAN.to(dev)) / STD.to(dev)


def backbone(weights, k):
    m = torchvision.models.resnet18(weights=weights)
    m.fc = nn.Linear(512, k)
    nn.init.zeros_(m.fc.weight)
    nn.init.zeros_(m.fc.bias)
    return m.eval()                              # batch-norm statistics stay those of ImageNet


@torch.no_grad()
def features(m, x, dev, side):
    trunk = nn.Sequential(*list(m.children())[:-1]).to(dev)
    return torch.cat([trunk(prep(b, dev, side)).flatten(1).cpu() for b in x.split(256)])


def label_maps(k, m, gen):
    """(L, k): name that group l gives to class j. m classes are renamed, by a random permutation per group."""
    maps = torch.arange(k).repeat(L, 1)
    s = torch.randperm(k, generator=gen)[:m]
    for row in maps:
        row[s] = s[torch.randperm(m, generator=gen)]
    return maps


def map_correlation(maps):
    k = maps.shape[1]
    match = [(maps[i] == maps[j]).sum().item() for i in range(L) for j in range(i)]
    return (np.mean(match) - 1) / (k - 1)


def choose_coupling(x, y, group, k):
    """cstarnet's choose_coupling (after 0.4.0): coupling of highest marginal likelihood, training data only."""
    y = F.one_hot(y, k).double()
    y = y - y.mean(0)
    x = x.double()
    x = x - x.mean(0)
    g = x @ x.T + x.pow(2).mean()
    g = g / g.diagonal().mean()
    same, (n, q), table = (group[:, None] == group[None]).double(), y.shape, {}
    for c in COUPLINGS:
        w, v = torch.linalg.eigh(g * (c + (1 - c) * same))
        proj = (v.T @ y).pow(2).sum(1)
        for r in RIDGES:
            e = w.clamp_min(0) + r
            table[c, r] = float(-0.5 * q * (n * ((proj / e).sum() / (n * q)).log() + e.log().sum()))
    c, r = max(table, key=table.get)
    return c, r, [round(max(table[a, b] for b in RIDGES), 3) for a in COUPLINGS]


def basis(c):
    return KernelBasis(torch.eye(L), mu=0.0) if c == 0 else KernelBasis.with_coupling(torch.eye(L), c)


class Trunk(nn.Module):
    def __init__(self, base, k):
        super().__init__()
        base.fc = nn.Identity()
        self.body, self.heads = base, nn.ModuleList(nn.Linear(512, k) for _ in range(L))
        for p in self.heads.parameters():
            nn.init.zeros_(p)

    def forward(self, a):
        return torch.cat([h(f) for h, f in zip(self.heads, self.body(a).chunk(L))])


def train(method, c, x, y, k, seed, steps, dev, weights, side, vertical, lr=1e-4):
    """x: (L, n, 3, s, s), y: (L, n) in each group's own names. Returns one network per group and the last loss."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n = y.shape[1]
    plan = torch.stack([torch.cat([torch.randperm(n, generator=gen) for _ in range(steps * B // n + 1)])[:steps * B]
                        .reshape(steps, B) for _ in range(L)], 1)                          # (steps, L, B)
    flips = torch.rand(steps, L * B, 2, generator=gen) < 0.5
    if not vertical:
        flips[..., 1] = False
    amp = dict(device_type=dev.split(":")[0], enabled=dev != "cpu")
    scaler = torch.amp.GradScaler(dev.split(":")[0], enabled=dev != "cpu")
    base = backbone(weights, k).to(dev)
    family = method == "cstar"
    net = CStarNet(base, basis(c), vectorize=False) if family else (Trunk(base, k).to(dev) if method == "trunk" else base)
    opt = torch.optim.Adam(net.parameters(), lr)
    rows = torch.arange(L)[:, None]
    for t in range(steps):
        a, b = prep(x[rows, plan[t]].flatten(0, 1), dev, side), y[rows, plan[t]].reshape(-1).to(dev)
        for dim, col in ((3, 0), (2, 1)):
            a = torch.where(flips[t, :, col].to(dev)[:, None, None, None], a.flip(dim), a)
        opt.zero_grad()
        with torch.autocast(**amp):
            o = net(per_node=(a.reshape(L, B, *a.shape[1:]),)) if family else net(a)
        loss = F.cross_entropy(o.float().reshape(-1, k), b, reduction="none").reshape(L, B).mean(1)
        if family:
            net.backward(scaler.scale(loss))     # the transform is linear, so the loss scale passes through
        else:
            scaler.scale(loss.mean()).backward()
        scaler.step(opt)
        scaler.update()
    if family:
        nets = [net.module_at_node(j) for j in range(L)]
    else:
        nets = [nn.Sequential(net.body, h) for h in net.heads] if method == "trunk" else [net]
    return nets, float(loss.detach().mean())


@torch.no_grad()
def evaluate(nets, x, y, maps, dev, side):
    """Accuracy and log loss per group; every group is tested on the same images, with its own names."""
    acc, ll = [], []
    done = []
    for net in nets:
        net.eval()
        o = []
        for b in x.split(500):
            with torch.autocast(dev.split(":")[0], enabled=dev != "cpu"):
                o.append(net(prep(b, dev, side)).float().cpu())
        done.append(torch.cat(o))
    for j in range(L):
        o, t = done[j if len(done) > 1 else 0], maps[j][y]
        acc.append(round(float((o.argmax(1) == t).float().mean()), 5))
        ll.append(float(F.cross_entropy(o, t)))
    return acc, float(np.mean(ll))


def check():
    """Coupling close to 1 is close to the pooled network; the label maps have the stated correlation; the choice finds the ends."""
    x, y, xt, yt = load("digits", "")
    draw = torch.arange(L * 20).reshape(L, 20)
    a, _ = train("pooled", 0, x[draw], y[draw], 10, 0, 5, "cpu", None, 32, True)
    b, _ = train("cstar", 0.9999, x[draw], y[draw], 10, 0, 5, "cpu", None, 32, True)
    with torch.no_grad():
        p = [n.eval()(prep(xt[:50], "cpu", 32)) for n in (a[0], b[0], b[5])]
    print("pooled against coupling 0.9999:", float((p[0] - p[1]).abs().max()), float((p[0] - p[2]).abs().max()),
          "size of the outputs", float(p[0].abs().max()))
    assert (p[0] - p[1]).abs().max() < 0.05 * p[0].abs().max()
    for k in (9, 10):
        for m in (0, 3, 5, 7, k):
            r = [map_correlation(label_maps(k, m, torch.Generator().manual_seed(s))) for s in range(400)]
            print(k, m, "correlation of the label maps", round(float(np.mean(r)), 3), "expected",
                  1.0 if m == 0 else round((k - m) / (k - 1), 3))
            assert abs(np.mean(r) - (1 if m == 0 else (k - m) / (k - 1))) < 0.01
    f = x.flatten(1).float()
    for m in (0, 10):
        maps = label_maps(10, m, torch.Generator().manual_seed(1))
        i = torch.arange(300)
        g = i % L
        print("m", m, "chosen", choose_coupling(f[i], maps[g, y[i]], g, 10)[:2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--sets", nargs="+", default=["cifar10", "pathmnist"])
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--side", type=int, default=96)
    ap.add_argument("--hours", type=float, default=9)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-weights", action="store_true", help="random initial weights, for testing the script only")
    a = ap.parse_args()
    if a.check:
        return check()
    i, parts = map(int, a.part.split("/"))
    start = time.time()
    dev = f"cuda:{i % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    weights = None if a.no_weights else torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    path = os.path.join(a.out, f"runs_{i}.csv")
    cols = ["data", "seed", "m", "label_corr", "method", "coupling", "is_chosen", "acc", "logloss", "train_loss",
            "ridge", "seconds", "each", "loglik", "maps"]
    done = set()
    if os.path.exists(path):
        done = {(r["data"], int(r["seed"]), int(r["m"]), r["method"], float(r["coupling"])) for r in csv.DictReader(open(path))}
    else:
        csv.writer(open(path, "w", newline="")).writerow(cols)
    cache = {}
    settings = [(s, name, lev) for s in range(a.seeds) for name in a.sets for lev in range(5)]
    for seed, name, lev in settings[i::parts]:
        if name not in cache:
            x, y, xt, yt = load(name, a.data)
            torch.manual_seed(0)
            f = features(backbone(weights, 2), x, dev, a.side)
            np.savez_compressed(os.path.join(a.out, f"features_{name}_{i}.npz"), x=f.numpy().astype(np.float16), y=y)
            cache[name] = x, y, xt, yt, f, int(y.max()) + 1
        x, y, xt, yt, f, k = cache[name]
        m = (0, 3, 5, 7, k)[lev]
        gen = torch.Generator().manual_seed(20_000 + seed)      # same images at every level
        draw = torch.randperm(len(y), generator=gen)[:L * a.n].reshape(L, a.n)
        maps = label_maps(k, m, gen)
        names = maps[torch.arange(L)[:, None], y[draw]]
        group = torch.arange(L)[:, None].expand(L, a.n)
        c, ridge, table = choose_coupling(f[draw.reshape(-1)], names.reshape(-1), group.reshape(-1), k)
        jobs = [("cstar", v) for v in FIXED] + [("cstar", c)] * (c not in FIXED) + [("pooled", 1.0), ("trunk", 0.0)]
        for method, v in jobs:
            if (name, seed, m, method, v) in done:
                continue
            if time.time() - start > a.hours * 3600:
                print("time limit reached")
                return
            t0 = time.time()
            nets, last = train(method, v, x[draw], names, k, seed, a.steps, dev, weights, a.side, name == "pathmnist")
            acc, ll = evaluate(nets, xt, yt, maps, dev, a.side)
            r = dict(data=name, seed=seed, m=m, label_corr=round(map_correlation(maps), 4), method=method, coupling=v,
                     is_chosen=int(method == "cstar" and v == c), acc=round(float(np.mean(acc)), 5), logloss=round(ll, 5),
                     train_loss=round(last, 5), ridge=ridge, seconds=round(time.time() - t0, 1), each=json.dumps(acc),
                     loglik=json.dumps(table), maps=json.dumps(maps.tolist(), separators=(",", ":")))
            with open(path, "a", newline="") as fh:
                csv.DictWriter(fh, cols).writerow(r)
            print(f"{(time.time() - start) / 3600:5.2f} h {name} seed={seed} m={m} corr={r['label_corr']:.2f} {method:7s} "
                  f"c={v}{'*' if r['is_chosen'] else ' '} acc={r['acc']:.3f} loss={last:.3f} {r['seconds']} s", flush=True)
    print("finished")


if __name__ == "__main__":
    main()
