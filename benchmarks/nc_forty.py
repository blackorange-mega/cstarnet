# ruff: noqa: E401, E501, I001  (kept as it was run)
"""Matrix nets with up to 40 sub-networks: interaction or architecture?

Repeats the image classification of Hataya & Hashimoto (2023), Table 1, and adds the controls it lacks.
Fixed before any result was seen (22 December 2026):
  data      MNIST, Kuzushiji-MNIST, Fashion-MNIST; d sub-networks on disjoint class-balanced parts of the training
            set, tested on the full test set; d = 5, 10, 20, 40.
  net       four layers, hidden width 128 (of d x d matrices), leaky ReLU on the diagonal, squared error, penalty on
            off-diagonal outputs, Adam, batch 32 per sub-network, 30 epochs, as in the paper.
  budgets   learning rate 1e-4 (the paper's) and 1e-3.
  models    separate   d networks of width 128                 (the paper's comparison)
            matrix     the noncommutative net
            unshared   d copies of the matrix net, sub-network j read from copy j: same architecture and initial
                       values, nothing shared. Decides between interaction and architecture.
            matched    d networks with, together, as many parameters as the matrix net
            *-nopenalty  matrix and unshared without the off-diagonal penalty (d = 40 only), since the penalty
                       itself ties sub-networks that share an output layer
  primary   matrix - unshared, accuracy averaged over sub-networks, d = 40, per data set and learning rate, paired by seed.
  seeds     5 for d = 40, 3 otherwise.

Sub-network j uses column j of every hidden matrix, so the net is computed as d ordinary networks of width 128 d that
share their middle layers; ``--check`` compares this with cstarnet.MatrixAlgebraMLP.
"""
import argparse, csv, json, math, os, time

import torch
import torch.nn.functional as F

H, K, MIDDLE = 128, 10, 2
MODELS = ("separate", "matrix", "unshared", "matched", "matrix-nopenalty", "unshared-nopenalty")


class Columns(torch.nn.Module):
    """Columns J of a d x d matrix net. shared=True: one set of middle and last weights for all columns."""

    def __init__(self, n_in, h, k, d, middle, shared, columns, gen, dev):
        super().__init__()
        self.d, self.h, self.k, self.shared = d, h, k, shared
        J = torch.tensor(columns, device=dev)
        s = 1 if shared else len(columns)
        unit = torch.arange(h * d, device=dev) % d                  # row index a of hidden entry (o, a)
        out = torch.arange(k * d, device=dev) % d

        def scale(rows, cols, fan):
            return torch.where(rows[:, None] == cols[None], 1 / math.sqrt(fan), 1 / math.sqrt(fan * d))

        # the random numbers do not depend on `shared` or `columns`, so every variant starts from the same net
        first = []
        for j in range(d):
            w = torch.randn(h * d, n_in, generator=gen, device=dev)
            if j in columns:
                first.append(w * scale(unit, torch.tensor([j], device=dev), n_in))
        self.first = torch.nn.Parameter(torch.stack(first))
        self.mid = torch.nn.ParameterList(
            torch.nn.Parameter((torch.randn(h * d, h * d, generator=gen, device=dev) * scale(unit, unit, h))
                               .expand(s, -1, -1).clone()) for _ in range(middle))
        self.last = torch.nn.Parameter((torch.randn(k * d, h * d, generator=gen, device=dev) * scale(out, unit, h))
                                       .expand(s, -1, -1).clone())
        n = len(columns)
        self.bias = torch.nn.ParameterList(torch.nn.Parameter(torch.zeros(n, 1, m, device=dev))
                                           for m in [h * d] * (1 + middle) + [k * d])
        self.register_buffer("on", (unit[None] == J[:, None])[:, None])      # entries with an activation
        self.register_buffer("read", (out[None] == J[:, None])[:, None])     # entries that are the prediction

    def mul(self, x, w):
        return F.linear(x, w[0]) if self.shared else torch.bmm(x, w.transpose(1, 2))

    def act(self, x):
        return torch.where(self.on, F.leaky_relu(x), x)

    def forward(self, x):                                           # x: (n, B, n_in)
        x = self.act(torch.bmm(x, self.first.transpose(1, 2)) + self.bias[0])
        for w, b in zip(self.mid, self.bias[1:]):
            x = self.act(self.mul(x, w) + b)
        y = self.mul(x, self.last) + self.bias[-1]
        pred = y.reshape(*y.shape[:2], self.k, self.d).transpose(2, 3)[self.read.reshape(len(y), 1, self.k, self.d)
                                                                       .transpose(2, 3).expand(-1, y.shape[1], -1, -1)]
        return pred.reshape(*y.shape[:2], self.k), y.masked_fill(self.read, 0)


class Separate(torch.nn.Module):
    """d ordinary networks of width w."""

    def __init__(self, n_in, w, k, d, middle, gen, dev):
        super().__init__()
        dims = [n_in] + [w] * (1 + middle) + [k]
        self.w = torch.nn.ParameterList(torch.nn.Parameter(torch.randn(d, b, a, generator=gen, device=dev) / math.sqrt(a))
                                        for a, b in zip(dims[:-1], dims[1:]))
        self.b = torch.nn.ParameterList(torch.nn.Parameter(torch.zeros(d, 1, b, device=dev)) for b in dims[1:])

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.bmm(x, w.transpose(1, 2)) + b
            if i < len(self.w) - 1:
                x = F.leaky_relu(x)
        return x, None


def count_matrix(d):
    return d * d * (784 * H + MIDDLE * H * H + H * K + (1 + MIDDLE) * H + K)


def matched_width(d):
    want = count_matrix(d) / d
    return min(range(H, 4000), key=lambda w: abs(784 * w + MIDDLE * w * w + w * K + (1 + MIDDLE) * w + K - want))


def load(name, folder, dev):
    import torchvision
    cls = {"mnist": torchvision.datasets.MNIST, "kmnist": torchvision.datasets.KMNIST,
           "fashion": torchvision.datasets.FashionMNIST}[name]
    out = []
    for train in (True, False):
        s = cls(folder, train=train, download=True)
        out.append((s.data.reshape(len(s.data), -1).float().to(dev) / 255, s.targets.to(dev)))
    return out


def split(y, d, seed):
    """(d, n) indices: disjoint parts with the same number of images of every class."""
    g = torch.Generator().manual_seed(seed)
    per = int(y.bincount().min()) // d
    parts = [torch.nonzero(y.cpu() == c)[:, 0] for c in range(K)]
    parts = [p[torch.randperm(len(p), generator=g)][:per * d].reshape(d, per) for p in parts]
    return torch.cat(parts, 1)


def fit(net, idx, x, y, lr, epochs, seed, penalty, batch=32):
    """Training of the sub-networks whose data are the rows of idx = [(j, indices)]."""
    opt = torch.optim.Adam(net.parameters(), lr, fused=x.is_cuda)
    n = idx.shape[1]
    gens = [torch.Generator().manual_seed(1000 * seed + int(j)) for j in net.ids]
    steps = 0
    for _ in range(epochs):
        order = torch.stack([i[torch.randperm(n, generator=g)] for i, g in zip(idx, gens)]).to(x.device)
        for s in range(0, n - batch + 1, batch):
            i = order[:, s:s + batch]
            pred, off = net(x[i])
            loss = (pred - F.one_hot(y[i], K)).pow(2).sum()
            if penalty and off is not None:
                loss = loss + off.pow(2).sum()
            opt.zero_grad(set_to_none=True)
            (loss / (batch * K)).backward()
            opt.step()
            steps += 1
    return steps, float(loss.detach()) / (batch * K * len(idx))


@torch.no_grad()
def predict(net, x, n):
    return torch.cat([net(b.expand(n, -1, -1))[0] for b in x.split(500)], 1)


def run(model, data, d, lr, seed, epochs, dev, chunk_params=420e6):
    (x, y), (xt, yt) = data
    idx = split(y, d, seed)

    def fresh():
        return torch.Generator(dev).manual_seed(seed)

    logits, start = [], time.time()
    if model in ("separate", "matched"):
        net = Separate(x.shape[1], H if model == "separate" else matched_width(d), K, d, MIDDLE, fresh(), dev)
        groups = [(list(range(d)), net)]
    elif model.startswith("unshared"):
        c = max(1, min(d, int(chunk_params // (MIDDLE * (H * d) ** 2))))
        groups = [(list(range(a, min(a + c, d))), None) for a in range(0, d, c)]
    else:
        groups = [(list(range(d)), None)]
    for ids, net in groups:
        if net is None:
            net = Columns(x.shape[1], H, K, d, MIDDLE, model.startswith("matrix"), ids, fresh(), dev)
        net.ids = ids
        steps, loss = fit(net, idx[ids], x, y, lr, epochs, seed, not model.endswith("nopenalty"))
        logits.append(predict(net, xt, len(ids)))
        del net
    groups = None
    p = torch.cat(logits)
    each = (p.argmax(2) == yt).float().mean(1)
    return dict(acc=float(each.mean()), ensemble=float((p.mean(0).argmax(1) == yt).float().mean()),
                n_train=idx.shape[1], steps=steps, train_loss=loss, seconds=round(time.time() - start, 1),
                each=json.dumps([round(float(v), 4) for v in each]))


def check():
    """The fast version against cstarnet, outputs and gradients, shared and unshared."""
    from cstarnet import MatrixAlgebraMLP
    torch.set_default_dtype(torch.float64)
    d, n_in, h, k, m, b = 4, 6, 5, 3, 2, 7
    ref = MatrixAlgebraMLP([n_in] + [h] * (m + 1) + [k], d)
    lin = [q for q in ref.modules() if hasattr(q, "weight")]
    for q in lin:
        torch.nn.init.normal_(q.bias)
    x, t = torch.randn(b, d, n_in), torch.randn(b, d, k)
    worst = 0.0
    for shared in (True, False):
        net = Columns(n_in, h, k, d, m, shared, list(range(d)), torch.Generator().manual_seed(0), "cpu").double()

        def flat(w):                                                # (o, i, a, c) -> (o a, i c)
            return w.permute(0, 2, 1, 3).reshape(w.shape[0] * d, -1)

        with torch.no_grad():
            for j in range(d):
                net.first[j] = lin[0].weight[..., j].permute(0, 2, 1).reshape(h * d, n_in)
                for q, bias in zip(lin, net.bias):
                    bias[j, 0] = q.bias[..., j].reshape(-1)
            for w, q in zip(net.mid, lin[1:-1]):
                w[:] = flat(q.weight)
            net.last[:] = flat(lin[-1].weight)
        copy = ref if shared else ref.unshared()
        copy.zero_grad()
        y, _ = copy(x)
        pred, off = net(x.transpose(0, 1))
        worst = max(worst, float((pred.transpose(0, 1) - y).detach().abs().max()))
        # the full output matrix, for the penalty
        if shared:
            z = ref.layers(ref.embed(x))
            z = z - torch.diag_embed(torch.diagonal(z, dim1=-2, dim2=-1))
            worst = max(worst, abs(float((z.pow(2).sum() - off.pow(2).sum()).detach())))
            ((y - t).pow(2).sum() + z.pow(2).sum()).backward()
            ((pred.transpose(0, 1) - t).pow(2).sum() + off.pow(2).sum()).backward()
            g = [flat(q.weight.grad) for q in lin[1:]]
            worst = max([worst] + [float((a.grad[0] - c).abs().max()) for a, c in zip([*net.mid, net.last], g)])
        else:
            (y - t).pow(2).sum().backward()
            (pred.transpose(0, 1) - t).pow(2).sum().backward()
            for j, c in enumerate(copy.copies):
                q = [v for v in c.modules() if hasattr(v, "weight")]
                worst = max([worst] + [float((a.grad[j] - flat(v.weight.grad)).abs().max())
                                       for a, v in zip([*net.mid, net.last], q[1:])])
    torch.set_default_dtype(torch.float32)
    print(f"largest difference from cstarnet: {worst:.1e}")
    assert worst < 1e-9
    a = Columns(20, 4, 3, 5, 1, True, list(range(5)), torch.Generator().manual_seed(3), "cpu")
    c = Columns(20, 4, 3, 5, 1, False, [2, 3], torch.Generator().manual_seed(3), "cpu")
    assert torch.equal(a.first[2:4], c.first) and torch.equal(a.mid[0][0], c.mid[0][1]) and torch.equal(a.last[0], c.last[0])
    print("shared and unshared nets start from the same values")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hours", type=float, default=10.5)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    i, k = map(int, a.part.split("/"))
    start, dev = time.time(), f"cuda:{i % max(1, torch.cuda.device_count())}" if torch.cuda.is_available() else "cpu"
    if dev != "cpu":
        torch.set_float32_matmul_precision("high")
    jobs = []
    for seed in range(5):                        # most important first: d = 40, all models, seed by seed
        for name in ("mnist", "kmnist", "fashion"):
            for lr in (1e-4, 1e-3):
                jobs += [(name, 40, lr, seed, m) for m in MODELS]
        if seed < 3:
            for d in (20, 10, 5):
                for name in ("mnist", "kmnist", "fashion"):
                    jobs += [(name, d, lr, seed, m) for lr in (1e-4, 1e-3)
                             for m in MODELS[:4]]
    path = f"{a.out}_{i}.csv"
    cols = ["data", "d", "lr", "seed", "model", "acc", "ensemble", "n_train", "steps", "train_loss", "seconds", "each"]
    done = set()
    if os.path.exists(path):
        done = {(r["data"], int(r["d"]), float(r["lr"]), int(r["seed"]), r["model"]) for r in csv.DictReader(open(path))}
    else:
        csv.writer(open(path, "w", newline="")).writerow(cols)
    sets = {}
    # whole comparisons (all models of one setting) stay on one GPU
    keys = sorted({j[:4] for j in jobs}, key=[j[:4] for j in jobs].index)
    mine = {key for n, key in enumerate(keys) if n % k == i}
    for job in jobs:
        if job[:4] not in mine or job in done:
            continue
        if time.time() - start > a.hours * 3600:
            print("time limit reached")
            break
        name, d, lr, seed, model = job
        if name not in sets:
            sets[name] = load(name, a.data, dev)
        r = run(model, sets[name], d, lr, seed, a.epochs, dev)
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, cols).writerow(dict(data=name, d=d, lr=lr, seed=seed, model=model, **r))
        print(f"{(time.time() - start) / 3600:5.2f} h {name} d={d} lr={lr:g} seed={seed} {model:18s} acc={r['acc']:.4f} "
              f"ens={r['ensemble']:.4f} loss={r['train_loss']:.4f} steps={r['steps']} {r['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
