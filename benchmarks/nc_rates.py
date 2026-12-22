# ruff: noqa: E401, E501, I001  (kept as it was run)
"""Matrix nets against separate networks: how much of the published gap is the learning rate?

Follows the current version of Hataya & Hashimoto (arXiv:2302.01191v2, Tables 1 and 2): 1,000 class-balanced training
images per sub-network, four layers, 30 epochs, batch 32, squared error plus off-diagonal penalty, Adam with learning
rate 1e-5 for separate networks and 1e-5 * sqrt(d) for the matrix net.
Fixed before any result of this script was seen (22 December 2026), after the results of nc_forty.py:
  table 1   d = 40, width 128:  separate, matrix, matched (separate networks with, together, as many parameters),
            unshared (control: same architecture, nothing shared; two learning rates only, because it is slow)
  table 2   d = 20: separate width 128 against matrix width 8 (almost equal numbers of parameters), and unshared width 8
  rates     1e-5, 1e-5 sqrt(d), 3e-5, 1e-4, 3e-4, 1e-3, 3e-3 for every model
  outcome   test accuracy averaged over sub-networks. First, matrix - separate at the published rates: is the gap there?
            Then every model at the rate with the best accuracy on 5,000 training images that no model is trained on:
            matrix - separate, matrix - matched, matrix - unshared (table 2).
  seeds     3, paired; MNIST, Kuzushiji-MNIST, Fashion-MNIST.
"""
import argparse, csv, json, math, os, time

import torch

import nc_forty as nf


def split(y, d, seed, n=1000, held=500):
    """(d, n) disjoint class-balanced training indices, and class-balanced held-out indices."""
    g = torch.Generator().manual_seed(seed)
    per, tr, va = n // nf.K, [], []
    for c in range(nf.K):
        p = torch.nonzero(y.cpu() == c)[:, 0]
        p = p[torch.randperm(len(p), generator=g)]
        assert len(p) >= per * d + held
        tr.append(p[:per * d].reshape(d, per))
        va.append(p[per * d:per * d + held])
    return torch.cat(tr, 1), torch.cat(va)


def run(model, width, data, d, lr, seed, epochs, dev, chunk_params=420e6):
    (x, y), (xt, yt) = data
    idx, held = split(y, d, seed)
    nf.H = width
    fresh = lambda: torch.Generator(dev).manual_seed(seed)  # noqa: E731
    start, logits, vlogits = time.time(), [], []
    if model in ("separate", "matched"):
        w = width if model == "separate" else nf.matched_width(d)
        groups = [(list(range(d)), nf.Separate(x.shape[1], w, nf.K, d, nf.MIDDLE, fresh(), dev))]
    elif model == "unshared":
        c = max(1, min(d, int(chunk_params // (nf.MIDDLE * (width * d) ** 2))))
        groups = [(list(range(a, min(a + c, d))), None) for a in range(0, d, c)]
    else:
        groups = [(list(range(d)), None)]
    losses = []
    for ids, net in groups:
        if net is None:
            net = nf.Columns(x.shape[1], width, nf.K, d, nf.MIDDLE, model == "matrix", ids, fresh(), dev)
        net.ids = ids
        steps, loss = nf.fit(net, idx[ids], x, y, lr, epochs, seed, True)
        losses.append(loss)
        logits.append(nf.predict(net, xt, len(ids)))
        vlogits.append(nf.predict(net, x[held.to(x.device)], len(ids)))
        del net
    p, v = torch.cat(logits), torch.cat(vlogits)
    each = (p.argmax(2) == yt).float().mean(1)
    return dict(acc=round(float(each.mean()), 5), held=round(float((v.argmax(2) == y[held.to(y.device)]).float().mean()), 5),
                ensemble=round(float((p.mean(0).argmax(1) == yt).float().mean()), 5), steps=steps, train_loss=sum(losses) / len(losses),
                seconds=round(time.time() - start, 1), each=json.dumps([round(float(a), 4) for a in each]))


def jobs():
    out = []
    for seed in range(3):
        for name in ("mnist", "kmnist", "fashion"):
            for d, models in ((20, (("separate", 128), ("matrix", 8), ("unshared", 8))),
                              (40, (("separate", 128), ("matrix", 128), ("matched", 128), ("unshared", 128)))):
                scaled = 1e-5 * math.sqrt(d)
                for model, width in models:
                    rates = (scaled, 3e-4) if (d, model) == (40, "unshared") else (1e-5, scaled, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
                    out += [(name, d, model, width, lr, seed) for lr in rates]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--limit", type=int, default=None, help="number of jobs, for testing the script only")
    a = ap.parse_args()
    i, k = map(int, a.part.split("/"))
    start, dev = time.time(), f"cuda:{i % max(1, torch.cuda.device_count())}" if torch.cuda.is_available() else "cpu"
    path = f"{a.out}_{i}.csv"
    cols = ["data", "d", "model", "width", "lr", "seed", "acc", "held", "ensemble", "steps", "train_loss", "seconds", "each"]
    done = set()
    if os.path.exists(path):
        done = {(r["data"], int(r["d"]), r["model"], int(r["width"]), float(r["lr"]), int(r["seed"])) for r in csv.DictReader(open(path))}
    else:
        csv.writer(open(path, "w", newline="")).writerow(cols)
    sets = {}
    for job in jobs()[i::k][:a.limit]:
        if job in done:
            continue
        if time.time() - start > a.hours * 3600:
            print("time limit reached")
            return
        name, d, model, width, lr, seed = job
        if name not in sets:
            sets[name] = nf.load(name, a.data, dev)
        r = run(model, width, sets[name], d, lr, seed, a.epochs, dev)
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, cols).writerow(dict(data=name, d=d, model=model, width=width, lr=lr, seed=seed, **r))
        print(f"{(time.time() - start) / 3600:5.2f} h ROW {name},{d},{model},{width},{lr:.6g},{seed},{r['acc']:.4f},{r['held']:.4f},"
              f"{r['ensemble']:.4f},{r['train_loss']:.5f} {r['seconds']} s", flush=True)
    print("finished")


if __name__ == "__main__":
    main()
