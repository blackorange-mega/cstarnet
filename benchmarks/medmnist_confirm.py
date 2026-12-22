"""Confirmatory run on organ CT from three planes: equal label budgets, settings fixed beforehand.

``medmnist_views.py`` explored methods and coupling strengths. This script tests what that
exploration suggested on new random draws, with two rules:

* every method sees the same n labelled images per plane and nothing else: no method gets a
  validation set of its own;
* hyperparameters are fixed before the test images are looked at. The coupling is 0.7 or 0.95,
  values taken from the exploratory runs (seeds 0-4, 100-109, 200-209). The weight rho of the
  explicit penalty, which had not been explored, is chosen on development draws (seeds 600-604)
  scored on the official validation split.

Usage:
    python benchmarks/medmnist_confirm.py DATA_DIR OUT.csv --base mlp --seeds 500-519 --n 25 50 100
    python benchmarks/medmnist_confirm.py DATA_DIR OUT.csv --base mlp --develop
Rows already in OUT.csv are skipped, so an interrupted run can be continued.
"""
from __future__ import annotations

import argparse
import csv
import os

import torch
from medmnist_views import run

HIDDEN = {"mlp": 64, "cnn": 16}
RHO_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
# (base, n) -> rho with the best mean validation accuracy in the development runs
RHO_CHOSEN = {("mlp", 25): 1e-1, ("mlp", 50): 1e-4, ("mlp", 100): 1e-4, ("cnn", 25): 1e-3, ("cnn", 100): 1e-4}
CHECKPOINTS = (100, 300, 750, 1500)


def methods() -> dict:
    out = {"separate": ("independent", {}), "pooled": ("pooled", {}), "shared-trunk": ("shared-trunk", {}),
           "finetune": ("finetune", {}), "soft": ("soft", {})}
    for c in (0.7, 0.95):
        out[f"cstar-{c}"] = ("cstar", {"coupling": c})
        out[f"cstar-warm-{c}"] = ("cstar-warm", {"coupling": c})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--base", choices=("mlp", "cnn"), default="mlp")
    ap.add_argument("--seeds", default=None, help="first-last; default 500-509, or 600-604 with --develop")
    ap.add_argument("--n", type=int, nargs="+", default=[25, 50, 100])
    ap.add_argument("--develop", action="store_true", help="score the grid for rho on validation images")
    ap.add_argument("--methods", nargs="+", default=None, help="a subset of the methods")
    ap.add_argument("--part", default="0/1", help="i/k: run every k-th job, starting at i")
    a = ap.parse_args()
    lo, _, hi = (a.seeds or ("600-604" if a.develop else "500-509")).partition("-")
    todo = {f"soft rho={r:g}": ("soft", {"rho": r}) for r in RHO_GRID} if a.develop else methods()
    if a.methods:
        todo = {k: todo[k] for k in a.methods}
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(r["base"], r["n_train"], r["config"], r["seed"]) for r in csv.DictReader(f)}
    jobs = [(s, n, name) for s in range(int(lo), int(hi or lo) + 1) for n in a.n for name in todo]
    i, k = map(int, a.part.split("/"))
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["base", "n_train", "config", "seed", "split", "step", "acc", "train_loss"])
        for seed, n, name in jobs[i::k]:
            if (a.base, str(n), name, str(seed)) in done:
                continue
            method, kw = todo[name]
            if name == "soft":
                kw = {"rho": RHO_CHOSEN[a.base, n]}
            if a.develop:
                r = run(method, seed, n, a.data_dir, h=HIDDEN[a.base], base=a.base, n_test=1,
                        n_val=1000, **kw)
                w.writerow([a.base, n, name, seed, "val", 1500, f"{r['val_acc']:.6f}", ""])
            else:
                r = run(method, seed, n, a.data_dir, h=HIDDEN[a.base], base=a.base, lam=0.0,
                        checkpoints=CHECKPOINTS, **kw)
                for t, c in r["curve"].items():
                    w.writerow([a.base, n, name, seed, "test", t, f"{c['acc']:.6f}", f"{c['loss']:.6g}"])
            f.flush()


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    main()
