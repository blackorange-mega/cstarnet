"""Figures of the benchmark pages and the paper, from the per-seed CSV files.

Usage: python benchmarks/plots.py [RESULTS_DIR]      (needs matplotlib)
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from summarize import paired

BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#6B6B6B"


def style() -> None:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight"})


def letter(ax, text: str, dx: float) -> None:
    ax.text(dx, 1.1, text, transform=ax.transAxes, fontweight="bold", fontsize=10)


def implicit_bias(d: pd.DataFrame):
    def pos(c):
        return -np.log10(1 - np.asarray(c, float))

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35))
    fig.subplots_adjust(wspace=0.52)
    q, half = d[d.part == "dial"], 0.5
    for name, colour, marker, line in (("separate", BLUE, "o", "-"), ("pooled", ORANGE, "s", "--")):
        g = q[(q.similarity == half) & (q.quantity == f"|theta - {name}|")].groupby("coupling").value.mean()
        ax[0].plot(pos(g.index), g, color=colour, marker=marker, ls=line, ms=3.5, lw=1.3)
    ax[0].text(1.0, 0.38, "to separate", color="#005080", fontsize=8)
    ax[0].text(1.05, 1.04, "to pooled", color="#A34700", fontsize=8)
    ax[0].set(ylabel="distance of solution", ylim=(-0.06, 1.33),
              title="Coupling moves from\nseparate to pooled")
    tasks = {0.0: ("unrelated tasks", GREY, "o"), 0.5: ("similarity 0.5", "#56B4E9", "^"),
             0.9: ("similarity 0.9", BLUE, "s"), 1.0: ("identical tasks", "#003A5D", "D")}
    for s, (name, colour, marker) in tasks.items():
        g = q[(q.similarity == s) & (q.quantity == "test risk")].groupby("coupling").value.mean()
        ax[1].plot(pos(g.index), g, color=colour, marker=marker, ms=3.5, lw=1.3, label=name)
    ax[1].set(ylabel="test risk", ylim=(0.4, 1.85), title="The best coupling grows\nwith task similarity")
    ax[1].legend(loc="upper left", handlelength=1.6, labelspacing=0.25)
    for a in ax[:2]:
        ticks = [0, 0.7, 0.9, 0.99, 0.999]
        a.set_xticks(pos(ticks), [f"{t:g}" for t in ticks])
        a.set_xlabel("coupling")
    n = d[(d.part == "network") & (d.quantity == "rms gap to kernel regression")]
    for c, colour, marker, line in ((0.0, GREY, "o", "--"), (0.7, BLUE, "s", "-")):
        v = n[n.coupling == c]
        g = v.groupby("width").value.mean()
        ax[2].plot(g.index, g, color=colour, marker=marker, ls=line, ms=3.5, lw=1.3, label=f"coupling {c:g}")
        ax[2].scatter(v.width * (1.07 if c else 0.93), v.value, s=5, color=colour, alpha=0.45, lw=0)
    ax[2].set_xscale("log", base=2)
    ax[2].set_yscale("log")
    ax[2].set_xticks([32, 128, 512, 2048], ["32", "128", "512", "2048"])
    ax[2].minorticks_off()
    ax[2].set(xlabel="hidden width", ylabel="gap to kernel prediction", ylim=(6e-4, 0.3),
              title="Wide networks follow\nthe kernel formula")
    ax[2].legend(loc="lower left")
    for a, t in zip(ax, "abc"):
        letter(a, t, -0.32)
    return fig


def organ_ct(d: pd.DataFrame):
    """Paired accuracy difference of the C*-net to every baseline, against training images."""
    base = {"separate": ("separate", GREY, "o", "-"), "pooled": ("pooled", ORANGE, "s", "--"),
            "soft": ("explicit penalty", "#009E73", "^", "-."),
            "finetune": ("pooled + fine-tune", BLUE, "D", ":")}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    fig.subplots_adjust(wspace=0.12)
    d = d[d.step == 1500]
    for a, (net, c, title) in zip(ax, (("mlp", "0.7", "MLP, coupling 0.7 (20 seeds)"),
                                       ("cnn", "0.95", "CNN, coupling 0.95 (10 seeds)"))):
        w = d[d.base == net].pivot(index=["n_train", "seed"], columns="config", values="acc")
        sizes = sorted(w.index.unique(0))
        for i, (m, (name, colour, marker, line)) in enumerate(base.items()):
            r = [paired(w.loc[n, f"cstar-{c}"], w.loc[n, m]) for n in sizes]
            x = np.array([[25, 50, 100].index(n) for n in sizes]) + (i - 1.5) * 0.09
            mean = np.array([v["mean"] for v in r])
            err = np.array([[v["mean"] - v["low"], v["high"] - v["mean"]] for v in r]).T
            a.errorbar(x, mean, err, color=colour, marker=marker, ls=line, ms=4, lw=1.2, label=name)
        a.axhline(0, color="black", lw=0.7)
        a.set_xticks([0, 1, 2], ["25", "50", "100"])
        a.set(xlabel="training images per plane", title=title, xlim=(-0.35, 2.35))
    ax[0].set_ylabel("C*-net minus baseline\n(accuracy, points)")
    ax[0].set_ylim(-4, 8.5)
    ax[1].legend(loc="upper right", ncol=2, labelspacing=0.3, handlelength=2.4, columnspacing=1.2)
    for a, t in zip(ax, "ab"):
        letter(a, t, -0.12 if t == "a" else -0.07)
    return fig


def coupling_choice(curve: pd.DataFrame, choice: pd.DataFrame, real: pd.DataFrame):
    """Best coupling, chosen coupling, and the chosen coupling on real data."""
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.7))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.18, top=0.84, wspace=0.4)
    risk = curve[curve.coupling <= 0.95].groupby(["similarity", "coupling"]).risk.mean()
    for s, colour, marker in ((0.3, "#7FB5D8", "^"), (0.5, "#4C9BD0", "s"), (0.7, "#1F6FB2", "o"),
                              (0.9, "#0B3C68", "*")):
        g = risk[s]
        ax[0].plot(g.index, g, color=colour, marker=marker, ms=3, lw=1.2)
        ax[0].plot(g.idxmin(), g.min(), "o", ms=8, mfc="none", mec=ORANGE, mew=1.3)
        ax[0].text(0.98, g.iloc[-1], f"{s}", fontsize=8, color="#22577A", va="center")
    ax[0].set(xlim=(-0.05, 1.13), ylim=(0.33, 1.36), xlabel="coupling", ylabel="test risk",
              xticks=[0, 0.3, 0.5, 0.7, 0.9], title="Best coupling (circles) =\ntask correlation (labels)")
    looks = (("3 tasks, 10 each", GREY, "o", "-"), ("3 tasks, 50 each", BLUE, "s", "-"),
             ("6 tasks, 80 to 5", ORANGE, "^", "--"))
    for i, (name, colour, marker, line) in enumerate(looks):
        g = choice[(choice.noise == 0) & (choice.setting == name)].groupby("similarity").c_likelihood
        ax[1].errorbar(g.mean().index + (i - 1) * 0.02, g.mean(), yerr=g.std(), color=colour, marker=marker,
                       ls=line, ms=4, lw=1.2, elinewidth=0.8, capsize=2, label=name)
    ax[1].plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=":")
    ax[1].set(xlabel="true correlation", ylabel="chosen coupling", xlim=(-0.07, 1.07), ylim=(-0.95, 1.13),
              yticks=[0, 0.5, 1], title="The training data\nreveal it")
    ax[1].legend(loc="lower right", fontsize=7, handlelength=1.8)
    key = ["data", "n", "seed"]
    pick = {m: q.loc[q.groupby(key).loglik.idxmax()].set_index(key).acc for m, q in
            (("separate", real[real.coupling == 0]), ("pooled", real[real.coupling == 0.99]),
             ("chosen", real))}
    for other, colour, marker, line, dx in (("separate", GREY, "o", "-", -0.08),
                                            ("pooled", ORANGE, "s", "--", 0.08)):
        d = 100 * (pick["chosen"] - pick[other]).groupby(["data", "n"]).agg(["mean", "std"])
        for name, start in (("organ CT", 0), ("skin", 4)):
            g = d.loc[name]
            ax[2].errorbar(np.arange(len(g)) + start + dx, g["mean"], yerr=2.093 * g["std"] / 20 ** 0.5,
                           color=colour, marker=marker, ls=line, ms=4, lw=1.2, capsize=2,
                           label=f"minus {other}" if start == 0 else None)
    ax[2].axhline(0, color="k", lw=0.7)
    ax[2].set_xticks([0, 1, 2, 4, 5, 6, 7], ["25", "50", "100", "25", "50", "100", "200"])
    ax[2].set(xlabel="training images per group", ylabel="accuracy difference (points)", ylim=(-3.2, 10),
              xlim=(-0.9, 7.5), title="Chosen coupling\non real data")
    ax[2].text(1, -2.6, "CT planes", ha="center", fontsize=8)
    ax[2].text(5.5, -2.6, "skin centres", ha="center", fontsize=8)
    ax[2].legend(loc="upper right", fontsize=7)
    for a, t in zip(ax, "abc"):
        letter(a, t, -0.24)
    return fig


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results")
    style()
    implicit_bias(pd.read_csv(os.path.join(out, "implicit_bias_runs.csv"))).savefig(
        os.path.join(out, "implicit_bias.png"))
    organ_ct(pd.read_csv(os.path.join(out, "medmnist_confirm_runs.csv"))).savefig(
        os.path.join(out, "medmnist_confirm.png"))
    coupling_choice(*(pd.read_csv(os.path.join(out, f"{n}_runs.csv")) for n in
                      ("coupling_curve", "coupling_choice", "kernel_real"))).savefig(
        os.path.join(out, "coupling_choice.png"))


if __name__ == "__main__":
    main()
