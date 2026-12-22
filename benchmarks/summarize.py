"""Summary tables of the confirmatory benchmarks, from the per-seed CSV files.

Usage: python benchmarks/summarize.py [RESULTS_DIR]      (prints Markdown)

Differences are paired by seed; intervals are 95 % t intervals over seeds; "won" counts the seeds in
which the first method was better.
"""
from __future__ import annotations

import os
import sys

import pandas as pd
from scipy import stats

NAMES = {"separate": "separate", "pooled": "pooled", "shared-trunk": "shared trunk",
         "soft": "explicit penalty",
         "finetune": "pooled + fine-tune", "cstar-0.7": "C\\*, 0.7", "cstar-0.95": "C\\*, 0.95",
         "cstar-warm-0.7": "pooled + C\\*, 0.7", "cstar-warm-0.95": "pooled + C\\*, 0.95",
         "indep-h": "separate, width h", "full": "matrix net", "unshared-full": "unshared control",
         "indep-matched": "separate, same number of parameters", "indep-dh": "separate, width d h"}


def paired(a: pd.Series, b: pd.Series, scale: float = 100.0) -> dict:
    """Mean of a - b over the seeds both have, its 95 % t interval, and the seeds won."""
    d = ((a - b) * scale).dropna()
    half = stats.t.ppf(0.975, len(d) - 1) * d.std() / len(d) ** 0.5
    return {"mean": d.mean(), "low": d.mean() - half, "high": d.mean() + half,
            "won": int((d > 0).sum()), "n": len(d)}


def show(r: dict) -> str:
    return f"{r['mean']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}] ({r['won']}/{r['n']})"


def wide(df: pd.DataFrame, by: list, column: str) -> pd.DataFrame:
    return df.pivot(index=[*by, "seed"], columns=column, values="acc")


def table(w: pd.DataFrame, by: list, methods: list, against: list, title: str) -> None:
    print(f"\n### {title}\n\nMean test accuracy (%)\n")
    print("| " + " | ".join([*by, *(NAMES[m] for m in methods)]) + " |")
    print("|" + "---|" * (len(by) + len(methods)))
    for key, g in w.groupby(by):
        print("| " + " | ".join([*map(str, key), *(f"{100 * g[m].mean():.1f}" for m in methods)]) + " |")
    for ref, others in against:
        print(f"\n{NAMES[ref]} minus the method in the column, in points\n")
        print("| " + " | ".join([*by, *(NAMES[m] for m in others)]) + " |")
        print("|" + "---|" * (len(by) + len(others)))
        for key, g in w.groupby(by):
            print("| " + " | ".join([*map(str, key), *(show(paired(g[ref], g[m])) for m in others)]) + " |")


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results")
    nc = pd.read_csv(os.path.join(out, "nc_sharing_runs.csv"))
    models = ["indep-h", "full", "unshared-full", "indep-matched", "indep-dh"]
    table(wide(nc, ["kind", "n"], "model"), ["kind", "n"], models,
          [("full", ["indep-h", "unshared-full", "indep-matched", "indep-dh"])], "Noncommutative net")
    ct = pd.read_csv(os.path.join(out, "medmnist_confirm_runs.csv"))
    ct = ct[ct.step == 1500]
    for base, g in ct.groupby("base", sort=False):
        w = wide(g, ["n_train"], "config")
        methods = [m for m in NAMES if m in w]
        plain = [m for m in ("separate", "pooled", "shared-trunk", "soft", "finetune") if m in w]
        table(w, ["n_train"], methods, [(m, plain) for m in methods if m.startswith("cstar")],
              f"Organ CT, {base.upper()}")


if __name__ == "__main__":
    main()
