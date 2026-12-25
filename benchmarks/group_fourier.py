"""Speed of a layer over a group C*-algebra: direct convolution against the group Fourier transform.

Both compute the same product; the columns `difference_*` say how closely. One training step is a
forward and a backward pass of one GroupAlgebraLinear in single precision. Times are medians over 7
repetitions and depend on the machine. `*_temporary_mb` is the size of the largest tensor that the layer
builds on the way.

Run:  python benchmarks/group_fourier.py
"""
from __future__ import annotations

import csv
import statistics
import time
from pathlib import Path

import torch

from cstarnet import FiniteGroup, GroupAlgebraLinear

GROUPS = {"S3": FiniteGroup.symmetric(3), "S4": FiniteGroup.symmetric(4), "S5": FiniteGroup.symmetric(5),
          "S6": FiniteGroup.symmetric(6), "Z/24": FiniteGroup.cyclic(24), "Z/120": FiniteGroup.cyclic(120)}
SETTINGS = [(32, 32), (4, 64), (256, 8)]                                     # batch size, channels in and out


def step_ms(layer: GroupAlgebraLinear, x: torch.Tensor) -> float:
    times = []
    for i in range(8):
        n, start = 0, time.perf_counter()
        while n == 0 or time.perf_counter() - start < 0.05:
            layer.zero_grad()
            layer(x).pow(2).sum().backward()
            n += 1
        if i:                                                                # the first one warms up
            times.append((time.perf_counter() - start) / n * 1000)
    return statistics.median(times)


def main() -> None:
    torch.manual_seed(0)
    rows = []
    for name, group in GROUPS.items():
        start = time.perf_counter()
        dims = group.fourier.dims
        basis_s = time.perf_counter() - start
        for batch, c in SETTINGS:
            if group.order > 120 and batch * c > 256:                        # over 4 GB for the direct one
                continue
            direct = GroupAlgebraLinear(c, c, group, fourier=False)
            fast = GroupAlgebraLinear(c, c, group, fourier=True)
            fast.load_state_dict(direct.state_dict())
            x = torch.randn(batch, c, group.order)
            y, z = direct(x), fast(x)
            y.pow(2).sum().backward()
            z.pow(2).sum().backward()
            a, b = direct.weight.grad, fast.weight.grad
            t = [step_ms(direct, x), step_ms(fast, x)]
            width = group.fourier.forward.shape[1]
            rows.append({
                "group": name, "order": group.order, "largest_block": max(dims),
                "batch": batch, "channels": c,
                "direct_ms": round(t[0], 3), "fourier_ms": round(t[1], 3), "speed_up": round(t[0] / t[1], 1),
                "direct_temporary_mb": round(batch * c * group.order ** 2 * 4 / 1e6, 2),
                "fourier_temporary_mb": round(max(batch, c) * c * width * 4 / 1e6, 2),
                "difference_output": f"{float(((y - z).abs().max() / y.abs().max()).detach()):.0e}",
                "difference_gradient": f"{float((a - b).abs().max() / a.abs().max()):.0e}",
                "basis_s": round(basis_s, 3)})
            print(rows[-1], flush=True)
    out = Path(__file__).parent / "results" / "group_fourier_runs.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
