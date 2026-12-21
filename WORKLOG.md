# Work log

A dated research log: what was done, why, what came out, and where the files are.
Numbers are copied from the files named, which the code in this repository wrote.

## 2026-12-21 — Session 1: v0.1.0

**Done.** Commutative C*-algebra net over C(Z) (`cstarnet/basis.py`, `cstarnet/net.py`).
Parameters are stored by their values at l nodes; the gradient transform implements
Eq. (4) of Hashimoto et al. (2022): g → P(g) + λ ∫ P(g) dD, then any torch optimizer.

**Decisions.**
- Node-value storage (the l trained models) rather than coefficients: simplest to wrap
  any `nn.Module` with `torch.func.functional_call` + `vmap`. Consequence: with μ > 0,
  `module_at(z_k)` (which goes through P) differs from node k's model. Coefficient
  storage is planned (Phase B1).
- λ enters as a weight relative to the gradient (the gradient of L_reg), so it works
  unchanged under Adam.
- The integral over Z is quadrature at the nodes with weights 1/l, matching the paper's
  D (uniform on discs of radius 0.05 around the nodes).

**Tests.** 14 unit tests pass, including: μ = λ = 0 reproduces l independently trained
models exactly; the transform matches its formula; the two-point ridge example
(1, 3) → (1.011, 2.723).

**Experiment.** Small re-run of Sec. 5.1 (MAF, 100 train / 900 test, 5 seeds, 3000 epochs).
Results in `examples/results/RESULTS.md`. Test NLL at 3000 epochs: swiss roll —
standard 11.34 ± 3.95, discrete 3.71 ± 0.11, C*-net 3.74 ± 0.17; circles — standard
10.44 ± 3.77, discrete 3.84 ± 0.08, C*-net 3.84 ± 0.11.

**Finding.** The single flow overfits; the nine-flow methods do not. The C*-net does
not beat the discrete ensemble here, unlike the paper's Fig. 4. Open question for
Phase C1: with nodes ≥ 2 apart and γ = 10 the Gram matrix is ≈ identity, so P barely
couples the nodes; is the λ term alone enough?
