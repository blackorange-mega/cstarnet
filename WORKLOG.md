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

## 2026-12-21 — Session 2: Phases A, B1, B2, B3

**Phase A.** Added ROADMAP.md (phases A–E), this log, CHANGELOG, CONTRIBUTING, CITATION.cff and a
GitHub Actions workflow (Linux/Windows/macOS × Python 3.9–3.12, CPU torch).

**B1: coefficient storage.** `storage="coefficients"` keeps c ∈ R^{l×…} with θ(z_k) = (G c)_k, so θ is
exactly in V = span{k(·, z_i)} as in the paper, and `module_at(z_k)` equals node k's model. The node
gradient g is captured by a hook on G c; the update applied to c is (G+μI)^{-1}(g + λ ∫ P g), which makes
the node values move by P(g) + λ∫P(g), i.e. Eq. (4). Tests: with μ = 0 it equals values storage exactly;
one step matches the formula.

**B2: noncommutative net.** `MatrixAlgebraMLP` over d×d matrices with full, block and diagonal weight
structure; activation on diagonal entries only (Hataya & Hashimoto 2023).

*Finding (important for the paper).* Two of my first tests assumed that, in the full structure,
sub-model i's output depends on sub-model j's input. It does not: the input is diag(x_1..x_d), left
multiplication by W keeps columns apart, and the diagonal activation reads only diagonal entries, so
column i only ever sees x_i. The sub-models interact only through (a) the shared off-diagonal weights
that every column uses in the middle layers and (b) the off-diagonal penalty. In the full structure each
sub-model in effect has d times as many hidden units as in the diagonal one (parameter count 9× vs 3×
for d = 3 in our test). Any gain of NC over independent models must therefore be compared with
independent models of matched width, or it cannot be told apart from extra capacity. Tests now check
own-input dependence, overlapping gradient support (full) and disjoint support across blocks (block).

**B3: hypernetwork baseline.** `HyperNet`: θ(z) = θ_0 + g_φ(z), g_φ a tanh MLP whose last layer starts
at scale 1e-2, same `call`/`forward`/`module_at` interface as `CStarNet`. This is the natural rival
for every experiment (pFedHN, HyperRecon and similar use it).

**Tests.** 31 pass.
