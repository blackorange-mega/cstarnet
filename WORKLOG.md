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

## 2026-12-21 — Session 2 (cont.): D1, E1 draft, coupling diagnostic, C2

**D1.** ruff lint config and CI lint job; SPDX license string (setuptools ≥ 77); package
metadata (keywords, classifiers). `python -m build` makes a clean sdist and wheel.

**E1 draft.** `paper/paper.md` + `paper.bib` in JOSS format; author names are placeholders.
arXiv records of all seven references checked (IDs, titles, authors). `paper/research/outline.md`
holds the plan of the research paper.

**Coupling diagnostic.** `KernelBasis.coupling()` = max_{i≠j}|P_ij| / min_i P_ii. Since
P = G(G+μI)⁻¹ = I − μ(G+μI)⁻¹, the off-diagonal entries of P are about μ·k(z_i, z_j)/(1+μ)² when
the kernel values are small: coupling through P scales with μ times the kernel overlap. For three
nodes 2 apart with μ = 0.1: coupling 3.9e-19 at γ = 10 (the paper's setting), 1.7e-3 at γ = 1,
1.3e-2 at γ = 0.5, 0.10 at γ = 0.1. So even the "strong coupling" configurations of the C1
ablation (γ = 0.5) couple weakly; a γ around 0.1 would be needed for real mixing.

**C2 (results in `examples/results/NC_CAPACITY.md`).** Rotated digits, d = 4 tasks, h = 16,
10 seeds, n_train ∈ {10, 30, 100}. NC full beats same-width independent nets by +0.2 to +0.7
points, but not width-matched ones (same parameter count): differences +0.0006, −0.0009, −0.0030;
at n_train = 100 the width-matched independent nets win in 10/10 seeds. The off-diagonal penalty
(β = 0.1) changes nothing. In this setting the NC gain is a capacity effect.

**C1 (results in `examples/results/ABLATION.md`).** 9 configurations × 5 seeds on swiss roll.
No configuration is reliably better than the discrete ensemble. P only at γ = 10 is identical to
discrete (+0.002 ± 0.021), as the coupling diagnostic predicts. λ = 3 is worse in 5/5 seeds
(+0.198); the untuned hypernetwork is worse in 5/5 (+0.096). Coefficient storage matches value
storage. Conclusion for the paper: on this benchmark the interaction terms of the C*-net neither
help nor (at the paper's settings) hurt; the paper's Fig. 4 gain is not reproduced here.
Next: a benchmark where nodes should share information (few data per node, smooth dependence on z).

## 2026-12-21 — Session 2 (cont.): authorship, publishing, C3 preparation

**Authorship.** Author: Aria Ghasedi (Faculty of Mathematics and Computer Science, Amirkabir
University of Technology; Shahid Beheshti University of Medical Sciences). Repository:
github.com/blackorange-mega/cstarnet (name checked free on 2026-12-21). Filled in LICENSE,
CITATION.cff, pyproject.toml (authors, URLs), README (badges, install from GitHub, citing),
paper/paper.md. PUBLISHING.md lists the steps for GitHub, Zenodo DOI, PyPI and JOSS.

**C3 design.** zenodo.org is blocked from the compute machine, so the MedMNIST files are fetched
by the author in Chrome (record 10.5281/zenodo.10519652, MedMNIST+ v3.0). Chosen task: the same
11 organs in CT seen from three planes (OrganAMNIST, OrganCMNIST, OrganSMNIST); z = plane.
Script `examples/medmnist_views.py` compares independent, pooled, C*-net, hypernetwork, NC and
capacity-matched independent models; tested on random stand-in data only so far.

**C3 data (2026-12-21).** The author downloaded organamnist.npz, organcmnist.npz and
organsmnist.npz (28×28) from Zenodo record 10519652 (MedMNIST+ v3.0) in Chrome. MD5 sums match
the record's: 68e3f8846a6bd62f0c9bf841c0d9eacc, b9ceb9546e10131b32923c5bbeaea2b1,
9ab87b696fb54e2a387ebe992d6ed5f1. Sizes: train 34,561 / 12,975 / 13,932, test 17,778 / 8,216 /
8,827 images; 11 classes each. Because the upload link was slow, a fixed subset was drawn first on
the author's computer (rng seed 20261221; 1,500 train and 1,000 test images per plane, indices
stored in the file, `organ_small.npz`, sha256 prefix b767baa105d801a8); the full files followed.
`medmnist_views.py` reads either form. Licence: CC BY 4.0.

**C3 results (`examples/results/MEDMNIST.md`, figure `coupling_sweep.png`).**
Run 1 (subset, 5 seeds, 7 methods): at 50 images per plane the C*-net (μ = 0.1, γ = 0.1, coupling
0.68) beats separate models in 5/5 seeds (+3.3 ± 0.8 points) and the pooled model (+3.9); it also has
a higher mean than the capacity-matched independent nets and the NC net. Gains shrink to +0.6 at 150
and 500. NC again matches its capacity-matched control; the untuned hypernetwork is weakest.
Run 2 (full data, 2,000 random test images per plane per seed, 10 new seeds, coupling sweep): with no coupling the C*-net equals
separate models (|Δ| ≤ 0.0002), so the gains come from coupling. Gain grows with coupling and is
largest with least data (+2.9 at n = 25, +2.2 at 50, +1.2 at 100); the best coupling falls as data
grow, and near-total coupling hurts at n = 100. First positive result for the C*-net in this project:
the interaction helps exactly in the regime it is meant for (few samples per related group).


## 2026-12-22 — Session 3

**Correction.** The C3 coupling sweep used 2,000 random test images per plane per seed (the
script's default `n_test`), not the full test sets as MEDMNIST.md and this log first said. The
pages and the figure's method notes are corrected; the numbers do not change.

**C3 Run 3 (validation-chosen coupling, MLP, 10 seeds).** +1.8 / +1.1 / +0.9 points over separate
models at n = 25 / 50 / 100 (9/10, 8/10, 7/10 wins); over pooled +0.6 (7/10), +3.6 (10/10), +4.8
(10/10). Smaller than the hindsight optimum (+2.5 at n = 25) because tiny validation sets pick γ noisily.

**C3 Run 4 (CNN, 5 seeds).** All couplings beat separate models; more coupling, more gain. At n = 25
the pooled CNN is best (+4.9 over separate vs +2.4 for the validation-chosen C*-net); at n = 100 the
validation-chosen C*-net beats separate (+2.3, 5/5) and pooled (+0.5 ± 0.5, 4/5). Lesson: the C*-net is
a dial between separate and pooled; always report pooled and extend the grid towards coupling 1.
Next for the paper: multi-task baselines (shared trunk + heads; pooled + fine-tune) and a continuous-z
experiment with unseen z.

**Library (Session 3).** `KernelBasis.with_coupling()`; tutorial; documentation site (mkdocs,
API reference, results page, Pages workflow); state_dict round-trip test; 35 tests.

*Finding: coefficient storage and Adam.* While preparing C4, the C*-net with
`storage="coefficients"`, Adam and coupling 0.7 trained to near-chance accuracy, while value
storage trained normally (400 steps, n = 25: about 0.43 vs 0.09 at z = 0.5). Adam's per-coordinate
scaling acts on the coefficients c, so the update is no longer Eq. (4); with strong coupling
(ill-conditioned G + μI) it fails. The C1 coefficient run used γ = 10 (no coupling), so it was not
affected. Documented in `CStarNet`, with a warning when coupling > 0.5; Adam should be used with
value storage. Exact with plain SGD.

**Runs started.** Multi-task baselines (shared trunk with per-plane heads; pooled training then
per-plane fine-tuning) for MLP (seeds 200–209, same draws as Run 3) and CNN (200–204), the CNN at
the strongest coupling (γ = 0.01), and C4: continuous z (noise level as a dose stand-in, OrganAMNIST,
5 training nodes, test at 4 unseen levels between nodes and 1 beyond).

**Results (Session 3, cont.).**
- C3 Run 5 (MLP multi-task baselines): validation-chosen C*-net beats shared trunk at every n;
  pooled + fine-tune wins at n = 25 (C* −1.3, 1/10), C* ahead at 50 (+0.6, 6/10) and 100 (+1.2, 8/10).
- C3 Run 6 (CNN): C* beats separate and shared trunk (+2.4 to +3.6); pooled + fine-tune best at
  n = 100 (C* −1.0, 0/5), pooled best at n = 25. Idea: initialise the C*-net from a pooled model.
- C4 (continuous z): θ(z) between training levels beats the nearest node (+1.9 / +0.9), separate
  models and the hypernetwork; fails beyond the range (Gaussian decay) → `module_at(..., clamp=True)`;
  pooled best or tied (noise is a nuisance variable).
- Repository published at github.com/blackorange-mega/cstarnet (all commits authored by Aria Ghasedi),
  docs live at blackorange-mega.github.io/cstarnet, CI moved to Python 3.10–3.13, v0.2.0 prepared
  with a PyPI trusted-publishing workflow, governance and community files.

**Release v0.2.0 (2026-12-22).** GitHub release published; the release workflow uploaded it to PyPI (`pip install cstarnet`) by trusted publishing; Zenodo archived it with DOI 10.5281/zenodo.25507829. CI reduced to one macOS job after macOS runners were not acquired.

**Repository layout (2026-12-22).** Paper drafts (research paper, software paper, submission notes) moved out of the public repository at the author's request and kept privately; the `paper/` folder was removed from the whole Git history. Mentions of `paper/` above refer to those private drafts.
