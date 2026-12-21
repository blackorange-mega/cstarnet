# Changelog

All notable changes are listed here. Format: [Keep a Changelog](https://keepachangelog.com/), versions: [SemVer](https://semver.org/).

## [Unreleased]
### Added
- Project files: ROADMAP, WORKLOG, CONTRIBUTING, CITATION.cff, CI on Linux/Windows/macOS × Python 3.9–3.12.
- `CStarNet(storage="coefficients")`: parameters stored as coefficients c, θ(z) = Σ c_i k(z, z_i),
  so θ lies exactly in V as in the paper; gradient step c ← c − η (G+μI)^{-1}(g + λ∫P g).
- `MatrixAlgebraMLP`, `MatrixAlgebraLinear`, `DiagonalActivation`, `structure_mask`:
  noncommutative C*-net over d×d matrices (Hataya & Hashimoto 2023) with full, block and diagonal structure.
- `HyperNet` baseline: θ(z) = θ_0 + g_φ(z), same interface as `CStarNet`.
- Ablation options in the density example (`mu`, `lam`, `gamma`, `storage`, `model`).
- `KernelBasis.coupling()` diagnostic and `KernelBasis.with_coupling()` (γ for a target coupling).
- `docs/tutorial.md`.
- Experiments: C3 medical benchmark on OrganA/C/SMNIST (`examples/medmnist_views.py`, `MEDMNIST.md`),
  C1 ablation (`examples/results/ABLATION.md`), C2 capacity study (`NC_CAPACITY.md`).
- Lint (ruff) in CI; JOSS paper draft in `paper/`.
- Tests: 32 in total.

## [0.1.0] — 2026-12-21
### Added
- `KernelBasis`: Gaussian basis on Z, kernel-ridge projector P, quadrature over D.
- `CStarNet`: wraps any `nn.Module`; parameters as functions on Z stored by node values;
  vmap forward over nodes; gradient transform of Eq. (4); `module_at(z)`, `module_at_node(k)`.
- 14 unit tests; density-estimation example (Sec. 5.1) and its results.
