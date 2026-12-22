# Changelog

All notable changes are listed here. Format: [Keep a Changelog](https://keepachangelog.com/), versions: [SemVer](https://semver.org/).

## [Unreleased]
### Changed
- GitHub Actions updated (checkout v7, setup-python v7, upload-artifact v7, download-artifact v8).

## [0.3.0] — 2026-12-22
### Added
- `examples/quickstart.py` and `examples/noncommutative.py`, run in the test suite (38 tests).
- `benchmarks/README.md`; documentation pages for concepts and the changelog.
- `py.typed` marker, pre-commit configuration, Dependabot for GitHub Actions and pip.
### Changed
- Benchmark scripts and results moved from `examples/` to `benchmarks/`.
- README rewritten; design notes moved to the documentation.
- Citation uses the Zenodo concept DOI 10.5281/zenodo.25507828, which always resolves to the latest version.
### Removed
- Internal planning notes (roadmap, research log, publishing notes) from the repository.

## [0.2.0] — 2026-12-22
### Added
- Project files: CONTRIBUTING, CITATION.cff, CI on Linux/Windows/macOS × Python 3.10–3.13.
- `CStarNet(storage="coefficients")`: parameters stored as coefficients c, θ(z) = Σ c_i k(z, z_i),
  so θ lies exactly in V as in the paper; gradient step c ← c − η (G+μI)^{-1}(g + λ∫P g).
- `MatrixAlgebraMLP`, `MatrixAlgebraLinear`, `DiagonalActivation`, `structure_mask`:
  noncommutative C*-net over d×d matrices (Hataya & Hashimoto 2023) with full, block and diagonal structure.
- `HyperNet` baseline: θ(z) = θ_0 + g_φ(z), same interface as `CStarNet`.
- Ablation options in the density example (`mu`, `lam`, `gamma`, `storage`, `model`).
- `KernelBasis.coupling()` diagnostic and `KernelBasis.with_coupling()` (γ for a target coupling).
- `docs/tutorial.md`.
- Benchmarks: medical benchmark on OrganA/C/SMNIST (`medmnist_views.py`), ablation of the density
  experiment, capacity study of the noncommutative net.
- Lint (ruff) in CI.
- `CStarNet.module_at(z, clamp=True)`; warning for coefficient storage with strong coupling.
- Multi-task baselines and continuous-z benchmark.
- Documentation site, release workflow (PyPI trusted publishing), community files.
- Tests: 36 in total.
### Changed
- Python 3.10 or newer.

## [0.1.0] — 2026-12-21
### Added
- `KernelBasis`: Gaussian basis on Z, kernel-ridge projector P, quadrature over D.
- `CStarNet`: wraps any `nn.Module`; parameters as functions on Z stored by node values;
  vmap forward over nodes; gradient transform of Eq. (4); `module_at(z)`, `module_at_node(k)`.
- 14 unit tests; density-estimation example (Sec. 5.1) and its results.
