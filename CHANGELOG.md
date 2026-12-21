# Changelog

All notable changes are listed here. Format: [Keep a Changelog](https://keepachangelog.com/), versions: [SemVer](https://semver.org/).

## [Unreleased]

## [0.1.0] — 2026-12-21
### Added
- `KernelBasis`: Gaussian basis on Z, kernel-ridge projector P, quadrature over D.
- `CStarNet`: wraps any `nn.Module`; parameters as functions on Z stored by node values;
  vmap forward over nodes; gradient transform of Eq. (4); `module_at(z)`, `module_at_node(k)`.
- 14 unit tests; density-estimation example (Sec. 5.1) and its results.
