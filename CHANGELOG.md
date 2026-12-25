# Changelog

All notable changes are listed here. Format: [Keep a Changelog](https://keepachangelog.com/), versions: [SemVer](https://semver.org/).

## [0.8.0] — 2026-12-25
### Added
- Layers over a group C\*-algebra can use the group Fourier transform (`GroupAlgebraLinear(..., fourier=True)`, the default for
  groups with more than 24 elements; `FiniteGroup.fourier` holds the basis, found for any finite group). It computes the same
  product, gradients and state dicts included, up to rounding. For the symmetric group on five letters a training step was 4 to 38
  times faster; on six, with batch size 32 and 32 channels, the peak memory of the process fell from 4.7 to 0.6 GB. For very
  small groups the direct product is faster and stays the default.
- Benchmark `group_fourier.py` (`GROUP_FOURIER.md`).
### Changed
- For groups with more than 24 elements, results can differ from 0.7.1 in the last digits, and `GroupAlgebraLinear` no longer has the
  buffer `quotient`. `fourier=False` gives the earlier computation. Saved models load as before.

## [0.7.1] — 2026-12-24
### Fixed
- `choose_coupling` and `estimate_relatedness` counted q classes as q outputs, although the last one follows from the others. The
  log-likelihood was q/(q − 1) times too large: twice for two classes. The chosen coupling is unaffected; `gain` was too large by that
  factor, which matters because it is compared with a number of parameters, and the prior of `estimate_relatedness` was too weak by
  it. The images in `RELATEDNESS_MATRIX.md` were run again: averages moved by at most 0.04 points.
- `CStarNet` warns when `lam` is so large for its basis that a node's own gradient raises its own loss. Training could diverge
  without a message. It needs negative entries in P together with unequal weights or a `from_relatedness` matrix.
### Corrected
- "The best coupling is the correlation between the groups" holds for targets without noise, or with weight decay matched to the
  noise. With noise and training to a perfect fit the best coupling is smaller. The documentation now says so.
- `coupling()` was described as a number between 0 and 1. That is true for equidistant nodes; for others it can exceed 1.
- `ABLATION.md` and `DENSITY.md` called λ = 0.3 the paper's setting. In the units of `lam` the paper's value is 300; that run is added, and
  is worse.

## [0.7.0] — 2026-12-23
### Added
- `KernelBasis.from_relatedness`: a basis whose projector is proportional to any positive definite matrix, for groups of which some
  are closer to each other than others. Negative entries are allowed.
- `estimate_relatedness`: that matrix from the training data, a multi-task Gaussian process with a prior centred on the result of
  `choose_coupling`.
- Benchmark `relatedness_matrix.py` (`RELATEDNESS_MATRIX.md`).
- `CStarNet.backward_in_chunks`: forward and backward for a few nodes at a time. Same gradients; for six ResNet-18 on a CPU
  the peak memory fell from about 1.7 to 0.9 GB at the same speed.
- `CStarNet(..., share_frozen=True)`: frozen parameters are stored, and layers that depend on nothing else run, once for all nodes.
  State dicts are interchangeable with those of a net without it.
### Fixed
- `MatrixAlgebraMLP.unshared()` returned 0 as the off-diagonal penalty, so a control trained with the penalty was not penalised. It now
  returns the penalty of the shared net, column by column. The published benchmarks are not affected: `nc_sharing.py` uses no
  penalty and `nc_rates.py` has its own implementation, which penalises the control.
- `storage="coefficients"`: gradients of a step that was dropped with `zero_grad()` before `transform_grads()` leaked into the next step.
- `choose_coupling` gives a clear error for constant or non-finite features and for a single group, instead of failing inside
  `eigh` or returning 0.
- `KernelBasis`, `CStarNet` and `structure_mask` reject NaN, infinite and negative settings that they used to accept.
- Buffers that a module replaces (`self.buf = ...`) instead of updating in place keep their new value.
- `DistributedDataParallel`: gave wrong results with `storage="coefficients"`, because the gradients at the nodes were not averaged
  over the processes. The default storage already worked, against what the README said. Both are now tested against one process.
- Attention layers failed under PyTorch 2.1 and 2.2 on a CPU.
- `FiniteGroup` checks associativity with n² instead of n³ numbers: `FiniteGroup.symmetric(6)` took 6 GB.
- A tensor given as `per_node` instead of a tuple is refused with a clear message, and so is a negative `init_noise`.
### Corrected
- `COUPLING_CHOICE.md`: the class means were not added back to the scores of the kernel machine, which favours rare classes. The page now
  says so and gives the results with the means added; on skin the gain over separate models is then smaller.

## [0.6.0] — 2026-12-23
### Added
- `CStarNet(..., layer_bases=...)`: a different coupling for the layers you name, and `CStarNet.basis_of`.
- `SpectralTruncationKernel`, `FunctionalKernelRidge` and `truncated_product`: kernel ridge regression between functions
  on a circle, after Hashimoto, Hafid, Ikeda & Kadri (JMLR 2026).

## [0.5.0] — 2026-12-22
### Added
- `choose_coupling`: the coupling with the highest likelihood on the training data, without validation data or training runs.
- `KernelBasis.equidistant`: nodes for groups that have no order.
- Benchmarks `coupling_choice.py` (`COUPLING_CHOICE.md`), `fed_isic.py` (`FED_ISIC.md`), `relatedness.py` (`RELATEDNESS.md`)
  and `nc_rates.py` with `nc_forty.py` (`NC_FORTY.md`).
### Changed
- Tutorial and README: groups without an order go at equal distances, not on a line.
- The code in the README and the documentation is run by the test suite.
- Documentation: how `lam` relates to λ in Eq. (4) of the original paper, and what `storage="coefficients"` does with
  the integral term; references to Hataya & Hashimoto follow arXiv v2.

## [0.4.0] — 2026-12-22
### Fixed
- `net.eval()` and `net.train()` now reach the wrapped network. Before, dropout stayed active and
  BatchNorm stayed in training mode at test time, and `module_at` returned modules in training mode.
- BatchNorm and other modules with buffers work in training mode, with separate statistics per node.
- `net.to(device)`, `.cuda()` and `.double()` also move buffers and the modules that `module_at` builds.
- Gradient accumulation: calling `net.backward` several times per step no longer transforms the
  earlier gradients again.
- Parameters with `requires_grad=False` stay frozen at every node, and keep their value at every z.
- LSTM, GRU and RNN bases work (the nodes run in a loop; see `vectorize`).
- Parameter names that differ only by `.` against `__` no longer overwrite each other.
- `state_dict()` includes the basis (nodes, γ, μ, weights) and λ. State dicts of 0.3 still load.
- The projector is computed in double precision, whatever the dtype of the nodes; with μ = 0 it is
  exactly the identity.
- Calling the net under `torch.inference_mode()` before training no longer makes `backward` fail.
- `KernelBasis.with_coupling` works for nodes in any unit. For very small ones (below about 1e-5 apart)
  it returned a basis with the wrong coupling without a warning; coinciding nodes now raise an error.
- Bases with `nn.Embedding(sparse=True)` train; the family uses dense gradients for them.
- The wrapped module is copied, so training, moving or switching the net never changes it.
### Added
- `GroupAlgebraMLP`, `GroupAlgebraLinear` and `FiniteGroup`: nets over the group C\*-algebra of a
  finite group (Hataya & Hashimoto 2023, Sec. 3.1.4).
- `MatrixAlgebraMLP.shared_parameter_count()` and `.unshared()`, to tell interaction from architecture.
- `module_at(z, center=True)`: tends to the mean network away from the nodes instead of to zero.
- `HyperNet.backward` and `HyperNet.module_at_node`, for the same training loop as `CStarNet`.
- `CStarNet(vectorize=False)` runs the nodes one after another.
- Benchmarks: `implicit_bias.py`, `nc_sharing.py`, `medmnist_confirm.py`; two methods in
  `medmnist_views.py` (coupled fine-tuning, explicit penalty).
- Type checking (mypy) and a job with the oldest supported PyTorch in CI.
### Changed
- `init="independent"` warns about parameters it cannot re-initialise.
- `per_node` tensors must have one entry per node; other shapes raise an error.
### Corrected
- `NC_CAPACITY.md`: that experiment used one hidden layer, where the sub-models share no parameter,
  so it could not test interaction. `NC_SHARING.md` repeats it with three hidden layers and a control.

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
