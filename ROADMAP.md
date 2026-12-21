# Roadmap to cstarnet 1.0 and the accompanying paper

Each phase ends with passing tests, a WORKLOG entry and a git tag.

## Phase A — Project infrastructure (v0.1.x)
- [x] Git history, `.gitignore`
- [x] ROADMAP, WORKLOG (research log), CHANGELOG, CONTRIBUTING, CITATION.cff
- [x] Continuous integration (GitHub Actions: tests on Linux/Windows/macOS, Python 3.9–3.12)

## Phase B — Library features (v0.2)
- [x] B1 Coefficient storage: θ kept exactly in V = span{v_1..v_l}, as in the paper
- [x] B2 Noncommutative matrix-algebra net (Hataya & Hashimoto 2023): full, block-diagonal, diagonal
- [x] B3 Hypernetwork baseline (weights as an MLP of z) for fair comparisons
- [ ] B4 Per-node buffers (BatchNorm), mixed precision, GPU tests
- [ ] B5 Group C*-algebra layers (permutation-equivariant, Hataya & Hashimoto 2023 Sec. 3.3)

## Phase C — Experiments for the paper (v0.3)
- [x] C1 Ablation of the two interaction mechanisms (P and lambda) on density estimation
- [x] C2 Noncommutative net vs same-width and capacity-matched independent nets (rotated digits)
- [x] C3 Medical benchmark: multi-site / covariate-indexed task with few samples per group
      (candidate: MedMNIST subsets with z = acquisition or site descriptor), against
      one model, one model per group, hypernetwork, C*-net
- [x] C4 Continuous z and unseen z (noise level as a dose stand-in, OrganAMNIST)
- [ ] C4b Few-shot (Sec. 5.2) on LEO embeddings, if the embeddings can be obtained
- [ ] C5 Cost table: time and memory vs l (CPU and GPU)

## Phase D — Documentation and release (v1.0)
- [ ] D1 API reference (docstrings → Sphinx or MkDocs), tutorials as notebooks
- [ ] D2 Type hints checked, lint (ruff), coverage report
- [ ] D3 PyPI release, Zenodo DOI for the software
- [ ] D4 GitHub repository: README badges, issue templates, release notes

## Phase E — Paper
- [ ] E1 Software paper (JOSS): summary, statement of need, functionality, examples
- [ ] E2 Research paper: what the C*-net adds over ensembles and hypernetworks on
      small, structured (e.g. medical) data; ablations of the interaction mechanisms;
      reproducibility package from this repository
