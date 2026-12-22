# Governance

**Maintainers.** cstarnet is maintained by Aria Ghasedi (@blackorange-mega). New maintainers are
invited by the existing maintainers after sustained, high-quality contributions (code, reviews,
documentation or experiments), and are listed here.

**Decisions.** Day-to-day changes are made through pull requests reviewed by a maintainer
(see `.github/CODEOWNERS`). Larger changes, such as a new algebra, an API change or a change to
supported PyTorch versions, are proposed in an issue first and decided by the maintainers by
consensus; if consensus is not reached, the lead maintainer decides.

**Releases.** Versions follow Semantic Versioning. Each release is tagged on GitHub, listed in
`CHANGELOG.md`, archived on Zenodo and published to PyPI by the release workflow.

**Support.** The project is tested against the two most recent PyTorch releases and the Python
versions in the CI matrix, and is maintained for at least 12 months from each minor release.

**Research integrity.** Every reported number comes from a script in `benchmarks/` with per-seed
results in `benchmarks/results/`; corrections are stated on the result pages and in `CHANGELOG.md`.
