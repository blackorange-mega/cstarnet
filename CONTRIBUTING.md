# Contributing

Thank you for considering a contribution. Bug reports, examples, new algebras and benchmark
results are all welcome.

## Development setup

```bash
git clone https://github.com/blackorange-mega/cstarnet
cd cstarnet
pip install -e ".[dev,examples]"
pre-commit install          # runs ruff on every commit
```

## Before opening a pull request

1. Add or update tests for every change in behaviour: `pytest -q`.
2. Lint: `ruff check cstarnet tests examples benchmarks`.
3. Document public functions with docstrings (Google style); cite the equation or section of
   the paper that a function implements.
4. Add a line to `CHANGELOG.md` under *Unreleased*.
5. For a new benchmark: put the script in `benchmarks/`, write per-seed results to
   `benchmarks/results/`, and compare against separate, pooled and fine-tuned baselines on the
   same seeds.

## Reporting bugs

Open an issue with a minimal script that reproduces the problem and the versions of cstarnet,
PyTorch, Python and your operating system.
