# cstarnet

[![tests](https://github.com/blackorange-mega/cstarnet/actions/workflows/tests.yml/badge.svg)](https://github.com/blackorange-mega/cstarnet/actions/workflows/tests.yml)
[![docs](https://github.com/blackorange-mega/cstarnet/actions/workflows/docs.yml/badge.svg)](https://blackorange-mega.github.io/cstarnet/)
[![PyPI](https://img.shields.io/pypi/v/cstarnet.svg)](https://pypi.org/project/cstarnet/)
[![Python](https://img.shields.io/pypi/pyversions/cstarnet.svg)](https://pypi.org/project/cstarnet/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25507828.svg)](https://doi.org/10.5281/zenodo.25507828)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**C\*-algebra nets in PyTorch.** Neural networks whose weights live in a C\*-algebra: over the
continuous functions C(Z), one network becomes a family of networks indexed by z (a hospital, a
scanner, an acquisition setting) that share what they have in common; over d × d matrices, d
networks are coupled through the matrix product.

- **Any `torch.nn.Module`** becomes a C\*-net over C(Z) with one wrapper, trained with any PyTorch
  optimizer (Hashimoto, Wang & Matsui, [ICML 2022](https://arxiv.org/abs/2206.09513)).
- **Measure and set the coupling** between the members (`KernelBasis.coupling()`,
  `KernelBasis.with_coupling()`), the quantity that decides whether the members interact at all.
- **Noncommutative nets** over d × d matrices with full, block or diagonal structure
  (Hataya & Hashimoto, [2023](https://arxiv.org/abs/2302.01191)).
- **Baselines included**: a hypernetwork with the same interface, plus benchmark scripts with
  separate, pooled, shared-trunk and fine-tuned models.
- **Tested**: exact limits (no coupling equals independent training), 38 tests, CI on Linux,
  Windows and macOS.

## Install

```bash
pip install cstarnet
```

Requires Python 3.10+ and PyTorch 2.0+. Development version:
`pip install git+https://github.com/blackorange-mega/cstarnet`.

## Quickstart

```python
import torch
from torch import nn
from cstarnet import CStarNet, KernelBasis

nodes = torch.tensor([[0.0], [1.0], [2.0]])                  # one point z per group
basis = KernelBasis.with_coupling(nodes.double(), 0.7)        # how much the groups share
net = CStarNet(nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1)), basis)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)

x = torch.randn(3, 64, 10)                                    # each group's own data
y = torch.randn(3, 64, 1)
pred = net(per_node=(x,))                                     # (3, 64, 1)
loss = ((pred - y) ** 2).mean(dim=(1, 2))                     # one loss per group
opt.zero_grad()
net.backward(loss)                                            # C(Z)-valued gradient
opt.step()

model_for_new_group = net.module_at(torch.tensor([0.5]))      # an ordinary nn.Module
```

More: [`examples/quickstart.py`](examples/quickstart.py) (five groups with few samples each),
[`examples/noncommutative.py`](examples/noncommutative.py), and the
[tutorial](https://blackorange-mega.github.io/cstarnet/tutorial/).

## Documentation

https://blackorange-mega.github.io/cstarnet/ — tutorial, concepts (how the code maps to the
papers), API reference and benchmark results.

## Benchmarks

Scripts and per-seed results are in [`benchmarks/`](benchmarks/). In short:

| Benchmark | Finding |
| --- | --- |
| Density estimation (original Sec. 5.1) | With the original node layout the projector does not couple the nodes; no gain over independent flows |
| Noncommutative net, rotated digits | The gain over same-width networks disappears against width-matched ones |
| Abdominal CT from three planes (MedMNIST) | With real coupling, beats separate and shared-trunk models (up to +2.9 points); pooled training plus fine-tuning is stronger with very little data or a CNN |
| Continuous z (noise level) | Between training values, θ(z) beats the nearest trained model and a hypernetwork; no extrapolation |

## Citing

If you use cstarnet, please cite the software and the original paper:

```bibtex
@software{ghasedi_cstarnet,
  author    = {Ghasedi, Aria},
  title     = {cstarnet: C*-algebra nets in PyTorch},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25507828},
  url       = {https://github.com/blackorange-mega/cstarnet}
}

@inproceedings{hashimoto2022cstar,
  author    = {Hashimoto, Yuka and Wang, Zhao and Matsui, Tomoko},
  title     = {C*-algebra Net: A New Approach Generalizing Neural Network Parameters to C*-algebra},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning},
  series    = {PMLR},
  volume    = {162},
  pages     = {8523--8534},
  year      = {2022}
}
```

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md). Report bugs and ideas in
[issues](https://github.com/blackorange-mega/cstarnet/issues).

## License

MIT © 2026 Aria Ghasedi. This is an independent implementation, not the original authors' code.
