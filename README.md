<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/blackorange-mega/cstarnet/main/docs/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/blackorange-mega/cstarnet/main/docs/assets/logo.png" alt="cstarnet logo: a star with C* inside, in a network of nodes" width="200">
  </picture>
</p>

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

- **Wrap an existing network**: `CStarNet(base, basis)` turns a `torch.nn.Module` into a C\*-net over
  C(Z), trained with any PyTorch optimizer (Hashimoto, Wang & Matsui,
  [ICML 2022](https://arxiv.org/abs/2206.09513)). See [what works](#what-works-inside-a-c-net).
- **Measure, set and choose the coupling** between the members (`KernelBasis.coupling()`,
  `KernelBasis.with_coupling()`, `KernelBasis.equidistant()`), the quantity that decides whether the members
  interact at all. `choose_coupling` estimates it from the training data, without a validation set;
  `estimate_relatedness` estimates a whole matrix when some groups are closer than others. `layer_bases` gives
  chosen layers a coupling of their own.
- **Noncommutative nets** over d × d matrices (full, block or diagonal structure) and over group
  C\*-algebras, which are permutation-equivariant for the symmetric group
  (Hataya & Hashimoto, [2023](https://arxiv.org/abs/2302.01191)); larger groups are computed through the
  group Fourier transform.
- **Kernels for function-valued data**: ridge regression between functions on a circle with spectral truncation
  kernels (Hashimoto, Hafid, Ikeda & Kadri, [JMLR 2026](https://arxiv.org/abs/2405.17823)).
- **Controls included**: a hypernetwork with the same interface, `unshared()` and
  `shared_parameter_count()` to tell interaction from architecture, and benchmark scripts with
  separate, pooled, shared-trunk, explicitly regularised and fine-tuned models.
- **Tested**: exact limits against hand-written references, on Linux, Windows and macOS, from
  PyTorch 2.0 to the current release, and on an NVIDIA GPU.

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

nodes = torch.tensor([[0.0], [1.0], [2.0]])                  # one point z per group (ordered groups)
basis = KernelBasis.with_coupling(nodes, 0.7)                 # how much the groups share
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
[`examples/noncommutative.py`](examples/noncommutative.py),
[`examples/group_algebra.py`](examples/group_algebra.py) (order-invariant predictions), and the
[tutorial](https://blackorange-mega.github.io/cstarnet/tutorial/).

## What works inside a C\*-net

| Module | Status |
| --- | --- |
| Linear, convolution, normalisation (LayerNorm, GroupNorm, BatchNorm), attention, dropout | works; BatchNorm keeps separate statistics for every node |
| LSTM, GRU, RNN | works; the nodes run one after another, because PyTorch's `vmap` does not support these modules |
| Frozen (`requires_grad=False`) and tied parameters | stay frozen and tied |
| Buffers, updated in place or replaced (`self.buf = ...`) | kept for every node, if the new value has the old shape |
| `DistributedDataParallel` | works: every process holds all nodes and a part of the batch. Call `ddp(...)` for the forward pass and `net.backward` as usual; not with `no_sync` or `backward_in_chunks` |

A net with l nodes is l trained models, by the definition in the paper, so memory and time grow with l. Two
options make the memory smaller and leave the result as it is: `net.backward_in_chunks` holds the activations of
one node at a time, and `CStarNet(..., share_frozen=True)` stores frozen parameters once. The trained parameters,
their gradients and the optimizer's state still take one copy per node.

## Documentation

https://blackorange-mega.github.io/cstarnet/ — tutorial, concepts (how the code maps to the
papers, and what the coupling does to the solution), API reference and benchmark results.

## Benchmarks

Scripts and per-seed results are in [`benchmarks/`](benchmarks/). In short:

| Benchmark | Finding |
| --- | --- |
| What the coupling does | It leaves the optima of separate training unchanged and biases training towards weights that vary smoothly with z |
| Best coupling | For linear models it is the correlation between the groups (targets without noise, or weight decay matched to it), and the training data can tell it |
| One coupling or a whole matrix | On six skin centres a matrix estimated from the training data adds 0.6 to 1.4 points over the best single coupling (kernel machine, 50 to 200 images per centre); no gain when all groups are equally related |
| Pretrained ResNet-18 on six medical centres (Fed-ISIC2019) | Better than separate networks; level with one pooled network and with a shared trunk |
| Groups with a known relatedness (CIFAR-10, PathMNIST) | The coupling chosen from the training data follows it; level with pooling on identical tasks and with separate networks on unrelated ones; a shared trunk is better when label maps differ much |
| Organ CT from three planes (MedMNIST), equal label budgets | Better than separate networks in every setting (+0.5 to +2.6 points); level with a tuned explicit penalty for an MLP with 50 or 100 images per plane; pooled training better for a CNN with 25 |
| Noncommutative net on digits | +4.5 to +8.2 points over separate networks of the same width, but a control that shares nothing gains as much |
| Noncommutative net with 40 sub-networks (MNIST and two relatives) | The published advantage appears at the published learning rates and disappears when both models use the same one; with the best rate for each, separate networks are better; sharing helps against the unshared control |
| Continuous z (noise level) | Between training values, θ(z) beats the nearest trained model and a hypernetwork; beyond them use `clamp` or `center` |
| Density estimation (original Sec. 5.1) | With the original node layout the projector does not couple the nodes; no gain over independent flows in our setting |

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

## Releases

Versions follow [Semantic Versioning](https://semver.org/); before 1.0 a minor version may change the
interface, and the [changelog](CHANGELOG.md) says how. A release is made when a fix or feature is
complete and the test suite passes on every supported platform; it is tagged on GitHub, published to
PyPI by the release workflow and archived on Zenodo.

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md). Report bugs and ideas in
[issues](https://github.com/blackorange-mega/cstarnet/issues).

## Supporting the project

cstarnet is free, MIT-licensed and maintained by [Aria Ghasedi](https://ariaghasedi.ir). Ways to help:

- **Results**: try it on data from several groups (hospitals, scanners, sites) and report what you find,
  good or bad, in an [issue](https://github.com/blackorange-mega/cstarnet/issues).
- **Research collaboration, data or computing time**: write to
  [drariaghasedi@gmail.com](mailto:drariaghasedi@gmail.com).
- **Donations**: send only the listed coin, on the listed network.

| Coin | Network | Address |
| --- | --- | --- |
| Bitcoin (BTC) | Bitcoin | `bc1qfsxcmsw34lfxsesm3ugp7sz2purey8aydnsrm4` |
| USDT | TRON (TRC20) | `TSwrRaT8gedZ53kJDGtpfmYCncfHNRqUij` |
| TRX | TRON | `TSwrRaT8gedZ53kJDGtpfmYCncfHNRqUij` |
| Gram (GRAM, formerly Toncoin) | TON | `UQA6pYq2nZhTwDcgkmhuC-X5kLpj1YeNARYw5vLnm2-lJw2x` |

Support does not influence which results are reported.

## License

MIT © 2026 Aria Ghasedi. This is an independent implementation, not the original authors' code.
