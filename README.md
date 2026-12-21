# cstarnet

[![tests](https://github.com/blackorange-mega/cstarnet/actions/workflows/tests.yml/badge.svg)](https://github.com/blackorange-mega/cstarnet/actions/workflows/tests.yml)
[![docs](https://github.com/blackorange-mega/cstarnet/actions/workflows/docs.yml/badge.svg)](https://blackorange-mega.github.io/cstarnet/)
[![PyPI](https://img.shields.io/pypi/v/cstarnet.svg)](https://pypi.org/project/cstarnet/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25507829.svg)](https://doi.org/10.5281/zenodo.25507829)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

C*-algebra nets in PyTorch: neural networks whose parameters are continuous
functions on a space Z, so that one network is a continuous family of ordinary
networks that are trained together.

This package implements

* the commutative C*-algebra net over C(Z) of
  Y. Hashimoto, Z. Wang, T. Matsui, *C\*-algebra Net: A New Approach
  Generalizing Neural Network Parameters to C\*-algebra*, ICML 2022,
  PMLR 162:8523–8534 ([arXiv:2206.09513](https://arxiv.org/abs/2206.09513));
* the noncommutative net over d×d matrices of R. Hataya, Y. Hashimoto,
  *Noncommutative C\*-algebra Net* ([arXiv:2302.01191](https://arxiv.org/abs/2302.01191));
* a hypernetwork baseline (weights as an MLP of z) with the same interface.

It is an independent implementation, not the authors' code.

## Install

```bash
pip install cstarnet          # needs torch >= 2.0
# development version:
pip install git+https://github.com/blackorange-mega/cstarnet
# or, from a clone:
pip install -e .
pip install -e ".[examples,test]"
pytest tests
```

## Thirty-second version

```python
import torch
from torch import nn
from cstarnet import CStarNet, KernelBasis

base = nn.Sequential(nn.Linear(640, 5))            # any nn.Module
nodes = torch.randn(10, 2)                          # z_1..z_l in Z
basis = KernelBasis(nodes, gamma=10.0, mu=0.1)      # V = span of Gaussians, P = kernel ridge
net = CStarNet(base, basis, lam=0.3)                # parameters now live in C(Z)

opt = torch.optim.Adam(net.parameters(), lr=1e-3)
x, y = torch.randn(32, 640), torch.randint(0, 5, (32,))
logits = net(x)                                     # (l, 32, 5): every node at once
per_node = torch.stack([nn.functional.cross_entropy(o, y) for o in logits])
opt.zero_grad()
net.backward(per_node)                              # backward + P and lambda transform
opt.step()

model_at_z = net.module_at(torch.tensor([0.3, -1.2]))   # an ordinary nn.Module at any z
```

## How it maps to the paper

| Paper | Here |
| --- | --- |
| A = C(Z), Z compact | `KernelBasis.nodes` (a finite set of points of Z) |
| V = span{v_1..v_l}, v_i(z) = exp(-gamma ‖z_i − z‖²) | `KernelBasis` (`gamma`) |
| P: kernel ridge regression with parameter mu | `KernelBasis.project`, `.evaluate`; `mu` |
| D, the measure in the integral term | `KernelBasis.weights` (default uniform) |
| f^θ of Eq. (2), evaluated at z | `CStarNet.forward` / `.call` (vmap over the nodes) |
| Eq. (4) with Adam or SGD (Remark 4.5) | `CStarNet.transform_grads` + any `torch.optim` optimizer |
| lambda of L_reg | `CStarNet(lam=...)` |
| x ≡ x (data as constant functions) | ordinary inputs to `forward`; per-node inputs via `per_node=` |

`transform_grads` replaces the per-node gradients g by
`P(g) + lam * ∫ P(g) dD`, which is the A-valued gradient of
`L_reg = L + lam · (∫ L dD) · 1_A` passed through P. With `mu = 0` and
`lam = 0` the nodes train independently (the "discrete" ensemble).

### Design choices to know

* **Two storage modes.** `storage="values"` (default) keeps each parameter's
  values at the nodes, i.e. the l models that are trained; `module_at(z)`
  evaluates P(θ) by kernel ridge regression, so with `mu > 0` `module_at(z_k)`
  is close to but not equal to node k's model (`module_at_node(k)` gives the
  node itself). `storage="coefficients"` keeps θ = Σ c_i v_i exactly in V,
  as in the paper; then `module_at(z_k)` is node k's model.
* **The integral is a quadrature over the nodes** with weights `weights`
  (default 1/l). This matches the paper's choice of D uniform on small discs
  around the nodes.
* **Buffers** (e.g. BatchNorm running statistics) are shared by all nodes in
  this version.
* **The loss must be per node**: build a tensor of shape (l,) with node k's
  loss L(θ)(z_k) and pass it to `net.backward`.

## Example: density estimation (Sec. 5.1)

`examples/density_estimation.py` re-runs the paper's first experiment at a
small scale (MAF flow, 100 training and 900 test points, nine nodes,
mu = 0.1, lam = 0.3). See RESULTS.md for the numbers this produced.

## Noncommutative net

```python
from cstarnet import MatrixAlgebraMLP
net = MatrixAlgebraMLP([64, 16, 10], d=4, structure="full")   # or "block", "diagonal"
y, offdiag = net(x)        # x: (batch, 4, 64), sub-model j's input in x[:, j]
loss = task_loss(y) + beta * offdiag
```

Each sub-model's output depends only on its own input; sub-models interact
through the shared off-diagonal weights, which also give each one d times as
many hidden units. Compare with independent models of matched width
(`structure="diagonal"` with hidden width d·h); `examples/nc_capacity.py`
does this.

## Hypernetwork baseline

```python
from cstarnet import HyperNet
net = HyperNet(base, nodes, hidden=(64,))   # theta(z) = theta_0 + g_phi(z)
out = net(x)                                # same shape as CStarNet: (l, ...)
```

## Results so far

| Experiment | Finding | Details |
| --- | --- | --- |
| Density estimation (paper's Sec. 5.1) | With the paper's settings P does not couple the nodes; no gain over 9 independent flows | `examples/results/ABLATION.md` |
| Rotated digits, NC net | Gain over same-width nets disappears against capacity-matched ones | `examples/results/NC_CAPACITY.md` |
| Organ CT, 3 planes (MedMNIST) | With real coupling, beats separate and shared-trunk models (up to +2.9 points); pooled + fine-tune is stronger with very little data or a CNN | `examples/results/MEDMNIST.md` |
| Continuous z (noise level) | Between training values, θ(z) beats the nearest trained model and a hypernetwork; no extrapolation | `examples/results/CONTINUOUS_Z.md` |

Check the coupling of your own node layout with `KernelBasis.coupling()` (near 0 means the nodes
train independently), or set it directly with `KernelBasis.with_coupling(nodes, 0.7)`.
Documentation: https://blackorange-mega.github.io/cstarnet/ (tutorial, API reference, results).

## Project documents

[ROADMAP.md](ROADMAP.md) (phases), [WORKLOG.md](WORKLOG.md) (dated research
log of every decision and result), [CHANGELOG.md](CHANGELOG.md),
[CONTRIBUTING.md](CONTRIBUTING.md), [paper/](paper/) (software-paper draft).

## Citing

If you use cstarnet, please cite it (see [CITATION.cff](CITATION.cff)) and the
original papers above.

## License

MIT © 2026 Aria Ghasedi. Faculty of Mathematics and Computer Science, Amirkabir
University of Technology; Shahid Beheshti University of Medical Sciences.
