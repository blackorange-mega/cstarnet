# cstarnet

C*-algebra nets in PyTorch: neural networks whose parameters are continuous
functions on a space Z, so that one network is a continuous family of ordinary
networks that are trained together.

This package implements the commutative C*-algebra net of

> Y. Hashimoto, Z. Wang, T. Matsui. *C\*-algebra Net: A New Approach
> Generalizing Neural Network Parameters to C\*-algebra.* ICML 2022,
> PMLR 162:8523–8534. https://doi.org/10.48550/arxiv.2206.09513

It is an independent implementation, not the authors' code.

## Install

```bash
pip install -e .            # needs torch >= 2.0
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

* **Parameters are stored by their values at the nodes**, i.e. the l models
  that are actually trained. `module_at(z)` evaluates P(θ) at a new point by
  kernel ridge regression. With `mu > 0`, P shrinks values, so
  `module_at(z_k)` is close to but not equal to node k's model; use
  `module_at_node(k)` for the trained node itself.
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

## Roadmap

- [x] Commutative C(Z) net with kernel-ridge projection (v0.1)
- [ ] Few-shot experiment of Sec. 5.2 on top of LEO embeddings
- [ ] Coefficient storage (θ kept exactly in V) as an alternative to node values
- [ ] Noncommutative matrix-algebra net (Hataya & Hashimoto 2023)
- [ ] Group C*-algebra layers
- [ ] Per-node buffers, mixed precision, multi-GPU
- [ ] Documentation site and tutorials

## License

MIT.
