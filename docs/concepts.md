# Concepts

## C*-algebra nets in one paragraph

A C\*-algebra net replaces each real weight by an element of a C\*-algebra *A*. With
*A = C(Z)*, the continuous functions on a space *Z*, a weight is a function *θ(z)*, so the network
is a family of ordinary networks, one for every *z*. Training uses an *A*-valued gradient, which
lets the members influence each other (Hashimoto, Wang & Matsui, ICML 2022). With *A* the algebra of
*d × d* matrices, *d* networks are coupled through the matrix product (Hataya & Hashimoto, 2023).

## Coupling

The members interact through the kernel-ridge projector *P = G (G + μI)⁻¹*, where *G* is the Gram
matrix of the nodes. For small kernel overlaps its off-diagonal entries are about
*μ k(z_i, z_j) / (1 + μ)²*, so the coupling depends on the kernel width *relative to the node
spacing* and on *μ*. `KernelBasis.coupling()` reports
*max_{i≠j} |P_ij| / min_i P_ii*: 0 means the nodes train independently. For equidistant nodes it is a
correlation, and values near 1 mean that they are almost forced to agree. For other layouts it can exceed 1, because
the smallest diagonal entry may belong to another node than the largest interaction, and below 1 it is not a correlation
either: for three nodes on a line, coupling 0.7 means a correlation of 0.54 between neighbours. `KernelBasis.with_coupling(nodes, c)` picks the kernel width for a target *c*.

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
`P(g) + lam * ∫ P(g) dD`, as Eq. (4) does: the A-valued gradient of
`L_reg = L + lam · (∫ L dD) · 1_A` with P applied to every gradient of L in it. (P applied to the whole
gradient would give ∫ g dD · P(1) for the second term instead, which is not a constant function.) With `mu = 0` and
`lam = 0` the nodes train independently (the "discrete" ensemble).

Two details differ from Eq. (4) as it is printed. The equation does not multiply the integral term by the learning
rate η; the gradient of L_reg does, and so do we, which makes `lam` equal to the paper's λ/η. And with
`storage="coefficients"` the constant function 1 in that term is replaced by its projection onto V, because it does not lie in V. Neither
matters when `lam = 0`.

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
* **Buffers** (e.g. BatchNorm running statistics) are kept separately for every node.
  `module_at(z)` interpolates them with non-negative kernel weights, so variances stay positive.
* **The loss must be per node**: build a tensor of shape (l,) with node k's
  loss L(θ)(z_k) and pass it to `net.backward`.


## What the coupling does to the solution

Write P for the projector on the nodes, G for the Gram matrix and g for the per-node gradients.

**It does not move the optimum.** With μ > 0 and distinct nodes, both P and the integral term are
invertible maps, so the transformed gradient is zero exactly when every node's own gradient is
zero. The C\*-net therefore has the same stationary points as separate models. If each node's loss
is strictly convex, training to convergence gives the separate solutions, whatever the coupling
and λ. Neither P nor λ is a penalty. This is a statement about where training can stop, not that it always
gets there: with a large λ and negative entries in P (a `from_relatedness` matrix, or unequal weights) a node's own gradient can
raise its own loss. `CStarNet` warns in that case.

**It chooses among optima.** When a node has more parameters than data, many solutions fit
perfectly. For linear models trained with gradient descent and λ = 0, the C\*-net converges to the one
that minimises

> Σ_k ‖δ_k‖² + μ ‖δ‖²_H,  δ = θ − θ₀,

where ‖·‖_H is the norm of the kernel's function space, because P⁻¹ = I + μ G⁻¹. The first term is
the usual minimum-norm bias; the second prefers changes that vary smoothly with z. As the coupling
goes from 0 to 1 the solution moves from the separate models to one pooled model.

**Weight decay makes it a penalty.** With `torch.optim.SGD(..., weight_decay=d)`, training minimises
Σ_k L_k + (d/2)(Σ_k ‖θ_k‖² + μ ‖θ‖²_H): regularised multi-task learning.

`benchmarks/implicit_bias.py` checks all three statements numerically. They are exact for plain
gradient descent. Adam rescales every coordinate, so with Adam they are a guide, not a theorem.

## How strong should the coupling be?

Suppose the parameters that the groups need, minus the common start, are random with covariance B between
groups, and that the targets carry no noise. For linear models trained by gradient descent, the net whose projector P is proportional to B then
has the smallest expected test error among all choices of P. For groups without an order, such as hospitals, put the nodes at
equal distances with `KernelBasis.equidistant(l, coupling)`. P then has one value on the diagonal and one off it, and the statement
becomes: **the best coupling is the correlation between the groups' parameters.**

**With noisy targets** this changes if training goes on until the data are fitted perfectly. The best coupling is then smaller,
because coupled groups also share their noise: for five linear tasks with correlation 0.5 (20 examples and 100 features each,
signal of variance 1) it falls to about 0.45, 0.35 and 0.25 at a noise standard deviation of 0.3, 0.6 and 1, and at 1 a coupling
of 0.5 is worse than separate models. With weight decay matched to the noise, the correlation is the best value again. So with noisy labels use weight decay or early stopping, or go
below the value that `choose_coupling` returns.

`choose_coupling` estimates that correlation from the training data by maximum likelihood, without validation data and without a
training run:

```python
import torch
from cstarnet import CStarNet, KernelBasis, choose_coupling

# features: (N, p) last-layer features of a pretrained network; y: (N,) labels; group: (N,) group index
features, y = torch.randn(60, 8), torch.randint(0, 2, (60,))
group = torch.arange(3).repeat_interleave(20)
c = choose_coupling(features, y, group).coupling
net = CStarNet(torch.nn.Linear(8, 2), KernelBasis.equidistant(3, c))
```

For networks this is a guide, not a theorem, and for classes of very different frequency the choice favours plain accuracy over
balanced accuracy (see `COUPLING_CHOICE.md` in the benchmarks).

## Groups that are not equally related

One coupling treats all pairs of groups alike. Often some hospitals are close to each other and one is not. The statement above
holds for any positive definite covariance B, so P can be a whole matrix:

```python
import torch
from cstarnet import CStarNet, KernelBasis, estimate_relatedness

features, y = torch.randn(90, 8), torch.randint(0, 2, (90,))
group = torch.arange(3).repeat_interleave(30)
found = estimate_relatedness(features, y, group)
print(found.relatedness, found.gain)                   # the matrix, and its gain in log-likelihood over one coupling
net = CStarNet(torch.nn.Linear(8, 2), KernelBasis.from_relatedness(found.relatedness))
```

The estimate is a multi-task Gaussian process with a prior centred on the single coupling, so with little data it stays close to
`choose_coupling`. Use it when `gain` is well above the number of extra parameters, *l(l + 1)/2 − 2*. If the groups really are equally
related, a matrix costs a few per cent of the risk (`RELATEDNESS_MATRIX.md` in the benchmarks). `from_relatedness` also accepts a matrix you
know or assume, negative entries included, which no Gaussian kernel can give. Such a net exists at the groups only: there is no θ(z) in between.

## A different coupling per layer

One basis couples every layer in the same way. `layer_bases` changes that for the parts you name; the longest matching
name wins, and everything else keeps the main basis:

```python
import torch
from cstarnet import CStarNet, KernelBasis

base = torch.nn.Sequential(torch.nn.Linear(784, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10))
net = CStarNet(base, KernelBasis.equidistant(4, 0.99),                  # the body: nearly one network
               layer_bases={"2": KernelBasis.equidistant(4, 0.0)})     # the last layer: one per group
```

With coupling 1 in the body and 0 in the last layer this is the familiar shared network with one output layer per group;
other values lie between that and separate networks. Use it when the groups see similar inputs but need different outputs,
for example when they number their classes differently. `choose_coupling` returns one value for the whole network and
says nothing about single layers.

## Noncommutative nets

Each sub-network's output depends only on its own input: left multiplication keeps the columns of
*diag(x_1, …, x_d)* apart, and the nonlinearity reads only diagonal entries (Remark 4 of Hataya &
Hashimoto, arXiv v2). Sub-networks interact during training, through weights that several of them use. Those
are the weights *between* hidden layers only: column j of the first layer and row j of the last
belong to sub-network j alone. **With one hidden layer nothing is shared** and the net trains like
d separate ones; `MatrixAlgebraMLP.shared_parameter_count()` tells you.

The full structure also gives every sub-network extra hidden units, (d − 1) linear ones for each
nonlinear one. To see whether a gain comes from interaction or from these, compare with
`net.unshared()`, which keeps the architecture and shares nothing (`benchmarks/nc_sharing.py`).

`GroupAlgebraMLP` works over the group C\*-algebra of a finite group: weights are functions on the
group and layers are group convolutions, equivariant to translations. With
`FiniteGroup.symmetric(n)` and `GroupAlgebraMLP.orbit` it gives permutation-invariant predictions
for sets of n items; the group algebra has n! dimensions, whatever the implementation, so n must be small.

C\*(G) is isomorphic to a direct sum of matrix algebras, one for each irreducible representation of G, and the group Fourier
transform is that isomorphism. For groups with more than 24 elements the layers use it to replace the convolution by products of small
matrices (`GroupAlgebraLinear(..., fourier=...)`). Parameters and results stay the same; five items (120 permutations) become
about 20 times faster and need about 1/100 of the working memory at batch size 32 with 32 channels (`GROUP_FOURIER.md` in the benchmarks).

## When the data, not the model, depend on z

Everything above gives each group its own network. If instead each *sample* is a function on a circle (a day of
measurements, a signal over one period) and the target is one too, use the kernels of
[Hashimoto et al. (JMLR 2026)](https://arxiv.org/abs/2405.17823):

```python
import torch
from cstarnet import FunctionalKernelRidge, SpectralTruncationKernel

z = torch.arange(48) / 48 * 2 * torch.pi
x = torch.randn(200, 1) * torch.sin(z) + torch.randn(200, 1)           # 200 functions at 48 points
y = x.mean(1, keepdim=True) + x                                       # needs the average and the value at z
model = FunctionalKernelRidge(SpectralTruncationKernel(n=4, gamma=0.1), ridge=1e-4).fit(x[:150], y[:150])
error = (model.predict(x[150:]) - y[150:]).abs().mean()
```

The truncation `n` sets how far the output at z may look: `n=1` sees averages over the whole circle, `n=None` only the value
at z. Choose `n`, `gamma` and `ridge` on validation data, and compare with an ordinary
kernel on the whole function x, which is often as good. For an input that does not vary with z, such as one image given
to a group, every `n` gives the same kernel, so these kernels do not replace the coupling of `CStarNet`.
