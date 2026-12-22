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
*max_{i≠j} |P_ij| / min_i P_ii*: 0 means the nodes train independently, values near 1 mean they are
almost forced to agree. `KernelBasis.with_coupling(nodes, c)` picks the kernel width for a target *c*.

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


## Noncommutative nets

Each sub-network's output depends only on its own input: left multiplication keeps the columns of
*diag(x_1, …, x_d)* apart, and the nonlinearity reads only diagonal entries. Sub-networks interact
by sharing the off-diagonal weights, which also gives each of them *d* times as many hidden units
as the diagonal structure. Compare with independent networks of matched width
(`structure="diagonal"`, hidden width *d·h*); `examples/noncommutative.py` shows how.
