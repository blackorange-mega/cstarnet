# Tutorial: sharing information between related groups

This tutorial trains one network per group (hospital, scanner, viewing plane, …) and lets the
groups share what they have in common through a C\*-algebra net. It follows
`benchmarks/medmnist_views.py`, where the groups are the three CT planes of MedMNIST's organ
datasets.

## 1. Put each group at a point z

Each group gets a node z_k in a space Z. Distances matter: groups that should share more go
closer together. If the groups have an order (a dose, an age, a noise level), use it:

```python
import torch
nodes = torch.tensor([[0.0], [1.0], [2.0]])      # an ordered quantity, one value per group
```

Hospitals, scanners or viewing planes have no order. Then put all groups at the same distance from each
other, with `KernelBasis.equidistant` (next step). (The CT benchmark above predates this function and has its
planes on a line.)

## 2. Choose how strongly the groups are coupled

The nodes interact through the projector P of kernel ridge regression. How much depends on the
kernel width γ *relative to the node spacing*, and on μ. Do not copy γ from elsewhere; set the
coupling directly and let the library find γ:

```python
from cstarnet import KernelBasis
basis = KernelBasis.with_coupling(nodes, coupling=0.7, mu=0.1)    # ordered groups
print(basis.gamma, basis.coupling())             # ~0.1, 0.70
unordered = KernelBasis.equidistant(3, coupling=0.7)              # groups without an order
```

`coupling()` is the largest off-diagonal entry of P over its smallest diagonal entry: 0 means
the groups train independently, values near 1 mean they are almost forced to agree. For linear
models the best value is the correlation between the groups, and `choose_coupling` estimates it from the
training data, without a validation set. For networks this is a guide; see
[Concepts](concepts.md#how-strong-should-the-coupling-be) for an example. If you have validation data, you
can also treat the coupling as a hyperparameter.

## 3. Wrap any network

```python
from torch import nn
from cstarnet import CStarNet

base = nn.Sequential(nn.Linear(784, 64), nn.LeakyReLU(), nn.Linear(64, 11))
net = CStarNet(base, basis, lam=0.0)             # one copy of `base` per node
```

## 4. Train with one loss per group

Each node sees its own group's data (`per_node=`) and contributes its own loss. `net.backward`
replaces the gradients by their C(Z)-valued version, after which any optimizer works.

```python
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
# x: (3, n, 784) images of each group, y: (3, n) labels
logits = net(per_node=(x,))                      # (3, n, 11)
loss = torch.stack([nn.functional.cross_entropy(logits[k], y[k]) for k in range(3)])
opt.zero_grad(); net.backward(loss); opt.step()
```

`net.backward` may be called several times before `opt.step()` (gradient accumulation).

If memory runs out, run the nodes in chunks. The gradients are the same, but only one node's activations are held at a time:

```python
opt.zero_grad()
losses = net.backward_in_chunks(nn.functional.cross_entropy, per_node=(x,), targets=(y,))
opt.step()
```

When most of the network is frozen, `CStarNet(..., share_frozen=True)` stores the frozen part once instead of once per node.

## 5. Use the trained family

```python
net.eval()                                       # dropout off, BatchNorm uses each node's statistics
model_axial = net.module_at_node(0)              # an ordinary nn.Module, also in eval mode
model_between = net.module_at(torch.tensor([0.5]))   # interpolated (values storage: through P)
```

Away from the nodes the basis functions vanish and θ(z) shrinks to zero. For z outside the range
of the nodes use `module_at(z, clamp=True)` (the network at the boundary) or
`module_at(z, center=True)` (tends to the mean network). Neither is a substitute for data there.

## 6. Save and load

```python
torch.save(net.state_dict(), "net.pt")           # includes the nodes, the kernel width and mu
net.load_state_dict(torch.load("net.pt"))
```

## 7. Compare fairly

Always report, on the same seeds and with the same number of labels:

- separate models (coupling 0);
- one pooled model trained on all groups;
- a shared network with one output layer per group;
- pooled training followed by fine-tuning on each group;
- an explicit penalty on the distance between the groups' weights.

If you choose the coupling on validation data, the other methods should get those labels too, for
training or for their own settings. For noncommutative nets, compare with `net.unshared()`.

`benchmarks/medmnist_confirm.py` is a worked example of such a comparison.
