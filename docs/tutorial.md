# Tutorial: sharing information between related groups

This tutorial trains one network per group (hospital, scanner, viewing plane, …) and lets the
groups share what they have in common through a C\*-algebra net. It follows
`benchmarks/medmnist_views.py`, where the groups are the three CT planes of MedMNIST's organ
datasets.

## 1. Put each group at a point z

Each group gets a node z_k in a space Z. Distances matter: groups that should share more go
closer together. With no natural geometry, put them on a line.

```python
import torch
nodes = torch.tensor([[0.0], [1.0], [2.0]])      # axial, coronal, sagittal
```

## 2. Choose how strongly the groups are coupled

The nodes interact through the projector P of kernel ridge regression. How much depends on the
kernel width γ *relative to the node spacing*, and on μ. Do not copy γ from elsewhere; set the
coupling directly and let the library find γ:

```python
from cstarnet import KernelBasis
basis = KernelBasis.with_coupling(nodes.double(), coupling=0.7, mu=0.1)
print(basis.gamma, basis.coupling())             # ~0.1, 0.70
```

`coupling()` is the largest off-diagonal entry of P over its smallest diagonal entry: 0 means
the groups train independently, values near 1 mean they are almost forced to agree. In our
MedMNIST runs the best value was high (0.9–1) with 25 images per group and about 0.7 with 100;
treat it as a hyperparameter and choose it on validation data.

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

## 5. Use the trained family

```python
model_axial = net.module_at_node(0)              # an ordinary nn.Module
model_between = net.module_at(torch.tensor([0.5]))   # interpolated (values storage: through P)
```

## 6. Compare fairly

Always report, on the same seeds:

- separate models (`KernelBasis(..., mu=0)` or `lam=0` with coupling 0);
- one pooled model trained on all groups;
- the C\*-net at the coupling chosen on validation data;
- for noncommutative nets, independent models of the same parameter count.

The benchmark scripts in `benchmarks/` do all four.
