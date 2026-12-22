"""Baselines that also make network weights a function of z.

``HyperNet`` is the standard alternative to a C*-algebra net: a small MLP maps z to all the
weights of the base network (Ha et al., 2017; used for personalised federated learning by
Shamsian et al., 2021). It has the same interface as ``CStarNet`` (``call``, ``forward``,
``module_at``, ``module_at_node``, ``backward``), so the two can be swapped in an experiment.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

from ._family import NetworkFamily


class HyperNet(NetworkFamily):
    """Weights theta(z) = theta_0 + g_phi(z), with g_phi a small MLP.

    Args:
        base: the network whose weights are generated; its current values are theta_0. It is
            copied, never modified. Parameters with ``requires_grad=False`` stay at theta_0.
        nodes: (l, dz) points at which ``forward`` evaluates the family.
        hidden: hidden widths of g_phi.
        init_scale: scale of g_phi's last layer at initialisation, so that at the start every
            theta(z) is close to theta_0.
        vectorize: as in ``CStarNet``.
    """

    nodes: torch.Tensor
    theta0: torch.Tensor

    def __init__(self, base: nn.Module, nodes: torch.Tensor, hidden: Sequence[int] = (64,),
                 init_scale: float = 1e-2, vectorize: Optional[bool] = None) -> None:
        nodes = torch.as_tensor(nodes, dtype=torch.get_default_dtype())
        if nodes.dim() == 1:
            nodes = nodes[:, None]
        super().__init__(base, nodes.shape[0], vectorize)
        self.register_buffer("nodes", nodes.clone())
        own = dict(base.named_parameters())
        self._generated = [n for n in self._names if own[n].requires_grad]
        if not self._generated:
            raise ValueError("base has no trainable parameters")
        self._shapes = [own[n].shape for n in self._generated]
        flat0 = torch.cat([own[n].detach().reshape(-1) for n in self._generated])
        self.register_buffer("theta0", flat0.clone())
        dims = [nodes.shape[1], *hidden]
        layers: List[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.Tanh()]
        last = nn.Linear(dims[-1], flat0.numel())
        with torch.no_grad():
            last.weight.mul_(init_scale)
            last.bias.zero_()
        layers.append(last)
        self.generator = nn.Sequential(*layers)

    @property
    def size(self) -> int:
        """Number of nodes l."""
        return self.nodes.shape[0]

    def _node_weights(self, z: torch.Tensor) -> torch.Tensor:
        d2 = (torch.as_tensor(z).to(self.nodes).reshape(1, -1) - self.nodes).pow(2).sum(-1)
        return nn.functional.one_hot(d2.argmin(), self.size).to(self.nodes)

    def params_at(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Parameters at points z of shape (m, dz) (or (dz,) for one): each with a leading m."""
        z = torch.as_tensor(z).to(self.nodes)
        if z.dim() < 2:
            z = z.reshape(1, -1)
        flat = self.theta0 + self.generator(z)
        frozen = dict(self.template.named_parameters())
        out, i = {}, 0
        generated = dict(zip(self._generated, self._shapes))
        for n in self._names:
            if n not in generated:
                out[n] = frozen[n].detach().expand(z.shape[0], *frozen[n].shape)
                continue
            shape = generated[n]
            out[n] = flat[:, i:i + shape.numel()].reshape(z.shape[0], *shape)
            i += shape.numel()
        return out

    def stacked_params(self) -> Dict[str, torch.Tensor]:
        """Weights at every node, by the base module's names: (l, ...)."""
        return self.params_at(self.nodes)

    def module_at(self, z: torch.Tensor) -> nn.Module:
        """A standalone copy of the base module with parameters theta(z), for one point z.

        Buffers such as BatchNorm statistics come from the nearest node.
        """
        return self._build({n: v[0].detach() for n, v in self.params_at(z).items()}, self.buffers_at(z))

    def backward(self, per_node_loss: torch.Tensor, retain_graph: bool = False) -> torch.Tensor:
        """Sum per-node losses (shape (l,)) and backpropagate; the counterpart of ``CStarNet.backward``."""
        self._check_loss(per_node_loss)
        total = per_node_loss.sum()
        total.backward(retain_graph=retain_graph)
        return total.detach()
