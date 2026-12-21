"""Baselines that also make network weights a function of z.

``HyperNet`` is the standard alternative to a C*-algebra net: a small MLP maps
z to all the weights of the base network (Ha et al., 2017; used for
personalised federated learning by Shamsian et al., 2021). It has the same
interface as ``CStarNet`` (``call``, ``forward``, ``module_at``), so the two
can be swapped in an experiment.
"""
from __future__ import annotations

import copy
from typing import Callable, Dict, Sequence, Union

import torch
from torch import nn
from torch.func import functional_call, vmap


class HyperNet(nn.Module):
    """Weights theta(z) = theta_0 + g_phi(z), with g_phi a small MLP.

    Args:
        base: the network whose weights are generated; its current values are theta_0.
        nodes: (l, dz) points at which ``forward`` evaluates the family.
        hidden: hidden widths of g_phi.
        init_scale: scale of g_phi's last layer at initialisation, so that at the
            start every theta(z) is close to theta_0.
    """

    def __init__(self, base: nn.Module, nodes: torch.Tensor, hidden: Sequence[int] = (64,),
                 init_scale: float = 1e-2) -> None:
        super().__init__()
        self.__dict__["_template"] = base
        nodes = torch.as_tensor(nodes, dtype=torch.get_default_dtype())
        if nodes.dim() == 1:
            nodes = nodes[:, None]
        self.register_buffer("nodes", nodes)
        self._names = [n for n, _ in base.named_parameters()]
        self._shapes = [p.shape for _, p in base.named_parameters()]
        self._sizes = [p.numel() for _, p in base.named_parameters()]
        flat0 = torch.cat([p.detach().reshape(-1) for _, p in base.named_parameters()])
        self.register_buffer("theta0", flat0.clone())
        dims = [nodes.shape[1], *hidden]
        layers = []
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
        return self.nodes.shape[0]

    @property
    def template(self) -> nn.Module:
        return self.__dict__["_template"]

    def _unflatten(self, flat: torch.Tensor) -> Dict[str, torch.Tensor]:
        out, i = {}, 0
        for n, shape, k in zip(self._names, self._shapes, self._sizes):
            out[n] = flat[..., i:i + k].reshape(flat.shape[:-1] + tuple(shape))
            i += k
        return out

    def params_at(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = torch.as_tensor(z, dtype=self.nodes.dtype)
        if z.dim() == 1:
            z = z[None]
        flat = self.theta0 + self.generator(z)
        return self._unflatten(flat)

    def stacked_params(self) -> Dict[str, torch.Tensor]:
        return self.params_at(self.nodes)

    def module_at(self, z: torch.Tensor) -> nn.Module:
        m = copy.deepcopy(self.template)
        with torch.no_grad():
            own = dict(m.named_parameters())
            for n, v in self.params_at(z).items():
                own[n].copy_(v[0])
        return m

    def call(self, method: Union[str, Callable] = "forward", *args,
             per_node: Sequence[torch.Tensor] = (), **kwargs):
        from .net import _MethodCaller
        target = self.template if method == "forward" else _MethodCaller(self.template, method)
        prefix = "" if method == "forward" else "base."
        buffers = {prefix + n: b for n, b in self.template.named_buffers()}

        def one(params, *node_args):
            p = {prefix + n: v for n, v in params.items()}
            return functional_call(target, (p, buffers), args + tuple(node_args), kwargs)

        in_dims = (0,) + (0,) * len(per_node)
        return vmap(one, in_dims=in_dims, randomness="different")(self.stacked_params(), *per_node)

    def forward(self, *args, per_node: Sequence[torch.Tensor] = (), **kwargs):
        return self.call("forward", *args, per_node=per_node, **kwargs)
