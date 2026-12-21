"""C*-algebra net over A = C(Z) (Hashimoto, Wang & Matsui, ICML 2022).

``CStarNet`` wraps any ``torch.nn.Module`` and turns each of its real parameters
into an element of C(Z), stored by its values at the l nodes of a
``KernelBasis``. Evaluated at a node z_k, the net is the wrapped module with
parameters theta(z_k), so a forward pass runs all l models at once (with
``torch.func.vmap``).

Training follows Eq. (4) of the paper. After ``loss.backward()`` the per-node
gradients g(z_k) are replaced by

    g' = P(g) + lam * integral_Z P(g)(z) dD(z)

which is the A-valued gradient of L_reg = L + lam * (integral L dz) 1_A, passed
through the projection P onto V. Any torch optimizer then takes the step, which
gives the SGD and Adam variants of Remark 4.5. With mu = 0 and lam = 0 the
models train independently (the "Discrete" ensemble of Sec. 5.1.3).
"""
from __future__ import annotations

import copy
import warnings
from typing import Callable, Dict, Sequence, Union

import torch
from torch import nn
from torch.func import functional_call, vmap

from .basis import KernelBasis

_SEP = "__"  # replaces "." in parameter names, which ParameterDict does not allow


class _MethodCaller(nn.Module):
    """Lets functional_call reach a method other than ``forward``."""

    def __init__(self, base: nn.Module, method: str) -> None:
        super().__init__()
        self.base = base
        self.method = method

    def forward(self, *args, **kwargs):
        return getattr(self.base, self.method)(*args, **kwargs)


def _reset_all(module: nn.Module) -> None:
    for m in module.modules():
        if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
            m.reset_parameters()


class CStarNet(nn.Module):
    """A neural network whose parameters live in C(Z).

    Args:
        base: the ordinary network f^theta. Its architecture is shared by all
            nodes; its parameter values are only used for initialisation.
        basis: the ``KernelBasis`` that fixes the nodes, the kernel, mu and D.
        lam: weight of the integral regularisation term (lambda in Eq. (4)).
        init: how the l copies start. "copy": all nodes start from base's
            current values (theta is then a constant function). "independent":
            each node is re-initialised with reset_parameters().
        init_noise: standard deviation of Gaussian noise added to each node's
            initial values.
        storage: "values" (default) stores each parameter by its values at the
            nodes, i.e. the l trained models. "coefficients" stores the
            coefficients c of theta = sum_i c_i v_i, so theta stays exactly in
            V as in the paper; the initial values are then projected by P, and
            each step updates c by (G + mu I)^{-1} (g + lam * integral P(g) 1).
            This reproduces Eq. (4) exactly with plain SGD. With adaptive
            optimizers (Adam, RMSprop) the per-coordinate scaling acts on c, not
            on the node values, so the update is no longer Eq. (4); with strong
            coupling (``basis.coupling()`` near 1) training can then fail. Use
            "values" storage with adaptive optimizers.
    """

    def __init__(
        self,
        base: nn.Module,
        basis: KernelBasis,
        lam: float = 0.0,
        init: str = "copy",
        init_noise: float = 0.0,
        storage: str = "values",
    ) -> None:
        super().__init__()
        if init not in ("copy", "independent"):
            raise ValueError("init must be 'copy' or 'independent'")
        if lam < 0:
            raise ValueError("lam must be non-negative")
        if storage == "coefficients" and basis.coupling() > 0.5:
            warnings.warn("storage='coefficients' with strong coupling: use plain SGD, or "
                          "storage='values' with Adam (see the docstring)", stacklevel=2)
        if storage not in ("values", "coefficients"):
            raise ValueError("storage must be 'values' or 'coefficients'")
        self.storage = storage
        self._captured: Dict[str, torch.Tensor] = {}
        self.basis = basis
        self.lam = float(lam)
        # The template is kept outside the module registry so that its own
        # parameters are not trained or returned by .parameters().
        self.__dict__["_template"] = base
        l = basis.size

        self._names = [n for n, _ in base.named_parameters()]
        if not self._names:
            raise ValueError("base has no parameters")
        if init == "copy":
            copies = [base] * l
        else:
            copies = []
            for _ in range(l):
                c = copy.deepcopy(base)
                _reset_all(c)
                copies.append(c)
        self.node_values = nn.ParameterDict()
        for name in self._names:
            stacked = torch.stack([dict(c.named_parameters())[name].detach().clone() for c in copies])
            if init_noise > 0:
                stacked = stacked + init_noise * torch.randn_like(stacked)
            if storage == "coefficients":
                stacked = basis.ridge_solve(stacked)       # c of P(theta_0)
            self.node_values[name.replace(".", _SEP)] = nn.Parameter(stacked)

    # ------------------------------------------------------------------ access
    @property
    def size(self) -> int:
        """Number of nodes l."""
        return self.basis.size

    @property
    def template(self) -> nn.Module:
        return self.__dict__["_template"]

    def stored(self) -> Dict[str, torch.Tensor]:
        """The trained tensors (node values or coefficients), by the base module's names."""
        return {n: self.node_values[n.replace(".", _SEP)] for n in self._names}

    def stacked_params(self) -> Dict[str, torch.Tensor]:
        """Node values theta(z_k) of every parameter, by the base module's names: (l, ...)."""
        stored = self.stored()
        if self.storage == "values":
            return stored
        out = {}
        for n, c in stored.items():
            v = self.basis.values_from_coefficients(c)
            if v.requires_grad:
                v.register_hook(self._capture(n))
            out[n] = v
        return out

    def _capture(self, name: str):
        def hook(grad):
            prev = self._captured.get(name)
            self._captured[name] = grad.detach() if prev is None else prev + grad.detach()
        return hook

    def params_at(self, z: torch.Tensor, clamp: bool = False) -> Dict[str, torch.Tensor]:
        """Parameters theta(z) at an arbitrary point z of Z.

        Gaussian basis functions decay away from the nodes, so theta(z) shrinks towards zero
        outside the region the nodes cover and the network degrades there. ``clamp=True``
        clips each coordinate of z to the nodes' range first (extrapolation by the boundary).
        """
        if clamp:
            nodes = self.basis.nodes
            z = torch.as_tensor(z, dtype=nodes.dtype)
            z = torch.minimum(torch.maximum(z, nodes.min(0).values), nodes.max(0).values)
        if self.storage == "coefficients":
            return {n: self.basis.evaluate_coefficients(c.detach(), z) for n, c in self.stored().items()}
        return {n: self.basis.evaluate(v.detach(), z) for n, v in self.stored().items()}

    def module_at(self, z: torch.Tensor, clamp: bool = False) -> nn.Module:
        """A standalone copy of the base module with parameters theta(z) (see ``params_at``)."""
        m = copy.deepcopy(self.template)
        with torch.no_grad():
            own = dict(m.named_parameters())
            for n, v in self.params_at(z, clamp=clamp).items():
                own[n].copy_(v)
        return m

    def module_at_node(self, k: int) -> nn.Module:
        """A standalone copy of the base module with the k-th node's parameters."""
        m = copy.deepcopy(self.template)
        with torch.no_grad():
            own = dict(m.named_parameters())
            for n, v in self.stacked_params().items():
                own[n].copy_(v[k].detach())
        return m

    # ----------------------------------------------------------------- forward
    def call(
        self,
        method: Union[str, Callable] = "forward",
        *args,
        per_node: Sequence[torch.Tensor] = (),
        **kwargs,
    ):
        """Run a method of the base module at every node at once.

        ``args`` and ``kwargs`` are the same for every node (data given as a
        constant function, x == x, as in the paper). Tensors in ``per_node``
        have a leading dimension l and give node k its own extra arguments,
        placed after ``args`` (e.g. the base distribution's mean z_k).
        Returns the method's output with a leading dimension l.
        """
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

    # ---------------------------------------------------------------- training
    @torch.no_grad()
    def transform_grads(self) -> None:
        """Replace per-node gradients g by P(g) + lam * integral P(g).

        Call between ``loss.backward()`` and ``optimizer.step()``. The loss
        must be the sum (or mean) over nodes of the per-node losses L(theta)(z_k).
        """
        if self.storage == "coefficients":
            for n, c in self.stored().items():
                g = self._captured.pop(n, None)          # dL/d theta(z_k), (l, ...)
                if g is None or c.grad is None:
                    continue
                target = g
                if self.lam > 0:
                    avg = self.basis.integrate(self.basis.project(g))
                    target = g + self.lam * avg.unsqueeze(0)
                c.grad.copy_(self.basis.ridge_solve(target))
            self._captured.clear()
            return
        for p in self.node_values.values():
            if p.grad is None:
                continue
            g = self.basis.project(p.grad)
            if self.lam > 0:
                g = g + self.lam * self.basis.integrate(g).unsqueeze(0)
            p.grad.copy_(g)

    def backward(self, per_node_loss: torch.Tensor) -> torch.Tensor:
        """Sum per-node losses (shape (l,)), backpropagate and transform grads."""
        if per_node_loss.shape != (self.size,):
            raise ValueError(f"expected per-node loss of shape ({self.size},)")
        total = per_node_loss.sum()
        total.backward()
        self.transform_grads()
        return total.detach()
