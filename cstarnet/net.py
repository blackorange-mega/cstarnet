"""C*-algebra net over A = C(Z) (Hashimoto, Wang & Matsui, ICML 2022).

``CStarNet`` wraps a ``torch.nn.Module`` and turns each of its real parameters into an element of
C(Z), stored by its values at the l nodes of a ``KernelBasis``. Evaluated at a node z_k, the net
is the wrapped module with parameters theta(z_k), so a forward pass runs all l models at once
(with ``torch.func.vmap``).

Training follows Eq. (4) of the paper. After ``loss.backward()`` the per-node gradients g(z_k)
are replaced by

    g' = P(g) + lam * integral_Z P(g)(z) dD(z)

as in Eq. (4): the A-valued gradient of L_reg = L + lam * (integral L dz) 1_A, with every gradient of L
in it replaced by its projection P onto V. Any torch optimizer then takes the step, which gives the
SGD and Adam variants of Remark 4.5. As printed, Eq. (4) does not multiply the integral by the learning
rate eta; here it is multiplied, as the gradient of L_reg requires, so lam is the paper's lambda / eta.
With mu = 0 and lam = 0 the models train independently (the "Discrete" ensemble of Sec. 5.1.3).
"""
from __future__ import annotations

import copy
import warnings
import weakref
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils._pytree import tree_map

from ._family import NetworkFamily, safe_keys
from .basis import KernelBasis

# The DistributedDataParallel that ran a net's last forward pass. Kept outside the net, which must stay
# picklable, and weakly, because a process group must not outlive its owner.
_WRAPPERS: "weakref.WeakKeyDictionary[nn.Module, weakref.ref]" = weakref.WeakKeyDictionary()


def _reinitialise(module: nn.Module) -> None:
    before = {n: p.detach().clone() for n, p in module.named_parameters()}
    for m in module.modules():
        reset = getattr(m, "reset_parameters", None) or getattr(m, "_reset_parameters", None)
        if callable(reset):
            reset()
    with torch.no_grad():
        for n, p in module.named_parameters():
            if not p.requires_grad:              # frozen (for example pretrained) weights stay
                p.copy_(before[n])
    same = [n for n, p in module.named_parameters()
            if p.requires_grad and torch.equal(p, before[n]) and p.numel() > 1 and bool(p.std() > 0)]
    if same:
        warnings.warn(f"init='independent' could not re-initialise {same}: their modules have no "
                      "reset_parameters(), so these start equal at every node", stacklevel=4)


class CStarNet(NetworkFamily):
    """A neural network whose parameters live in C(Z).

    Args:
        base: the ordinary network f^theta. Its architecture is shared by all nodes; its
            parameter values are used for initialisation. It is copied, never modified.
            Parameters with ``requires_grad=False`` stay frozen at every node. Buffers (such as
            BatchNorm running statistics) are kept separately for every node.
        basis: the ``KernelBasis`` that fixes the nodes, the kernel, mu and D.
        lam: weight of the integral regularisation term. Eq. (4) as printed does not multiply that term
            by the learning rate; lam is its lambda divided by the learning rate. A net warns if lam is so
            large for its basis that a node's own gradient would raise its own loss; that needs negative
            entries in P together with unequal weights or a ``from_relatedness`` matrix.
        init: how the l copies start. "copy": all nodes start from base's current values (theta
            is then a constant function). "independent": each node is re-initialised with
            reset_parameters().
        init_noise: standard deviation of Gaussian noise added to each node's initial values.
        storage: "values" (default) stores each parameter by its values at the nodes, i.e. the l
            trained models. "coefficients" stores the coefficients c of theta = sum_i c_i v_i, so
            theta stays exactly in V as in the paper; the initial values are then projected by P,
            and each step updates c by (G + mu I)^{-1} (g + lam * integral P(g) 1). With
            plain SGD this is Eq. (4), except that the constant function 1 is replaced by its
            projection, because it does not lie in V. With adaptive optimizers (Adam, RMSprop)
            the per-coordinate scaling acts on c, not on the node values, so the update is no
            longer Eq. (4); with strong coupling (``basis.coupling()`` near 1) training can then
            fail. Use "values" storage with adaptive optimizers.
        vectorize: run the nodes in one ``torch.func.vmap`` call (True) or one after another
            (False). Default: True unless base contains an RNN, LSTM or GRU, which vmap does not
            support. Use False if vmap reports a missing batching rule (spectral_norm, for example).
            The loop can also be faster for small networks on a CPU.
        layer_bases: optional bases for parts of the network, so that some layers are shared between
            the nodes more than others. Keys are names of submodules or parameters of ``base``, as in
            ``base.named_parameters()``; a key covers everything below it, and the longest matching
            key wins. Parameters that no key covers use ``basis``. All bases need the same nodes and
            weights; they differ in gamma and mu, that is, in their coupling. Example, a shared body
            with a separate last layer "head"::

                CStarNet(net, KernelBasis.equidistant(4, 0.99),
                         layer_bases={"head": KernelBasis.equidistant(4, 0.0)})
        share_frozen: store parameters with ``requires_grad=False`` once instead of once per node, and
            run layers that depend on nothing else once as well. The results are the same. Use it to
            train a part of a large pretrained network. The stored tensor then has a leading dimension
            of 1, and cannot be made trainable later. State dicts are interchangeable with those of a
            net without it.
    """

    def __init__(self, base: nn.Module, basis: KernelBasis, lam: float = 0.0, init: str = "copy",
                 init_noise: float = 0.0, storage: str = "values", vectorize: Optional[bool] = None,
                 layer_bases: Optional[Mapping[str, KernelBasis]] = None,
                 share_frozen: bool = False) -> None:
        if init not in ("copy", "independent"):
            raise ValueError("init must be 'copy' or 'independent'")
        if not 0 <= lam < float("inf"):
            raise ValueError("lam must be non-negative and finite")
        if not 0 <= init_noise < float("inf"):
            raise ValueError("init_noise must be non-negative and finite")
        if storage not in ("values", "coefficients"):
            raise ValueError("storage must be 'values' or 'coefficients'")
        super().__init__(base, basis.size, vectorize)
        self.basis = basis
        self.layer_bases = self._checked(basis, layer_bases or {})
        used = {id(b): b for b in map(self.basis_of, self._names)}.values()
        if storage == "coefficients" and any(b.coupling() > 0.5 for b in used):
            warnings.warn("storage='coefficients' with strong coupling: use plain SGD, or "
                          "storage='values' with Adam (see the docstring)", stacklevel=2)
        self.storage = storage
        self.lam = float(lam)
        self._check_lam(used)
        self._captured: Dict[str, torch.Tensor] = {}
        self._keys = safe_keys(self._names)

        copies = [self.template] * basis.size
        if init == "independent":
            copies = [copy.deepcopy(self.template) for _ in range(basis.size)]
            for c in copies:
                _reinitialise(c)
        states = [dict(c.named_parameters()) for c in copies]
        self._frozen = frozenset(n for n in self._names if not states[0][n].requires_grad)
        if share_frozen and len(self._frozen) < len(self._names):
            self._shared = self._frozen
        self.node_values = nn.ParameterDict()
        for name in self._names:
            trainable = states[0][name].requires_grad
            stored = states[:1] if name in self._shared else states
            stacked = torch.stack([s[name].detach().clone() for s in stored])
            if init_noise > 0 and trainable:
                stacked = stacked + init_noise * torch.randn_like(stacked)
            if self._in_coefficients(trainable):
                stacked = self.basis_of(name).ridge_solve(stacked)       # c of P(theta_0)
            self.node_values[self._keys[name]] = nn.Parameter(stacked, requires_grad=trainable)
        self._register_state_dict_hook(self._expand_shared)

    # ------------------------------------------------------------------ access
    @property
    def size(self) -> int:
        """Number of nodes l."""
        return self.basis.size

    def _checked(self, basis: KernelBasis, layer_bases: Mapping[str, KernelBasis]) -> Dict[str, KernelBasis]:
        for key, b in layer_bases.items():
            if not any(n == key or n.startswith(key + ".") for n in self._names):
                raise ValueError(f"layer_bases: {key!r} names no parameter or submodule with parameters")
            if b._nodes.shape != basis._nodes.shape or not torch.allclose(b._nodes, basis._nodes):
                raise ValueError(f"layer_bases: the basis of {key!r} must have the same nodes as basis")
            if not torch.allclose(b._weights, basis._weights):
                raise ValueError(f"layer_bases: the basis of {key!r} must have the same weights as basis")
        return dict(layer_bases)

    def _check_lam(self, bases) -> None:
        """Warn if the integral term turns the step of a node against that node's own gradient.

        The values move by -eta M g with M = (I + lam 1 w^T) P, or P (I + lam 1 w^T P) for coefficient
        storage. If M_kk <= 0, node k climbs its own loss, and training can diverge at any learning rate.
        """
        for b in bases:
            p, w = b._projector, b._weights
            pull = w @ p                                       # what node k's gradient adds to every node
            if self.storage == "coefficients":
                pull = pull * p.sum(1)
            bad = (p.diagonal() + self.lam * pull <= 0).nonzero().flatten().tolist()
            if bad:
                limit = float((p.diagonal() / -pull)[pull < 0].min())
                warnings.warn(f"lam={self.lam:g} is too large for {b}: the gradients of nodes {bad} would "
                              f"raise their own losses, and training can diverge. Use lam below {limit:.3g}.",
                              stacklevel=3)

    def basis_of(self, name: str) -> KernelBasis:
        """The basis used for one parameter, given by its name in ``base.named_parameters()``."""
        if name not in self._names:
            raise ValueError(f"base has no parameter {name!r}")
        keys = [k for k in self.layer_bases if name == k or name.startswith(k + ".")]
        return self.layer_bases[max(keys, key=len)] if keys else self.basis

    def _in_coefficients(self, trainable: bool) -> bool:
        return self.storage == "coefficients" and trainable

    def stored(self) -> Dict[str, torch.Tensor]:
        """The stored tensors (node values or coefficients), by the base module's names: (l, ...)."""
        out: Dict[str, torch.Tensor] = {}
        for n in self._names:
            p = self.node_values[self._keys[n]]
            out[n] = p.expand(self.size, *p.shape[1:]) if n in self._shared else p
        return out

    def stacked_params(self) -> Dict[str, torch.Tensor]:
        """Node values theta(z_k) of every parameter, by the base module's names: (l, ...)."""
        out = {}
        for n, c in self.stored().items():
            if not self._in_coefficients(n not in self._frozen):
                out[n] = c
                continue
            v = self.basis_of(n).values_from_coefficients(c)
            # Gradients captured for a step that was dropped (zero_grad without transform_grads) must not
            # leak into the next one: they are void once the parameter itself has no gradient.
            if n in self._captured and (c.grad is None or not c.grad.any()):
                del self._captured[n]
            if v.requires_grad:
                v.register_hook(self._capture(n))
            out[n] = v
        return out

    def _run(self, *args, **kwargs):
        if self.storage == "coefficients" and torch.is_grad_enabled():
            ddp = getattr(DistributedDataParallel, "_active_ddp_module", None)
            if ddp is None:
                _WRAPPERS.pop(self, None)
            else:
                _WRAPPERS[self] = weakref.ref(ddp)
        return super()._run(*args, **kwargs)

    def _capture(self, name: str):
        def hook(grad):
            prev = self._captured.get(name)
            self._captured[name] = grad.detach() if prev is None else prev + grad.detach()
        return hook

    def _node_weights(self, z: torch.Tensor) -> torch.Tensor:
        return self.basis.smoothing_weights(z)

    def params_at(self, z: torch.Tensor, clamp: bool = False,
                  center: bool = False) -> Dict[str, torch.Tensor]:
        """Parameters theta(z) at one point z of Z.

        Gaussian basis functions decay away from the nodes, so theta(z) shrinks towards zero
        outside the region the nodes cover and the network degrades there. Two remedies:
        ``clamp=True`` clips each coordinate of z to the nodes' range first (extrapolation by the
        boundary); ``center=True`` applies the regression to theta minus its mean over the nodes
        and adds the mean back, so theta(z) tends to the average network instead of to zero.
        Frozen parameters keep their value at the nodes, whichever option is chosen.
        """
        if clamp:
            z = self.basis.clamp(z)
        out = {}
        for n, s in self.stored().items():
            s = s.detach()
            if n in self._frozen:
                out[n] = s[0]
                continue
            basis = self.basis_of(n)
            v = basis.values_from_coefficients(s) if self.storage == "coefficients" else s
            if center:
                mean = v.mean(0, keepdim=True)
                r = basis.evaluate(v - mean, z)
                out[n] = r + (mean[0] if r.dim() == v.dim() - 1 else mean)
            elif self.storage == "coefficients":
                out[n] = basis.evaluate_coefficients(s, z)
            else:
                out[n] = basis.evaluate(v, z)
        return out

    def module_at(self, z: torch.Tensor, clamp: bool = False, center: bool = False) -> nn.Module:
        """A standalone copy of the base module with parameters theta(z) (see ``params_at``).

        ``z`` is a single point. The module is in the same mode (train or eval) as this one.
        """
        z = self.basis.point(z)
        if clamp:
            z = self.basis.clamp(z)
        return self._build(self.params_at(z, center=center), self.buffers_at(z))

    # ---------------------------------------------------------------- training
    @torch.no_grad()
    def transform_grads(self) -> None:
        """Replace per-node gradients g by P(g) + lam * integral P(g).

        Call once between ``loss.backward()`` and ``optimizer.step()``; after several backward
        passes (gradient accumulation) call it once, at the end. ``backward`` does this for you
        and may be called any number of times per step. The loss must be the sum over nodes of
        the per-node losses L(theta)(z_k).
        """
        wrapper = _WRAPPERS[self]() if self in _WRAPPERS else None
        if self._captured and wrapper is not None:
            self._average_captured(wrapper.process_group)
        for n, p in self.stored().items():
            if p.grad is None:
                continue
            basis = self.basis_of(n)
            if self.storage == "values":
                g = basis.project(p.grad)
                if self.lam > 0:
                    g = g + self.lam * basis.integrate(g).unsqueeze(0)
                p.grad.copy_(g)
            else:
                captured = self._captured.get(n)         # dL/d theta(z_k), (l, ...)
                if captured is None:
                    continue
                target = captured
                if self.lam > 0:
                    target = target + self.lam * basis.integrate(basis.project(target)).unsqueeze(0)
                p.grad.copy_(basis.ridge_solve(target))
        self._captured.clear()

    def _average_captured(self, group) -> None:
        """Mean over the processes. DistributedDataParallel takes it for the stored coefficients only."""
        for n in self._names:                    # the same order in every process
            if n in self._captured:
                g = self._captured[n] / torch.distributed.get_world_size(group)
                torch.distributed.all_reduce(g, group=group)
                self._captured[n] = g

    def backward(self, per_node_loss: torch.Tensor, retain_graph: bool = False) -> torch.Tensor:
        """Sum per-node losses (shape (l,)), backpropagate and transform the new gradients.

        Gradients already present are kept and added to, as with ``Tensor.backward``, so gradient
        accumulation over several calls gives the transform of the summed gradient.
        """
        self._check_loss(per_node_loss)
        total = per_node_loss.sum()
        self._new_grads(lambda: total.backward(retain_graph=retain_graph))
        return total.detach()

    def _new_grads(self, fill: Callable[[], Any]) -> None:
        """Let ``fill`` write the gradients of one backward pass, transform them, add the earlier ones."""
        params = list(self.node_values.values())
        earlier = [p.grad for p in params]
        for p in params:
            p.grad = None
        self._captured.clear()
        try:
            fill()
            self.transform_grads()
        finally:
            for p, g in zip(params, earlier):
                if g is not None:
                    p.grad = g if p.grad is None else g + p.grad

    def backward_in_chunks(self, loss_fn: Callable[..., torch.Tensor], *args: Any,
                           per_node: Sequence[Any] = (), targets: Sequence[Any] = (),
                           chunk_size: int = 1, method: str = "forward", **kwargs: Any) -> torch.Tensor:
        """Forward and backward for ``chunk_size`` nodes at a time, to save memory.

        The gradients are those of ``net.backward(losses)`` after one forward pass, but only the activations
        of one chunk are held at any time. Parameters, gradients and the optimizer's state still take l
        copies. ``args``, ``per_node`` and ``kwargs`` are passed on as in ``net(...)``. For every node,
        ``loss_fn(output, *targets)`` gets that node's output and its entries of ``targets`` (each with a
        leading dimension l) and returns a scalar. Returns the l losses, detached. Example::

            losses = net.backward_in_chunks(F.cross_entropy, per_node=(x,), targets=(y,))
            opt.step()

        May be called several times before a step, as ``backward``. Not for ``DistributedDataParallel``, which
        does not see these backward passes.
        """
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        per_node, targets = self._per_node(per_node, "per_node"), self._per_node(targets, "targets")

        def part(tree, index):
            return tree_map(lambda t: t[index] if isinstance(t, torch.Tensor) else t, tree)

        values = {n: v.detach() for n, v in self.stacked_params().items()}
        buffers = self.stacked_buffers()
        grads: Dict[str, torch.Tensor] = {}
        losses: List[torch.Tensor] = []
        for start in range(0, self.size, chunk_size):
            nodes = slice(start, min(start + chunk_size, self.size))
            own = {n: v[nodes].detach().requires_grad_(n not in self._frozen) for n, v in values.items()}
            out, replaced = self._run(method, args, part(per_node, nodes), kwargs, own,
                                      {n: b[nodes] for n, b in buffers.items()})
            self._keep(replaced, nodes)
            loss = torch.stack([loss_fn(part(out, k - start), *part(targets, k))
                                for k in range(nodes.start, nodes.stop)])
            if loss.dim() != 1:
                raise ValueError("loss_fn must return a scalar for one node, "
                                 f"got shape {tuple(loss.shape[1:])}")
            loss.sum().backward()
            losses.append(loss.detach())
            for n, v in own.items():
                if v.grad is not None:
                    if n not in grads:
                        grads[n] = torch.zeros_like(values[n])
                    grads[n][nodes] = v.grad

        def fill():
            for n, g in grads.items():
                if self.storage == "coefficients":
                    self._captured[n] = g
                    g = torch.zeros_like(g)
                self.node_values[self._keys[n]].grad = g

        self._new_grads(fill)
        return torch.cat(losses)

    # ------------------------------------------------------------------ saving
    def get_extra_state(self) -> Dict[str, Any]:
        return {"basis": self.basis.state(), "lam": self.lam, "storage": self.storage,
                "layer_bases": {k: b.state() for k, b in self.layer_bases.items()}}

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        if state["storage"] != self.storage:
            raise ValueError(f"the saved net uses storage={state['storage']!r}, this one {self.storage!r}")
        saved, own = tuple(state["basis"]["nodes"].shape), tuple(self.basis.nodes.shape)
        if saved != own:
            raise ValueError(f"the saved net has nodes of shape {saved}, this one {own}")
        basis = KernelBasis.from_state(state["basis"])
        # State dicts written before version 0.6 have no layer_bases: one basis served every parameter.
        self.layer_bases = self._checked(basis, {k: KernelBasis.from_state(b)
                                                 for k, b in state.get("layer_bases", {}).items()})
        self.basis = basis
        self.lam = float(state["lam"])

    @staticmethod
    def _expand_shared(net: "CStarNet", state_dict, prefix, _) -> None:
        for n in net._shared:                    # views: torch.save writes the values once
            key = f"{prefix}node_values.{net._keys[n]}"
            state_dict[key] = state_dict[key].expand(net.size, *state_dict[key].shape[1:])

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        for n in self._shared:
            key = f"{prefix}node_values.{self._keys[n]}"
            v = state_dict.get(key)
            if v is not None and v.dim() > 0 and len(v) == self.size:
                if not torch.equal(v, v[:1].expand_as(v)):
                    raise ValueError(f"share_frozen: the saved values of {n!r} differ between the nodes")
                state_dict[key] = v[:1]
        # State dicts written before version 0.4 hold neither basis nor buffers: keep the current ones.
        old = prefix + "_extra_state" not in state_dict
        if old and any(k.startswith(prefix + "node_values.") for k in state_dict):
            state_dict[prefix + "_extra_state"] = self.get_extra_state()
            for name, b in self.stacked_buffers().items():
                if self._buffer_is_saved(name):
                    state_dict.setdefault(f"{prefix}node_buffers.{self._buffer_keys[name]}", b)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _buffer_is_saved(self, name: str) -> bool:
        return self._buffer_keys[name] not in self.node_buffers._non_persistent_buffers_set

    def extra_repr(self) -> str:
        width = "" if self.basis.gamma != self.basis.gamma else f"gamma={self.basis.gamma:.4g}, "
        return (f"base={type(self.template).__name__}, nodes={self.size}, {width}"
                f"mu={self.basis.mu:.4g}, coupling={self.basis.coupling():.3g}, lam={self.lam:.4g}, "
                f"storage={self.storage!r}" + "".join(f", coupling[{k}]={b.coupling():.3g}"
                                                      for k, b in self.layer_bases.items()))
