"""Machinery shared by the models that turn one network into a family of networks.

``CStarNet`` and ``HyperNet`` differ only in how the weights of the member at node z_k are
represented. Everything else is here: the private copy of the base network, one copy of its
buffers per node, train/eval mode, device and dtype moves, running all members at once, and
building a standalone module for one member.
"""
from __future__ import annotations

import contextlib
import copy
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
from torch.func import functional_call, vmap
from torch.nn.parameter import is_lazy
from torch.utils._pytree import tree_flatten, tree_unflatten

# PyTorch 2.1 and 2.2 cannot run the fast attention kernel for the CPU under vmap; the plain one works.
_PLAIN_ATTENTION = torch.__version__.startswith(("2.1.", "2.2."))
_SEP = "__"  # replaces "." in parameter names, which ParameterDict does not allow


class _MethodCaller(nn.Module):
    """Lets functional_call reach any method of ``base``, and reports the buffers that the call replaced.

    A buffer that is updated in place needs no report. One that is replaced (``self.buf = new``) would be
    lost, because functional_call puts the old tensor back when it returns.
    """

    def __init__(self, base: nn.Module, method: str) -> None:
        super().__init__()
        self.base = base
        self.method = method

    def forward(self, *args, **kwargs):
        before = dict(self.base.named_buffers())
        run = self.base if self.method == "forward" else getattr(self.base, self.method)
        out = run(*args, **kwargs)
        after = dict(self.base.named_buffers())
        replaced = {n: after[n].detach() for n, b in before.items()
                    if n in after and after[n] is not b and after[n].shape == b.shape}
        return out, replaced


def safe_keys(names: Sequence[str]) -> Dict[str, str]:
    """Map dotted names to distinct keys without dots ("a.b" -> "a__b", then "a__b__2", ...)."""
    out: Dict[str, str] = {}
    used = set()
    for name in names:
        key = stem = name.replace(".", _SEP)
        i = 2
        while key in used:
            key = f"{stem}{_SEP}{i}"
            i += 1
        used.add(key)
        out[name] = key
    return out


def _is_persistent(module: nn.Module, name: str) -> bool:
    owner, _, leaf = name.rpartition(".")
    return leaf not in module.get_submodule(owner)._non_persistent_buffers_set


class NetworkFamily(nn.Module):
    """A family of networks {f(.; theta(z_k))}, k = 1..l, with the architecture of ``base``.

    Subclasses implement ``size``, ``stacked_params``, ``params_at`` and ``_node_weights``.
    """

    def __init__(self, base: nn.Module, size: int, vectorize: Optional[bool] = None) -> None:
        super().__init__()
        if any(is_lazy(p) for p in base.parameters()) or any(is_lazy(b) for b in base.buffers()):
            raise ValueError("base has uninitialised lazy parameters; run one forward pass through it first")
        if not any(True for _ in base.parameters()):
            raise ValueError("base has no parameters")
        # A private copy, kept outside the module registry: its own parameters are not trained,
        # saved or returned by .parameters(), and the caller's module is never modified.
        self.__dict__["_template"] = copy.deepcopy(base)
        for m in self.template.modules():        # autograd cannot stack sparse gradients over the nodes
            if isinstance(m, (nn.Embedding, nn.EmbeddingBag)):
                m.sparse = False
        self._names: List[str] = [n for n, _ in base.named_parameters()]
        self._buffer_keys = safe_keys([n for n, _ in base.named_buffers()])
        self.node_buffers = nn.Module()          # every buffer of base, one copy per node: (l, ...)
        for name, b in base.named_buffers():
            stacked = b.detach().unsqueeze(0).repeat((size,) + (1,) * b.dim())
            self.node_buffers.register_buffer(self._buffer_keys[name], stacked,
                                              persistent=_is_persistent(base, name))
        if vectorize is None:                    # torch.func.vmap has no batching rule for RNNs
            vectorize = not any(isinstance(m, nn.RNNBase) for m in base.modules())
        self.vectorize = vectorize
        self._shared: FrozenSet[str] = frozenset()      # frozen parameters stored once for all nodes
        super().train(base.training)             # leaves the modes set inside the template alone

    # -------------------------------------------------------- to be implemented
    @property
    def size(self) -> int:
        raise NotImplementedError

    def stacked_params(self) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def _node_weights(self, z: torch.Tensor) -> torch.Tensor:
        """Non-negative weights (l,), summing to 1, that interpolate buffers at a point z."""
        raise NotImplementedError

    # -------------------------------------------------- mode, device and dtype
    @property
    def template(self) -> nn.Module:
        """The private copy of the base network that fixes the architecture."""
        return self.__dict__["_template"]

    def train(self, mode: bool = True):
        super().train(mode)
        if "_template" in self.__dict__:
            self.template.train(mode)
        return self

    def _apply(self, fn, *args, **kwargs):       # .to(), .cuda(), .double(), ...
        super()._apply(fn, *args, **kwargs)
        self.template._apply(fn, *args, **kwargs)
        return self

    # ------------------------------------------------------------------ members
    def stacked_buffers(self) -> Dict[str, torch.Tensor]:
        """Every buffer of the base network at every node, by the base module's names: (l, ...)."""
        return {n: getattr(self.node_buffers, k) for n, k in self._buffer_keys.items()}

    def buffers_at(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Buffers for the network at z: a kernel-weighted mean of the nodes' floating-point
        buffers (so running variances stay positive); other buffers come from the nearest node."""
        w = self._node_weights(z)
        out = {}
        for n, b in self.stacked_buffers().items():
            if b.is_floating_point():
                out[n] = (w.to(b) @ b.reshape(self.size, -1)).reshape(b.shape[1:])
            else:
                out[n] = b[int(w.argmax())]
        return out

    def _build(self, params: Dict[str, torch.Tensor], buffers: Dict[str, torch.Tensor]) -> nn.Module:
        m = copy.deepcopy(self.template)
        with torch.no_grad():
            own_p, own_b = dict(m.named_parameters()), dict(m.named_buffers())
            for n, v in params.items():
                own_p[n].copy_(v)
            for n, v in buffers.items():
                own_b[n].copy_(v)
        return m

    def module_at_node(self, k: int) -> nn.Module:
        """A standalone copy of the base module with the k-th node's parameters and buffers.

        It is in the same mode (train or eval) as this module.
        """
        return self._build({n: v[k].detach() for n, v in self.stacked_params().items()},
                           {n: b[k] for n, b in self.stacked_buffers().items()})

    # ----------------------------------------------------------------- forward
    def call(self, method: Union[str, Callable] = "forward", *args: Any,
             per_node: Sequence[Any] = (), **kwargs: Any) -> Any:
        """Run a method of the base module at every node.

        ``args`` and ``kwargs`` are the same for every node (data given as a constant function,
        x == x, as in the paper). Entries of ``per_node`` have a leading dimension l and give
        node k its own extra arguments, placed after ``args`` (its data, for example, or its
        base distribution's mean z_k). Returns the method's output with a leading dimension l.
        """
        if callable(method):
            method = method.__name__
        per_node = self._per_node(per_node, "per_node")
        out, replaced = self._run(method, args, per_node, kwargs,
                                  self.stacked_params(), self.stacked_buffers())
        self._keep(replaced, slice(None))
        return out

    def _per_node(self, per_node: Sequence[Any], name: str) -> Tuple:
        """Check a sequence of arguments with one entry per node in each."""
        if isinstance(per_node, (torch.Tensor, dict)):
            raise ValueError(f"{name} must be a tuple of arguments, for example {name}=(x,)")
        per_node = tuple(per_node)
        for t in tree_flatten(per_node)[0]:
            if isinstance(t, torch.Tensor) and (t.dim() == 0 or t.shape[0] != self.size):
                raise ValueError(f"{name} tensors need a leading dimension of {self.size} "
                                 f"(one entry per node), got shape {tuple(t.shape)}")
        return per_node

    def _keep(self, replaced: Dict[str, torch.Tensor], nodes: slice) -> None:
        """Store buffers that the base module replaced instead of updating them in place.

        The old tensor is left as it is, because the backward pass may still need it.
        """
        with torch.inference_mode(False), torch.no_grad():
            for n, b in replaced.items():
                stored = getattr(self.node_buffers, self._buffer_keys[n]).clone()
                stored[nodes] = b
                setattr(self.node_buffers, self._buffer_keys[n], stored)

    def _run(self, method: str, args: Tuple, per_node: Tuple, kwargs: Dict[str, Any],
             params: Dict[str, torch.Tensor],
             buffers: Dict[str, torch.Tensor]) -> Tuple[Any, Dict[str, torch.Tensor]]:
        """Run some nodes, given by their stacked parameters and buffers: outputs and replaced buffers.

        Parameters in ``self._shared`` have one value for all nodes, passed without the leading
        dimension.
        """
        target = _MethodCaller(self.template, method)
        params = {"base." + n: v[0] if n in self._shared else v for n, v in params.items()}
        buffers = {"base." + n: b for n, b in buffers.items()}

        def one(p, b, node_args):
            return functional_call(target, (p, b), args + tuple(node_args), kwargs)

        shared = {"base." + n for n in self._shared}
        if self.vectorize:
            dims = ({n: None if n in shared else 0 for n in params}, 0, 0)
            plain = (torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False)
                     if _PLAIN_ATTENTION else contextlib.nullcontext())
            with plain:
                return vmap(one, in_dims=dims, randomness="different")(params, buffers, per_node)
        return self._loop(one, params, buffers, per_node, shared)

    def _loop(self, one: Callable, params, buffers, per_node: Tuple, shared) -> Any:
        leaves, spec = tree_flatten(per_node)
        size = next(len(v) for n, v in params.items() if n not in shared)
        outs = [one({n: v if n in shared else v[k] for n, v in params.items()},
                    {n: b[k] for n, b in buffers.items()},
                    tree_unflatten([t[k] for t in leaves], spec)) for k in range(size)]
        # Older PyTorch versions leave the last node's tensors in an RNN's private weight list.
        for m in self.template.modules():
            if isinstance(m, nn.RNNBase):
                m._flat_weights = [getattr(m, n, None) for n in m._flat_weights_names]
        flat = [tree_flatten(o) for o in outs]
        return tree_unflatten([torch.stack(ts) for ts in zip(*(f[0] for f in flat))], flat[0][1])

    def forward(self, *args: Any, per_node: Sequence[Any] = (), **kwargs: Any) -> Any:
        return self.call("forward", *args, per_node=per_node, **kwargs)

    # ---------------------------------------------------------------- training
    def _check_loss(self, per_node_loss: torch.Tensor) -> None:
        if per_node_loss.shape != (self.size,):
            raise ValueError(f"expected one loss per node, shape ({self.size},), "
                             f"got {tuple(per_node_loss.shape)}")
