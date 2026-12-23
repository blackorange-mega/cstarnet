"""Nets over the group C*-algebra C*(G) of a finite group G (Hataya & Hashimoto, 2023, Sec. 3.1.4).

An element of C*(G) is a function on G, stored by its |G| values, with the product

    (a . b)(g) = sum_h a(h) b(h^{-1} g).

A net whose weights live in C*(G), and whose activation acts on each value separately, is
equivariant to right translations: replacing the input x(g) by x(g h) replaces the output y(g) by
y(g h) (Remark 2 of arXiv v2). With G the symmetric group this gives permutation-equivariant
nets, and the mean over G of the output is an invariant. For the cyclic group Z/n the algebra is
isomorphic to that of the n x n circulant matrices, and the layer is a circular convolution.

Values are real here. The algebra has |G| dimensions (n! for the symmetric group on n letters),
and memory and time grow with it in any implementation.
"""
from __future__ import annotations

import math
from itertools import permutations
from typing import Callable, Optional, Sequence

import torch
from torch import nn


class FiniteGroup:
    """A finite group, given by its multiplication table.

    Args:
        table: (n, n) integer tensor with table[a, b] = index of the product a b.
        elements: optional descriptions of the elements, in the order of the table.
    """

    def __init__(self, table: torch.Tensor, elements: Optional[Sequence] = None) -> None:
        table = torch.as_tensor(table, dtype=torch.long)
        n = table.shape[0]
        want = torch.arange(n)
        if table.shape != (n, n) or n == 0:
            raise ValueError("table must be a square (n, n) tensor")
        if not (torch.equal(table.sort(0).values, want[:, None].expand(n, n))
                and torch.equal(table.sort(1).values, want.expand(n, n))):
            raise ValueError("every row and column of table must contain each element once")
        ident = [e for e in range(n) if torch.equal(table[e], want) and torch.equal(table[:, e], want)]
        if not ident:
            raise ValueError("table has no identity element")
        if any(not torch.equal(table[row], row[table]) for row in table):       # (ab)c against a(bc)
            raise ValueError("table is not associative")
        self.table = table
        self.identity = ident[0]
        self.inverse = (table == self.identity).long().argmax(1)
        self.elements = list(elements) if elements is not None else list(range(n))

    @property
    def order(self) -> int:
        return self.table.shape[0]

    @property
    def is_abelian(self) -> bool:
        return torch.equal(self.table, self.table.T)

    @classmethod
    def cyclic(cls, n: int) -> FiniteGroup:
        """The integers modulo n under addition."""
        r = torch.arange(n)
        return cls((r[:, None] + r[None]) % n)

    @classmethod
    def symmetric(cls, n: int) -> FiniteGroup:
        """All permutations of n letters; (a b)(i) = a(b(i)). ``elements`` lists them as tuples."""
        perms = list(permutations(range(n)))
        index = {p: i for i, p in enumerate(perms)}
        table = [[index[tuple(a[i] for i in b)] for b in perms] for a in perms]
        return cls(torch.tensor(table), perms)

    def __repr__(self) -> str:
        return f"FiniteGroup(order={self.order}, abelian={self.is_abelian})"


class GroupAlgebraLinear(nn.Module):
    """Affine map C*(G)^{n_in} -> C*(G)^{n_out}.

    Input and output have shape (batch, n, |G|). By default the bias is a multiple of the constant
    function on G, which keeps the layer equivariant; ``free_bias=True`` gives it one value per
    group element, as in the reference listing of the paper, and gives up exact equivariance.
    """

    quotient: torch.Tensor

    def __init__(self, n_in: int, n_out: int, group: FiniteGroup, free_bias: bool = False) -> None:
        super().__init__()
        self.n_in, self.n_out, self.group = n_in, n_out, group
        self.register_buffer("quotient", group.table[group.inverse], persistent=False)   # [h, g] = h^{-1} g
        self.weight = nn.Parameter(torch.empty(n_out, n_in, group.order))
        self.bias = nn.Parameter(torch.empty(n_out, group.order if free_bias else 1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = math.sqrt(3.0 / (self.n_in * self.group.order))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1:] != (self.n_in, self.group.order):
            raise ValueError(f"x must have shape (batch, {self.n_in}, {self.group.order}), "
                             f"got {tuple(x.shape)}")
        # kernel[o, i, k, g] is the weight with which x_i(k) enters y_o(g): w(h) for h^{-1} g = k
        return torch.einsum("oih,nihg->nog", self.weight, x[:, :, self.quotient]) + self.bias

    def extra_repr(self) -> str:
        return f"{self.n_in}, {self.n_out}, group={self.group}"


class GroupAlgebraMLP(nn.Module):
    """An MLP over C*(G).

    Args:
        sizes: layer widths, e.g. [32, 32, 32, 10].
        group: the finite group G.
        act: activation, applied to every value separately.
        free_bias: see ``GroupAlgebraLinear``.

    ``forward`` maps (batch, n_in, |G|) to (batch, n_out, |G|). Take ``.mean(-1)`` of the output
    for a prediction that is invariant to right translations.
    """

    def __init__(self, sizes: Sequence[int], group: FiniteGroup,
                 act: Callable[[torch.Tensor], torch.Tensor] = nn.functional.leaky_relu,
                 free_bias: bool = False) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("sizes needs an input and an output width")
        self.group = group
        self.act = act
        self.layers = nn.ModuleList(
            [GroupAlgebraLinear(a, b, group, free_bias) for a, b in zip(sizes[:-1], sizes[1:])])

    @staticmethod
    def orbit(x: torch.Tensor, group: FiniteGroup) -> torch.Tensor:
        """All reorderings of a set, as a function on the symmetric group.

        ``x``: (batch, n, features), a set of n items per row; ``group``: ``FiniteGroup.symmetric(n)``.
        Returns (batch, n * features, n!), whose value at g is the action g . x, item i of which is
        item g^{-1}(i) of x. Reordering the items of x translates this function from the right, so
        ``net(orbit(x, group)).mean(-1)`` does not depend on the order of the items.
        """
        perms = torch.tensor(group.elements)[group.inverse].to(x.device)       # (n!, n), g^{-1}
        if perms.dim() != 2 or perms.shape[1] != x.shape[1]:
            raise ValueError("group must be FiniteGroup.symmetric(n) with n the number of items")
        return x[:, perms].flatten(2).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.act(x)
        return x
