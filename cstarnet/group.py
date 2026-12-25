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

Two ways to compute the product give the same result up to rounding. The direct one needs |G|^2
multiplications for every pair of an input and an output unit. The other uses that C*(G) is isomorphic
to a direct sum of matrix algebras, one for each irreducible representation: the group Fourier transform
turns the convolution into products of small blocks (``FourierBasis``).
"""
from __future__ import annotations

import math
from itertools import permutations
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
        self._fourier: Optional[FourierBasis] = None

    @property
    def order(self) -> int:
        return self.table.shape[0]

    @property
    def is_abelian(self) -> bool:
        return torch.equal(self.table, self.table.T)

    @property
    def fourier(self) -> FourierBasis:
        """The Fourier transform of the group, computed at first use and kept."""
        if self._fourier is None:
            self._fourier = FourierBasis(self)
        return self._fourier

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


class FourierBasis:
    """The group Fourier transform over the real numbers, for any finite group.

    The space of real functions on G is a direct sum of irreducible real representations. For each
    class of them this holds one orthogonal matrix representation rho, found numerically: the
    eigenspaces of a random symmetric matrix that commutes with all left translations are irreducible
    (Dixon's method). The transform a -> sum_g a(g) rho(g), one block for each class, turns the product
    of C*(G) into products of matrices.

    Attributes:
        dims: size of each block, in increasing order.
        forward: (|G|, D) matrix, D = sum of dims squared; row g holds all the rho(g), flattened.
        inverse: (D, |G|) matrix with forward @ inverse = 1.
    """

    def __init__(self, group: FiniteGroup, seed: int = 0) -> None:
        n = group.order
        gen = torch.Generator().manual_seed(seed)
        for _ in range(5):                                  # draws again only if two eigenvalues meet
            reps = self._decompose(group, gen)
            if sum(r.shape[1] ** 2 // e for r, e in reps) == n:
                break
        else:
            raise RuntimeError("could not decompose the regular representation of the group")
        reps.sort(key=lambda r: r[0].shape[1])
        self.dims: List[int] = [r.shape[1] for r, _ in reps]
        self.forward = torch.cat([r.reshape(n, -1) for r, _ in reps], 1)
        # inversion: a(g) = 1/|G| sum_rho (dim/e) tr(rho(g)^T A_rho); e = 1, 2, 4 for a rho of real,
        # complex or quaternionic type
        self.inverse = torch.cat([r.reshape(n, -1) * (r.shape[1] / (e * n)) for r, e in reps], 1).T
        self._cache: Dict[Tuple[str, torch.device, torch.dtype], torch.Tensor] = {}

    @staticmethod
    def _decompose(group: FiniteGroup, gen: torch.Generator) -> List[Tuple[torch.Tensor, int]]:
        n, table = group.order, group.table
        a = torch.randn(n, generator=gen, dtype=torch.float64)
        a = a + a[group.inverse]
        values, vectors = torch.linalg.eigh(a[table[group.inverse]])         # entry [k, h] = a(k^{-1} h)
        gaps = (values[1:] - values[:-1] > 1e-9 * values.abs().max()).nonzero()[:, 0] + 1
        found: List[Tuple[torch.Tensor, int]] = []
        seen: List[torch.Tensor] = []
        sample = torch.randperm(n, generator=gen)[:64].tolist()              # enough to tell classes apart
        for q in torch.tensor_split(vectors, gaps.tolist(), dim=1):
            chi = torch.stack([(q[table[g]] * q).sum() for g in sample])     # trace of the translation by g
            if any(torch.allclose(chi, c, atol=1e-6) for c in seen):
                continue
            seen.append(chi)
            rho = torch.stack([q[table[g]].T @ q for g in range(n)])
            e = round(float(rho.diagonal(dim1=1, dim2=2).sum(1).pow(2).sum()) / n)
            if e in (1, 2, 4):                                               # otherwise reducible
                found.append((rho, e))
        return found

    def _on(self, name: str, like: torch.Tensor) -> torch.Tensor:
        """``forward`` or ``inverse`` on the device and in the dtype of ``like`` (cached)."""
        key = (name, like.device, like.dtype)
        if key not in self._cache:
            with torch.inference_mode(False):     # an inference tensor could not be used in training later
                self._cache[key] = getattr(self, name).to(like.device, like.dtype, copy=True)
        return self._cache[key]

    def product(self, weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Matrix product over C*(G): (n_out, n_in, |G|) times (batch, n_in, |G|) -> (batch, n_out, |G|)."""
        w, z = weight @ self._on("forward", weight), x @ self._on("forward", x)
        out, start = [], 0
        for d in sorted(set(self.dims)):                                     # all blocks of one size at once
            m = self.dims.count(d)
            stop = start + m * d * d
            wb = w[..., start:stop].reshape(*w.shape[:-1], m, d, d).permute(2, 0, 3, 1, 4)
            zb = z[..., start:stop].reshape(*z.shape[:-1], m, d, d).permute(2, 1, 3, 0, 4)
            # for each of the m blocks (n_out d, n_in d) times (n_in d, batch d)
            yb = wb.flatten(3).flatten(1, 2) @ zb.flatten(3).flatten(1, 2)
            yb = yb.reshape(m, w.shape[0], d, z.shape[0], d)
            out.append(yb.permute(3, 1, 0, 2, 4).flatten(2))
            start = stop
        return torch.cat(out, -1) @ self._on("inverse", x)


class GroupAlgebraLinear(nn.Module):
    """Affine map C*(G)^{n_in} -> C*(G)^{n_out}.

    Input and output have shape (batch, n, |G|). By default the bias is a multiple of the constant
    function on G, which keeps the layer equivariant; ``free_bias=True`` gives it one value per
    group element, as in the reference listing of the paper, and gives up exact equivariance.

    ``fourier`` chooses how the product is computed, not what it is: parameters, gradients and state
    dicts are the same. ``None`` takes the Fourier transform for groups with more than 24 elements.
    """

    quotient: torch.Tensor

    def __init__(self, n_in: int, n_out: int, group: FiniteGroup, free_bias: bool = False,
                 fourier: Optional[bool] = None) -> None:
        super().__init__()
        self.n_in, self.n_out, self.group = n_in, n_out, group
        self.fourier = group.order > 24 if fourier is None else fourier
        if self.fourier:
            _ = group.fourier                   # found now, not in the first forward pass
        else:                                   # entry [h, g] = h^{-1} g
            self.register_buffer("quotient", group.table[group.inverse], persistent=False)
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
        if self.fourier:
            return self.group.fourier.product(self.weight, x) + self.bias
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
        fourier: see ``GroupAlgebraLinear``.

    ``forward`` maps (batch, n_in, |G|) to (batch, n_out, |G|). Take ``.mean(-1)`` of the output
    for a prediction that is invariant to right translations.
    """

    def __init__(self, sizes: Sequence[int], group: FiniteGroup,
                 act: Callable[[torch.Tensor], torch.Tensor] = nn.functional.leaky_relu,
                 free_bias: bool = False, fourier: Optional[bool] = None) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("sizes needs an input and an output width")
        self.group = group
        self.act = act
        self.layers = nn.ModuleList(
            [GroupAlgebraLinear(a, b, group, free_bias, fourier) for a, b in zip(sizes[:-1], sizes[1:])])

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
