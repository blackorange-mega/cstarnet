"""Noncommutative C*-algebra net over d x d matrices (Hataya & Hashimoto, 2023).

The algebra is A = C^{d x d} (here real), so every weight, bias and hidden
value is a d x d matrix. Sub-model j lives on the j-th diagonal entry: its
input is placed at (j, j), its output is read from (j, j). Off-diagonal entries
of the weights couple the sub-models through the algebra's product, with no
extra regularisation term.

How the coupling works (worth knowing when reading results): weights multiply from the left, so
with diagonal inputs column j of every hidden matrix depends only on sub-model j's input; a
sub-model's prediction never uses another sub-model's data at test time (Remark 4 of arXiv v2).
The sub-models interact only during training, through parameters that several of them use:

* Column j reads column j of the first layer's weights, and output (j, j) reads row j of the last
  layer's weights. These belong to sub-model j alone. Only the layers in between are shared, so a
  net with ONE hidden layer has no shared parameter at all and trains exactly like d separate
  models (unless the off-diagonal penalty ties them). ``shared_parameter_count()`` reports this.
* Each sub-model also gets extra hidden units, the entries (c, j) with c != j of column j. They
  are linear, because the activation acts on the diagonal only. Part of any gain over the diagonal
  (commutative) net can come from them rather than from interaction. To tell the two apart,
  compare with ``unshared()``, which gives every sub-model its own copy of the full net.

Structures (the mask on every weight and bias):
    "diagonal" : commutative; the sub-models are independent.
    "block"    : groups of sub-models share information inside each group.
    "full"     : every sub-model can interact with every other.

The activation acts on the diagonal entries only, and the training loss should
add ``offdiag_weight * offdiag`` (returned by the model), which pushes the
off-diagonal entries of the output towards zero, as in the paper.

A parameter is a d x d matrix, by the definition in the paper, so memory grows as d^2.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from torch import nn


def structure_mask(d: int, structure: str = "full", blocks: Optional[Sequence[int]] = None) -> torch.Tensor:
    """0/1 mask of shape (d, d) for the chosen structure."""
    if structure == "full":
        return torch.ones(d, d)
    if structure == "diagonal":
        return torch.eye(d)
    if structure == "block":
        if blocks is None or sum(blocks) != d or min(blocks) < 1:
            raise ValueError("blocks must be given, positive and sum to d")
        m = torch.zeros(d, d)
        start = 0
        for b in blocks:
            m[start:start + b, start:start + b] = 1
            start += b
        return m
    raise ValueError("structure must be 'full', 'block' or 'diagonal'")


class MatrixAlgebraLinear(nn.Module):
    """Affine map A^{n_in} -> A^{n_out} with A = d x d matrices.

    Input and output have shape (batch, n, d, d).
    """

    mask: torch.Tensor

    def __init__(self, n_in: int, n_out: int, d: int, mask: torch.Tensor,
                 offdiag_scale: float = 1.0) -> None:
        super().__init__()
        self.n_in, self.n_out, self.d = n_in, n_out, d
        self.register_buffer("mask", mask.clone().float())
        eye = torch.eye(d)
        std_diag = 1.0 / math.sqrt(n_in)
        std_off = offdiag_scale / math.sqrt(n_in * d)
        scale = eye * std_diag + (1 - eye) * std_off
        self.weight = nn.Parameter(torch.randn(n_out, n_in, d, d) * scale)
        self.bias = nn.Parameter(torch.zeros(n_out, d, d))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = self.weight * self.mask.to(self.weight)
        b = self.bias * self.mask.to(self.bias)
        return torch.einsum("oiac,nicb->noab", w, h) + b


class DiagonalActivation(nn.Module):
    """Apply an elementwise activation to the diagonal entries only."""

    def __init__(self, act: Callable[[torch.Tensor], torch.Tensor] = nn.functional.leaky_relu) -> None:
        super().__init__()
        self.act = act

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        diag = torch.diagonal(h, dim1=-2, dim2=-1)
        return h - torch.diag_embed(diag) + torch.diag_embed(self.act(diag))


class MatrixAlgebraMLP(nn.Module):
    """d sub-models as one MLP over the d x d matrix algebra.

    Args:
        sizes: layer widths, e.g. [784, 128, 128, 10].
        d: number of sub-models.
        structure: "full", "block" or "diagonal".
        blocks: group sizes for "block" (summing to d).
        act: activation for the diagonal entries.
        offdiag_scale: relative scale of the initial off-diagonal weights.

    ``forward(x)`` takes x of shape (batch, d, n_in), where x[:, j] is
    sub-model j's input, and returns (y, offdiag): y of shape (batch, d, n_out)
    with sub-model j's output in y[:, j], and the mean square of the output's
    off-diagonal entries, to be added to the loss.
    """

    def __init__(self, sizes: Sequence[int], d: int, structure: str = "full",
                 blocks: Optional[Sequence[int]] = None,
                 act: Callable[[torch.Tensor], torch.Tensor] = nn.functional.leaky_relu,
                 offdiag_scale: float = 1.0) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("sizes needs an input and an output width")
        mask = structure_mask(d, structure, blocks)
        self.d = d
        layers: List[nn.Module] = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(MatrixAlgebraLinear(a, b, d, mask, offdiag_scale))
            if i < len(sizes) - 2:
                layers.append(DiagonalActivation(act))
        self.layers = nn.Sequential(*layers)

    @staticmethod
    def embed(x: torch.Tensor) -> torch.Tensor:
        """(batch, d, n) -> (batch, n, d, d), sub-model j's input on (j, j)."""
        return torch.diag_embed(x.transpose(1, 2))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3 or x.shape[1] != self.d:
            raise ValueError(f"x must have shape (batch, {self.d}, n_in)")
        h = self.layers(self.embed(x))                        # (batch, n_out, d, d)
        diag = torch.diagonal(h, dim1=-2, dim2=-1)            # (batch, n_out, d)
        off = h - torch.diag_embed(diag)
        n_off = self.d * (self.d - 1)
        offdiag = off.pow(2).sum(dim=(-2, -1)).mean() / max(n_off, 1)
        return diag.transpose(1, 2), offdiag

    def _column(self, x: torch.Tensor, j: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """The predictions, and the part of the off-diagonal penalty that comes from column j."""
        column = self.layers(self.embed(x))[..., j]           # (batch, n_out, d), entries (c, j)
        off = torch.cat([column[..., :j], column[..., j + 1:]], -1)
        y = column.new_zeros(len(x), self.d, column.shape[1])
        y[:, j] = column[..., j]
        return y, off.pow(2).sum(-1).mean() / max(self.d * (self.d - 1), 1)

    def parameter_count(self) -> int:
        """Trainable entries actually used (mask ones only)."""
        total = 0
        for m in self.modules():
            if isinstance(m, MatrixAlgebraLinear):
                k = int(m.mask.sum().item())
                total += m.n_out * m.n_in * k + m.n_out * k
        return total

    @torch.no_grad()
    def shared_parameter_count(self) -> int:
        """Number of trainable entries that influence the predictions of two or more sub-models.

        0 means the sub-models cannot interact through the network: always so for the diagonal
        structure and for nets with a single hidden layer. (The off-diagonal penalty, if used,
        still ties them.)
        """
        linears = [m for m in self.modules() if isinstance(m, MatrixAlgebraLinear)]
        eye = torch.eye(self.d, dtype=torch.bool)
        # alive[j] marks the entries (c, j) of column j that can be non-zero after each layer
        column = eye.clone()
        before = []
        for m in linears:
            before.append(column)
            mask = m.mask.cpu() > 0
            column = ((mask.float() @ column.float()) > 0) | mask      # product plus bias
        # needed[j] marks the entries (c, j) that output (j, j) depends on, from the last layer back
        needed, total = eye.clone(), 0
        for m, col in zip(reversed(linears), reversed(before)):
            mask = m.mask.cpu() > 0
            # entry (a, c) of a weight is used by sub-model j if (a, j) is needed and (c, j) alive
            users = torch.einsum("aj,cj->ac", needed.float(), col.float()) * mask
            bias_users = needed.float() * mask                          # entry (a, j): sub-model j only
            total += m.n_out * m.n_in * int((users > 1).sum()) + m.n_out * int((bias_users > 1).sum())
            needed = (mask.float().T @ needed.float()) > 0
        return total

    def unshared(self) -> "UnsharedMatrixAlgebraMLP":
        """The control for interaction: d copies of this net, sub-model j read from copy j."""
        return UnsharedMatrixAlgebraMLP(self)


class UnsharedMatrixAlgebraMLP(nn.Module):
    """d separate copies of a ``MatrixAlgebraMLP``; prediction j comes from copy j alone.

    Each sub-model computes the same kind of function as in the shared net, with the same
    initial values, but no parameter is used by two sub-models. A gain of the shared net over this
    one is due to interaction; a gain of this one over separate models is due to architecture.

    ``forward`` returns the predictions and the off-diagonal penalty, as the shared net does. Copy j is
    penalised for column j alone, the part of the output that sub-model j produces, so that at equal
    weights both nets have the same predictions, penalty and gradients per sub-model.
    """

    def __init__(self, net: MatrixAlgebraMLP) -> None:
        super().__init__()
        self.d = net.d
        self.copies = nn.ModuleList([copy.deepcopy(net) for _ in range(net.d)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        outs = [MatrixAlgebraMLP._column(c, x, j) for j, c in enumerate(self.copies)]    # type: ignore[arg-type]
        y = torch.stack([o[0][:, j] for j, o in enumerate(outs)], dim=1)
        return y, torch.stack([o[1] for o in outs]).sum()
