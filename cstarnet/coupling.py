"""Choosing the coupling from the training data.

For linear models trained by gradient descent, a C(Z)-net whose projector P is proportional to the
covariance of the groups' parameters makes the best linear predictions (see the documentation,
"How strong should the coupling be?"). For equidistant nodes, the natural choice for groups without
an order such as hospitals, this says: the best coupling is the correlation between the groups'
parameters. That correlation can be estimated from the training data alone, by the marginal likelihood
of the Gaussian model behind the statement. No validation set and no training run is needed.
"""
from __future__ import annotations

from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import torch

COUPLINGS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


class CouplingChoice(NamedTuple):
    """Result of ``choose_coupling``."""

    coupling: float
    ridge: float
    log_likelihood: Dict[Tuple[float, float], float]


def choose_coupling(features: Optional[torch.Tensor], targets: torch.Tensor, group: torch.Tensor,
                    gram: Optional[torch.Tensor] = None, couplings: Sequence[float] = COUPLINGS,
                    ridges: Sequence[float] = RIDGES) -> CouplingChoice:
    """Coupling between equidistant nodes with the highest marginal likelihood.

    The model is linear: target = <features, theta_group> + noise, with Gaussian theta whose
    correlation between any two groups is the coupling. For a neural network, use features that
    describe the network at the start of training: the last hidden layer of a pretrained network, or
    a neural tangent kernel passed as ``gram``. The choice is then a guide, not a theorem.

    Args:
        features: (N, p), all groups' training examples stacked; None if ``gram`` is given. They are
            centred, and a constant feature is added.
        targets: (N,) class labels (an integer tensor) or (N,) / (N, q) real targets. Labels are
            one-hot encoded. Each output is centred.
        group: (N,) group index of every example.
        gram: optional (N, N) kernel matrix between the examples, used as it is.
        couplings: values to try, in [0, 1].
        ridges: values to try, positive. A ridge is relative to the mean diagonal of the kernel
            matrix and stands for the noise.

    The cost is one eigendecomposition of an N x N matrix per coupling, so subsample beyond a few
    thousand examples. Use the result as ``KernelBasis.equidistant(l, coupling)``.
    """
    y = targets
    if not y.is_floating_point():
        if y.dim() != 1:
            raise ValueError("class labels must have shape (N,)")
        y = torch.nn.functional.one_hot(y.long())
    y = y.double().reshape(len(y), -1)
    y = y - y.mean(0)
    n, q = y.shape
    if group.shape != (n,):
        raise ValueError(f"group must have shape ({n},)")
    if gram is None:
        if features is None or features.dim() != 2 or len(features) != n:
            raise ValueError(f"features must have shape ({n}, p)")
        x = features.double()
        x = x - x.mean(0)
        k = x @ x.T + x.pow(2).mean()
    else:
        if gram.shape != (n, n):
            raise ValueError(f"gram must have shape ({n}, {n})")
        k = gram.double()
    if any(not 0 <= c <= 1 for c in couplings) or any(r <= 0 for r in ridges):
        raise ValueError("couplings must be in [0, 1] and ridges positive")
    if float(y.abs().max()) == 0:
        raise ValueError("targets are constant")
    k = k / k.diagonal().mean()
    same = (group[:, None] == group[None]).to(k)
    table = {}
    for c in couplings:
        w, v = torch.linalg.eigh(k * (c + (1 - c) * same))
        proj = (v.T @ y).pow(2).sum(1)
        for r in ridges:
            e = w.clamp_min(0) + r
            # Gaussian log-likelihood with the overall scale at its maximum, constants dropped
            scale = (proj / e).sum() / (n * q)
            table[float(c), float(r)] = float(-0.5 * q * (n * scale.log() + e.log().sum()))
    c, r = max(table, key=lambda i: table[i])
    return CouplingChoice(c, r, table)
