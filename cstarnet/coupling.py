"""Choosing the coupling from the training data.

For linear models trained by gradient descent on targets without noise, a C(Z)-net whose projector P is
proportional to the covariance of the groups' parameters makes the best linear predictions (see the
documentation, "How strong should the coupling be?", also for what changes with noise). For equidistant
nodes, the natural choice for groups without an order such as hospitals, this says: the best coupling is
the correlation between the groups' parameters. That correlation can be estimated from the training data
alone, by the marginal likelihood of the Gaussian model behind the statement. No validation set
and no training run is needed.

``choose_coupling`` estimates one correlation for all pairs. ``estimate_relatedness`` estimates the whole
matrix, for groups of which some are closer to each other than others.
"""
from __future__ import annotations

import math
from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import torch

COUPLINGS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


class CouplingChoice(NamedTuple):
    """Result of ``choose_coupling``."""

    coupling: float
    ridge: float
    log_likelihood: Dict[Tuple[float, float], float]


def _prepare(features: Optional[torch.Tensor], targets: torch.Tensor, group: torch.Tensor,
             gram: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Checked and centred targets (N, q), the scaled kernel matrix and the matrix of equal groups."""
    if targets.device.type == "mps":                          # Apple GPUs have no double precision
        features, gram = (None if t is None else t.cpu() for t in (features, gram))
        targets = targets.cpu()
    y, group = targets, group.to(targets.device)
    if not y.is_floating_point():
        if y.dim() != 1:
            raise ValueError("class labels must have shape (N,)")
        y = torch.nn.functional.one_hot(y.long())
    y = y.double().reshape(len(y), -1)
    y = y - y.mean(0)
    n = len(y)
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
    if not (torch.isfinite(y).all() and torch.isfinite(k).all()):
        raise ValueError("features, gram and targets must be finite")
    if float(y.abs().max()) == 0:
        raise ValueError("targets are constant")
    y = y[:, y.abs().amax(0) > 0]                # a class that never occurs carries no information
    y = _independent_outputs(y)
    if not float(k.diagonal().mean()) > 0:
        raise ValueError("the features are constant, so they say nothing about the groups")
    same = (group[:, None] == group[None]).to(k)
    if bool(same.all()):
        raise ValueError("all examples belong to one group; a coupling needs at least two")
    return y, k / k.diagonal().mean(), same


def _independent_outputs(y: torch.Tensor) -> torch.Tensor:
    """One column less if the outputs of every example have the same sum, as one-hot labels do.

    The last class then follows from the others. Counting it as one more output would multiply the
    log-likelihood of q classes by q / (q - 1): by 2 for two classes. The columns are replaced by their
    coordinates in an orthonormal basis of the vectors with sum zero, which keeps all sums of squares.
    """
    q = y.shape[1]
    if q < 2 or float(y.sum(1).abs().max()) > 1e-9 * float(y.abs().max()):
        return y
    basis = torch.linalg.qr(torch.cat([torch.ones(q, 1), torch.eye(q)[:, :-1]], 1).to(y))[0]
    return y @ basis[:, 1:]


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
            one-hot encoded. Each output is centred. q classes count as q - 1 outputs, because the last one
            follows from the others.
        group: (N,) group index of every example.
        gram: optional (N, N) kernel matrix between the examples, used as it is.
        couplings: values to try, in [0, 1].
        ridges: values to try, positive. A ridge is relative to the mean diagonal of the kernel
            matrix and stands for the noise.

    The cost is one eigendecomposition of an N x N matrix per coupling, so subsample beyond a few
    thousand examples. Use the result as ``KernelBasis.equidistant(l, coupling)``.
    """
    y, k, same = _prepare(features, targets, group, gram)
    if any(not 0 <= c <= 1 for c in couplings) or any(r <= 0 for r in ridges):
        raise ValueError("couplings must be in [0, 1] and ridges positive")
    if len(couplings) == 0 or len(ridges) == 0:
        raise ValueError("couplings and ridges must not be empty")
    n, q = y.shape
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


class RelatednessEstimate(NamedTuple):
    """Result of ``estimate_relatedness``."""

    relatedness: torch.Tensor
    ridge: float
    gain: float
    single: CouplingChoice


def estimate_relatedness(features: Optional[torch.Tensor], targets: torch.Tensor, group: torch.Tensor,
                         gram: Optional[torch.Tensor] = None, strength: Optional[float] = None,
                         steps: int = 100) -> RelatednessEstimate:
    """The matrix of relatedness between groups, estimated from the training data.

    The model is that of ``choose_coupling`` with any covariance B between the groups in place of one
    correlation: a multi-task Gaussian process (Bonilla, Chai & Williams, 2007). A whole matrix is hard to
    estimate from little data, so B gets a prior centred on the single coupling S that ``choose_coupling``
    finds: the estimate maximises log-likelihood(B) - strength / 2 * (log det B + tr(S B^{-1})). It stays
    near S unless the data speak against it.

    Args:
        features: as in ``choose_coupling``.
        targets: as in ``choose_coupling``.
        group: as in ``choose_coupling``; the groups must be numbered 0, ..., l - 1.
        gram: as in ``choose_coupling``.
        strength: weight of the prior, positive. Default: l + 1. Larger values keep B closer to S.
        steps: iterations of the optimiser (L-BFGS); each factorises N x N matrices a few times.

    Returns:
        ``relatedness``, an (l, l) positive definite matrix with mean diagonal 1, for
        ``KernelBasis.from_relatedness``; ``ridge``, the noise in the units of ``choose_coupling``; ``gain``,
        the log-likelihood of the matrix minus that of the single coupling (compare it with the number of
        extra parameters, l (l + 1) / 2 - 2, before reading much into the matrix); and ``single``, the result
        of ``choose_coupling`` on the same data.
    """
    single = choose_coupling(features, targets, group, gram)
    y, k, _ = _prepare(features, targets, group, gram)
    g = group.to(k.device).long()
    l = int(g.max()) + 1
    if int(g.min()) < 0 or not torch.equal(g.unique().cpu(), torch.arange(l)):
        raise ValueError("groups must be numbered 0, ..., l - 1, each with at least one example")
    nu = float(l + 1 if strength is None else strength)
    if not 0 < nu < math.inf:
        raise ValueError("strength must be positive and finite")
    n, q = y.shape
    eye, small = torch.eye(n).to(k), 1e-6 * torch.eye(l).to(k)
    c = min(single.coupling, 0.99)                      # keeps the centre of the prior positive definite
    centre = c + (1 - c) * torch.eye(l).to(k)

    def likelihood(b: torch.Tensor, ridge: torch.Tensor) -> torch.Tensor:
        chol = torch.linalg.cholesky(b[g][:, g] * k + ridge * eye)
        fit = torch.linalg.solve_triangular(chol, y, upper=False).pow(2).sum() / (n * q)
        return -0.5 * q * (n * fit.log() + 2 * chol.diagonal().log().sum())

    # B = L L^T with mean diagonal 1; its overall scale is part of the scale that the likelihood removes
    root = torch.linalg.cholesky(centre).contiguous().clone().requires_grad_()
    log_ridge = torch.tensor(math.log(single.ridge), dtype=k.dtype, device=k.device, requires_grad=True)

    def current() -> Tuple[torch.Tensor, torch.Tensor]:
        low = root.tril()
        b = low @ low.T
        return b / b.diagonal().mean() + small, log_ridge.exp() + 1e-6

    opt = torch.optim.LBFGS([root, log_ridge], max_iter=steps, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        with torch.enable_grad():
            b, ridge = current()
            prior = torch.logdet(b) + torch.linalg.solve(b, centre).diagonal().sum()
            value = (0.5 * nu * prior - likelihood(b, ridge)) / n
        value.backward()
        return value

    opt.step(closure)
    with torch.no_grad():
        b, ridge = current()
        gain = float(likelihood(b, ridge)) - single.log_likelihood[single.coupling, single.ridge]
    b = (b + b.T) / 2
    return RelatednessEstimate((b / b.diagonal().mean()).cpu(), float(ridge), gain, single)
