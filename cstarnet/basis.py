"""Finite-dimensional representation of elements of C(Z).

The C*-algebra net of Hashimoto et al. (ICML 2022) takes network parameters in
A = C(Z), the continuous functions on a compact space Z. A computer can only
store a finite-dimensional subspace V = span{v_1, ..., v_l}. Following Sec. 5.1.3
of the paper, the v_i are Gaussian bumps centred at nodes z_1, ..., z_l and the
projection P onto V is kernel ridge regression.

This module holds that representation. Throughout, a parameter is stored by its
values at the l nodes; ``KernelBasis`` turns those values into a function of z.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch


class KernelBasis:
    """Gaussian kernel basis on Z, with the kernel-ridge projector P.

    Args:
        nodes: tensor of shape (l, dz): the points z_1..z_l in Z (dz = dim of Z).
        gamma: kernel width parameter, k(a, b) = exp(-gamma * ||a - b||^2).
            The paper uses gamma = 10.
        mu: ridge parameter of the regression. mu = 0 means exact interpolation
            (P is the identity on the nodes, so the nodes never interact).
        weights: quadrature weights of the probability measure D on Z, shape (l,),
            used for the integral term. Default: uniform 1/l, which matches the
            paper's choice of D uniform on small discs around the nodes.

    The matrices are computed in double precision, whatever the dtype of ``nodes``, because G is
    badly conditioned when the coupling is strong; results come back in the dtype and on the
    device of the values they are applied to.

    Attributes:
        nodes: (l, dz), in the default dtype.
        gram: the Gram matrix G, (l, l).
        projector: P restricted to the nodes, G (G + mu I)^{-1}, (l, l).
        weights: the normalised quadrature weights, (l,).
    """

    def __init__(
        self,
        nodes: torch.Tensor,
        gamma: float = 10.0,
        mu: float = 0.1,
        weights: Optional[torch.Tensor] = None,
    ) -> None:
        nodes = torch.as_tensor(nodes).detach().to("cpu", torch.float64)
        if nodes.dim() == 1:
            nodes = nodes[:, None]
        if nodes.dim() != 2 or nodes.shape[0] == 0:
            raise ValueError("nodes must have shape (l, dz) with l >= 1")
        if not torch.isfinite(nodes).all():
            raise ValueError("nodes must be finite")
        if not 0 <= mu < math.inf:
            raise ValueError("mu must be non-negative and finite")
        if not 0 < gamma < math.inf:
            raise ValueError("gamma must be positive and finite")
        l = nodes.shape[0]
        if weights is None:
            weights = torch.full((l,), 1.0 / l)
        weights = torch.as_tensor(weights).detach().to("cpu", torch.float64)
        if weights.shape != (l,):
            raise ValueError("weights must have shape (l,)")
        if not torch.isfinite(weights).all() or torch.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("weights must be finite, non-negative and not all zero")
        self.gamma = float(gamma)
        self.mu = float(mu)
        self._nodes = nodes
        self._weights = weights / weights.sum()
        self._gram = self._kernel(nodes, nodes)                    # G, (l, l)
        eye = torch.eye(l, dtype=torch.float64)
        try:
            # (G + mu I)^{-1}; solve instead of inv for stability
            self._ridge_inv = torch.linalg.solve(self._gram + self.mu * eye, eye)
        except RuntimeError as e:
            raise ValueError("G + mu I is singular: with mu = 0 the nodes must be distinct and not "
                             "too close for this gamma") from e
        # P restricted to the nodes. With mu = 0 it is the identity exactly, whatever the rounding.
        self._projector = eye if self.mu == 0 else self._gram @ self._ridge_inv
        self._cache: Dict[Tuple[str, torch.device, torch.dtype], torch.Tensor] = {}

    def _on(self, name: str, like: torch.Tensor) -> torch.Tensor:
        """One of the stored matrices on the device and in the dtype of ``like`` (cached)."""
        key = (name, like.device, like.dtype)
        if key not in self._cache:
            with torch.inference_mode(False):    # an inference tensor could not be used in training later
                self._cache[key] = getattr(self, name).to(like.device, like.dtype, copy=True)
        return self._cache[key]

    @property
    def nodes(self) -> torch.Tensor:
        return self._nodes.to(torch.get_default_dtype())

    @property
    def weights(self) -> torch.Tensor:
        return self._weights.to(torch.get_default_dtype())

    @property
    def gram(self) -> torch.Tensor:
        return self._gram.to(torch.get_default_dtype())

    @property
    def projector(self) -> torch.Tensor:
        return self._projector.to(torch.get_default_dtype())

    @property
    def size(self) -> int:
        """Number of basis functions l."""
        return self._nodes.shape[0]

    def _kernel(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (a[:, None] - b[None]).pow(2).sum(-1))

    def _points(self, z: Any) -> torch.Tensor:
        """z as a (m, dz) tensor in double precision."""
        return torch.as_tensor(z).detach().to("cpu", torch.float64).reshape(-1, self._nodes.shape[1])

    def point(self, z: Any) -> torch.Tensor:
        """Check that z is one point of Z and return it with shape (dz,)."""
        p = self._points(z)
        if p.shape[0] != 1:
            raise ValueError(f"expected one point with {self._nodes.shape[1]} coordinate(s), "
                             f"got shape {tuple(torch.as_tensor(z).shape)}")
        return p[0]

    def clamp(self, z: Any) -> torch.Tensor:
        """z with each coordinate clipped to the range the nodes cover."""
        t = torch.as_tensor(z)
        lo, hi = self._nodes.min(0).values, self._nodes.max(0).values
        return torch.minimum(torch.maximum(self._points(t), lo), hi).reshape(t.shape)

    def kernel(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """k(a_i, b_j) for all pairs: shape (len(a), len(b))."""
        return self._kernel(self._points(a), self._points(b)).to(torch.get_default_dtype())

    def smoothing_weights(self, z: Any) -> torch.Tensor:
        """Weights k(z, z_i) / sum_j k(z, z_j), shape (l,): non-negative, summing to 1 even far
        from the nodes. Used to interpolate buffers, which P could make negative."""
        d2 = (self.point(z)[None] - self._nodes).pow(2).sum(-1)
        return torch.softmax(-self.gamma * d2, dim=0)

    def coefficients(self, values: torch.Tensor) -> torch.Tensor:
        """Ridge coefficients c with P(f) = sum_i c_i v_i, from node values.

        ``values`` has shape (l, ...); the result has the same shape.
        """
        flat = values.reshape(self.size, -1)
        return (self._on("_ridge_inv", flat) @ flat).reshape(values.shape)

    def project(self, values: torch.Tensor) -> torch.Tensor:
        """Apply P and evaluate the result at the nodes: (l, ...) -> (l, ...)."""
        flat = values.reshape(self.size, -1)
        return (self._on("_projector", flat) @ flat).reshape(values.shape)

    def evaluate(self, values: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Evaluate P(f) at arbitrary points z, given f's node values.

        ``values``: (l, ...); ``z``: (m, dz) or (dz,). Returns (m, ...) or (...).
        """
        return self.evaluate_coefficients(self.coefficients(values), z)

    def values_from_coefficients(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Node values G c of the function sum_i c_i v_i: (l, ...) -> (l, ...)."""
        flat = coeffs.reshape(self.size, -1)
        return (self._on("_gram", flat) @ flat).reshape(coeffs.shape)

    def evaluate_coefficients(self, coeffs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Evaluate sum_i c_i v_i at points z: (l, ...) -> (m, ...) or (...) for one point."""
        t = torch.as_tensor(z)
        dz = self._nodes.shape[1]
        single = t.dim() == 0 or (t.dim() == 1 and t.numel() == dz)
        k = self._kernel(self._points(t), self._nodes)
        flat = coeffs.reshape(self.size, -1)
        out = (k.to(flat) @ flat).reshape((k.shape[0],) + tuple(coeffs.shape[1:]))
        return out[0] if single else out

    def ridge_solve(self, values: torch.Tensor) -> torch.Tensor:
        """(G + mu I)^{-1} applied along the node axis: (l, ...) -> (l, ...)."""
        flat = values.reshape(self.size, -1)
        return (self._on("_ridge_inv", flat) @ flat).reshape(values.shape)

    def integrate(self, values: torch.Tensor) -> torch.Tensor:
        """Integral over Z w.r.t. D, by quadrature at the nodes: (l, ...) -> (...)."""
        flat = values.reshape(self.size, -1)
        return (self._on("_weights", flat) @ flat).reshape(values.shape[1:])

    @classmethod
    def with_coupling(cls, nodes: torch.Tensor, coupling: float, mu: float = 0.1,
                      weights: Optional[torch.Tensor] = None, tol: float = 1e-6) -> "KernelBasis":
        """A basis whose kernel width gamma is chosen so that ``coupling()`` equals ``coupling``.

        Coupling goes from 1 (gamma -> 0, all nodes alike) to 0 (gamma -> inf, independent nodes), so
        gamma is found by bisection on log gamma. In between it can first rise above 1 (see
        ``coupling``), and for a few irregular layouts more than one gamma gives the target; one of
        them is returned. Useful because a sensible gamma depends on the node spacing: the paper's
        gamma = 10 gives coupling ~ 0 for nodes 2 apart.

        Args:
            nodes: as in the constructor.
            coupling: target in (0, 1).
            mu: as in the constructor, but must be > 0 (mu = 0 never couples).
            weights: as in the constructor.
            tol: tolerance on the coupling.
        """
        if not 0.0 < coupling < 1.0:
            raise ValueError("coupling must be in (0, 1)")
        if mu <= 0:
            raise ValueError("mu must be > 0 for the nodes to couple")
        points = cls(nodes, mu=mu, weights=weights)._nodes
        if points.shape[0] < 2:
            raise ValueError("coupling needs at least two nodes")
        d2 = (points[:, None] - points[None]).pow(2).sum(-1)[~torch.eye(len(points), dtype=torch.bool)]
        if not d2.min() > 0:
            raise ValueError("nodes must be distinct to choose their coupling")
        # log10 gamma; coupling(lo) high, coupling(hi) low, also for nodes in very small or large units
        lo = min(-8.0, -6.0 - math.log10(float(d2.max())))
        hi = max(8.0, 3.0 - math.log10(float(d2.min())))
        if cls(nodes, gamma=10.0 ** lo, mu=mu, weights=weights).coupling() < coupling:
            raise ValueError("this coupling cannot be reached with these nodes and mu")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            c = cls(nodes, gamma=10.0 ** mid, mu=mu, weights=weights).coupling()
            if abs(c - coupling) < tol:
                break
            lo, hi = (mid, hi) if c > coupling else (lo, mid)
        return cls(nodes, gamma=10.0 ** mid, mu=mu, weights=weights)

    @classmethod
    def equidistant(cls, size: int, coupling: float, mu: float = 0.1) -> "KernelBasis":
        """Nodes with the same distance between any two, for groups that have no order.

        The nodes are the ``size`` unit vectors, so P is a multiple of the matrix with ones on the
        diagonal and ``coupling`` elsewhere. Coupling 0 gives separate networks (mu = 0). See
        ``choose_coupling`` for a way to find the value, and ``from_relatedness`` for groups of which
        some are closer to each other than others.
        """
        nodes = torch.eye(size, dtype=torch.float64)
        return cls(nodes, mu=0.0) if coupling == 0 else cls.with_coupling(nodes, coupling, mu)

    @classmethod
    def from_relatedness(cls, relatedness: torch.Tensor, mu: float = 0.1) -> "RelatednessBasis":
        """A basis whose projector P is proportional to a given matrix, one row per group.

        For linear models the best P is proportional to the covariance of the parameters that the groups
        need, so ``relatedness`` can be any symmetric positive definite matrix: a guess, a correlation
        known from elsewhere, or the result of ``estimate_relatedness``. Unlike a Gaussian kernel on nodes
        it can hold several clusters of groups, and negative entries. With ones on the diagonal and c
        elsewhere the result is ``equidistant(l, c)``.
        """
        return RelatednessBasis(relatedness, mu)

    def coupling(self) -> float:
        """How much the projector mixes nodes: max_{i != j} |P_ij| / min_i P_ii.

        For equidistant nodes this is the correlation between any two rows of theta that the net
        favours, a number from 0 to 1. For other layouts it is not a correlation: it divides by the
        smallest diagonal entry, so it can exceed 1 when nodes differ in how many close neighbours they
        have (up to 1.66 for six nodes in a row). On a line it describes neighbours; nodes further apart
        interact less.
        0 means P is diagonal, so the nodes interact only through the integral term
        (lambda). Values below about 1e-6 mean ``gamma`` is too large (the kernel too
        narrow) for the node spacing to couple anything.
        """
        p = self._projector
        if self.size == 1:
            return 0.0
        off = p - torch.diag(torch.diagonal(p))
        return float(off.abs().max() / torch.diagonal(p).min())

    # ------------------------------------------------------------------ saving
    def state(self) -> Dict[str, Any]:
        """Everything needed to rebuild the basis, as tensors and floats."""
        return {"nodes": self._nodes, "gamma": self.gamma, "mu": self.mu, "weights": self._weights}

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> KernelBasis:
        """Rebuild a basis from ``state()``."""
        if "relatedness" in state:
            return RelatednessBasis(state["relatedness"], mu=state["mu"], weights=state["weights"])
        return cls(state["nodes"], gamma=state["gamma"], mu=state["mu"], weights=state["weights"])

    def __getstate__(self) -> Dict[str, Any]:
        return {**self.__dict__, "_cache": {}}

    def __repr__(self) -> str:
        return (f"KernelBasis(l={self.size}, dz={self._nodes.shape[1]}, gamma={self.gamma:.4g}, "
                f"mu={self.mu:.4g}, coupling={self.coupling():.3g})")


class RelatednessBasis(KernelBasis):
    """A basis given by a relatedness matrix instead of a kernel width; see ``KernelBasis.from_relatedness``.

    Here Z is the finite set of groups, on which any positive definite matrix is a kernel. The Gram matrix
    is G = mu s R (I - s R)^{-1}, for which P = G (G + mu I)^{-1} = s R; the scale s is the one that gives G
    a mean diagonal of 1, as a Gaussian kernel has. The nodes are the unit vectors. There is nothing between
    two groups, so theta(z) exists at the nodes only.

    Attributes:
        relatedness: the matrix R, (l, l).
    """

    def __init__(self, relatedness: torch.Tensor, mu: float = 0.1,
                 weights: Optional[torch.Tensor] = None) -> None:
        r = torch.as_tensor(relatedness).detach().to("cpu", torch.float64)
        if r.dim() != 2 or r.shape[0] != r.shape[1] or r.shape[0] == 0:
            raise ValueError("relatedness must be a square matrix")
        size = float(r.abs().max())
        if not torch.isfinite(r).all() or not torch.allclose(r, r.T, rtol=1e-6, atol=1e-6 * size):
            raise ValueError("relatedness must be finite and symmetric")
        if not mu > 0:
            raise ValueError("mu must be > 0 for the nodes to couple")
        r = (r + r.T) / 2
        e, v = torch.linalg.eigh(r)
        if e[0] <= 1e-10 * e[-1] or e[-1] <= 0:
            raise ValueError("relatedness must be positive definite; mix it with a little of the identity, "
                             "for example 0.99 * R + 0.01 * torch.eye(len(R))")
        self._relatedness = r                                  # read by _kernel in the next line
        super().__init__(torch.eye(len(r), dtype=torch.float64), mu=mu, weights=weights)
        # p = s e / e_max are the eigenvalues of P; the mean diagonal of G grows from 0 to infinity with s.
        e = e / e[-1]
        lo, hi = 0.0, 1.0
        for _ in range(200):
            s = (lo + hi) / 2
            if float((mu * s * e / (1 - s * e)).mean()) < 1:
                lo = s
            else:
                hi = s
        p = lo * e
        self.gamma = math.nan                                  # there is no kernel width
        self._gram = (v * (mu * p / (1 - p))) @ v.T
        self._ridge_inv = (v * ((1 - p) / mu)) @ v.T
        self._projector = (v * p) @ v.T

    @property
    def relatedness(self) -> torch.Tensor:
        return self._relatedness.to(torch.get_default_dtype())

    def _index(self, a: torch.Tensor) -> torch.Tensor:
        """The group number of each point, which must be a node."""
        d = (a[:, None] - self._nodes[None]).abs().amax(-1)
        near, k = d.min(1)
        if not (near < 1e-6).all():
            raise ValueError("a basis made from a relatedness matrix has no points between its nodes; use "
                             "module_at_node(k), or KernelBasis(nodes, ...) if the groups lie in a space")
        return k

    def _kernel(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        gram = getattr(self, "_gram", self._relatedness)       # R itself while the base class is set up
        return gram[self._index(a)][:, self._index(b)]

    def smoothing_weights(self, z: Any) -> torch.Tensor:
        return torch.eye(self.size, dtype=torch.float64)[self._index(self.point(z)[None])[0]]

    def state(self) -> Dict[str, Any]:
        return {**super().state(), "relatedness": self._relatedness}

    def __repr__(self) -> str:
        return f"RelatednessBasis(l={self.size}, mu={self.mu:.4g}, coupling={self.coupling():.3g})"
