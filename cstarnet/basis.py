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

from typing import Optional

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
    """

    def __init__(
        self,
        nodes: torch.Tensor,
        gamma: float = 10.0,
        mu: float = 0.1,
        weights: Optional[torch.Tensor] = None,
    ) -> None:
        nodes = torch.as_tensor(nodes, dtype=torch.get_default_dtype())
        if nodes.dim() == 1:
            nodes = nodes[:, None]
        if nodes.dim() != 2:
            raise ValueError("nodes must have shape (l, dz)")
        if mu < 0:
            raise ValueError("mu must be non-negative")
        self.nodes = nodes
        self.gamma = float(gamma)
        self.mu = float(mu)
        l = nodes.shape[0]
        if weights is None:
            weights = torch.full((l,), 1.0 / l, dtype=nodes.dtype)
        weights = torch.as_tensor(weights, dtype=nodes.dtype)
        if weights.shape != (l,):
            raise ValueError("weights must have shape (l,)")
        if torch.any(weights < 0):
            raise ValueError("weights must be non-negative")
        self.weights = weights / weights.sum()

        self.gram = self.kernel(nodes, nodes)                      # G, (l, l)
        eye = torch.eye(l, dtype=nodes.dtype)
        # (G + mu I)^{-1}; solve instead of inv for stability
        self._ridge_inv = torch.linalg.solve(self.gram + self.mu * eye, eye)
        # P restricted to the nodes: values -> values, M = G (G + mu I)^{-1}
        self.projector = self.gram @ self._ridge_inv               # (l, l)

    @property
    def size(self) -> int:
        """Number of basis functions l."""
        return self.nodes.shape[0]

    def kernel(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """k(a_i, b_j) for all pairs: shape (len(a), len(b))."""
        a = torch.as_tensor(a, dtype=self.nodes.dtype)
        b = torch.as_tensor(b, dtype=self.nodes.dtype)
        if a.dim() == 1:
            a = a[:, None]
        if b.dim() == 1:
            b = b[:, None]
        return torch.exp(-self.gamma * torch.cdist(a, b).pow(2))

    def coefficients(self, values: torch.Tensor) -> torch.Tensor:
        """Ridge coefficients c with P(f) = sum_i c_i v_i, from node values.

        ``values`` has shape (l, ...); the result has the same shape.
        """
        flat = values.reshape(self.size, -1)
        c = self._ridge_inv.to(flat) @ flat
        return c.reshape(values.shape)

    def project(self, values: torch.Tensor) -> torch.Tensor:
        """Apply P and evaluate the result at the nodes: (l, ...) -> (l, ...)."""
        flat = values.reshape(self.size, -1)
        return (self.projector.to(flat) @ flat).reshape(values.shape)

    def evaluate(self, values: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Evaluate P(f) at arbitrary points z, given f's node values.

        ``values``: (l, ...); ``z``: (m, dz) or (dz,). Returns (m, ...) or (...).
        """
        z = torch.as_tensor(z, dtype=self.nodes.dtype)
        dz = self.nodes.shape[1]
        single = z.dim() == 0 or (z.dim() == 1 and z.numel() == dz)
        z = z.reshape(-1, dz)
        c = self.coefficients(values).reshape(self.size, -1)
        out = (self.kernel(z, self.nodes).to(c) @ c).reshape((z.shape[0],) + tuple(values.shape[1:]))
        return out[0] if single else out

    def values_from_coefficients(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Node values G c of the function sum_i c_i v_i: (l, ...) -> (l, ...)."""
        flat = coeffs.reshape(self.size, -1)
        return (self.gram.to(flat) @ flat).reshape(coeffs.shape)

    def evaluate_coefficients(self, coeffs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Evaluate sum_i c_i v_i at points z: (l, ...) -> (m, ...) or (...) for one point."""
        z = torch.as_tensor(z, dtype=self.nodes.dtype)
        dz = self.nodes.shape[1]
        single = z.dim() == 0 or (z.dim() == 1 and z.numel() == dz)
        z = z.reshape(-1, dz)
        flat = coeffs.reshape(self.size, -1)
        out = (self.kernel(z, self.nodes).to(flat) @ flat).reshape((z.shape[0],) + tuple(coeffs.shape[1:]))
        return out[0] if single else out

    def ridge_solve(self, values: torch.Tensor) -> torch.Tensor:
        """(G + mu I)^{-1} applied along the node axis: (l, ...) -> (l, ...)."""
        flat = values.reshape(self.size, -1)
        return (self._ridge_inv.to(flat) @ flat).reshape(values.shape)

    def integrate(self, values: torch.Tensor) -> torch.Tensor:
        """Integral over Z w.r.t. D, by quadrature at the nodes: (l, ...) -> (...)."""
        flat = values.reshape(self.size, -1)
        return (self.weights.to(flat) @ flat).reshape(values.shape[1:])

    @classmethod
    def with_coupling(cls, nodes: torch.Tensor, coupling: float, mu: float = 0.1,
                      weights: Optional[torch.Tensor] = None, tol: float = 1e-6) -> "KernelBasis":
        """A basis whose kernel width gamma is chosen so that ``coupling()`` equals ``coupling``.

        Coupling falls as gamma grows (narrower kernels overlap less), from 1 (gamma -> 0, all
        nodes alike) to 0 (gamma -> inf, independent nodes), so gamma is found by bisection on
        log gamma. Useful because a sensible gamma depends on the node spacing: the paper's
        gamma = 10 gives coupling ~ 0 for nodes 2 apart.

        Args:
            nodes, mu, weights: as in the constructor; mu must be > 0 (mu = 0 never couples).
            coupling: target in (0, 1).
            tol: tolerance on the coupling.
        """
        if not 0.0 < coupling < 1.0:
            raise ValueError("coupling must be in (0, 1)")
        if mu <= 0:
            raise ValueError("mu must be > 0 for the nodes to couple")
        lo, hi = -8.0, 8.0                         # log10 gamma; coupling(lo) high, coupling(hi) low
        if cls(nodes, gamma=10.0 ** lo, mu=mu, weights=weights).coupling() < coupling:
            raise ValueError("this coupling cannot be reached with these nodes and mu")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            c = cls(nodes, gamma=10.0 ** mid, mu=mu, weights=weights).coupling()
            if abs(c - coupling) < tol:
                break
            lo, hi = (mid, hi) if c > coupling else (lo, mid)
        return cls(nodes, gamma=10.0 ** mid, mu=mu, weights=weights)

    def coupling(self) -> float:
        """How much the projector mixes nodes: max_{i != j} |P_ij| / min_i P_ii.

        0 means P is diagonal, so the nodes interact only through the integral term
        (lambda). Values below about 1e-6 mean the kernel width ``gamma`` is too small
        for the node spacing to couple anything.
        """
        p = self.projector
        if self.size == 1:
            return 0.0
        off = p - torch.diag(torch.diagonal(p))
        return float(off.abs().max() / torch.diagonal(p).min())
