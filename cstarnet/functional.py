"""Spectral truncation kernels for function-valued data (Hashimoto, Hafid, Ikeda & Kadri, JMLR 2026).

Everything else in this package is about *models* that depend on z: one network per group. Here the
*data* depend on z: a sample is a function x(z) on a circle, such as a day of measurements, and so is
its target y(z). Functions are given by their values at m equally spaced points of one period.

Products in C(circle) are pointwise, so a kernel built from them predicts y(z) from x(z) alone. The
truncation replaces the product of a and b by S_n(R_n(a) R_n(b)): R_n(a) is the n x n Toeplitz matrix
of Fourier coefficients of a, and S_n turns a matrix back into a function. Matrices do not commute, and
values at different z interact. n = 1 uses only averages over z (global), n = infinity is the pointwise
product (local).

For inputs that do not vary with z, such as an image given to a group, every n gives the same kernel.
These kernels therefore do not replace the coupling of ``CStarNet``.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch


def _taper(n: int, like: torch.Tensor) -> torch.Tensor:
    """T[p, r] / n: how many index triples j, k, l < n have j - k = p and k - l = r."""
    f = torch.arange(-(n - 1), n, device=like.device)
    p, r = f[:, None], f[None]
    zero = torch.zeros_like(p + r)
    top = torch.maximum(torch.maximum(zero, r + zero), p + r)
    bottom = torch.minimum(torch.minimum(zero, r + zero), p + r)
    return (n - (top - bottom)).clamp(min=0).to(like.dtype) / n


def _coefficients(a: torch.Tensor, n: int) -> torch.Tensor:
    """Fourier coefficients of real functions a(..., m), frequencies -(n-1)..n-1."""
    f = torch.fft.rfft(a, norm="forward")[..., :n]
    return torch.cat([f[..., 1:].flip(-1).conj(), f], -1)


def _product_coefficients(a: torch.Tensor, b: torch.Tensor, taper: torch.Tensor) -> torch.Tensor:
    """Coefficients 0..n-1 of S_n(R_n(a) R_n(b)) from those of a and b (frequencies -(n-1)..n-1)."""
    n = (taper.shape[0] + 1) // 2
    out = []
    for s in range(n):                                             # s = p + r
        ip = torch.arange(s, 2 * n - 1, device=taper.device)       # index of p = s-(n-1) .. n-1
        ir = s - ip + 2 * (n - 1)
        out.append(((a[..., ip] * b[..., ir]) * taper[ip, ir]).sum(-1))
    return torch.stack(out, -1)


def _check_n(n: Optional[int], m: int) -> None:
    if n is not None and not (isinstance(n, int) and 1 <= n):
        raise ValueError("n must be a positive integer or None")
    if n is not None and 2 * (n - 1) >= m:
        raise ValueError(f"n = {n} needs more than {2 * (n - 1)} points per period, got {m}")


def truncated_product(a: torch.Tensor, b: torch.Tensor, n: Optional[int]) -> torch.Tensor:
    """S_n(R_n(a) R_n(b)): a product of functions on the circle in which values at different z interact.

    Args:
        a: real tensor (..., m), values at m equally spaced points.
        b: like a; the leading dimensions broadcast.
        n: size of the Toeplitz matrices, with 2 (n - 1) < m. None is the limit, a * b.
    """
    m = a.shape[-1]
    if b.shape[-1] != m:
        raise ValueError("a and b must have the same number of points")
    _check_n(n, m)
    if n is None:
        return a * b
    c = _product_coefficients(_coefficients(a, n), _coefficients(b, n), _taper(n, a))
    rest = c.new_zeros(*c.shape[:-1], m // 2 + 1 - n)
    return torch.fft.irfft(torch.cat([c, rest], -1), n=m, norm="forward")


class SpectralTruncationKernel:
    """The kernel k_n(x, y) = S_n(R_n(g) R_n(g)) + beta * mean(g)^2, with g(z) = exp(-gamma |x(z) - y(z)|^2).

    This is the kernel "k-hat prod, q = 1" of the paper with a Gaussian g and Haar measure of total mass 1.

    Args:
        n: truncation; small is global, large is local, None is the pointwise kernel g(z)^2.
        gamma: width of the Gaussian, for inputs of unit scale.
        beta: weight of the global term, which keeps the kernel positive definite. beta >= n^2 always
            suffices (Remark 16 of the paper); far smaller values usually do. Ignored for n = 1 and None,
            where the kernel is positive definite without it.
    """

    def __init__(self, n: Optional[int], gamma: float = 1.0, beta: float = 1.0) -> None:
        _check_n(n, 2 ** 62)
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        if beta < 0:
            raise ValueError("beta must be non-negative")
        self.n, self.gamma, self.beta = n, float(gamma), float(beta)

    def _g(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (x[:, None] - y[None]).pow(2).sum(2))      # (N, M, points)

    def prepare(self, x: torch.Tensor, y: torch.Tensor) -> Callable[[int], torch.Tensor]:
        """A function that returns the (N, M) kernel matrix at grid point number i.

        It keeps n numbers per pair of samples instead of m, so large problems fit in memory.
        """
        m = x.shape[-1]
        _check_n(self.n, m)
        n = self.n
        if n is None:
            return lambda i: self._g(x[..., i:i + 1], y[..., i:i + 1])[..., 0].pow(2)
        taper, rows = _taper(n, x), []
        step = max(1, 2 ** 24 // max(1, len(y) * x.shape[1] * m))
        for part in x.split(step):
            g = _coefficients(self._g(part, y), n)
            c = _product_coefficients(g, g, taper)
            if n > 1:
                c[..., 0] += self.beta * g[..., n - 1].real ** 2
            rows.append(c)
        coefs = torch.cat(rows)
        freq = torch.arange(n, device=x.device, dtype=x.dtype)

        def at(i: int) -> torch.Tensor:
            angle = freq * (2 * math.pi * i / m)
            twice = 2 - (freq == 0).to(x.dtype)                    # real function: c[-s] = conj(c[s])
            return coefs.real @ (twice * angle.cos()) - coefs.imag @ (twice * angle.sin())

        return at

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """k(x_i, y_j)(z) for all pairs: (N, d, m) and (M, d, m) to (N, M, m)."""
        x, y = _functions(x), _functions(y)
        at = self.prepare(x, y)
        return torch.stack([at(i) for i in range(x.shape[-1])], -1)

    def __repr__(self) -> str:
        return f"SpectralTruncationKernel(n={self.n}, gamma={self.gamma:.4g}, beta={self.beta:.4g})"


def _functions(x: torch.Tensor) -> torch.Tensor:
    x = x[:, None] if x.dim() == 2 else x
    if x.dim() != 3:
        raise ValueError("inputs must have shape (N, m) or (N, d, m): m values of d functions per sample")
    return x


class FunctionalKernelRidge:
    """Kernel ridge regression from functions to functions, with a C(circle)-valued kernel.

    The prediction is f(x)(z) = sum_i k(x, x_i)(z) c_i(z) with c(z) = (G(z) + ridge I)^{-1} y(z): one linear
    system of the size of the training set per point z.

    Args:
        kernel: a ``SpectralTruncationKernel``.
        ridge: regularisation, positive (N lambda in the paper).
    """

    def __init__(self, kernel: SpectralTruncationKernel, ridge: float = 1e-3) -> None:
        if ridge <= 0:
            raise ValueError("ridge must be positive")
        self.kernel, self.ridge = kernel, float(ridge)
        self._x: Optional[torch.Tensor] = None

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> "FunctionalKernelRidge":
        """x: (N, m) or (N, d, m); y: (N, m) or (N, q, m), on the same m points."""
        x, y = _functions(x).double(), y.double()
        if y.dim() not in (2, 3) or len(y) != len(x) or y.shape[-1] != x.shape[-1]:
            raise ValueError("y must have shape (N, m) or (N, q, m), with the N and m of x")
        self._x, self._shape = x, y.shape[1:]
        at, columns = self.kernel.prepare(x, x), y.reshape(len(y), -1, x.shape[-1])
        eye = torch.eye(len(x), dtype=x.dtype, device=x.device)
        c = []
        for i in range(x.shape[-1]):
            g = at(i)
            c.append(torch.linalg.solve((g + g.T) / 2 + self.ridge * eye, columns[..., i]))
        self._c = torch.stack(c, -1)                               # (N, q, m)
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predicted functions for new inputs, in double precision, shaped like y in ``fit``."""
        if self._x is None:
            raise RuntimeError("call fit first")
        x = _functions(x).double()
        if x.shape[1:] != self._x.shape[1:]:
            raise ValueError(f"inputs must have shape (N, {self._x.shape[1]}, {self._x.shape[2]})")
        at = self.kernel.prepare(x, self._x)
        out = torch.stack([at(i) @ self._c[..., i] for i in range(x.shape[-1])], -1)
        return out.reshape(len(x), *self._shape)
