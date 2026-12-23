"""Spectral truncation kernels, checked against Definition 6 of the paper written out with matrices."""
import math

import pytest
import torch

from cstarnet import FunctionalKernelRidge, SpectralTruncationKernel, truncated_product


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def toeplitz_product(a, b, n):
    """S_n(R_n(a) R_n(b)) for two functions of shape (m,), straight from the definitions."""
    m = len(a)
    t = 2 * math.pi * torch.arange(m, dtype=torch.float64) / m
    f = torch.arange(n, dtype=torch.float64)
    d = f[:, None] - f[None]
    wave = torch.exp(-1j * d[..., None] * t)
    matrix = ((a * wave).mean(-1)) @ ((b * wave).mean(-1))
    return (matrix[..., None] * wave.conj()).sum((0, 1)).real / n


@pytest.mark.parametrize("m", [16, 17])
@pytest.mark.parametrize("n", [1, 2, 5, 8])
def test_product_is_the_definition(n, m):
    a, b = torch.randn(2, m, dtype=torch.float64)
    assert torch.allclose(truncated_product(a, b, n), toeplitz_product(a, b, n), atol=1e-12)


def test_limits_of_the_product():
    t = 2 * math.pi * torch.arange(400, dtype=torch.float64) / 400
    a, b = torch.exp(torch.cos(t)), torch.sin(2 * t) + 0.5
    assert torch.allclose(truncated_product(a, b, 1), (a.mean() * b.mean()).expand(400))
    gap = [float((truncated_product(a, b, n) - a * b).abs().max()) for n in (10, 50, 200)]
    assert gap[0] > gap[1] > gap[2] and gap[2] < 0.04
    assert torch.equal(truncated_product(a, b, None), a * b)


def test_order_matters_only_through_more_than_two_factors():
    # S_n averages along diagonals, so two factors commute; the matrices behind it do not
    a, b = torch.randn(2, 30, dtype=torch.float64)
    assert torch.allclose(truncated_product(a, b, 4), truncated_product(b, a, 4))


def test_kernel_is_the_definition():
    x, y = torch.randn(3, 2, 20, dtype=torch.float64), torch.randn(4, 2, 20, dtype=torch.float64)
    k = SpectralTruncationKernel(4, gamma=0.7, beta=0.3)(x, y)
    for i in range(3):
        for j in range(4):
            g = torch.exp(-0.7 * (x[i] - y[j]).pow(2).sum(0))
            assert torch.allclose(k[i, j], toeplitz_product(g, g, 4) + 0.3 * g.mean() ** 2, atol=1e-12)
    pointwise = SpectralTruncationKernel(None, gamma=0.7)(x, y)
    assert torch.allclose(pointwise, torch.exp(-1.4 * (x[:, None] - y[None]).pow(2).sum(2)))


def test_rows_can_be_computed_separately():
    x = torch.randn(9, 1, 16, dtype=torch.float64)
    whole = SpectralTruncationKernel(3)(x, x)
    parts = torch.cat([SpectralTruncationKernel(3)(x[i:i + 1], x) for i in range(9)])
    assert torch.allclose(whole, parts)


@pytest.mark.parametrize("n", [1, 3, None])
def test_positive_definite(n):
    x = torch.randn(25, 1, 24, dtype=torch.float64)
    beta = 0.0 if n in (1, None) else float(n ** 2)
    g = SpectralTruncationKernel(n, gamma=0.5, beta=beta)(x, x).permute(2, 0, 1)
    assert float(torch.linalg.eigvalsh((g + g.mT) / 2).min()) > -1e-10


def test_inputs_without_z_make_n_irrelevant():
    """The reason these kernels do not replace the coupling between groups."""
    x = torch.randn(6, 3, 1, dtype=torch.float64).expand(6, 3, 16)
    ks = [SpectralTruncationKernel(n, beta=0.0)(x, x) for n in (1, 2, 5, None)]
    for k in ks:
        assert torch.allclose(k, ks[0]) and torch.allclose(k, k[..., :1].expand_as(k))


def test_ridge_is_the_closed_form_and_keeps_shapes():
    x, y = torch.randn(12, 16, dtype=torch.float64), torch.randn(12, 2, 16, dtype=torch.float64)
    new = torch.randn(5, 16, dtype=torch.float64)
    kernel = SpectralTruncationKernel(3)
    model = FunctionalKernelRidge(kernel, ridge=0.1).fit(x, y)
    out = model.predict(new)
    assert out.shape == (5, 2, 16)
    g, c = kernel(x, x), kernel(new, x)
    want = c[..., 7] @ torch.linalg.solve(g[..., 7] + 0.1 * torch.eye(12, dtype=torch.float64), y[..., 7])
    assert torch.allclose(out[..., 7], want)
    assert FunctionalKernelRidge(kernel).fit(x, y[:, 0]).predict(new).shape == (5, 16)


def test_global_targets_need_a_small_n():
    """y(z) = mean of x: the pointwise kernel cannot see it, the truncated one can."""
    t = 2 * math.pi * torch.arange(32, dtype=torch.float64) / 32
    amp = torch.randn(150, 3, dtype=torch.float64)
    x = amp[:, :1] + amp[:, 1:2] * torch.sin(t) + amp[:, 2:] * torch.cos(3 * t)
    y = x.mean(1, keepdim=True).expand(-1, 32)
    err = {}
    for n in (1, None):
        model = FunctionalKernelRidge(SpectralTruncationKernel(n, gamma=0.1), 1e-4).fit(x[:100], y[:100])
        err[n] = float((model.predict(x[100:]) - y[100:]).pow(2).mean())
    assert err[1] < 0.05 * err[None]


def test_wrong_input():
    with pytest.raises(ValueError, match="positive integer"):
        SpectralTruncationKernel(0)
    with pytest.raises(ValueError, match="gamma"):
        SpectralTruncationKernel(2, gamma=0)
    with pytest.raises(ValueError, match="beta"):
        SpectralTruncationKernel(2, beta=-1)
    with pytest.raises(ValueError, match="points per period"):
        truncated_product(torch.randn(8), torch.randn(8), 5)
    with pytest.raises(ValueError, match="same number of points"):
        truncated_product(torch.randn(8), torch.randn(1), 2)
    with pytest.raises(ValueError, match="ridge"):
        FunctionalKernelRidge(SpectralTruncationKernel(2), 0)
    model = FunctionalKernelRidge(SpectralTruncationKernel(2))
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(torch.randn(2, 8))
    with pytest.raises(ValueError, match="y must have shape"):
        model.fit(torch.randn(4, 8), torch.randn(4, 9))
    model.fit(torch.randn(4, 8), torch.randn(4, 8))
    with pytest.raises(ValueError, match="inputs must have shape"):
        model.predict(torch.randn(2, 9))
