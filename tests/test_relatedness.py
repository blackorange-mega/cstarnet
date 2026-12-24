"""Bases from a relatedness matrix, and its estimate from data."""
import copy
import io
import math
import warnings

import pytest
import torch
from torch import nn

from cstarnet import CStarNet, KernelBasis, RelatednessBasis, choose_coupling, estimate_relatedness

R = torch.tensor([[1.0, 0.6, -0.2], [0.6, 2.0, 0.1], [-0.2, 0.1, 1.0]], dtype=torch.float64)


def test_projector_is_proportional_to_the_matrix():
    b = KernelBasis.from_relatedness(R)
    p = b._projector
    assert torch.allclose(p / p[0, 0], R, atol=1e-10)
    ridge = b.mu * torch.eye(3, dtype=torch.float64)
    assert torch.allclose(p, b._gram @ torch.linalg.inv(b._gram + ridge), atol=1e-10)
    assert math.isclose(float(b._gram.diagonal().mean()), 1, rel_tol=1e-9)
    assert float(torch.linalg.eigvalsh(b._gram)[0]) > 0
    assert torch.allclose(b.relatedness.double(), R, atol=1e-6)


@pytest.mark.parametrize("size,c", [(3, 0.5), (6, 0.95), (2, 0.01)])
def test_equal_entries_give_the_equidistant_basis(size, c):
    a = KernelBasis.equidistant(size, c)
    b = KernelBasis.from_relatedness((1 - c) * torch.eye(size) + c)
    assert torch.allclose(a._projector, b._projector, atol=1e-5)
    assert abs(b.coupling() - c) < 1e-5


def test_training_reaches_the_minimum_norm_solution():
    """Theorem 1 with a matrix P that no Gaussian kernel gives (negative entries)."""
    torch.manual_seed(0)
    basis = KernelBasis.from_relatedness(R)
    net = CStarNet(nn.Linear(20, 1, bias=False).double(), basis)
    start = net.stored()["weight"].detach().clone()[:, 0]
    x, y = torch.randn(3, 4, 20, dtype=torch.float64) / 20 ** 0.5, torch.randn(3, 4, 1, dtype=torch.float64)
    opt = torch.optim.SGD(net.parameters(), lr=1.0)
    for _ in range(4000):
        opt.zero_grad()
        net.backward(0.5 * (net(per_node=(x,)) - y).pow(2).sum((1, 2)))
        opt.step()
    a = x.reshape(12, 20)
    g = torch.arange(3).repeat_interleave(4)
    residual = (y - (x @ start[:, :, None])).reshape(12)
    alpha = torch.linalg.solve(R[g][:, g] * (a @ a.T), residual)
    want = start + torch.stack([(R[j][g] * alpha) @ a for j in range(3)])
    assert torch.allclose(net.stored()["weight"][:, 0], want, atol=1e-8)


def test_saving_copying_and_layers():
    base = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2))
    net = CStarNet(base, KernelBasis.from_relatedness(R),
                   layer_bases={"2": KernelBasis.equidistant(3, 0.2)})
    assert "gamma" not in repr(net)
    f = io.BytesIO()
    torch.save(net.state_dict(), f)
    f.seek(0)
    other = CStarNet(base, KernelBasis.equidistant(3, 0.9), init="independent")
    other.load_state_dict(torch.load(f))
    assert isinstance(other.basis, RelatednessBasis)
    assert torch.equal(other.basis._projector, net.basis._projector)
    x = torch.randn(3, 7, 4)
    assert torch.equal(net(per_node=(x,)), other(per_node=(x,)))
    assert torch.equal(copy.deepcopy(net)(per_node=(x,)), net(per_node=(x,)))


def test_there_is_nothing_between_the_nodes():
    b = KernelBasis.from_relatedness(R)
    net = CStarNet(nn.Linear(2, 1), b, init="independent")
    net.module_at(torch.tensor([0.0, 1.0, 0.0]))
    with pytest.raises(ValueError, match="between"):
        net.module_at(torch.tensor([0.5, 0.5, 0.0]))


@pytest.mark.parametrize("bad", [torch.ones(3, 3), -torch.eye(2), torch.ones(2, 3),
                                 torch.tensor([[1.0, 0.5], [0.1, 1.0]]), torch.full((2, 2), float("nan"))])
def test_unusable_matrices(bad):
    with pytest.raises(ValueError):
        KernelBasis.from_relatedness(bad)


def test_mu_must_be_positive():
    with pytest.raises(ValueError):
        KernelBasis.from_relatedness(R, mu=0)


def clustered(seed, n=40, p=100):
    """Six linear tasks in two clusters: correlation 0.9 inside a cluster and 0 between them."""
    gen = torch.Generator().manual_seed(seed)
    side = torch.arange(6) // 3
    b = torch.where(side[:, None] == side[None], 0.9, 0.0).double() + 0.1 * torch.eye(6, dtype=torch.float64)
    theta = torch.linalg.cholesky(b) @ torch.randn(6, p, generator=gen, dtype=torch.float64)
    x = torch.randn(6, n, p, generator=gen, dtype=torch.float64)
    y = torch.einsum("lnp,lp->ln", x, theta)
    return b, x.reshape(-1, p), y.reshape(-1), torch.arange(6).repeat_interleave(n)


def test_estimate_finds_two_clusters():
    b, x, y, g = clustered(0)
    e = estimate_relatedness(x, y, g)
    d = e.relatedness.diagonal().sqrt()
    corr = e.relatedness / d[:, None] / d[None]
    inside = (b > 0.5) & (b < 0.95)
    assert corr[inside].min() > 0.6 and corr[b == 0].abs().max() < 0.4
    assert e.gain > 6 * 7 / 2 - 2
    assert e.single.coupling == choose_coupling(x, y, g).coupling
    assert math.isclose(float(e.relatedness.diagonal().mean()), 1, rel_tol=1e-9)
    KernelBasis.from_relatedness(e.relatedness)


def test_a_strong_prior_gives_the_single_coupling():
    _, x, y, g = clustered(1)
    e = estimate_relatedness(x, y, g, strength=1e7)
    c = e.single.coupling
    assert torch.allclose(e.relatedness, c + (1 - c) * torch.eye(6, dtype=torch.float64), atol=1e-2)


def test_estimate_checks_its_input():
    x, y = torch.randn(20, 3), torch.randint(0, 2, (20,))
    with pytest.raises(ValueError, match="numbered"):
        estimate_relatedness(x, y, torch.tensor([0, 2]).repeat(10))
    with pytest.raises(ValueError, match="strength"):
        estimate_relatedness(x, y, torch.tensor([0, 1]).repeat(10), strength=0)


def test_labels_that_never_occur_do_not_matter():
    torch.manual_seed(0)
    x = torch.randn(60, 5)
    group = torch.arange(3).repeat(20)
    y = (x[:, 0] + 0.3 * torch.randn(60) > 0).long()
    a, b = estimate_relatedness(x, y, group), estimate_relatedness(x, 9 * y, group)
    assert torch.allclose(a.relatedness, b.relatedness) and abs(a.gain - b.gain) < 1e-9


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_apple_gpu():
    torch.manual_seed(0)
    x, group = torch.randn(40, 4, dtype=torch.float32), torch.arange(2).repeat(20)
    y = (x[:, 0] > 0).long()
    a = estimate_relatedness(x, y, group)
    b = estimate_relatedness(x.to("mps"), y.to("mps"), group.to("mps"))
    assert torch.allclose(a.relatedness, b.relatedness)
    basis = KernelBasis.from_relatedness(b.relatedness)
    net = CStarNet(nn.Linear(4, 2, dtype=torch.float32), basis).to("mps")
    net.backward(net(x.to("mps")).pow(2).mean((1, 2)))


def _grow(net, lr=0.02, steps=3000):
    """Largest loss of a linear task whose second group has much larger inputs than the others."""
    torch.manual_seed(0)
    scale = torch.tensor([0.1, 1.0, 0.1])[:, None, None]
    x = torch.randn(3, 30, 3) * scale
    y = x @ torch.randn(3, 3, 1) / scale
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    for _ in range(steps):
        loss = ((net(per_node=(x,)) - y) ** 2).mean((1, 2))
        if not loss.max() < 1e6:
            break
        opt.zero_grad()
        net.backward(loss)
        opt.step()
    return float(loss.detach().max())


def test_a_lam_that_makes_training_diverge_gives_a_warning():
    basis = KernelBasis.from_relatedness(torch.tensor([[4.0, -1.5, 0.0], [-1.5, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    base = nn.Linear(3, 1, bias=False)
    with pytest.warns(UserWarning, match="nodes \\[1\\].*Use lam below 6"):
        bad = CStarNet(base, basis, lam=30.0)
    assert not _grow(bad) < 1e6
    assert _grow(CStarNet(base, basis, lam=3.0)) < 10


@pytest.mark.parametrize("storage", ["values", "coefficients"])
def test_the_lam_warning_follows_the_map_from_gradients_to_steps(storage):
    basis = KernelBasis.with_coupling(torch.arange(5.0), 0.7, weights=torch.tensor([1.0, 0, 0, 0, 0]))
    p = basis._projector
    one = torch.ones(5, 1, dtype=p.dtype) if storage == "values" else p.sum(1, keepdim=True)
    for lam in (1.0, 30.0):
        step = p + lam * one @ (basis._weights @ p)[None]
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            CStarNet(nn.Linear(3, 1), basis, lam=lam, storage=storage)
        told = any("is too large" in str(w.message) for w in seen)
        assert told == bool((step.diagonal() < 0).any()) == (lam == 30.0)


@pytest.mark.parametrize("storage", ["values", "coefficients"])
def test_the_papers_lam_gives_no_warning(storage):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CStarNet(nn.Linear(3, 1), KernelBasis(3 * torch.arange(6.0), gamma=0.1), lam=300.0, storage=storage)
