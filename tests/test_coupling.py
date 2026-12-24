"""Equidistant nodes and the choice of the coupling."""
import pytest
import torch

from cstarnet import KernelBasis, choose_coupling, estimate_relatedness

torch.set_default_dtype(torch.float64)


@pytest.mark.parametrize("size", [2, 3, 6])
def test_equidistant_projector_has_one_off_diagonal_value(size):
    p = KernelBasis.equidistant(size, 0.6).projector
    want = 0.6 + 0.4 * torch.eye(size)
    assert torch.allclose(p / p[0, 0], want, atol=1e-5)
    assert torch.equal(KernelBasis.equidistant(size, 0).projector, torch.eye(size))


def tasks(seed, s, l=3, n=10, p=60):
    g = torch.Generator().manual_seed(seed)
    common, own = torch.randn(1, p, generator=g), torch.randn(l, p, generator=g)
    theta = (s ** 0.5 * common + (1 - s) ** 0.5 * own) / p ** 0.5
    x = torch.randn(l, n, p, generator=g)
    return x, torch.einsum("lnp,lp->ln", x, theta), theta


def solution(x, y, c):
    """The limit of gradient descent on the coupled net (Theorem 1), closed form."""
    l, n, p = x.shape
    group = torch.arange(l).repeat_interleave(n)
    corr = c + (1 - c) * torch.eye(l)
    flat = x.reshape(-1, p)
    a = torch.linalg.solve(corr[group][:, group] * (flat @ flat.T), y.reshape(-1))
    return (corr[:, group] * a) @ flat


@pytest.mark.parametrize("s", [0.0, 0.5, 0.9])
def test_best_coupling_is_the_correlation_of_the_tasks(s):
    grid = [0.0, 0.25, 0.5, 0.75, 0.9, 0.97]
    risk = torch.zeros(len(grid))
    for seed in range(300):
        x, y, theta = tasks(seed, s)
        risk += torch.stack([(solution(x, y, c) - theta).pow(2).sum() for c in grid])
    assert grid[int(risk.argmin())] == s


def test_choice_recovers_the_correlation():
    for s in (0.0, 0.5, 0.9):
        found = []
        for seed in range(20):
            x, y, _ = tasks(seed, s, l=4, n=60, p=100)
            group = torch.arange(4).repeat_interleave(60)
            found.append(choose_coupling(x.reshape(-1, 100), y.reshape(-1), group).coupling)
        assert abs(sum(found) / 20 - s) < 0.08


def test_labels_gram_and_bad_input():
    x, _, _ = tasks(0, 0.5)
    flat, group = x.reshape(-1, 60), torch.arange(3).repeat_interleave(10)
    labels = (flat[:, 0] > 0).long()
    a = choose_coupling(flat, labels, group)
    centred = flat - flat.mean(0)
    b = choose_coupling(None, labels, group, gram=centred @ centred.T + centred.pow(2).mean())
    assert (a.coupling, a.ridge) == (b.coupling, b.ridge)
    assert a.log_likelihood[a.coupling, a.ridge] == max(a.log_likelihood.values())
    for bad in (dict(features=flat[:5]), dict(group=group[:5]), dict(gram=torch.eye(4)),
                dict(targets=torch.zeros(30)), dict(couplings=[1.5])):
        with pytest.raises(ValueError):
            choose_coupling(**{**dict(features=flat, targets=labels, group=group), **bad})


def test_unusable_data_give_a_clear_error():
    y, g = torch.randint(0, 2, (20,)), torch.arange(2).repeat(10)
    x = torch.randn(20, 3)
    with pytest.raises(ValueError, match="constant"):
        choose_coupling(torch.ones(20, 3), y, g)
    with pytest.raises(ValueError, match="finite"):
        choose_coupling(torch.full((20, 3), float("nan")), y, g)
    with pytest.raises(ValueError, match="one group"):
        choose_coupling(x, y, torch.zeros(20, dtype=torch.long))
    with pytest.raises(ValueError, match="empty"):
        choose_coupling(x, y, g, couplings=())


@pytest.mark.parametrize("classes", [2, 4])
def test_the_last_class_is_not_counted_as_an_output(classes):
    """q classes hold q - 1 outputs: any q - 1 orthonormal contrasts have the same likelihood."""
    x, group = torch.randn(60, 6), torch.arange(3).repeat_interleave(20)
    y = torch.arange(60) % classes
    onehot = torch.nn.functional.one_hot(y).double()
    q = torch.linalg.qr(torch.cat([torch.ones(classes, 1), torch.randn(classes, classes - 1)], 1).double())[0]
    want = choose_coupling(x, onehot @ q[:, 1:], group).log_likelihood
    for targets in (y, onehot):
        got = choose_coupling(x, targets, group).log_likelihood
        assert all(abs(got[k] - want[k]) < 1e-6 for k in want)


def test_two_classes_give_the_gain_of_one_real_output():
    x, group = torch.randn(60, 6), torch.arange(3).repeat_interleave(20)
    y = (x[:, 0] * (group - 1) + 0.1 * torch.randn(60) > 0).long()
    labels, real = (estimate_relatedness(x, t, group).gain for t in (y, y.double()))
    assert labels == pytest.approx(real, abs=1e-3)


def test_many_real_outputs_are_all_counted():
    """More outputs than examples are linearly dependent too, but each is a draw of its own."""
    x, group = torch.randn(12, 4), torch.arange(2).repeat_interleave(6)
    y = torch.randn(12, 30)
    one, two = (choose_coupling(x, t, group).log_likelihood for t in (y, torch.cat([y, y], 1)))
    a, b = (0.5, 1.0), (0.0, 1.0)
    assert two[a] - two[b] == pytest.approx(2 * (one[a] - one[b]))


def test_noise_lowers_the_best_coupling_of_an_interpolating_model():
    """The best coupling is the correlation without noise, or with a matching ridge; else it is smaller."""
    rho, l, n, p, sd = 0.8, 5, 20, 100, 1.0
    r = torch.Generator().manual_seed(0)
    root = torch.linalg.cholesky(rho + (1 - rho) * torch.eye(l, dtype=torch.float64))
    g, values = torch.arange(l).repeat_interleave(n), (0.2, 0.3, 0.5, 0.8, 0.9)
    settings = (0.0, 0.0), (sd, 0.0), (sd, p * sd ** 2)                      # noise, ridge
    risk = {s: torch.zeros(len(values)) for s in settings}
    for _ in range(40):
        theta = root @ torch.randn(l, p, generator=r, dtype=torch.float64) / p ** 0.5
        x = torch.randn(l * n, p, generator=r, dtype=torch.float64)
        clean, e = (x * theta[g]).sum(1), torch.randn(l * n, generator=r, dtype=torch.float64)
        for (noise, ridge), total in risk.items():
            for i, c in enumerate(values):
                q = c + (1 - c) * torch.eye(l, dtype=torch.float64)
                k = q[g][:, g] * (x @ x.T) + (ridge + 1e-9) * torch.eye(l * n)
                a = torch.linalg.solve(k, clean + noise * e)
                total[i] += float(((q[:, g] * a) @ x - theta).pow(2).sum())
    best = {k: values[int(v.argmin())] for k, v in risk.items()}
    assert best[0.0, 0.0] == rho and best[sd, p * sd ** 2] == rho and best[sd, 0.0] < 0.6
