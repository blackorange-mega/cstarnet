"""Training as users do it: resuming, copying, and the C*-net against plain networks trained by hand."""
import copy
import io
import pickle

import pytest
import torch
from torch import nn

from cstarnet import CStarNet, KernelBasis, choose_coupling

NODES = torch.arange(3.0)[:, None]


def base():
    return nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 2))


def step(net, opt, x):
    opt.zero_grad()
    net.backward(net(per_node=(x,)).pow(2).mean((1, 2)))
    opt.step()


def test_resumed_training_continues_exactly():
    torch.manual_seed(0)
    x = torch.randn(3, 16, 4)
    a = CStarNet(base(), KernelBasis.with_coupling(NODES, 0.6))
    opt_a = torch.optim.AdamW(a.parameters(), 1e-2)
    for _ in range(3):
        step(a, opt_a, x)
    file = io.BytesIO()
    torch.save([a.state_dict(), opt_a.state_dict()], file)
    file.seek(0)
    net_state, opt_state = torch.load(file)
    b = CStarNet(base(), KernelBasis.with_coupling(NODES, 0.2))      # the basis comes from the file
    opt_b = torch.optim.AdamW(b.parameters(), 1e-2)
    b.load_state_dict(net_state)
    opt_b.load_state_dict(opt_state)
    for _ in range(3):
        step(a, opt_a, x)
        step(b, opt_b, x)
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.equal(p, q)


def test_copy_and_pickle_give_the_same_net():
    torch.manual_seed(0)
    x = torch.randn(3, 5, 4)
    a = CStarNet(base(), KernelBasis.with_coupling(NODES, 0.6)).eval()
    b = pickle.loads(pickle.dumps(copy.deepcopy(a)))
    assert torch.equal(a(per_node=(x,)), b(per_node=(x,)))


@pytest.mark.parametrize("coupling", [0.0, 0.5, 0.95])
def test_adam_training_equals_plain_networks_with_mixed_gradients(coupling):
    """One ordinary network and one Adam per group; the gradients are mixed by explicit loops."""
    torch.manual_seed(1)
    groups = 4
    x, y = torch.randn(groups, 12, 5, dtype=torch.float64), torch.randint(0, 3, (groups, 12))
    start = nn.Sequential(nn.Linear(5, 7), nn.Tanh(), nn.Linear(7, 3)).double()
    basis = KernelBasis.equidistant(groups, coupling)
    net = CStarNet(start, basis)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    nets = [copy.deepcopy(start) for _ in range(groups)]
    opts = [torch.optim.Adam(n.parameters(), 1e-2) for n in nets]
    scale = float(basis._projector[0, 0])
    for _ in range(20):
        opt.zero_grad()
        out = net(per_node=(x,))
        net.backward(torch.stack([nn.functional.cross_entropy(out[k], y[k]) for k in range(groups)]))
        opt.step()
        grads = [torch.autograd.grad(nn.functional.cross_entropy(n(x[k]), y[k]), list(n.parameters()))
                 for k, n in enumerate(nets)]
        for k, n in enumerate(nets):
            for i, p in enumerate(n.parameters()):
                p.grad = scale * sum((1.0 if j == k else coupling) * grads[j][i] for j in range(groups))
            opts[k].step()
    for k, n in enumerate(nets):
        assert torch.allclose(net.module_at_node(k)(x[k]), n(x[k]), atol=1e-5)


def test_choice_does_not_depend_on_order_scale_or_group_names():
    torch.manual_seed(0)
    x, y, group = torch.randn(60, 5), torch.randint(0, 3, (60,)), torch.arange(60) % 3
    perm = torch.randperm(60)
    first = choose_coupling(x, y, group)[:2]
    assert choose_coupling(x[perm], y[perm], group[perm])[:2] == first
    assert choose_coupling(x * 1000, y, group + 7)[:2] == first


def test_likelihood_is_that_of_the_gaussian_model():
    torch.manual_seed(2)
    x, y, group = torch.randn(30, 6), torch.randint(0, 3, (30,)), torch.arange(30) % 4
    result = choose_coupling(x, y, group)
    z = x.double() - x.double().mean(0)
    k = z @ z.T + z.pow(2).mean()
    k = k / k.diagonal().mean()
    t = nn.functional.one_hot(y).double()
    t = t - t.mean(0)
    # Three classes hold two outputs, because each row sums to zero: their coordinates in the plane
    plane = torch.tensor([[1.0, -1.0, 0.0], [1.0, 1.0, -2.0]], dtype=torch.float64)
    t = t @ (plane / plane.norm(dim=1, keepdim=True)).T
    offsets = []
    for (c, ridge), value in result.log_likelihood.items():
        mix = torch.where(group[:, None] == group[None], 1.0, c)
        cov = k * mix + ridge * torch.eye(30, dtype=torch.float64)
        cov = cov * (t * torch.linalg.solve(cov, t)).sum() / t.numel()
        model = torch.distributions.MultivariateNormal(torch.zeros(30, dtype=torch.float64), cov)
        offsets.append(value - float(model.log_prob(t.T).sum()))
    assert max(offsets) - min(offsets) < 1e-6


@pytest.mark.parametrize("storage", ["values", "coefficients"])
def test_one_sgd_step_is_equation_4(storage):
    """Eq. (4) of Hashimoto et al. (2022), typed from the paper; lam is its lambda divided by eta."""
    torch.manual_seed(0)
    eta, lam_paper, mu, gamma = 0.05, 0.02, 0.1, 2.0
    z = torch.tensor([[0.0, 0.0], [0.3, 0.1], [1.0, -0.2], [0.5, 0.9]], dtype=torch.float64)
    x, y = torch.randn(4, 9, 3, dtype=torch.float64), torch.randn(4, 9, 2, dtype=torch.float64)
    net = CStarNet(nn.Linear(3, 2).double(), KernelBasis(z, gamma=gamma, mu=mu), lam=lam_paper / eta,
                   storage=storage, init_noise=0.3)
    old = {n: v.detach().clone() for n, v in net.stacked_params().items()}
    residual = torch.einsum("koi,kni->kno", old["weight"], x) + old["bias"][:, None] - y
    grad = {"weight": 2 * torch.einsum("kno,kni->koi", residual, x) / 18, "bias": 2 * residual.sum(1) / 18}
    opt = torch.optim.SGD(net.parameters(), eta)
    net.backward((net(per_node=(x,)) - y).pow(2).mean((1, 2)))
    opt.step()
    gram = torch.exp(-gamma * (z[:, None] - z[None]).pow(2).sum(-1))
    proj = gram @ torch.linalg.inv(gram + mu * torch.eye(4, dtype=torch.float64))
    one = torch.ones(4, 1, dtype=torch.float64)
    if storage == "coefficients":                # the constant function does not lie in V
        one = proj @ one
    for name, value in net.stacked_params().items():
        pg = proj @ grad[name].reshape(4, -1)
        expected = old[name].reshape(4, -1) - eta * pg - lam_paper * one * pg.mean(0, keepdim=True)
        assert torch.allclose(value.reshape(4, -1), expected, atol=1e-12)
