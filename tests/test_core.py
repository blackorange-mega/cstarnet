
import warnings

import pytest
import torch
from torch import nn

from cstarnet import CStarNet, KernelBasis

torch.set_default_dtype(torch.float64)


def small_mlp(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 2))


def nodes_1d(l=5):
    return torch.linspace(0, 1, l)[:, None]


# --------------------------------------------------------------------- basis
def test_mu_zero_projector_is_identity():
    b = KernelBasis(nodes_1d(), gamma=10.0, mu=0.0)
    assert torch.allclose(b.projector, torch.eye(5), atol=1e-8)


def test_projector_symmetric_and_shrinks():
    b = KernelBasis(nodes_1d(), gamma=10.0, mu=0.1)
    P = b.projector
    assert torch.allclose(P, P.T, atol=1e-10)
    eig = torch.linalg.eigvalsh(P)
    assert torch.all(eig > 0) and torch.all(eig < 1)


def test_two_point_example_from_tutorial():
    # nodes 0 and 0.3, values (1, 3), mu = 0.1 -> fitted (1.011, 2.723)
    b = KernelBasis(torch.tensor([[0.0], [0.3]]), gamma=10.0, mu=0.1)
    fitted = b.project(torch.tensor([1.0, 3.0]))
    assert torch.allclose(fitted, torch.tensor([1.0114, 2.7230]), atol=2e-3)


def test_evaluate_at_nodes_matches_project():
    b = KernelBasis(nodes_1d(), gamma=10.0, mu=0.05)
    vals = torch.randn(5, 4, 3)
    assert torch.allclose(b.evaluate(vals, b.nodes), b.project(vals), atol=1e-10)
    single = b.evaluate(vals, torch.tensor([0.5]))
    assert single.shape == (4, 3)


def test_integrate_uniform_weights():
    b = KernelBasis(nodes_1d(4), mu=0.0)
    vals = torch.arange(4.0)[:, None]
    assert torch.allclose(b.integrate(vals), torch.tensor([1.5]))


# ----------------------------------------------------------------------- net
def test_forward_matches_each_node_module():
    b = KernelBasis(nodes_1d(), mu=0.1)
    net = CStarNet(small_mlp(), b, init="independent")
    x = torch.randn(7, 3)
    out = net(x)
    assert out.shape == (5, 7, 2)
    for k in range(5):
        assert torch.allclose(out[k], net.module_at_node(k)(x), atol=1e-12)


def test_module_at_node_point_with_mu_zero_reproduces_node():
    b = KernelBasis(nodes_1d(), mu=0.0)
    net = CStarNet(small_mlp(), b, init="independent")
    x = torch.randn(4, 3)
    m = net.module_at(b.nodes[2])
    assert torch.allclose(m(x), net.module_at_node(2)(x), atol=1e-6)


def test_mu_zero_lam_zero_equals_independent_training():
    """With no interaction, the net is exactly l separately trained models."""
    torch.manual_seed(1)
    b = KernelBasis(nodes_1d(3), mu=0.0)
    net = CStarNet(small_mlp(), b, lam=0.0, init="independent")
    separate = [net.module_at_node(k) for k in range(3)]
    x, y = torch.randn(16, 3), torch.randn(16, 2)

    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    opts = [torch.optim.SGD(m.parameters(), lr=0.1) for m in separate]
    for _ in range(20):
        opt.zero_grad()
        per_node = ((net(x) - y) ** 2).mean(dim=(1, 2))
        net.backward(per_node)
        opt.step()
        for m, o in zip(separate, opts):
            o.zero_grad()
            ((m(x) - y) ** 2).mean().backward()
            o.step()
    for k in range(3):
        assert torch.allclose(net(x)[k], separate[k](x), atol=1e-8)


def test_transform_grads_formula():
    b = KernelBasis(nodes_1d(4), mu=0.2, weights=torch.tensor([1.0, 2.0, 3.0, 4.0]))
    net = CStarNet(small_mlp(), b, lam=0.3, init="independent")
    x, y = torch.randn(10, 3), torch.randn(10, 2)
    per_node = ((net(x) - y) ** 2).mean(dim=(1, 2))
    per_node.sum().backward()
    raw = {n: p.grad.clone() for n, p in net.node_values.items()}
    net.transform_grads()
    w = torch.tensor([0.1, 0.2, 0.3, 0.4])
    for n, p in net.node_values.items():
        g = raw[n].reshape(4, -1)
        pg = b.projector @ g
        expected = pg + 0.3 * (w @ pg)[None]
        assert torch.allclose(p.grad.reshape(4, -1), expected, atol=1e-10)


def test_interaction_couples_nodes():
    """With mu > 0, a loss on node 0 alone moves the other nodes too."""
    b = KernelBasis(nodes_1d(3), gamma=1.0, mu=0.5)
    net = CStarNet(small_mlp(), b, init="independent")
    before = {n: v.detach().clone() for n, v in net.stacked_params().items()}
    x, y = torch.randn(8, 3), torch.randn(8, 2)
    per_node = ((net(x) - y) ** 2).mean(dim=(1, 2)) * torch.tensor([1.0, 0.0, 0.0])
    net.backward(per_node)
    torch.optim.SGD(net.parameters(), lr=0.1).step()
    moved = any(not torch.allclose(v[1], before[n][1]) for n, v in net.stacked_params().items())
    assert moved


def test_per_node_arguments_and_method_call():
    class Shift(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(2, 2)

        def forward(self, x, shift):
            return self.lin(x) + shift

        def score(self, x, shift):
            return self.forward(x, shift).sum(-1)

    b = KernelBasis(nodes_1d(3), mu=0.1)
    net = CStarNet(Shift(), b)
    x = torch.randn(5, 2)
    shifts = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])[:, None, :]
    out = net(x, per_node=(shifts,))
    assert out.shape == (3, 5, 2)
    assert torch.allclose(out[1] - out[0], torch.ones(5, 2), atol=1e-12)
    s = net.call("score", x, per_node=(shifts,))
    assert s.shape == (3, 5)


def test_adam_runs_and_reduces_loss():
    torch.manual_seed(0)
    b = KernelBasis(nodes_1d(4), mu=0.1)
    net = CStarNet(small_mlp(), b, lam=0.1, init="independent")
    x = torch.randn(32, 3)
    y = torch.sin(x[:, :2])
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    first = None
    for _ in range(200):
        opt.zero_grad()
        per_node = ((net(x) - y) ** 2).mean(dim=(1, 2))
        total = net.backward(per_node)
        first = total if first is None else first
        opt.step()
    assert total < 0.5 * first


def test_template_parameters_not_trained():
    base = small_mlp()
    b = KernelBasis(nodes_1d(3))
    net = CStarNet(base, b)
    n_net = sum(p.numel() for p in net.parameters())
    n_base = sum(p.numel() for p in base.parameters())
    assert n_net == 3 * n_base


def test_bad_arguments():
    with pytest.raises(ValueError):
        KernelBasis(torch.zeros(3, 1), mu=-1.0)
    with pytest.raises(ValueError):
        CStarNet(small_mlp(), KernelBasis(nodes_1d(3)), init="nope")


# ------------------------------------------------------- coefficient storage
def test_coefficients_theta_in_V():
    """In coefficient mode, module_at(z_k) is exactly node k's model."""
    b = KernelBasis(nodes_1d(4), mu=0.1)
    net = CStarNet(small_mlp(), b, init="independent", storage="coefficients")
    x = torch.randn(6, 3)
    for k in range(4):
        assert torch.allclose(net.module_at(b.nodes[k])(x), net.module_at_node(k)(x), atol=1e-10)


def test_coefficients_mu_zero_equals_independent_training():
    torch.manual_seed(2)
    b = KernelBasis(nodes_1d(3), mu=0.0)
    net_v = CStarNet(small_mlp(), b, init="independent")
    net_c = CStarNet(small_mlp(), b, init="independent", storage="coefficients")
    with torch.no_grad():   # same starting node values
        for n, c in net_c.stored().items():
            c.copy_(b.ridge_solve(net_v.stored()[n]))
    x, y = torch.randn(16, 3), torch.randn(16, 2)
    ov = torch.optim.SGD(net_v.parameters(), lr=0.05)
    oc = torch.optim.SGD(net_c.parameters(), lr=0.05)
    for _ in range(10):
        for net, opt in ((net_v, ov), (net_c, oc)):
            opt.zero_grad()
            net.backward(((net(x) - y) ** 2).mean(dim=(1, 2)))
            opt.step()
    assert torch.allclose(net_v(x), net_c(x), atol=1e-8)


@pytest.mark.filterwarnings("ignore:storage='coefficients' with strong coupling")
def test_coefficients_step_matches_formula():
    b = KernelBasis(nodes_1d(4), gamma=2.0, mu=0.2)
    net = CStarNet(small_mlp(), b, lam=0.5, init="independent", storage="coefficients")
    x, y = torch.randn(10, 3), torch.randn(10, 2)
    before = {n: c.detach().clone() for n, c in net.stored().items()}
    # raw node gradients g = dL/dtheta(z_k)
    theta = {n: v.detach().clone().requires_grad_(True) for n, v in net.stacked_params().items()}
    from torch.func import functional_call, vmap
    out = vmap(lambda p: functional_call(net.template, p, (x,)))(theta)
    ((out - y) ** 2).mean(dim=(1, 2)).sum().backward()
    net.zero_grad()
    net.backward(((net(x) - y) ** 2).mean(dim=(1, 2)))
    torch.optim.SGD(net.parameters(), lr=0.1).step()
    for n, c in net.stored().items():
        g = theta[n].grad
        avg = b.integrate(b.project(g))
        expected = before[n] - 0.1 * b.ridge_solve(g + 0.5 * avg.unsqueeze(0))
        assert torch.allclose(c, expected, atol=1e-10)


def test_coupling_diagnostic():
    far = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]], dtype=torch.float64)
    assert KernelBasis(far, gamma=10.0, mu=0.1).coupling() < 1e-12      # paper-like spacing
    assert KernelBasis(far, gamma=0.1, mu=0.1).coupling() > 0.05
    assert KernelBasis(far[:1], gamma=10.0, mu=0.1).coupling() == 0.0


def test_with_coupling_hits_target_and_is_monotone():
    nodes = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
    gammas = []
    for target in (0.05, 0.3, 0.68, 0.95):
        b = KernelBasis.with_coupling(nodes, target, mu=0.1)
        assert abs(b.coupling() - target) < 1e-5
        gammas.append(b.gamma)
    assert all(a > b for a, b in zip(gammas, gammas[1:]))       # more coupling, wider kernel
    with pytest.raises(ValueError):
        KernelBasis.with_coupling(nodes, 0.5, mu=0.0)
    with pytest.raises(ValueError):
        KernelBasis.with_coupling(nodes, 1.5)


def test_coefficients_with_strong_coupling_warns():
    nodes = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
    basis = KernelBasis.with_coupling(nodes, 0.9, mu=0.1)
    with pytest.warns(UserWarning):
        CStarNet(nn.Linear(2, 1).double(), basis, storage="coefficients")


def test_state_dict_round_trip(tmp_path):
    nodes = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
    torch.manual_seed(0)
    net = CStarNet(nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2)).double(),
                   KernelBasis(nodes, gamma=1.0, mu=0.1), lam=0.2, init="independent")
    torch.save(net.state_dict(), tmp_path / "net.pt")
    other = CStarNet(nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2)).double(),
                     KernelBasis(nodes, gamma=1.0, mu=0.1), lam=0.2, init="independent")
    other.load_state_dict(torch.load(tmp_path / "net.pt"))
    x = torch.randn(5, 3, dtype=torch.float64)
    assert torch.allclose(net(x), other(x))
    assert torch.allclose(net.module_at(torch.tensor([0.5]))(x), other.module_at(torch.tensor([0.5]))(x))


def test_module_at_clamp_extrapolates_by_boundary():
    nodes = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
    torch.manual_seed(0)
    net = CStarNet(nn.Linear(2, 1).double(), KernelBasis(nodes, gamma=1.0, mu=0.1), init="independent")
    x = torch.randn(4, 2, dtype=torch.float64)
    edge = net.module_at(torch.tensor([2.0]))(x)
    assert torch.allclose(net.module_at(torch.tensor([7.0]), clamp=True)(x), edge)
    far = net.params_at(torch.tensor([50.0]))
    assert all(v.abs().max() < 1e-6 for v in far.values())      # unclamped: decays to zero



@pytest.mark.parametrize("kwargs", [{"gamma": float("nan")}, {"mu": float("nan")}, {"mu": float("inf")},
                                    {"weights": torch.tensor([1.0, float("nan"), 1.0])}])
def test_basis_rejects_values_that_are_not_finite(kwargs):
    with pytest.raises(ValueError):
        KernelBasis(torch.arange(3.0), **kwargs)


def test_coefficients_forget_a_step_that_was_dropped():
    """backward() followed by zero_grad() must leave nothing behind for the next step."""
    torch.manual_seed(0)
    x = torch.randn(5, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        basis = KernelBasis.with_coupling(torch.arange(3.0), 0.4)
        net = CStarNet(nn.Linear(2, 1), basis, storage="coefficients")
    grads = []
    for dropped in (False, True):
        for set_to_none in (True, False):
            net.zero_grad()
            if dropped:
                net(x).pow(2).sum().backward()
                net.zero_grad(set_to_none=set_to_none)
            net(x).pow(2).sum().backward()
            net.transform_grads()
            grads.append(net.stored()["weight"].grad.clone())
    assert all(torch.equal(g, grads[0]) for g in grads)


def test_arguments_with_a_wrong_form_are_refused():
    basis = KernelBasis.equidistant(3, 0.3)
    net = CStarNet(torch.nn.Linear(3, 2), basis)
    with pytest.raises(ValueError, match="tuple of arguments"):
        net(per_node=torch.randn(3, 3, 3))
    with pytest.raises(ValueError, match="init_noise"):
        CStarNet(torch.nn.Linear(3, 2), basis, init_noise=-1.0)
