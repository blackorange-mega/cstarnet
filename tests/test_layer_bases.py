"""Coupling chosen per layer: CStarNet(..., layer_bases=...)."""
import copy

import pytest
import torch
from torch import nn

from cstarnet import CStarNet, KernelBasis


@pytest.fixture(autouse=True)
def double_precision():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(old)


def mlp():
    return nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 3))


def losses(net, x, y):
    out = net(per_node=(x,))
    return (out - y).pow(2).mean(dim=(1, 2))


def eq(c, l=3):
    return KernelBasis.equidistant(l, c)


def test_each_layer_gets_its_own_projection():
    net = CStarNet(mlp(), eq(0.9), lam=0.3, init="independent", layer_bases={"4": eq(0.0), "2.bias": eq(0.5)})
    x, y = torch.randn(3, 7, 4), torch.randn(3, 7, 3)
    raw = torch.autograd.grad(losses(net, x, y).sum(), list(net.node_values.values()))
    net.backward(losses(net, x, y))
    want = {"0.weight": 0.9, "0.bias": 0.9, "2.weight": 0.9, "2.bias": 0.5, "4.weight": 0.0, "4.bias": 0.0}
    for (name, p), g in zip(net.stored().items(), raw):
        pg = eq(want[name]).project(g)
        assert torch.allclose(p.grad, pg + 0.3 * pg.mean(0, keepdim=True), atol=1e-12)
        assert net.basis_of(name).coupling() == pytest.approx(want[name], abs=1e-5)


def test_same_basis_everywhere_changes_nothing():
    base, x, y = mlp(), torch.randn(3, 7, 4), torch.randn(3, 7, 3)
    a = CStarNet(base, eq(0.6), lam=0.1)
    b = CStarNet(base, eq(0.2), lam=0.1, layer_bases={k: eq(0.6) for k in ("0", "2", "4")})
    for net in (a, b):
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(5):
            opt.zero_grad()
            net.backward(losses(net, x, y))
            opt.step()
    for p, q in zip(a.stored().values(), b.stored().values()):
        assert torch.allclose(p, q, atol=1e-12)


def test_shared_body_with_separate_heads():
    """Coupling 1 in the body and 0 in the head is hard parameter sharing: one body, l heads."""
    l, lr = 3, 0.05
    base, x, y = mlp(), torch.randn(l, 7, 4), torch.randn(l, 7, 3)
    ones = KernelBasis(torch.eye(l), gamma=1e-14, mu=0.1)          # P = all ones / (l + mu)
    net = CStarNet(base, ones, layer_bases={"4": eq(0.0)})
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    body = copy.deepcopy(base[:4])
    heads = [copy.deepcopy(base[4]) for _ in range(l)]
    ref = torch.optim.SGD([{"params": body.parameters(), "lr": lr / (l + 0.1)},
                           {"params": [p for h in heads for p in h.parameters()], "lr": lr}], lr=lr)
    for _ in range(20):
        opt.zero_grad()
        net.backward(losses(net, x, y))
        opt.step()
        ref.zero_grad()
        sum((heads[k](body(x[k])) - y[k]).pow(2).mean() for k in range(l)).backward()
        ref.step()
    values = net.stored()
    for k in range(l):
        assert torch.allclose(values["0.weight"][k], body[0].weight, atol=1e-9)
        assert torch.allclose(values["4.weight"][k], heads[k].weight, atol=1e-9)
    assert not torch.allclose(values["4.weight"][0], values["4.weight"][1])


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("storage", ["values", "coefficients"])
def test_evaluation_at_a_point_uses_the_layer_basis(storage, center):
    nodes = torch.linspace(0, 1, 4)
    wide, narrow = KernelBasis(nodes, gamma=10.0), KernelBasis(nodes, gamma=30.0)
    net = CStarNet(mlp(), wide, init="independent", storage=storage, layer_bases={"4": narrow})
    z = torch.tensor(0.37)
    at, values = net.params_at(z, center=center), net.stacked_params()
    for name, basis in (("0.weight", wide), ("4.weight", narrow)):
        v = values[name].detach()
        if storage == "coefficients":
            c = net.stored()[name].detach()
            if center:
                want = basis.evaluate(v - v.mean(0), z) + v.mean(0)
            else:
                want = basis.evaluate_coefficients(c, z)
        else:
            want = basis.evaluate(v - v.mean(0), z) + v.mean(0) if center else basis.evaluate(v, z)
        assert torch.allclose(at[name], want.reshape(at[name].shape), atol=1e-10)


def test_state_dict_keeps_layer_bases_and_old_files_load():
    a = CStarNet(mlp(), eq(0.9), init="independent", layer_bases={"4": eq(0.1)})
    b = CStarNet(mlp(), eq(0.5))
    b.load_state_dict(a.state_dict())
    assert b.basis_of("4.bias").coupling() == pytest.approx(0.1, abs=1e-5)
    assert b.basis_of("0.bias").coupling() == pytest.approx(0.9, abs=1e-5)
    old = a.state_dict()
    del old["_extra_state"]["layer_bases"]                          # as written by version 0.5
    c = CStarNet(mlp(), eq(0.5))
    c.load_state_dict(old)
    assert c.layer_bases == {} and c.basis_of("4.bias").coupling() == pytest.approx(0.9, abs=1e-5)
    assert "coupling[4]=0.1" in repr(b)


def test_longest_key_wins_and_names_are_whole():
    net = nn.Module()
    net.enc, net.enc2 = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)), nn.Linear(2, 2)
    net.forward = lambda x: x
    c = CStarNet(net, eq(0.2), layer_bases={"enc": eq(0.6), "enc.1": eq(0.8)})
    got = {n: round(c.basis_of(n).coupling(), 3) for n in ("enc.0.weight", "enc.1.weight", "enc2.weight")}
    assert got == {"enc.0.weight": 0.6, "enc.1.weight": 0.8, "enc2.weight": 0.2}


def test_warning_looks_at_the_layers_too():
    with pytest.warns(UserWarning, match="strong coupling"):
        CStarNet(mlp(), eq(0.1), storage="coefficients", layer_bases={"4": eq(0.9)})


def test_wrong_input():
    with pytest.raises(ValueError, match="names no parameter"):
        CStarNet(mlp(), eq(0.5), layer_bases={"head": eq(0.1)})
    with pytest.raises(ValueError, match="names no parameter"):
        CStarNet(mlp(), eq(0.5), layer_bases={"1": eq(0.1)})        # Tanh has no parameters
    with pytest.raises(ValueError, match="same nodes"):
        CStarNet(mlp(), eq(0.5), layer_bases={"4": eq(0.1, l=4)})
    uneven = KernelBasis(torch.eye(3), weights=torch.tensor([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="same weights"):
        CStarNet(mlp(), eq(0.5), layer_bases={"4": uneven})
    with pytest.raises(ValueError, match="no parameter"):
        CStarNet(mlp(), eq(0.5)).basis_of("head")
