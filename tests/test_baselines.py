import torch
from torch import nn

from cstarnet.baselines import HyperNet

torch.set_default_dtype(torch.float64)


def base():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 2))


def test_shapes_and_init_close_to_base():
    b = base()
    nodes = torch.linspace(0, 1, 4)[:, None]
    hn = HyperNet(b, nodes, init_scale=0.0)
    x = torch.randn(5, 3)
    out = hn(x)
    assert out.shape == (4, 5, 2)
    for k in range(4):
        assert torch.allclose(out[k], b(x), atol=1e-12)


def test_module_at_matches_forward_at_node():
    hn = HyperNet(base(), torch.linspace(0, 1, 3)[:, None], init_scale=0.5)
    x = torch.randn(5, 3)
    assert torch.allclose(hn.module_at(torch.tensor([0.5]))(x), hn(x)[1], atol=1e-12)


def test_training_reduces_loss():
    torch.manual_seed(1)
    nodes = torch.linspace(0, 1, 5)[:, None]
    hn = HyperNet(base(), nodes)
    x = torch.randn(32, 3)
    # target depends on z: y_k = sin(x) * (1 + z_k)
    y = torch.sin(x[:, :2])[None] * (1 + nodes[:, :, None])
    opt = torch.optim.Adam(hn.parameters(), lr=1e-2)
    first = None
    for _ in range(300):
        opt.zero_grad()
        loss = ((hn(x) - y) ** 2).mean()
        first = loss.item() if first is None else first
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def test_template_not_trained():
    b = base()
    hn = HyperNet(b, torch.zeros(2, 1))
    names = [n for n, _ in hn.named_parameters()]
    assert all(n.startswith("generator") for n in names)
