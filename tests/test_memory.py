"""share_frozen, backward_in_chunks, replaced buffers, DistributedDataParallel: same results."""
import copy
import io
import os
import sys

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from cstarnet import CStarNet, KernelBasis

NODES = 3


@pytest.fixture(autouse=True)
def single_precision():
    before = torch.get_default_dtype()                        # other test files use double precision
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(before)


class Conv(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.ReLU())
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.body(x).mean((2, 3)))


def make(frozen=False, base=None, **kw):
    torch.manual_seed(0)
    base = base or Conv()
    if frozen:
        for p in base.body.parameters():
            p.requires_grad_(False)
    kw.setdefault("init_noise", 0.1)
    return CStarNet(base, KernelBasis.equidistant(NODES, 0.4), lam=0.1,
                    layer_bases={"head": KernelBasis.equidistant(NODES, 0.1)}, **kw)


def data(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(NODES, 6, 1, 8, 8, generator=g), torch.randint(0, 2, (NODES, 6), generator=g)


def losses(net, x, y):
    out = net(per_node=(x,))
    return F.cross_entropy(out.reshape(-1, 2), y.reshape(-1), reduction="none").reshape(NODES, -1).mean(1)


def same(a, b, tol=1e-5):
    a, b = a.state_dict(), b.state_dict()
    assert a.keys() == b.keys()
    for k, v in a.items():
        if isinstance(v, torch.Tensor):
            assert v.shape == b[k].shape and torch.allclose(v.float(), b[k].float(), atol=tol), k


@pytest.mark.parametrize("storage", ["values", "coefficients"])
@pytest.mark.parametrize("vectorize", [True, False])
@pytest.mark.parametrize("chunk_size", [1, 2, 5])
def test_chunks_train_like_backward(storage, vectorize, chunk_size):
    a, b = (make(storage=storage, vectorize=vectorize) for _ in range(2))
    oa, ob = (torch.optim.SGD(n.parameters(), 0.1, momentum=0.9) for n in (a, b))
    for step in range(3):
        oa.zero_grad()
        ob.zero_grad()
        for i in range(2):                                    # gradient accumulation
            x, y = data(10 * step + i)
            la = losses(a, x, y)
            a.backward(la)
            lb = b.backward_in_chunks(F.cross_entropy, per_node=(x,), targets=(y,), chunk_size=chunk_size)
            assert not lb.requires_grad and torch.allclose(la.detach(), lb, atol=1e-5)
        oa.step()
        ob.step()
    same(a, b)


def test_chunks_hold_the_activations_of_one_chunk():
    def saved(run):
        held = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: (held.append(t.numel()), t)[1], lambda t: t):
            run()
        return held

    net, (x, y) = make(vectorize=False), data()
    peak = []

    def loss_fn(o, t):
        peak.append(sum(held))
        held.clear()
        return F.cross_entropy(o, t)

    held = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (held.append(t.numel()), t)[1], lambda t: t):
        net.backward_in_chunks(loss_fn, per_node=(x,), targets=(y,))
    assert len(peak) == NODES and 2 * max(peak) < sum(saved(lambda: losses(net, x, y)))


def test_chunks_check_their_input():
    net, (x, y) = make(), data()
    with pytest.raises(ValueError, match="chunk_size"):
        net.backward_in_chunks(F.cross_entropy, per_node=(x,), targets=(y,), chunk_size=0)
    with pytest.raises(ValueError, match="leading dimension"):
        net.backward_in_chunks(F.cross_entropy, per_node=(x,), targets=(y[:2],))
    with pytest.raises(ValueError, match="scalar"):
        net.backward_in_chunks(lambda o, t: o[0], per_node=(x,), targets=(y,))


@pytest.mark.parametrize("storage", ["values", "coefficients"])
@pytest.mark.parametrize("vectorize", [True, False])
def test_shared_frozen_parameters_give_the_same_net(storage, vectorize):
    a = make(True, storage=storage, vectorize=vectorize)
    b = make(True, storage=storage, vectorize=vectorize, share_frozen=True)
    b.load_state_dict(a.state_dict())
    assert b.node_values["body__0__weight"].shape[0] == 1
    x, y = data()
    for n in (a, b):
        kind = torch.optim.Adam if storage == "values" else torch.optim.SGD
        opt = kind(n.parameters(), 0.01)
        for _ in range(3):
            opt.zero_grad()
            n.backward(losses(n, x, y))
            opt.step()
        opt.zero_grad()
        n.backward_in_chunks(F.cross_entropy, per_node=(x,), targets=(y,), chunk_size=2)
        opt.step()
    same(a, b)
    a.eval()
    b.eval()
    assert torch.allclose(a(x[0]), b(x[0]), atol=1e-5)
    z = torch.tensor([0.0, 0.0, 0.0])[: a.basis.nodes.shape[1]]
    assert torch.allclose(a.module_at(z)(x[0]), b.module_at(z)(x[0]), atol=1e-5)
    assert torch.allclose(a.module_at_node(1)(x[0]), b.module_at_node(1)(x[0]), atol=1e-5)


def test_shared_frozen_state_dicts_and_copies():
    a, b = make(True), make(True, share_frozen=True)
    b.load_state_dict(a.state_dict())
    file = io.BytesIO()
    torch.save(b.state_dict(), file)
    file.seek(0)
    c = make(True, init_noise=0.3)
    c.load_state_dict(torch.load(file, weights_only=False))
    same(a, c)
    same(copy.deepcopy(b), a)
    same(b.double().float(), a)
    bad = a.state_dict()
    bad["node_values.body__0__weight"] = torch.randn_like(bad["node_values.body__0__weight"])
    with pytest.raises(ValueError, match="differ between the nodes"):
        b.load_state_dict(bad)


def test_share_frozen_changes_nothing_when_all_or_none_are_frozen():
    x, _ = data()
    assert make(share_frozen=True)(per_node=(x,)).shape == (NODES, 6, 2)
    base = Conv().requires_grad_(False)
    assert make(base=base, share_frozen=True)(per_node=(x,)).shape == (NODES, 6, 2)


class Counter(nn.Module):
    """Replaces its buffers instead of updating them."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 2)
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("steps", torch.tensor(0))

    def forward(self, x):
        self.mean = 0.5 * self.mean + 0.5 * x.mean(0)
        self.steps = self.steps + 1
        return self.lin(x - self.mean)


@pytest.mark.parametrize("vectorize", [True, False])
def test_replaced_buffers_are_kept(vectorize):
    base = Counter()
    net = CStarNet(base, KernelBasis.equidistant(NODES, 0.3), vectorize=vectorize)
    x = torch.randn(NODES, 5, 3)
    alone = [copy.deepcopy(base) for _ in range(NODES)]
    for step in range(3):
        out = net(per_node=(x + step,)).detach()
        for k in range(NODES):
            assert torch.allclose(out[k], alone[k](x[k] + step), atol=1e-6)
    assert net.stacked_buffers()["steps"].tolist() == [3] * NODES
    assert torch.allclose(net.stacked_buffers()["mean"], torch.stack([m.mean for m in alone]), atol=1e-6)
    net.backward_in_chunks(lambda o: o.pow(2).mean(), per_node=(x,))
    assert net.stacked_buffers()["steps"].tolist() == [4] * NODES


def _train(net, call, part):
    opt = torch.optim.SGD(net.parameters(), 0.1)
    for step in range(3):
        g = torch.Generator().manual_seed(step)
        x, y = (torch.randn(NODES, 8, n, generator=g)[:, part] for n in (3, 2))
        opt.zero_grad()
        loss = (call(per_node=(x,)) - y).pow(2).mean((1, 2))
        copy.deepcopy(net).module_at_node(0)                  # must not disturb the step
        net.module_at_node(0)
        net.backward(loss)
        opt.step()
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def _mlp(storage):
    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 2))
    base[0].requires_grad_(False)
    return CStarNet(base, KernelBasis.equidistant(NODES, 0.4), lam=0.1, init="independent", share_frozen=True,
                    storage=storage)


def _worker(rank, folder, storage):
    torch.distributed.init_process_group("gloo", f"file://{folder}/store", rank=rank, world_size=2)
    net = _mlp(storage)
    v = _train(net, nn.parallel.DistributedDataParallel(net), slice(4 * rank, 4 * rank + 4))
    torch.save(v, f"{folder}/{rank}.pt")
    torch.distributed.barrier()
    os._exit(0)                               # closing the group can hang in old PyTorch versions


@pytest.mark.skipif(sys.platform != "linux", reason="gloo with spawned processes is tested on Linux only")
@pytest.mark.parametrize("storage", ["values", "coefficients"])
def test_distributed_data_parallel_equals_one_process(tmp_path, storage):
    torch.multiprocessing.spawn(_worker, (str(tmp_path), storage), nprocs=2)
    net = _mlp(storage)
    want = _train(net, net, slice(0, 8))
    for rank in (0, 1):
        assert torch.allclose(torch.load(tmp_path / f"{rank}.pt"), want, atol=1e-6)


class Memory(nn.Module):
    """The new state depends on the old one through a trained layer: the backward pass needs the old state."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 3)
        self.register_buffer("state", torch.ones(3))

    def forward(self, x):
        self.state = torch.tanh(self.lin(self.state) + x.mean(0))
        return self.state


@pytest.mark.parametrize("vectorize", [True, False])
def test_replacing_a_buffer_that_the_backward_pass_needs(vectorize):
    base = Memory()
    net = CStarNet(base, KernelBasis.equidistant(NODES, 0.0), vectorize=vectorize)
    x = torch.randn(NODES, 5, 3)
    alone = [copy.deepcopy(base) for _ in range(NODES)]
    for _ in range(2):
        net.zero_grad()
        net.backward(net(per_node=(x,)).sum(1))
        for k, m in enumerate(alone):
            m.zero_grad()
            m(x[k]).sum().backward()
            assert torch.allclose(net.node_values["lin__weight"].grad[k], m.lin.weight.grad, atol=1e-6)
            m.state = m.state.detach()
    grad = net.node_values["lin__weight"].grad.clone()
    assert net.backward_in_chunks(lambda o: o.sum(), per_node=(x,)).shape == (NODES,)
    assert not torch.equal(net.node_values["lin__weight"].grad, grad)
