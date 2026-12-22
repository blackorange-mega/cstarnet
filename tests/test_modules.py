"""CStarNet and HyperNet with real modules: modes, buffers, devices, accumulation, saving."""
import copy
import pickle

import pytest
import torch
from torch import nn

from cstarnet import CStarNet, HyperNet, KernelBasis

torch.set_default_dtype(torch.float64)
NODES = torch.tensor([[0.0], [1.0], [2.0]])


def basis(coupling=0.7):
    return KernelBasis.with_coupling(NODES, coupling)


def families(base, **kw):
    yield CStarNet(base, basis(), **kw)
    yield HyperNet(base, NODES, **kw)


# ---------------------------------------------------------------------- modes
def test_eval_reaches_the_base_network():
    x = torch.randn(6, 4)
    for net in families(nn.Sequential(nn.Linear(4, 16), nn.Dropout(0.5), nn.Linear(16, 1))):
        assert not torch.equal(net(x), net(x))
        net.eval()
        assert torch.equal(net(x), net(x))
        assert not net.module_at_node(0).training and not net.module_at(torch.tensor([0.5])).training
        assert net.train().module_at_node(0).training


def test_base_in_eval_mode_gives_a_net_in_eval_mode():
    base = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5)).eval()
    assert not CStarNet(base, basis()).training


def test_modes_set_inside_the_base_are_kept():
    base = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout(0.5))
    base[1].eval()                                                 # a common way to freeze statistics
    net = CStarNet(base, basis())
    before = net.stacked_buffers()["1.running_mean"].clone()
    net(torch.randn(8, 4))
    assert net.training and torch.equal(net.stacked_buffers()["1.running_mean"], before)


def test_inside_a_larger_module():
    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = CStarNet(nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout(0.5)), basis())

        def forward(self, x):
            return self.inner(x).mean(0)

    outer, x = Outer(), torch.randn(8, 4)
    outer.eval()
    assert torch.equal(outer(x), outer(x))
    twin = Outer().eval()
    twin.load_state_dict(outer.state_dict())
    assert torch.equal(twin(x), outer(x))
    assert outer.to(torch.float32)(x.float()).dtype == torch.float32


def test_the_callers_module_is_not_modified():
    base = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8))
    before = copy.deepcopy(base.state_dict())
    net = CStarNet(base, basis()).eval().to(torch.float32)
    net.train()(per_node=(torch.randn(3, 9, 4, dtype=torch.float32),))
    assert base.training and base[0].weight.dtype == torch.float64
    assert all(torch.equal(v, before[k]) for k, v in base.state_dict().items())


# -------------------------------------------------------------------- buffers
@pytest.mark.parametrize("vectorize", [True, False])
def test_batchnorm_statistics_are_kept_per_node(vectorize):
    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 2))
    x = torch.randn(3, 16, 4) * torch.tensor([1.0, 2.0, 5.0])[:, None, None]
    alone = [copy.deepcopy(base) for _ in range(3)]
    for net in families(base, vectorize=vectorize):
        if isinstance(net, HyperNet):                              # start all nodes at theta_0
            nn.init.zeros_(net.generator[-1].weight)
        ref = [copy.deepcopy(m) for m in alone]
        for _ in range(3):
            out = net(per_node=(x,))
            assert torch.allclose(out, torch.stack([m(x[k]) for k, m in enumerate(ref)]))
        net.eval()
        for k, m in enumerate(ref):
            m.eval()
            assert torch.allclose(net(per_node=(x,))[k], m(x[k]))
            assert torch.allclose(net.module_at_node(k)(x[k]), m(x[k]))
            assert int(net.module_at_node(k)[1].num_batches_tracked) == 3


def test_batchnorm_statistics_between_nodes():
    net = CStarNet(nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8)), basis())
    net(per_node=(torch.randn(3, 16, 4) * torch.tensor([1.0, 2.0, 50.0])[:, None, None],))
    var = net.stacked_buffers()["1.running_var"]
    for z in (-100.0, 0.5, 1.3, 100.0):
        v = net.module_at(torch.tensor([z]))[1].running_var
        assert (v >= var.min(0).values - 1e-12).all() and (v <= var.max(0).values + 1e-12).all()


# ----------------------------------------------------------- device and dtype
def test_dtype_moves_parameters_buffers_and_members():
    for net in families(nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8))):
        net.to(torch.float32)
        assert net(torch.randn(5, 4, dtype=torch.float32)).dtype == torch.float32
        m = net.module_at(torch.tensor([0.5]))
        assert {t.dtype for t in m.state_dict().values()} == {torch.float32, torch.int64}
        loss = (net(torch.randn(5, 4, dtype=torch.float32)) ** 2).mean((1, 2))
        assert net.backward(loss).dtype == torch.float32


def test_device_move_leaves_nothing_behind():
    for net in families(nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8))):
        net.to("meta")
        tensors = [*net.parameters(), *net.buffers(), *net.template.parameters(), *net.template.buffers()]
        assert {t.device.type for t in tensors} == {"meta"}
        assert net(torch.empty(5, 4, device="meta")).device.type == "meta"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_training_step_on_gpu():
    net = CStarNet(nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Linear(8, 1)), basis()).cuda()
    x = torch.randn(3, 16, 4, device="cuda")
    net.backward((net(per_node=(x,)) ** 2).mean((1, 2)))
    torch.optim.Adam(net.parameters()).step()
    assert net.module_at(torch.tensor([0.5]))(x[0]).device.type == "cuda"


# --------------------------------------------------------------- accumulation
@pytest.mark.parametrize("storage", ["values", "coefficients"])
@pytest.mark.filterwarnings("ignore:storage='coefficients' with strong coupling")
def test_gradient_accumulation_equals_one_large_batch(storage):
    torch.manual_seed(0)
    net = CStarNet(nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1)), basis(), lam=0.4,
                   init="independent", storage=storage)
    x = torch.randn(3, 12, 4)

    def loss(part):
        return (net(per_node=(part,)) ** 2).mean((1, 2)) * part.shape[1] / 12

    net.backward(loss(x))
    whole = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()
    for part in x.split(4, dim=1):
        net.backward(loss(part))
    assert all(torch.allclose(p.grad, g) for p, g in zip(net.parameters(), whole))
    net.zero_grad()                                                # by hand: transform once, at the end
    for part in x.split(4, dim=1):
        loss(part).sum().backward()
    net.transform_grads()
    assert all(torch.allclose(p.grad, g) for p, g in zip(net.parameters(), whole))


def test_failed_backward_keeps_earlier_gradients():
    net = CStarNet(nn.Linear(2, 1), basis())
    net.backward((net(torch.randn(4, 2)) ** 2).mean((1, 2)))
    before = net.node_values["weight"].grad.clone()
    with pytest.raises(RuntimeError):
        net.backward(torch.zeros(3))                               # not connected to any parameter
    assert torch.equal(net.node_values["weight"].grad, before)


# ----------------------------------------------- frozen, tied, odd parameters
def test_frozen_parameters_stay_frozen_everywhere():
    base = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 1))
    base[0].requires_grad_(False)
    for net in families(base):
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=0.1)
        net.backward((net(torch.randn(5, 4)) ** 2).mean((1, 2)))
        opt.step()
        for m in (net.module_at_node(1), *(net.module_at(torch.tensor([z])) for z in (0.5, 9.0))):
            assert torch.equal(m[0].weight, base[0].weight)
            assert not torch.equal(m[1].weight, base[1].weight)
    net = CStarNet(base, basis(), init="independent")
    assert torch.equal(net.module_at_node(2)[0].weight, base[0].weight)


def test_tied_weights_stay_tied():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False)
            self.b.weight = self.a.weight

        def forward(self, x):
            return self.b(torch.tanh(self.a(x)))

    net = CStarNet(Tied(), basis(), init="independent")
    x = torch.randn(5, 4)
    assert len(list(net.parameters())) == 1
    m = net.module_at_node(1)
    assert m.a.weight is m.b.weight and torch.allclose(net(x)[1], m(x))


def test_names_that_differ_only_in_separators():
    class Clash(nn.Module):
        def __init__(self):
            super().__init__()
            self.a__b = nn.Parameter(torch.ones(1))
            self.a = nn.Module()
            self.a.b = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return x * self.a__b + self.a.b

    net = CStarNet(Clash(), basis())
    assert len(list(net.parameters())) == 2
    assert torch.equal(net(torch.ones(1)), torch.ones(3, 1))


def test_independent_init_warns_about_modules_it_cannot_reset():
    class Raw(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(3))

        def forward(self, x):
            return x * self.w

    with pytest.warns(UserWarning, match="could not re-initialise"):
        CStarNet(Raw(), basis(), init="independent")


def test_lazy_and_parameterless_bases_are_refused():
    with pytest.raises(ValueError, match="lazy"):
        CStarNet(nn.LazyLinear(3), basis())
    with pytest.raises(ValueError, match="no parameters"):
        CStarNet(nn.ReLU(), basis())


# ----------------------------------------------------------- kinds of network
@pytest.mark.parametrize("cell", [nn.LSTM, nn.GRU])
def test_recurrent_networks_run_node_by_node(cell):
    torch.manual_seed(0)
    x = torch.randn(3, 2, 5, 4)
    net = CStarNet(cell(4, 6, batch_first=True), basis(), init="independent")
    assert not net.vectorize
    out, _ = net(per_node=(x,))
    for k in range(3):
        assert torch.allclose(out[k], net.module_at_node(k)(x[k])[0])
    net.backward((out ** 2).mean((1, 2, 3)))
    assert all(p.grad is not None for p in net.parameters())


@pytest.mark.parametrize("base,shape", [
    (nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True), (2, 5, 8)),
    (nn.Sequential(nn.Conv2d(1, 4, 3), nn.GroupNorm(2, 4), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                   nn.LazyLinear(3)), (2, 1, 8, 8)),
])
def test_loop_and_vmap_agree(base, shape):
    base(torch.randn(shape))                                       # materialises the lazy layer
    net = CStarNet(base, basis(), init="independent")
    x = torch.randn(3, *shape)
    out = net(per_node=(x,))
    net.vectorize = False
    assert torch.allclose(net(per_node=(x,)), out)
    assert torch.allclose(net.module_at_node(2)(x[2]), out[2])


def test_per_node_shape_is_checked():
    net = CStarNet(nn.Linear(4, 2), basis())
    with pytest.raises(ValueError, match="leading dimension of 3"):
        net(per_node=(torch.randn(5, 4),))
    with pytest.raises(ValueError, match="one loss per node"):
        net.backward(net(torch.randn(5, 4)).sum())


# --------------------------------------------------------------------- saving
def test_state_dict_restores_basis_buffers_and_lam(tmp_path):
    base = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Linear(8, 1))
    net = CStarNet(base, basis(0.9), lam=0.3)
    net(per_node=(torch.randn(3, 16, 4),))
    torch.save(net.state_dict(), tmp_path / "net.pt")
    other = CStarNet(base, KernelBasis(NODES + 5, gamma=3.0, mu=0.5))
    other.load_state_dict(torch.load(tmp_path / "net.pt", weights_only=True))
    z, x = torch.tensor([0.5]), torch.randn(5, 4)
    assert other.lam == 0.3 and other.basis.gamma == net.basis.gamma
    assert torch.equal(net.eval().module_at(z)(x), other.eval().module_at(z)(x))


def test_state_dict_of_version_0_3_still_loads():
    base = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8))
    net = CStarNet(base, basis())
    old = {k: v + 1 for k, v in net.state_dict().items() if k.startswith("node_values.")}
    net.load_state_dict(old)
    assert torch.equal(net.node_values["0__weight"], old["node_values.0__weight"])


def test_state_dict_of_a_different_net_is_refused():
    net = CStarNet(nn.Linear(4, 2), basis())
    with pytest.raises((ValueError, RuntimeError)):
        net.load_state_dict(CStarNet(nn.Linear(4, 2), KernelBasis(torch.arange(4.0))).state_dict())


def test_copy_and_pickle():
    for net in families(nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8))):
        x = torch.randn(5, 4)
        net.eval()
        for twin in (copy.deepcopy(net), pickle.loads(pickle.dumps(net))):
            assert torch.equal(twin(x), net(x))
        assert "CStarNet" in repr(net) or "HyperNet" in repr(net)


# ---------------------------------------------------------------------- basis
def test_basis_is_accurate_in_single_precision():
    """The projector is computed in double precision even when the default dtype is float32."""
    ref = KernelBasis.with_coupling(NODES, 0.99).projector
    torch.set_default_dtype(torch.float32)
    try:
        b = KernelBasis.with_coupling(torch.tensor([[0.0], [1.0], [2.0]]), 0.99)
        assert torch.allclose(b._projector, ref, atol=1e-10)
        assert b.projector.dtype == torch.float32
    finally:
        torch.set_default_dtype(torch.float64)


def test_mu_zero_never_couples_however_wide_the_kernel():
    b = KernelBasis(NODES, gamma=1e-3, mu=0.0)
    assert torch.equal(b.projector, torch.eye(3)) and b.coupling() == 0.0


def test_center_tends_to_the_mean_network():
    net = CStarNet(nn.Linear(4, 2), basis(), init="independent")
    far = net.params_at(torch.tensor([1e3]), center=True)
    for n, v in net.stacked_params().items():
        assert torch.allclose(far[n], v.mean(0))
    same = CStarNet(nn.Linear(4, 2), basis())                      # all nodes equal
    for z in (0.0, 0.5, 7.0):
        for n, v in same.params_at(torch.tensor([z]), center=True).items():
            assert torch.allclose(v, same.stacked_params()[n][0])


@pytest.mark.parametrize("kw", [dict(gamma=0.0), dict(mu=-1.0), dict(weights=torch.zeros(3)),
                                dict(weights=torch.ones(2))])
def test_bad_basis_arguments(kw):
    with pytest.raises(ValueError):
        KernelBasis(NODES, **kw)


def test_bad_nodes():
    with pytest.raises(ValueError, match="finite"):
        KernelBasis(torch.tensor([0.0, float("nan")]))
    with pytest.raises(ValueError, match="distinct"):
        KernelBasis(torch.zeros(2, 1), mu=0.0)
    with pytest.raises(ValueError, match="one point"):
        CStarNet(nn.Linear(2, 1), basis()).module_at(torch.tensor([0.0, 1.0]))


def test_several_points_at_once():
    b = KernelBasis(torch.rand(4, 2), gamma=2.0)
    v = torch.randn(4, 3)
    z = torch.rand(5, 2)
    assert torch.allclose(b.evaluate(v, z), torch.stack([b.evaluate(v, p) for p in z]))


# ------------------------------------------------------------- numerical and autograd corners
def test_inference_mode_first_does_not_break_training():
    for storage in ("values", "coefficients"):
        net = CStarNet(nn.Linear(3, 2), basis(0.4), storage=storage)
        with torch.inference_mode():
            net(torch.randn(2, 3))
            net.module_at(torch.tensor([0.5]))
        net.backward(net(torch.randn(2, 3)).pow(2).flatten(1).mean(1))
        values = torch.randn(3, 2, requires_grad=True)
        net.basis.evaluate(values, torch.tensor([0.5])).sum().backward()
        assert values.grad is not None


@pytest.mark.parametrize("unit", [1e-9, 1e-6, 1.0, 1e6])
def test_with_coupling_does_not_depend_on_the_unit_of_z(unit):
    b = KernelBasis.with_coupling(NODES * unit, 0.7)
    assert abs(b.coupling() - 0.7) < 1e-5
    assert torch.allclose(b.projector, basis().projector, atol=1e-5)


def test_with_coupling_refuses_nodes_that_coincide_or_a_single_node():
    with pytest.raises(ValueError, match="distinct"):
        KernelBasis.with_coupling(torch.tensor([0.0, 0.0, 2.0]), 0.5)
    with pytest.raises(ValueError, match="two nodes"):
        KernelBasis.with_coupling(torch.tensor([0.0]), 0.5)


def test_sparse_embedding_trains_with_dense_gradients():
    ids = torch.randint(0, 6, (5,))
    grads = []
    for sparse in (False, True):
        torch.manual_seed(0)
        net = CStarNet(nn.Embedding(6, 4, sparse=sparse), basis(), init_noise=0.1)
        net.backward(net(ids).pow(2).flatten(1).mean(1))
        grads.append(net.stored()["weight"].grad)
    assert torch.allclose(*grads)


def test_vectorize_false_runs_modules_without_a_batching_rule():
    layer = nn.utils.parametrizations.spectral_norm(nn.Linear(4, 3))
    net, x = CStarNet(layer, basis(), vectorize=False), torch.randn(5, 4)
    net.backward(net(x).pow(2).flatten(1).mean(1))
    net.eval()
    assert torch.allclose(net(x)[1], net.module_at_node(1)(x))
