import pytest
import torch
from torch import nn

from cstarnet import FiniteGroup, GroupAlgebraLinear, GroupAlgebraMLP

torch.set_default_dtype(torch.float64)


def test_groups():
    s3 = FiniteGroup.symmetric(3)
    assert s3.order == 6 and not s3.is_abelian
    assert s3.elements[s3.identity] == (0, 1, 2)
    e = torch.full((6,), s3.identity)
    assert torch.equal(s3.table[torch.arange(6), s3.inverse], e)
    assert FiniteGroup.cyclic(5).is_abelian


@pytest.mark.parametrize("table", [
    [[0, 0], [1, 1]],                                             # not a Latin square
    [[1, 0], [0, 1]],                                             # Z/2 with its elements swapped is fine
    [[0, 2, 1], [2, 1, 0], [1, 0, 2]],                            # no identity
])
def test_bad_tables(table):
    if table == [[1, 0], [0, 1]]:
        assert FiniteGroup(torch.tensor(table)).identity == 1
        return
    with pytest.raises(ValueError):
        FiniteGroup(torch.tensor(table))


def test_non_associative_table_is_refused():
    loop = [[0, 1, 2, 3, 4], [1, 0, 3, 4, 2], [2, 4, 0, 1, 3], [3, 2, 4, 0, 1], [4, 3, 1, 2, 0]]
    with pytest.raises(ValueError, match="associative"):
        FiniteGroup(torch.tensor(loop))


def test_linear_is_the_group_algebra_product():
    """(w x)(g) = sum_h w(h) x(h^{-1} g), written out."""
    g3 = FiniteGroup.symmetric(3)
    lin = GroupAlgebraLinear(2, 3, g3)
    x = torch.randn(4, 2, 6)
    ref = torch.zeros(4, 3, 6)
    for g in range(6):
        for h in range(6):
            k = g3.table[g3.inverse[h], g]
            ref[:, :, g] += x[:, :, k] @ lin.weight[:, :, h].T
    assert torch.allclose(lin(x), ref + lin.bias, atol=1e-12)


def test_cyclic_layer_is_a_circular_convolution():
    lin = GroupAlgebraLinear(1, 1, FiniteGroup.cyclic(5))
    x = torch.randn(1, 1, 5)
    f = torch.fft.ifft(torch.fft.fft(lin.weight[0, 0]) * torch.fft.fft(x[0, 0])).real
    assert torch.allclose(lin(x)[0, 0], f, atol=1e-12)


@pytest.mark.parametrize("group", [FiniteGroup.symmetric(3), FiniteGroup.cyclic(4)])
def test_mlp_is_equivariant_to_right_translations(group):
    torch.manual_seed(0)
    net = GroupAlgebraMLP([3, 8, 8, 2], group)
    x = torch.randn(5, 3, group.order)
    y = net(x)
    for h in range(group.order):
        shift = group.table[:, h]
        assert torch.allclose(net(x[..., shift]), y[..., shift], atol=1e-12)
    assert not torch.allclose(y[..., shift], y)


def test_free_bias_breaks_equivariance():
    group = FiniteGroup.symmetric(3)
    lin = GroupAlgebraLinear(2, 2, group, free_bias=True)
    nn.init.normal_(lin.bias)
    x, shift = torch.randn(4, 2, 6), group.table[:, 3]
    assert not torch.allclose(lin(x[..., shift]), lin(x)[..., shift])


def test_orbit_gives_permutation_invariant_predictions():
    torch.manual_seed(1)
    group = FiniteGroup.symmetric(3)
    net = GroupAlgebraMLP([6, 8, 4], group)
    x = torch.randn(5, 3, 2)
    y = net(GroupAlgebraMLP.orbit(x, group)).mean(-1)
    for p in group.elements:
        assert torch.allclose(net(GroupAlgebraMLP.orbit(x[:, list(p)], group)).mean(-1), y, atol=1e-12)
    with pytest.raises(ValueError):
        GroupAlgebraMLP.orbit(torch.randn(5, 4, 2), group)


def test_bad_shape():
    with pytest.raises(ValueError):
        GroupAlgebraLinear(2, 2, FiniteGroup.cyclic(3))(torch.randn(4, 2, 5))


def test_a_group_with_720_elements_needs_little_memory():
    group = FiniteGroup.symmetric(6)                              # the check of associativity once took 6 GB
    assert group.order == 720 and not group.is_abelian


def _dihedral(n):
    elements = [(r, s) for s in (0, 1) for r in range(n)]
    return FiniteGroup(torch.tensor([[elements.index(((a + (-1) ** s * b) % n, (s + t) % 2))
                                      for b, t in elements] for a, s in elements]))


def _quaternions():
    i = torch.tensor([[1j, 0], [0, -1j]], dtype=torch.complex128)
    j = torch.tensor([[0, 1], [-1, 0]], dtype=torch.complex128)
    e = torch.eye(2, dtype=torch.complex128)
    elements = [e, -e, i, -i, j, -j, i @ j, -i @ j]
    return FiniteGroup(torch.tensor([[next(n for n, c in enumerate(elements) if torch.allclose(a @ b, c))
                                      for b in elements] for a in elements]))


# sizes of the irreducible real representations: complex type counts twice, quaternionic type four times
FOURIER_GROUPS = [(FiniteGroup.cyclic(1), [1]), (FiniteGroup.cyclic(7), [1, 2, 2, 2]),
                  (_dihedral(4), [1, 1, 1, 1, 2]), (_quaternions(), [1, 1, 1, 1, 4]),
                  (FiniteGroup.symmetric(4), [1, 1, 2, 3, 3])]


@pytest.mark.parametrize("group, dims", FOURIER_GROUPS)
def test_fourier_basis_is_a_complete_set_of_representations(group, dims):
    basis, n = group.fourier, group.order
    assert basis.dims == dims
    assert torch.allclose(basis.forward @ basis.inverse, torch.eye(n), atol=1e-10)
    start = 0
    for d in dims:
        rho = basis.forward[:, start:start + d * d].reshape(n, d, d)
        assert torch.allclose(rho[:, None] @ rho[None], rho[group.table], atol=1e-10)
        assert torch.allclose(rho @ rho.transpose(1, 2), torch.eye(d).expand(n, d, d), atol=1e-10)
        start += d * d


@pytest.mark.parametrize("group", [g for g, _ in FOURIER_GROUPS])
def test_fourier_and_direct_layers_agree(group):
    torch.manual_seed(2)
    direct = GroupAlgebraLinear(3, 4, group, fourier=False)
    fast = GroupAlgebraLinear(3, 4, group, fourier=True)
    fast.load_state_dict(direct.state_dict())
    x = torch.randn(5, 3, group.order)
    xs = [x.clone().requires_grad_(), x.clone().requires_grad_()]
    target = torch.randn(5, 4, group.order)
    for layer, inp in zip((direct, fast), xs):
        ((layer(inp) - target) ** 2).sum().backward()
    assert torch.allclose(direct(x), fast(x), atol=1e-10)
    assert torch.allclose(direct.weight.grad, fast.weight.grad, atol=1e-9)
    assert torch.allclose(xs[0].grad, xs[1].grad, atol=1e-9)


def test_default_way_to_compute():
    assert not GroupAlgebraLinear(1, 1, FiniteGroup.symmetric(4)).fourier
    net = GroupAlgebraMLP([1, 2, 1], FiniteGroup.symmetric(5))
    assert all(layer.fourier and "quotient" not in dict(layer.named_buffers()) for layer in net.layers)
    assert not GroupAlgebraMLP([1, 1], FiniteGroup.symmetric(5), fourier=False).layers[0].fourier


def test_fourier_layer_in_single_precision_and_under_vmap():
    group = FiniteGroup.symmetric(4)
    layer = GroupAlgebraLinear(2, 2, group, fourier=True).float()
    x = torch.randn(3, 5, 2, 24, dtype=torch.float32)
    y = torch.func.vmap(layer)(x)
    assert y.dtype == torch.float32
    assert torch.allclose(y[1], layer(x[1]), atol=1e-5)
