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
