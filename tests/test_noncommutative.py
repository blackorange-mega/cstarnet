import pytest
import torch

from cstarnet.noncommutative import DiagonalActivation, MatrixAlgebraLinear, MatrixAlgebraMLP, structure_mask

torch.set_default_dtype(torch.float64)


def test_masks():
    assert torch.equal(structure_mask(3, "diagonal"), torch.eye(3))
    assert structure_mask(4, "block", [2, 2]).sum() == 8
    with pytest.raises(ValueError):
        structure_mask(4, "block", [3, 2])


def test_linear_is_matrix_product():
    lin = MatrixAlgebraLinear(2, 3, 4, torch.ones(4, 4))
    h = torch.randn(5, 2, 4, 4)
    out = lin(h)
    ref = torch.zeros(5, 3, 4, 4)
    for n in range(5):
        for o in range(3):
            ref[n, o] = lin.bias[o] + sum(lin.weight[o, i] @ h[n, i] for i in range(2))
    assert torch.allclose(out, ref, atol=1e-12)


def test_diagonal_activation_leaves_offdiagonal():
    h = torch.randn(2, 3, 4, 4)
    out = DiagonalActivation(torch.relu)(h)
    eye = torch.eye(4, dtype=torch.bool)
    assert torch.equal(out[..., ~eye], h[..., ~eye])
    assert torch.equal(torch.diagonal(out, dim1=-2, dim2=-1), torch.relu(torch.diagonal(h, dim1=-2, dim2=-1)))


def test_diagonal_structure_equals_independent_mlps():
    torch.manual_seed(0)
    d = 3
    net = MatrixAlgebraMLP([4, 6, 2], d, structure="diagonal", act=torch.tanh)
    x = torch.randn(7, d, 4)
    y, off = net(x)
    assert off.item() == 0.0
    l1, l2 = net.layers[0], net.layers[2]
    for j in range(d):
        h = torch.tanh(x[:, j] @ l1.weight[:, :, j, j].T + l1.bias[:, j, j])
        ref = h @ l2.weight[:, :, j, j].T + l2.bias[:, j, j]
        assert torch.allclose(y[:, j], ref, atol=1e-12)


def test_outputs_depend_only_on_own_input():
    """Left multiplication keeps columns apart: sub-model j sees only x[:, j]."""
    torch.manual_seed(1)
    net = MatrixAlgebraMLP([4, 8, 8, 2], 3, structure="full")
    x = torch.randn(5, 3, 4)
    y0, _ = net(x)
    x2 = x.clone()
    x2[:, 1] += 1.0
    y1, _ = net(x2)
    assert torch.allclose(y0[:, 0], y1[:, 0], atol=1e-12)
    assert not torch.allclose(y0[:, 1], y1[:, 1])


def _grad_support(net, j, x):
    net.zero_grad()
    y, _ = net(x)
    y[:, j].sum().backward()
    return [(p.grad.abs() > 0) for p in net.parameters()]


def test_full_structure_shares_parameters_between_submodels():
    """The coupling is through shared weights: two sub-models' outputs both
    depend on the same middle-layer entries."""
    torch.manual_seed(2)
    net = MatrixAlgebraMLP([4, 8, 8, 2], 3, structure="full")
    x = torch.randn(5, 3, 4)
    s0, s1 = _grad_support(net, 0, x), _grad_support(net, 1, x)
    shared = sum(int((a & b).sum()) for a, b in zip(s0, s1))
    assert shared > 0


def test_block_structure_isolates_groups():
    torch.manual_seed(3)
    net = MatrixAlgebraMLP([4, 8, 8, 2], 4, structure="block", blocks=[2, 2])
    x = torch.randn(5, 4, 4)
    s0, s1, s3 = (_grad_support(net, j, x) for j in (0, 1, 3))
    assert sum(int((a & b).sum()) for a, b in zip(s0, s1)) > 0      # same group
    assert sum(int((a & b).sum()) for a, b in zip(s0, s3)) == 0     # other group


def test_parameter_count():
    full = MatrixAlgebraMLP([4, 8, 2], 3, structure="full")
    diag = MatrixAlgebraMLP([4, 8, 2], 3, structure="diagonal")
    per_model = 4 * 8 + 8 + 8 * 2 + 2
    assert diag.parameter_count() == 3 * per_model
    assert full.parameter_count() == 9 * per_model


def test_training_reduces_loss_and_offdiag():
    torch.manual_seed(3)
    d = 3
    net = MatrixAlgebraMLP([2, 16, 1], d, structure="full")
    x = torch.randn(64, d, 2)
    y = torch.sin(x.sum(-1, keepdim=True))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    first = None
    for _ in range(300):
        opt.zero_grad()
        pred, off = net(x)
        loss = ((pred - y) ** 2).mean() + 0.1 * off
        first = loss.item() if first is None else first
        loss.backward()
        opt.step()
    assert loss.item() < 0.3 * first


def test_bad_input_shape():
    net = MatrixAlgebraMLP([4, 2], 3)
    with pytest.raises(ValueError):
        net(torch.randn(5, 4))


def _shared_by_brute_force(net, n_in):
    support = torch.zeros(sum(p.numel() for p in net.parameters()), dtype=torch.long)
    x = torch.randn(16, net.d, n_in)
    for j in range(net.d):
        support += torch.cat([s.flatten() for s in _grad_support(net, j, x)]).long()
    return int((support > 1).sum())


@pytest.mark.parametrize("structure,blocks", [("full", None), ("block", [2, 1, 1]), ("diagonal", None)])
@pytest.mark.parametrize("sizes", [[4, 2], [4, 5, 2], [4, 5, 6, 2], [4, 5, 6, 7, 2]])
def test_shared_parameter_count(sizes, structure, blocks):
    torch.manual_seed(4)
    net = MatrixAlgebraMLP(sizes, 4, structure, blocks)
    count = net.shared_parameter_count()
    assert count == _shared_by_brute_force(net, 4)
    if len(sizes) <= 3 or structure == "diagonal":
        assert count == 0                                          # one hidden layer never couples


def test_one_hidden_layer_trains_like_separate_nets():
    torch.manual_seed(5)
    net = MatrixAlgebraMLP([4, 8, 2], 3)
    control = net.unshared()
    x, y = torch.randn(16, 3, 4), torch.randn(16, 3, 2)
    for m in (net, control):
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for _ in range(20):
            opt.zero_grad()
            ((m(x)[0] - y) ** 2).mean().backward()
            opt.step()
    assert torch.allclose(net(x)[0], control(x)[0], atol=1e-10)


def test_two_hidden_layers_do_not():
    torch.manual_seed(5)
    net = MatrixAlgebraMLP([4, 8, 8, 2], 3)
    control = net.unshared()
    x, y = torch.randn(16, 3, 4), torch.randn(16, 3, 2)
    assert torch.allclose(net(x)[0], control(x)[0], atol=1e-12)    # same function at the start
    for m in (net, control):
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        ((m(x)[0] - y) ** 2).mean().backward()
        opt.step()
    assert not torch.allclose(net(x)[0], control(x)[0])


def test_unshared_control_keeps_the_offdiagonal_penalty():
    """At equal weights the control has the penalty of the shared net, and the same gradients in total."""
    torch.manual_seed(0)
    net = MatrixAlgebraMLP([4, 6, 6, 2], 3).double()
    control = net.unshared()
    x = torch.randn(5, 3, 4, dtype=torch.float64)
    (y, off), (y2, off2) = net(x), control(x)
    assert off > 0 and torch.allclose(y, y2) and torch.allclose(off, off2)
    (y.pow(2).sum() + off).backward()
    (y2.pow(2).sum() + off2).backward()
    for (name, p), *copies in zip(net.named_parameters(), *(c.parameters() for c in control.copies)):
        assert torch.allclose(p.grad, sum(c.grad for c in copies)), name


@pytest.mark.parametrize("blocks", [[4, -1], [3, 0]])
def test_blocks_must_be_positive(blocks):
    with pytest.raises(ValueError):
        structure_mask(3, "block", blocks)
