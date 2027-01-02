import numpy as np
import pytest

from microtorch._tensor import tensor, zeros, zeros_like, ones, ones_like, arange
from microtorch.utils.errors import MicrotorchError


def make(*shape):
    """Same values (0, 1, 2, ...) as a numpy array and as a Tensor."""
    a = np.arange(np.prod(shape), dtype="float32").reshape(shape)
    return a, tensor(a.tolist())

def check(t, a):
    assert t.shape == a.shape
    assert t.tolist() == a.tolist()


# Each line: the operation on a (2, 3) Tensor, then the same one in numpy
@pytest.mark.parametrize("op, np_op", [
    (lambda t: t[1],                     lambda a: a[1]),
    (lambda t: t[-1, 1:],                lambda a: a[-1, 1:]),
    (lambda t: t[:, ::-1],               lambda a: a[:, ::-1]),
    (lambda t: t.transpose(),            lambda a: a.T),
    (lambda t: t.transpose()[1:],        lambda a: a.T[1:]),
    (lambda t: t.permute((1, 0)),        lambda a: a.transpose(1, 0)),
    (lambda t: t.unsqueeze(1),           lambda a: a[:, None, :]),
    (lambda t: t.unsqueeze(-1),          lambda a: a[:, :, None]),
    (lambda t: t[:1].squeeze(),          lambda a: a[:1].squeeze()),
    (lambda t: t[:1].expand((4, 3)),     lambda a: np.broadcast_to(a[:1], (4, 3))),
    (lambda t: t.reshape((3, -1)),       lambda a: a.reshape(3, -1)),
    (lambda t: t.transpose().reshape((6,)), lambda a: a.T.reshape(6)),
    (lambda t: t[:, 1:].clone(),         lambda a: a[:, 1:].copy()),
])
def test_views(op, np_op):
    a, t = make(2, 3)
    check(op(t), np_op(a))
    check(t, a) # the original must not change

def test_setitem():
    a, t = make(2, 3)
    a[1, 2] = 9;      t[1, 2] = 9
    a[0] = [7, 8, 9]; t[0] = tensor([7, 8, 9])
    a[:, 1] = 5;      t[:, 1] = 5
    check(t, a)

def test_setitem_overlap():
    t = tensor([1, 2, 3])
    t[:] = t[::-1]
    assert t.tolist() == [3, 2, 1]


def test_view_shares_memory_but_clone_does_not():
    _, t = make(2, 3)
    t.transpose()[0, 1] = 99
    assert t[1, 0].item() == 99
    t.clone()[0, 0] = -1
    assert t[0, 0].item() == 0


@pytest.mark.parametrize("bad", [
    lambda t: t[2],                      # index out of range
    lambda t: t[0, 0, 0],                # too many indices
    lambda t: t + tensor([1, 2]),        # (2, 3) and (2,)
    lambda t: t.expand((4, 3)),
    lambda t: t.reshape((4, 2)),
    lambda t: tensor([[1, 2], [3]]),     # uneven lists
])
def test_errors(bad):
    _, t = make(2, 3)
    with pytest.raises((MicrotorchError, AssertionError)):
        bad(t)


@pytest.mark.parametrize("t, a", [
    (zeros((2, 3)), np.zeros((2, 3))),
    (ones((2, 3)),  np.ones((2, 3))),
    (ones([2, 3]),  np.ones((2, 3))), # a list as the shape
    (arange(6),     np.arange(6)),
    (arange(0),          np.arange(0)),
    (arange(2, 5),       np.arange(2, 5)),
    (arange(0, 1, 0.25), np.arange(0, 1, 0.25)),
    (arange(5, 0, -2),   np.arange(5, 0, -2)),
])
def test_constructors(t, a):
    check(t, a)

def test_like_constructors():
    a, t = make(2, 3)
    check(zeros_like(t.transpose()), np.zeros((3, 2)))
    check(ones_like(t.transpose()), np.ones((3, 2)))
    zeros_like(t).fill_(5)
    check(t, a) # has its own memory, so t must not change
