import operator

import numpy as np
import pytest

from microtorch import tensor, zeros
from microtorch.kernels import cpu
from microtorch.storage import Storage


def make(*shape):
    """Same values (1, 2, 3, ...) as a numpy array and as a Tensor."""
    a = np.arange(1, np.prod(shape) + 1, dtype="float32").reshape(shape)
    return a, tensor(a.tolist())

def check(t, a):
    assert t.shape == a.shape
    np.testing.assert_allclose(t.tolist(), a, rtol=1e-6)


@pytest.mark.parametrize("shape1, shape2", [
    ((2, 3), (2, 3)),
    ((2, 3), (3,)),
    ((2, 1), (2, 3)),
    ((4, 1), (3,)), # both are expanded
    ((2, 3), ()),
])
def test_add(shape1, shape2):
    a, t = make(*shape1)
    b, u = make(*shape2)
    check(t + u, a + b)

def test_add_views():
    a, t = make(3, 3)
    check(t + t.transpose(), a + a.T)
    check(t[0] + t[:, 1], a[0] + a[:, 1])


@pytest.mark.parametrize("shape1, shape2", [
    ((2, 3), (2, 3)),
    ((2, 3), (3,)),
    ((4, 1), (3,)),
])
def test_mul_sub_div(shape1, shape2):
    a, t = make(*shape1)
    b, u = make(*shape2)
    check(t * u, a * b)
    check(t - u, a - b)
    check(t / u, a / b)

@pytest.mark.parametrize("op", [
    lambda x: x + 2,
    lambda x: 2 + x,
    lambda x: x * 2.5,
    lambda x: 2.5 * x,
    lambda x: x - 1,
    lambda x: 1 - x,
    lambda x: -x,
    lambda x: x / 2,
    lambda x: 2 / x,
])
def test_numbers(op):
    a, t = make(2, 3)
    check(op(t), op(a))
    check(t, a) # the original must not change

@pytest.mark.parametrize("op", [operator.iadd, operator.isub, operator.imul, operator.itruediv]) # += -= *= /=
def test_in_place(op):
    a, t = make(2, 3)
    op(a[0], 2)
    op(t[0], 2)
    check(t, a) # changing the row must change the whole tensor

    op(a, a[1].copy())
    op(t, t[1]) # with a tensor, and broadcasting
    check(t, a)


@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dim", [None, 0, 1, 2, -1])
def test_sum_and_mean(dim, keepdim):
    a, t = make(2, 3, 4) # all sizes different, so that mixing them up fails
    check(t.sum(dim, keepdim), a.sum(axis=dim, keepdims=keepdim))
    check(t.mean(dim, keepdim), a.mean(axis=dim, keepdims=keepdim))

def test_sum_of_views():
    a, t = make(2, 3)
    check(t.transpose().sum(0, False), a.T.sum(0))
    check(t[0].sum(None, False), a[0].sum())

def test_sum_of_empty():
    check(zeros((0, 3)).sum(0), np.zeros((0, 3)).sum(0)) # three zeros


@pytest.mark.parametrize("shape1, shape2", [
    ((2, 3), (3, 4)),
    ((2, 3), (3,)), # matrix @ vector
    ((2,), (2, 3)), # vector @ matrix
    ((3,), (3,)),   # dot product
])
def test_matmul(shape1, shape2):
    a, t = make(*shape1)
    b, u = make(*shape2)
    check(t @ u, a @ b)

def test_matmul_transposed():
    a, t = make(2, 3)
    check(t.transpose() @ t, a.T @ a)

@pytest.mark.parametrize("shape1, shape2", [((2, 3), (2, 3)), ((2, 3), (2,)), ((2, 3, 4), (4, 2))])
def test_matmul_wrong_shapes(shape1, shape2):
    with pytest.raises(AssertionError):
        make(*shape1)[1] @ make(*shape2)[1]


# The kernels must check sizes, since C doesn't
@pytest.mark.parametrize("call", [
    lambda s: cpu.mul(s(2), s(3), s(3)),
    lambda s: cpu.div(s(2), s(3), s(3)),
    lambda s: cpu.sum(s(6), s(3), 3),                # 2 results, not 3
    lambda s: cpu.matmul(s(6), s(6), s(6), 2, 3, 3), # b should have 9 values
])
def test_kernels_reject_wrong_sizes(call):
    with pytest.raises(AssertionError):
        call(Storage)


def test_forward_pass(): # imitate forward pass in a neural net.
    x, tx = make(4, 3)
    w, tw = make(3, 2)
    b, tb = make(2)
    y, ty = make(4, 2)

    error = (x @ w + b) - y
    terror = (tx @ tw + tb) - ty
    check((terror * terror).mean(None, False), (error * error).mean())
