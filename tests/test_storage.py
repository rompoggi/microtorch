import pytest

from microtorch.storage import Storage
from microtorch.kernels.cpu import add


def test_new_storage_is_zeros():
    s = Storage(3)
    assert len(s) == s.size == 3, "Size must be set correctly"
    assert s[:] == [0, 0, 0], "Memory must be initialised correctly"

def test_read_and_write():
    s = Storage(4)
    s[0] = 1.5
    s[1:3] = [2, 3]
    assert s[:] == [1.5, 2, 3, 0], "Index slicing is incorrect"

def test_index_out_of_range():
    with pytest.raises(IndexError):
        Storage(3)[3]

@pytest.mark.parametrize("value", [2.5, 1, 0, -3]) # floats and ints
def test_fill(value):
    s = Storage(5)
    s[:] = [9] * 5
    assert s.fill_(value) is s, "'fill_' method must change values in place."
    assert s[:] == [value] * 5, "Check correct value is set"

def test_storages_are_independent():
    a, b = Storage(2), Storage(2)
    a.fill_(1)
    assert b[:] == [0, 0], "Independent storage"


def test_add():
    a, b, out = Storage(3), Storage(3), Storage(3)
    a[:] = [1, 2, 3]
    b[:] = [10, 20, 30]
    add(a, b, out)
    assert out[:] == [11, 22, 33], "Incorrect addition result"
    assert a[:] == [1, 2, 3], "Input was changed"
    assert b[:] == [10, 20, 30], "Input was changed"

@pytest.mark.parametrize("sizes", [(2, 3, 3), (3, 2, 3), (3, 3, 2)])
def test_add_rejects_different_sizes(sizes):
    with pytest.raises(AssertionError):
        add(*(Storage(n) for n in sizes))

