# File where C operations are called.

import ctypes
from pathlib import Path

from ..storage import Storage


LIB = Path(__file__).parent / "_build" / "libmtcpu.so"
lib = ctypes.CDLL(LIB)

FloatPtr = ctypes.POINTER(ctypes.c_float)
lib.add.argtypes = [FloatPtr, FloatPtr, FloatPtr, ctypes.c_size_t]
lib.add.restype = None


def add(a: Storage, b: Storage, out: Storage, size: int):
    assert a.size == b.size == out.size == size, "Both inputs and outputs must have the same size."
    lib.add(a.buffer, b.buffer, out.buffer, out.size)
