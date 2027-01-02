# File where C operations are called.

import ctypes
from pathlib import Path


LIB = Path(__file__).parent / "_build" / "libmtcpu.so"

if not LIB.exists(): # check make was run before.
    raise ImportError(f"C library not found at {LIB}. Run `make` at the root of the repo first.")

lib = ctypes.CDLL(LIB)

FloatPtr = ctypes.POINTER(ctypes.c_float)
lib.mt_add.argtypes = [FloatPtr, FloatPtr, FloatPtr, ctypes.c_size_t]
lib.mt_add.restype = None

lib.mt_fill.argtypes = [FloatPtr, ctypes.c_float, ctypes.c_size_t]
lib.mt_fill.restype = None


def add(a, b, out):
    assert a.size == b.size == out.size, "Both inputs and outputs must have the same size."
    lib.mt_add(a.buffer, b.buffer, out.buffer, out.size)

def fill(a, value: float):
    lib.mt_fill(a.buffer, value, a.size)
