# File where C operations are called.

import ctypes
from pathlib import Path


LIB = Path(__file__).parent / "_build" / "libmtcpu.so"

if not LIB.exists(): # check make was run before.
    raise ImportError(f"C library not found at {LIB}. Run `make` at the root of the repo first.")

lib = ctypes.CDLL(LIB)

FloatPtr = ctypes.POINTER(ctypes.c_float)

## Elementwise addition
lib.mt_add.argtypes = [FloatPtr, FloatPtr, FloatPtr, ctypes.c_size_t]
lib.mt_add.restype = None

def add(a, b, out):
    assert a.size == b.size == out.size, "Both inputs and outputs must have the same size."
    lib.mt_add(a.buffer, b.buffer, out.buffer, out.size)

## Elementwise fill
lib.mt_fill.argtypes = [FloatPtr, ctypes.c_float, ctypes.c_size_t]
lib.mt_fill.restype = None


def fill(a, value: float):
    lib.mt_fill(a.buffer, value, a.size)

## Elementwise multiplication
lib.mt_mul.argtypes = [FloatPtr, FloatPtr, FloatPtr, ctypes.c_size_t]
lib.mt_mul.restype = None

def mul(a, b, out):
    assert a.size == b.size == out.size, "Both inputs and outputs must have the same size."
    lib.mt_mul(a.buffer, b.buffer, out.buffer, out.size)


## Elementwise division
lib.mt_div.argtypes = [FloatPtr, FloatPtr, FloatPtr, ctypes.c_size_t]
lib.mt_div.restype = None

def div(a, b, out):
    assert a.size == b.size == out.size, "Both inputs and outputs must have the same size."
    lib.mt_div(a.buffer, b.buffer, out.buffer, out.size)


## Sum of tensor entries
lib.mt_sum.argtypes = [FloatPtr, FloatPtr, ctypes.c_size_t, ctypes.c_size_t]
lib.mt_sum.restype = None

def sum(a, out, last_dim): # last_dim: number of values added for each result
    assert a.size == out.size * last_dim, f"Cannot sum {a.size} values into {out.size} results of {last_dim} values."
    lib.mt_sum(a.buffer, out.buffer, out.size, last_dim)


## 2D Matrix Multiplication
lib.mt_matmul.argtypes = [FloatPtr, FloatPtr, FloatPtr, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
lib.mt_matmul.restype = None

def matmul(a, b, out, left, mid, right):
    assert (a.size == left * mid) and (b.size == mid * right) and (out.size == left * right)
    lib.mt_matmul(a.buffer, b.buffer, out.buffer, left, mid, right)
