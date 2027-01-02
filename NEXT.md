# Next steps I want to work on. (26th December 2026)

1) [Done] Memory management, with additions done in C for example.
- [https://docs.pytorch.org/docs/2.15/storage.html](https://docs.pytorch.org/docs/2.15/storage.html)
- [https://docs.python.org/3/library/ctypes.html](https://docs.python.org/3/library/ctypes.html)
- [https://numpy.org/devdocs/dev/internals.html](https://numpy.org/devdocs/dev/internals.html)

2) [Done] Tensor representation (for that, not in pure numpy but working on memory modules.)
- [https://blog.ezyang.com/2019/05/pytorch-internals/](https://blog.ezyang.com/2019/05/pytorch-internals/)
- There are many opeartions on Tensors, will defininetely not implement all of them. [https://docs.pytorch.org/docs/2.15/tensors.html](https://docs.pytorch.org/docs/2.15/tensors.html)

3) Autograd on Tensors.

4) Adapt the rest to the new memory management system (nn, optim, etc..)
- Optim: [https://docs.pytorch.org/docs/2.15/optim.html](https://docs.pytorch.org/docs/2.15/optim.html)
- NN: [https://docs.pytorch.org/docs/2.15/nn.init.html](https://docs.pytorch.org/docs/2.15/nn.init.html)

5) Examples (MLP on MNIST for example)

6) CUDA kernels
- malloc will probably be needed: [https://beej.us/guide/bgc/html/split/manual-memory-allocation.html](https://beej.us/guide/bgc/html/split/manual-memory-allocation.html)

7) Wheels, so that we don't need a C compiler to run the code.

8) [50% Lazy] Add unittests maybe, if I'm not too lazy.

The structure aimed for would be something along the lines of:

```
microtorch/
  __init__.py      # exports of main classes
  scalar.py        # current engine.py for reference
  kernels/
    __init__.py    # will need to export BACKENDS = {"cpu": cpu}
    cpu.c
    cpu.py         # will later add cuda.cu, cuda.py for backends.
  storage.py
  tensor.py
  autograd.py
  ops.py
  nn.py            # might become a module later
  optim.py         # maybe module later
  utils/
    __init__.py
    colors.py      # contains utils to print in color in terminal for prettier debugging
    errors.py      # custom errors I could work on later
examples/
```
