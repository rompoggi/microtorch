# Next steps I want to work on. (26th December 2026)

1) Memory management, with additions done in C for example.

2) Tensor representation (for that, not in pure numpy but working on memory modules.)

3) Autograd on Tensors.

4) Adapt the rest to the new memory management system (nn, optim, etc..)

5) Examples (MLP on MNIST for example)

6) CUDA kernels

7) Wheels, so that we don't need a C compiler to run the code.

8) Add unittests maybe, if I'm not too lazy.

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
