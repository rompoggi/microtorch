# microtorch

Micrograd & Tensors implementation. Project for educational purposes. 

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Inspiration from Andrej Karpathy's [Micrograd](https://github.com/karpathy/micrograd) with extra functionalities. The project is at an early stage. Tensors work on CPU, with the computations written in C. I plan to add autograd on Tensors and more general neural net modules in the future. See [NEXT.md](NEXT.md) for future work.

On the use of AI: I want to restrain myself from using LLMs as much as possible to gain deep understanding of the concepts.

<p align="center">
  <img src="microtorch.png" alt="microtorch logo" width="300" />
</p>

## Usage

With [gcc](https://gcc.gnu.org/) and [uv](https://docs.astral.sh/uv/) installed, run:

```bash
make main # compiles the C code if needed, then runs main.py
```

To run the older example, an MLP with scalars only:

```bash
make
uv run -m examples.scalar_mlp
```

## Tests

To run simple tests on tensor objects, run
```bash
make tests
```

Note that the tests are not exhaustive yet and there may still be bugs.