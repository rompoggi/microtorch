# microtorch

Micrograd & Tensors implementation. Project for educational purposes. 

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Inspiration from Andrej Karpathy's [Micrograd](https://github.com/karpathy/micrograd) with extra functionalities. The project is at an early stage. I plan to add Tensors and more general neural net modules in the future. See [NEXT.md](NEXT.md) for future work.

On the use  of AI: I want to restrain myself from using LLMs as much as possible to gain deep understanding of the concepts.

<img src="microtorch.png" alt="microtroch logo" width="300" position="center" />

## Usage

With [gcc](https://gcc.gnu.org/) installed, compile the cpu kernel `cpu.c` by running:
```bash
make
```

Install [uv](https://docs.astral.sh/uv/) and run:

```bash
uv run main.py
```

## Tests

To run simple tests on tensor objects, run
```bash
uv run -m pytest
```

note that the tests are not exhaustive yet and there may still be bugs.
