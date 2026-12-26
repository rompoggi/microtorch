# microtorch

Micrograd & Tensors implementation. Project for educational purposes. 

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Inspiration from Andrej Karpathy's [Micrograd](https://github.com/karpathy/micrograd) with extra functionalities. The project is at an early stage. I plan to add Tensors and more general neural net modules in the future. See [NEXT.md](NEXT.md) for future work.

On the use  of AI: I want to restrain myself from using LLMs as much as possible to gain deep understanding of the concepts.

<img src="microtorch.png" alt="microtroch logo" width="300" position="center" />

## Usage

Install [uv](https://docs.astral.sh/uv/) and run an experiment of the paper:

```bash
uv run main.py
```

For now, you must have [gcc](https://gcc.gnu.org/) installed to compile `cpu.c`, done by running 
```bash
make run
```
Later, I will add wheels to avoid this.
