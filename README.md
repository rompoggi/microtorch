# microtorch

Micrograd & Tensors implementation. Project for educational purposes. 

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Inspiration from Andrej Karpathy's [Micrograd](https://github.com/karpathy/micrograd) with extra functionalities. The project is at an early stage. I plan to add Tensors and more general neural net modules in the future. See [NEXT.md](NEXT.md) for future work.

On the use  of AI: I want to restrain myself from using LLMs as much as possible to gain deep understanding of the concepts.

<!-- ![microtorch logo](microtorch.png) -->
<img src="microtorch.png" alt="microtroch logo" width="300"/>


## Usage

Install [uv](https://docs.astral.sh/uv/) and run an experiment of the paper:

```bash
uv run main.py
```

## 2. Structure
`/engine`: `Float` object with operators and autodiff

`/nn`: `Module`, `Neuron`, `Layer`, and `MLP` - building blocks for neural nets.

`/optim`: Implementation of `Adam` and general `Optimizer` class.
