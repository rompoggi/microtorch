# microtorch

Micrograd & Tensors implementation. Project for educational purposes. 

Inspiration from Andrej Karpathy's [Micrograd](https://github.com/karpathy/micrograd) with extra functionalities. The project is at an early stage. I plan to add Tensors and more general neural net modules in the future.

![microtorch logo](microtorch.png)

## 1. Setup - with uv

```bash
uv sync
uv run main.py
```

## 2. Structure
`/engine`: `Float` object with operators and autodiff

`/nn`: `Module`, `Neuron`, `Layer`, and `MLP` - building blocks for neural nets.

`/optim`: Implementation of `Adam` and general `Optimizer` class.
