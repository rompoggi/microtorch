import random
from abc import abstractmethod

from .scalar import Float

class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    @abstractmethod
    def parameters(self):
        return []

    def backprog(self, lr):
        for p in self.parameters():
            p.value -= lr * p.grad


class Neuron(Module):
    def __init__(self, nin, fn: str = "tanh"):
        self.w = [Float(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Float(random.uniform(-1, 1))
        self._fn: str = fn

    def __call__(self, x):
        z = sum((xi * wi for (xi, wi) in zip(x, self.w)), self.b)
        if self._fn == "tanh":
            return z.tanh()
        elif self._fn == "lin":
            return z
        else:
            return z.sigmoid()

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self) -> str:
        return f"Neuron({len(self.w)})"


class Layer(Module):
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]
        
    def __call__(self, x):
        out = [neur(x) for neur in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]
    
    def __repr__(self):
        return f"Layer({", ".join(str(neur) for neur in self.neurons)})"
    
    @property
    def fn(self):
        return self._fn
    
    @fn.setter
    def fn(self, value):
        self._fn = value
        for n in self.neurons:
            n._fn = value


class MLP(Module):
    def __init__(self, nin, nouts):
        """_summary_

        Args:
            nin int: input dimension
            nouts list[int]: out dimension of intermediate layers
        """
        sizes = [nin] + nouts
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(sizes)-1)]
        self.layers[-1].fn = "lin"

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
