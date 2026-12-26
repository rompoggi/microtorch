"""Contains optimizers like Adam"""

from abc import abstractmethod
import numpy as np

from .scalar import Float

class Optimizer:
    def __init__(self, params, lr: float):
        assert (lr > 0.0), f"learning rate {lr} must be greater than 0.0"
        self.name: str = "Optim"
        self.lr: float = lr

    def __repr__(self):
        return f"{self.name}(lr={self.lr})"
    
    @abstractmethod
    def step(self):
        pass


class Adam(Optimizer):
    def __init__(self, params: list[Float], lr: float=0.001, betas=(0.9, 0.999), eps: float=1e-08, weight_decay: float=0.0, maximize: bool=False):
        """Known issue is we have a copy of the weights, so if grads are changed by hand before optimizer step, this is ignored."""
        self.name: str = "Adam"
        self.params = params
        self.lr: float = lr
        self.beta1: float = betas[0]
        self.beta2: float = betas[1]
        self.eps: float = eps
        self.weight_decay: float = weight_decay
        self.maximize: bool = maximize # was False, caused an issue where passed param was ignored.

        self._t = 1.0
        self._gt = np.zeros_like(params, dtype=float)
        self._mt = np.zeros_like(params, dtype=float)
        self._vt = np.zeros_like(params, dtype=float)
        # self._theta = np.array([p.value for p in self.params])  No need to store theta here, can be done at each step

    def step(self):
        _theta = np.array([p.value for p in self.params])
        self._gt = np.array([p.grad for p in self.params]) * (-1.0 if self.maximize else 1.0) # invert gradient direction if maximize is True
        if self.weight_decay > 0.0:
            self._gt = self._gt + self.weight_decay * _theta

        self._mt = self.beta1 * self._mt + (1 - self.beta1) * self._gt
        self._vt = self.beta2 * self._vt + (1-self.beta2) * self._gt**2
        mth = self._mt / (1 - self.beta1**self._t)
        vth = self._vt / (1 - self.beta2**self._t)
        _theta = _theta - self.lr * mth  / (np.sqrt(vth) + self.eps)
        for p, theta in zip(self.params, _theta):
            p.value = theta
        self._t += 1.0 # so bias correction is correctly applied

# class SGD(Optimizer): # not implemented yet
#     def __init__(self, lr:float, momentum: float):
#         self.name: str = "SGD"
#         self.lr = lr
#         self.momentum = momentum
