# import math
from math import exp


class Float:
    def __init__(self, value: float, _children = (), _op = ''):
        self.value: float = value # value of the Float
        self.grad = 0.0

        # private vars
        self._backward = lambda: None
        self._children: set[Float] = set(_children) # Float that created the node
        self._op: str = _op # operation the created the node

    def __repr__(self) -> str:
        return f"Float(value={self.value}, grad={self.grad})"

    def __add__(self, other): # self + other
        other = other if isinstance(other, Float) else Float(other)
        out = Float(self.value + other.value, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other): # self * other
        other = other if isinstance(other, Float) else Float(other)
        out = Float(self.value * other.value, (self, other), '*')

        def _backward():
            self.grad += other.value * out.grad
            other.grad += self.value * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other): # self ** other
        assert isinstance(other, (int, float)), '__pow__ only supports int and float'
        out = Float(self.value ** other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.value ** (other - 1)) * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other): # self + other
        return self + other

    def __neg__(self): # -self
        return (-1) * self

    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return other + (-self)

    def __rmul__(self, other): # other * self
        return self * other

    def __truediv__(self, other): # self / other
        return self * (other ** -1)

    def __rtruediv__(self, other):  # other / self
        return other * self**-1

    ### Activation function
    def tanh(self):
        """tanh(x) = sinh(x) / cosh(x) = exp(x) - exp(-x) / exp(x) + exp(-x) = sign(x)* (1 - exp(-2|x|)) / (1 + exp(-2|x|))"""
        # val = (exp(2 * self.value) - 1) / (exp(2 * self.value) + 1) # overflow when x>= 355, and subtracting 1 could cause catastrophic cancellation when x is near 0.
        s = 1 if self.value >= 0 else -1
        val = s * (1 - exp(-2*abs(self.value))) / (1 + exp(-2 * abs(self.value))) # when x is near 0, we still have the issue with exp(x) - 1, so we would need math.expm1 builtin which is more accurate.
        out = Float(val, (self,), "tanh")

        def _backward():
            f"""d/dx tanh(x) = 4 * (exp(x) + exp(-x))^(-2)"""
            # self.grad += (
            #     1
            #     - (math.exp(2 * self.value) - 1) ** 2
            #     / (math.exp(2 * self.value) + 1) ** 2
            # ) * out.grad
            # self.grad += 4 * out.grad * (exp(self.value) + exp(-self.value))**(-2) # might be more stable
            self.grad += (1 - out.value**2) * out.grad # reuse computation, stable if call is stable

        out._backward = _backward
        return out

    def relu(self): # relu(x) = max(x, 0)
        val = (self.value >= 0) * self.value
        out = Float(val, (self,), "ReLU")

        def _backward(): # d/dx = 1 if x > 0 else 0.
            self.grad += out.grad if (self.value > 0) else 0.0

        out._backward = _backward
        return out

    def sigmoid(self):
        # value = 1 / (1 + exp(-self.value)) # unstable when x is negative, with overflow for x=800. 
        # https://stackoverflow.com/questions/51976461/optimal-way-of-defining-a-numerically-stable-sigmoid-function-for-a-list-in-pyth
        value = (1 / (1 + exp(-self.value))) if (self.value >= 0) else exp(self.value) / (1 + exp(self.value))
        out = Float(value, (self,), _op='sigmoid')

        def _backward():
            self.grad += (1/(1 + exp(-self.value))) * (1 - 1/(1 + exp(-self.value))) * out.grad

        out._backward = _backward
        return out

    # def datan(self): # 1 / (1+x^2)
    #     out = Float(1 / (1+self.value**2), (self,), _op="(1+x**2)**-1")
    #     def _backward():
    #         self.grad = - out.grad * (2 * self.value) / (1 + self.value**2)**2

    #     self._backward = _backward
    #     return out

    def backward(self):
        """Comptues topological sort of children in the graph."""
        topo = []
        visited = set()
        def aux(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    aux(child)
                topo.append(v)
        aux(self)

        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
