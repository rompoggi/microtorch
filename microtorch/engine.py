import math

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
        val = (math.exp(2 * self.value) - 1) / (math.exp(2 * self.value) + 1)
        out = Float(val, (self,), "tanh")

        def _backward():
            self.grad += (
                1
                - (math.exp(2 * self.value) - 1) ** 2
                / (math.exp(2 * self.value) + 1) ** 2
            ) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        val = (self.value >= 0) * self.value
        out = Float(val, (self,), "ReLU")

        def _backward():
            self.grad = out.grad if (out.grad > 0) else 0.0

        out._backward = _backward
        return out

    def sigmoid(self):
        out  = Float(1 / (1+math.exp(-self.value)), (self,), _op='sigmoid')

        def _backward():
            self.grad = (1/(1 + math.exp(-self.value))) * (1 - 1/(1 + math.exp(-self.value))) * out.grad

        out._backward = _backward
        return out

    def datan(self): # 1 / (1+x^2)
        out = Float(1 / (1+self.value**2), (self,), op_="(1+x**2)**-1")
        def _backward():
            self.grad = - out.grad * (2 * self.value) / (1 + self.value**2)**2

        self._backward = _backward
        return out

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
