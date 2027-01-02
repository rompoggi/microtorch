# /usr/bin/python3
from microtorch.storage import Storage
from microtorch.kernels.cpu import add

from microtorch import tensor, Tensor

if __name__ == "__main__":

    W = tensor([[1, 2], [3, 4]], requires_grad=True)
    b = tensor([1, 2], requires_grad=True)
    c = tensor([[1], [2]], requires_grad=True)
    l = ((W + b) * c).sum()
    l.backward()
    
    print(l.grad)
    print(W.grad)
    print(b.grad)
    print(c.grad)