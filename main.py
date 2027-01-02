# /usr/bin/python3
from microtorch.storage import Storage
from microtorch.kernels.cpu import add

from microtorch._tensor import tensor, Tensor

if __name__ == "__main__":
    # a = Storage(5)
    # b = Storage(5)
    # out = Storage(5)

    # for i in range(5):
    #     a.buffer[i] = i**2

    # b.fill_(-1)

    # add(a, b, out)

    # print(f"{a=}")
    # print(f"{b=}")
    # print(f"{out=}")

    # print(f"{len(a)=}")
    # print(f"{a[0:2]=}")

    t = tensor([[1, 2, 3], [4, 5, 6]])
    print(t)

    print(t.shape)

    print(t[1, 0:1])
    # print(t[[0, 5]])
