# /usr/bin/python3
from microtorch.storage import Storage
from microtorch.kernels.cpu import add

if __name__ == "__main__":
    a = Storage(5)
    b = Storage(5)
    out = Storage(5)

    for i in range(5):
        a.buffer[i] = i
        b.buffer[i] = i**2

    add(a, b, out, out.size)

    print("a=", a)
    print("b=", b)
    print("out=", out)

    print("len(a)=", len(a))
    print(a[0:2])
