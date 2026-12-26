# /usr/bin/python3
import matplotlib.pyplot as plt # for plotting

from microtorch.nn import MLP
from microtorch.optim import Adam
from microtorch.scalar import Float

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
    
    print(a)
    print(b)
    print(out)
    
    print(len(a), a[0:2])
 
    # print(help(a.buffer))
 
    # xs = [
    # [Float(3.0), Float(0.2), Float(-4.0)],
    # [Float(5.0), Float(1.0), Float(-0.5)],
    # [Float(-3), Float(0.1), Float(0.0)]
    # ]
    # ys = [Float(1.0), Float(-1.0), Float(1.0)]

    # mlp = MLP(3, [4, 4, 1])

    # adam = Adam(mlp.parameters(), lr=0.1)

    # epochs = 20
    # losses = []
    # for i in range(epochs):
    #     ypreds = [mlp(x) for x in xs]
    #     loss = sum((ypred - ytrue)**2 for (ypred, ytrue) in zip(ypreds, ys))
    #     loss.backward()
    #     adam.step()
    #     mlp.zero_grad()
        
    #     print(f"Loss {i:02}/{epochs}: {loss}")
    #     losses.append(loss.value)


    # x = [Float(0.0), Float(0.0), Float(4.0)]
    # print(f"Mlp({x=}) = {mlp(x)}")
    # plt.plot(list(range(epochs)), losses)
    # plt.title('Training MSE Loss')
    # plt.xlabel('Epochs')
    # plt.show();
