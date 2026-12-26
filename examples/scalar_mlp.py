# /usr/bin/python3
import matplotlib.pyplot as plt  # for plotting

from microtorch.nn import MLP
from microtorch.optim import Adam
from microtorch.scalar import Float

if __name__ == "__main__":
    xs = [
        [Float(3.0), Float(0.2), Float(-4.0)],
        [Float(5.0), Float(1.0), Float(-0.5)],
        [Float(-3), Float(0.1), Float(0.0)]
    ]
    ys = [Float(1.0), Float(-1.0), Float(1.0)]

    mlp = MLP(3, [4, 4, 1])

    adam = Adam(mlp.parameters(), lr=0.1)

    epochs = 20
    losses = []
    for i in range(epochs):
        ypreds = [mlp(x) for x in xs]
        loss = sum((ypred - ytrue)**2 for (ypred, ytrue) in zip(ypreds, ys))
        loss.backward()
        adam.step()
        mlp.zero_grad()
        
        print(f"Loss {i:02}/{epochs}: {loss}")
        losses.append(loss.value)


    x = [Float(0.0), Float(0.0), Float(4.0)]
    print(f"MLP({x=}) = {mlp(x)}")
    plt.plot(list(range(epochs)), losses)
    plt.title('Training MSE Loss')
    plt.xlabel('Epochs')
    plt.show();
