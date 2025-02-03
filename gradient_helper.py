import numpy as np
from utils import *
from sklearn.datasets import fetch_openml
from network__construct import net_create, net_backprop

def gradient1(net):
    # Import MNIST data
    from sklearn.datasets import fetch_openml
    mnist = fetch_openml('mnist_784',version=1)

    # Getting training and testing data:
    # We are setting up just a simple binary classification problem in which we aim to
    # properly classify the number 2.
    X, y_str = mnist["data"], mnist["target"]
    if (not(type(X) is np.ndarray)):
        X = X.to_numpy()
    y = np.array([int(int(i)==2) for i in y_str])
    X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

    # Computing gradients
    nabla_b, nabla_W = net_backprop(net,X_train,y_train)

    return nabla_b, nabla_W
