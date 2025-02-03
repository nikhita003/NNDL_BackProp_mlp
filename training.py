from utils import *
from network__construct import *

import numpy as np
from sklearn.datasets import fetch_openml
import numpy as np
import pdb
def train():

    print('Fetching the data')

    mnist = fetch_openml('mnist_784',version=1)
    # Getting training and testing data:
    # We are setting up just a simple binary classification problem in which we aim to
    # properly classify the number 2.
    X, y_str = mnist["data"], mnist["target"]
    if (not(type(X) is np.ndarray)):
         X = X.to_numpy() 
    y = np.array([int(int(i)==2) for i in y_str])
    X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

    print('data loaded')
    # creating the network
    net = net_create([784,100,1])
    
    # training the model
    Loss,Loss_val,missed_val = net_train(net,X_train,y_train,X_test,y_test,epsilon=1e-6,NIter=200)

    return Loss,Loss_val,missed_val,y_test

def main():
    Loss,Loss_val,missed_val,y_test=train()

    # Checking that the final value of accuracy is correct
    assert (100-100*(missed_val[-1])/len(y_test))>98.5, ' the final value of accuracy is not correct'

if __name__ == "__main__":
    main()