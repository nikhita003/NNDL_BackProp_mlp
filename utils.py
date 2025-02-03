import numpy as np
# Function evaluating the sigmoid
def sigmoid(x):
    return 1/(1+np.exp(-x))

# Function evaluating the derivative of the sigmoid
def sigmoidPrime(x):
    return sigmoid(x)*(1-sigmoid(x))

# Function evaluating the entropy loss
def net_loss(y,yhat):
    y = y.reshape([len(y),1])
    return np.sum(-(1-y)*np.log(1-yhat)-y*np.log(yhat))

# Function to determine the number of mismatches on the prediction
def net_missed(y,yhat):
    y = y.reshape([len(y),1])
    return np.sum(np.abs(y-(yhat>0.5)))