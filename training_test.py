import training
from network__construct import net_create
import sys
import numpy as np


# Checking that the training has the appropriate results
def test_train():
    rng = np.random.default_rng(seed=42)
    net = net_create([784,100,1])
    Loss,Loss_val,missed_val,y_test = training.train()

    assert (100-100*(missed_val[-1])/len(y_test))>98, ' the final value of accuracy is not correct'


if __name__ == "__main__":
    test_train()