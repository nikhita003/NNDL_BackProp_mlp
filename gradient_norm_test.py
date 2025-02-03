import gradient_helper
from network__construct import net_create
import sys
import numpy as np


# Checking the values of the output
def test_values_b():
    rng = np.random.default_rng(seed=42)
    net = net_create([784,100,1])
    nabla_b, nabla_W = gradient_helper.gradient1(net)

    assert np.abs(nabla_b[2]-24080.54)<0.1, 'gradient norm is no correct'
    assert np.abs(nabla_b[1][0,50]+0.3647)<1e-3, 'gradient norm is no correct'


# Checking the values of the output
def test_values_W():
    rng = np.random.default_rng(seed=42)
    net = net_create([784,100,1])
    nabla_b, nabla_W = gradient_helper.gradient1(net)

    assert np.abs(nabla_W[2][50]-16374.24)<0.1, 'gradient norm is no correct'
    assert np.abs(nabla_W[1][100,50]-14.24)<0.01, 'gradient norm is no correct'


if __name__ == "__main__":
    test_values_b()
    test_values_W()