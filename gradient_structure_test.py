import gradient_helper
from network__construct import net_create
import sys
import numpy as np

# Checking the structure of the ouptut
def test_structure():
    net = net_create([784,100,1])
    nabla_b, nabla_W = gradient_helper.gradient1(net)
    assert len(nabla_b)==len(net['struct']), ' number of gradient vectors is not correct'
    assert len(nabla_W)==len(net['struct']), ' number of gradient vectors is not correct'

    assert nabla_b[0]==None, 'the gradients for an index of 0 are not empty'
    assert nabla_W[0]==None, 'the gradients for an index of 0 are not empty'
    assert len(nabla_b[2])==1,'the dimensions of the individual gradients are not correct'


# Checking the shape of the output
def test_values():
    net = net_create([784,100,1])
    nabla_b, nabla_W = gradient_helper.gradient1(net)
    assert nabla_b[1].shape[0]==1,'the dimensions of the individual gradients are not correct'
    assert nabla_b[1].shape[1]==100,'the dimensions of the individual gradients are not correct'
    assert nabla_W[1].shape[0]==784,'the dimensions of the individual gradients are not correct'
    assert nabla_W[1].shape[1]==100,'the dimensions of the individual gradients are not correct'
    assert nabla_W[2].shape[0]==100,'the dimensions of the individual gradients are not correct'
    assert nabla_W[2].shape[1]==1,'the dimensions of the individual gradients are not correct'


if __name__ == "__main__":
    test_structure()
    test_values()