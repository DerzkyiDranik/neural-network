import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1.0, 0.0)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    output = sigmoid(x)
    return output * (1 - output)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    output = np.tanh(x)
    return 1 - output ** 2

def linear(x):
    return(x)

def linear_derivative(x):
    return np.ones_like(x)

ACTIVATIONS = {
    "relu": (relu, relu_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "linear": (linear, linear_derivative)
}
