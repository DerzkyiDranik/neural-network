import numpy as np

from layer import Layer

def test_forward_relu():
    layer = Layer(2, 2, activation="relu")

    layer.weights = np.array([
        [1.0, -1.0],
        [-1.0, 1.0]
    ])

    layer.biases = np.array([0.0, 0.0])

    inputs = np.array([2.0, 1.0])

    result = layer.forward(inputs)

    expected = np.array([1.0, 0.0])

    np.testing.assert_allclose(result, expected)

def test_forward_linear_with_negative_output():
    layer = Layer(2, 2, activation="linear")

    layer.weights = np.array([
        [1.0, -1.0],
        [-1.0, -1.0]
    ])

    layer.biases = np.array([-0.5, 0.0])

    inputs = np.array([2.0, 1.0])

    result = layer.forward(inputs)

    expected = np.array([0.5, -3.0])

    np.testing.assert_allclose(result, expected)

def test_forward_linear():
    layer = Layer(2, 2, activation="linear")

    layer.weights = np.array([
        [1.0, 2.0],
        [-1.0, 0.5]
    ])

    layer.biases = np.array([0.1, -0.2])

    inputs = np.array([2.0, 3.0])

    result = layer.forward(inputs)

    expected = np.array([8.1, -0.7])

    np.testing.assert_allclose(result, expected)

def test_backward_relu():
    layer = Layer(2, 2, activation="relu")

    inputs = np.array([1.0, 2.0])
    layer.forward(inputs)

    gradient = np.array([1.0, -1.0])

    input_gradient = layer.backward(gradient)

    assert input_gradient.shape == (2,)

def test_backward_linear():
    layer = Layer(2, 2, activation="linear")

    inputs = np.array([1.0, 2.0])
    layer.forward(inputs)

    gradient = np.array([1.0, -1.0])

    input_gradient = layer.backward(gradient)

    assert input_gradient.shape == (2,)
