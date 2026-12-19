import numpy as np

from activations import ACTIVATIONS
from layer import Layer


def test_layer_initialization():
    layer = Layer(2, 3)

    assert layer.weights.shape == (3, 2)
    assert layer.biases.shape == (3,)
    assert layer.activation is ACTIVATIONS["relu"][0]

    np.testing.assert_array_equal(
        layer.biases,
        np.zeros(3)
    )

def test_forward_linear():
    layer = Layer(2, 2, activation="linear")

    layer.weights = np.array([
        [1.0, -1.0],
        [-1.0, -1.0]
    ])

    layer.biases = np.array([-0.5, 0.0])

    inputs = np.array([2.0, 1.0])

    result = layer.forward(inputs)

    expected = np.array([0.5, 0.0])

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

def test_backward():
    layer = Layer(2, 2, activation="linear")

    layer.weights = np.array([
        [1.0, 2.0],
        [-1.0, 0.5]
    ])

    inputs = np.array([2.0, 3.0])
    layer.forward(inputs)

    gradient = np.array([0.4, -0.6])

    gradient_weights, gradient_biases, gradient_input = (
        layer.backward(gradient)
    )

    expected_weights = np.array([
        [0.8, 1.2],
        [-1.2, -1.8]
    ])

    expected_biases = np.array([0.4, -0.6])
    expected_input = np.array([1.0, 0.5])

    np.testing.assert_allclose(
        gradient_weights, expected_weights
    )

    np.testing.assert_allclose(
        gradient_biases, expected_biases
    )

    np.testing.assert_allclose(
        gradient_input, expected_input
    )

def test_update():
    layer = Layer(2, 2, activation="linear")

    layer.weights = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    layer.biases = np.array([0.5, -0.5])

    gradient_weights = np.array([
        [0.1, 0.2],
        [0.3, 0.4]
    ])

    gradient_biases = np.array([0.1, -0.2])

    layer.update(
        gradient_weights,
        gradient_biases,
        learning_rate=0.1
    )

    expected_weights = np.array([
        [0.99, 1.98],
        [2.97, 3.96]
    ])

    expected_biases = np.array([0.49, -0.48])

    np.testing.assert_allclose(
        layer.weights, expected_weights
    )

    np.testing.assert_allclose(
        layer.biases, expected_biases
    )
    
if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
