import numpy as np

from activations import ACTIVATIONS
from network import Network


def test_network_initialization():
    network = Network([2, 4, 3])
    
    assert len(network.layers) == 2
    
    assert network.layers[0].weights.shape == (4, 2)
    assert network.layers[1].weights.shape == (3, 4)
    
    assert network.layers[0].activation is ACTIVATIONS["relu"][0]
    assert network.layers[1].activation is ACTIVATIONS["linear"][0]
    
def test_network_custom_activations():
    network = Network(
        layer_sizes=[2, 8, 4, 3],
        activations=["relu", "tanh", "linear"]
    )
    
    assert network.layers[0].activation is ACTIVATIONS["relu"][0]
    assert network.layers[1].activation is ACTIVATIONS["tanh"][0]
    assert network.layers[2].activation is ACTIVATIONS["linear"][0]
    
def test_network_forward():
    network = Network([2, 4, 3])
    
    inputs = np.array([1.0, 2.0])
    
    result = network.forward(inputs)
    
    assert result.shape == (3,)
    
def test_network_predict():
    network = Network([2, 4, 3])
    
    inputs = np.array([1.0, 2.0])
    
    result = network.predict(inputs)
    
    assert result.shape == (3,)
    
def test_network_evaluate():
    network = Network([2, 3])
    
    network.layers[0].weights = np.zeros((3, 2))
    network.layers[0].biases = np.array([1.0, 2.0, 3.0])
    
    data = [
        (
            np.array([1.0, 2.0]),
            np.array([2.0, 2.0, 2.0])
        )
    ]
    
    result = network.evaluate(data)
    
    np.testing.assert_allclose(result, 2 / 3)
    
def test_network_save_load(tmp_path):
    network = Network([2, 4, 3])

    original_parameters = []

    for layer in network.layers:
        original_parameters.append((
            layer.weights.copy(),
            layer.biases.copy()
        ))

    filepath = tmp_path / "model.npz"

    network.save(filepath)

    for layer in network.layers:
        layer.weights.fill(0)
        layer.biases.fill(0)

    network.load(filepath)

    for layer, (weights, biases) in zip(
        network.layers, original_parameters
    ):
        np.testing.assert_array_equal(
            layer.weights, weights
        )

        np.testing.assert_array_equal(
            layer.biases, biases
        )
        
def test_network_train():
    np.random.seed(42)
    
    network = Network([2, 4, 3], learning_rate=0.001)
    
    data = [
        (
            np.array([1.0, 2.0]),
            np.array([2.0, 3.0, 4.0])
        ),
        (
            np.array([2.0, 1.0]),
            np.array([3.0, 4.0, 5.0])
        ),
        (
            np.array([1.0, 1.0]),
            np.array([1.0, 2.0, 3.0])
        )
    ]
    
    initial_loss = network.evaluate(data)
    
    history = network.train(
        data,
        validation_data=data,
        epochs=1000,
        batch_size=3,
        patience=300
    )
    
    final_loss = network.evaluate(data)
    
    assert len(history) > 0
    assert "loss" in history[0]
    assert "validation_loss" in history[0]
    assert final_loss < initial_loss
