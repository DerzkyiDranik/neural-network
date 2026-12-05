import numpy as np

from network import Network, mse_loss

def gradient_check():
    network = Network([2, 3, 2])

    network.layers[0].weights = np.array([
        [0.2, -0.1],
        [0.4, 0.3],
        [-0.3, 0.2]
    ])

    network.layers[0].biases = np.array([
        0.5, 0.4, -0.1
    ])

    network.layers[1].weights = np.array([
        [0.2, -0.4, 0.3],
        [-0.1, 0.5, 0.2]
    ])

    network.layers[1].biases = np.array([
        0.1, -0.2
    ])

    inputs = np.array([0.7, 0.9])
    targets = np.array([0.5, 0.8])

    epsilon = 1e-5

    predictions = network.forward(inputs)
    gradient = 2 * (predictions - targets) / targets.size

    backward_gradients = network.backward(gradient)

    analytical_gradients = []
    numerical_gradients = []

    for layer_index, layer in enumerate(network.layers):
        gradient_index = len(network.layers) - 1 - layer_index

        analytical_weights, analytical_biases = (
            backward_gradients[gradient_index]
        )

        numerical_weights = np.zeros_like(layer.weights)
        numerical_biases = np.zeros_like(layer.biases)

        for i in range(layer.weights.shape[0]):
            for j in range(layer.weights.shape[1]):
                original = layer.weights[i, j]

                layer.weights[i, j] = original + epsilon
                loss_plus = mse_loss(
                    network.predict(inputs), targets
                )

                layer.weights[i, j] = original - epsilon
                loss_minus = mse_loss(
                    network.predict(inputs), targets
                )

                layer.weights[i, j] = original

                numerical_weights[i, j] = (
                    loss_plus - loss_minus
                ) / (2 * epsilon)

        for i in range(layer.biases.size):
            original = layer.biases[i]

            layer.biases[i] = original + epsilon
            loss_plus = mse_loss(
                network.predict(inputs), targets
            )

            layer.biases[i] = original - epsilon
            loss_minus = mse_loss(
                network.predict(inputs), targets
            )

            layer.biases[i] = original

            numerical_biases[i] = (
                loss_plus - loss_minus
            ) / (2 * epsilon)

        analytical_gradients.extend([
            analytical_weights.flatten(),
            analytical_biases.flatten()
        ])

        numerical_gradients.extend([
            numerical_weights.flatten(),
            numerical_biases.flatten()
        ])

    analytical_gradients = np.concatenate(analytical_gradients)
    numerical_gradients = np.concatenate(numerical_gradients)

    relative_errors = (
        np.abs(analytical_gradients - numerical_gradients)
        / np.maximum(
            1e-8,
            np.abs(analytical_gradients)
            + np.abs(numerical_gradients)
        )
    )

    max_error = np.max(relative_errors)

    print(f"Максимальная относительная ошибка: {max_error:.10e}")

    if max_error < 1e-5:
        print("Gradient Checking пройден!")
    else:
        print("Обнаружено расхождение градиентов!")

if __name__ == "__main__":
    gradient_check()
