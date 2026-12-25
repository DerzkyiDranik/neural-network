import numpy as np

from activations import ACTIVATIONS


class Layer:
    def __init__(self, input_size, output_size, activation="relu"):
        self.weights = np.random.randn(output_size, input_size) * 0.1
        self.biases = np.zeros(output_size)
        
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"Неизвестная функция активации: {activation}"
            )
            
        self.activation, self.activation_derivative = ACTIVATIONS[activation]
        
        self.x = None
        self.z = None

    def forward(self, x):
        self.x = x
        self.z = self.weights @ x + self.biases
    
        return self.activation(self.z)
    
    def backward(self, gradient):
        gradient = gradient * self.activation_derivative(self.z)
        
        gradient_weights = np.outer(gradient, self.x)
        gradient_biases = gradient
        gradient_input = self.weights.T @ gradient
        
        return (
            gradient_weights,
            gradient_biases,
            gradient_input
        )
        
    def update(
        self,
        gradient_weights,
        gradient_biases,
        learning_rate
    ):
        self.weights -= learning_rate * gradient_weights
        self.biases -= learning_rate * gradient_biases
