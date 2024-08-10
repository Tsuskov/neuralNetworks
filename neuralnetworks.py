import numpy as np

# Define the sigmoid activation function and its derivative
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Define the Neuron class
class Neuron:
    def __init__(self, input_size):
        # Initialize weights and bias
        self.weights = np.random.rand(input_size)
        self.bias = np.random.rand()
    
    def forward(self, inputs):
        # Calculate weighted sum and apply activation function
        self.output = sigmoid(np.dot(inputs, self.weights) + self.bias)
        return self.output
    
    def backward(self, inputs, output_error, learning_rate):
        # Calculate gradient and update weights and bias
        gradient = output_error * sigmoid_derivative(self.output)
        self.weights += learning_rate * gradient * inputs
        self.bias += learning_rate * gradient

# Define the NeuralNetwork class
class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        # Initialize neurons for hidden and output layers
        self.hidden_layer = [Neuron(input_size) for _ in range(hidden_size)]
        self.output_layer = [Neuron(hidden_size) for _ in range(output_size)]
    
    def forward(self, inputs):
        # Forward pass through hidden layer
        self.hidden_outputs = np.array([neuron.forward(inputs) for neuron in self.hidden_layer])
        
        # Forward pass through output layer
        self.final_outputs = np.array([neuron.forward(self.hidden_outputs) for neuron in self.output_layer])
        return self.final_outputs
    
    def backward(self, inputs, expected_outputs, learning_rate):
        # Calculate errors
        output_errors = expected_outputs - self.final_outputs
        
        # Backward pass through output layer
        for i, neuron in enumerate(self.output_layer):
            neuron.backward(self.hidden_outputs, output_errors[i], learning_rate)
        
        # Backward pass through hidden layer
        hidden_errors = np.dot(output_errors, [neuron.weights for neuron in self.output_layer])
        for i, neuron in enumerate(self.hidden_layer):
            neuron.backward(inputs, hidden_errors[i], learning_rate)
    
    def train(self, inputs, expected_outputs, epochs, learning_rate):
        for epoch in range(epochs):
            for input_data, expected_output in zip(inputs, expected_outputs):
                # Forward pass
                self.forward(input_data)
                # Backward pass
                self.backward(input_data, expected_output, learning_rate)

# Example usage
if __name__ == "__main__":
    # Input data and expected outputs
    inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    expected_outputs = np.array([[0], [1], [1], [0]])  # XOR problem

    # Initialize and train the neural network
    nn = NeuralNetwork(input_size=2, hidden_size=2, output_size=1)
    nn.train(inputs, expected_outputs, epochs=10000, learning_rate=0.1)

    # Test the neural network
    for input_data in inputs:
        output = nn.forward(input_data)
        print(f"Input: {input_data} => Output: {output}")
