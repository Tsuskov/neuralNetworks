Introduced Neurons
Neurons: The basic units of a neural network, mimicking the neurons in the human brain.
Function: Each neuron takes an input, applies a linear transformation, and then applies a non-linear activation function.
Sigmoid Activation Function
Properties:
Maps input values to the range (0, 1).
Commonly used in binary classification problems.
Smooth gradient, which helps during backpropagation.

Neural Networks
Structure: Composed of layers of neurons – input layer, hidden layers, and output layer.
Connections: Neurons in one layer are connected to neurons in the subsequent layer.
Learning: Adjust weights and biases through training to make accurate predictions.

Dataset with Weight, Height, and Gender
Features (Inputs): Weight and Height.
Label (Output): Gender.
Purpose: Train the neural network to predict gender based on weight and height.

Loss Functions and Mean Squared Error (MSE)
Loss Function: Measures how well the model's predictions match the actual values.
Mean Squared Error (MSE):

 
Interpretation: Average of the squared differences between actual and predicted values.
Goal: Minimize the MSE to improve model accuracy.
Minimizing Loss
Objective: Training a neural network involves minimizing its loss function.
Process: Adjust weights and biases to reduce the loss, thereby improving the model's predictions.
Backpropagation
Purpose: Compute the gradient of the loss function with respect to each weight.
Steps:
Forward Pass: Calculate the output of the network.
Loss Calculation: Compute the loss based on the network's output.
Backward Pass: Propagate the error back through the network to compute gradients.
Chain Rule: Used to break down the computation of gradients into simpler parts.
Stochastic Gradient Descent (SGD)
Definition: An optimization algorithm used to minimize the loss function.
Process:
Randomly select a subset (mini-batch) of the data.
Compute the gradient of the loss function with respect to the model's parameters using the mini-batch.
Update the model's parameters in the opposite direction of the gradient.
Benefits:
Efficient with large datasets.
Helps avoid local minima by introducing randomness.

---
*Imported to GitHub in July 2026 from my local archive — commit dates reflect the original file modification times from 2024.*
