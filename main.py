import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x)) # sigmoid function '1 / (1 + e^(-x))'

class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def feedforward(self, inputs):
        total = np.dot(self.weights, inputs) + self.bias # w1*x1 + w2*x2 + b
        return sigmoid(total)
    
weights = np.array([0, 1]) # w1 = 0, w2 = 1
bias = 4 # b = 4
n = Neuron(weights, bias)

x = np.array([2, 3]) # x1 = 2, x2 = 3
print(n.feedforward(x)) # 0.9990889488055994

#In neuronalen Netzwerken wird die Sigmoidfunktion oft als Aktivierungsfunktion verwendet,
# um zu entscheiden, ob ein Neuron "aktiviert" werden soll oder nicht.
# Die Ausgabe liegt zwischen 0 und 1, was gut zur Interpretation als Wahrscheinlichkeit passt.
# In diesem Fall ist der Ausgang des Neurons 0.999, was bedeutet, dass es zu 99,9% aktiviert ist.
# Dies ist ein einfaches Beispiel für ein Neuron, das auf zwei Eingaben reagiert.
# In einem tatsächlichen neuronalen Netzwerk würden Sie normalerweise viel mehr Neuronen haben, die auf viele mehr Eing aben reagieren.

class OurNeuralNetwork:
    '''
    Ein neuronales Netzwerk mit:
      - 2 Eingaben
      - eine versteckte Schicht mit 2 Neuronen (h1, h2)
      - eine Ausgabeschicht mit 1 Neuron (o1)
    Jedes Neuron hat die gleichen Gewichte und den gleichen Bias:
      - w = [0, 1]
      - b = 0
    '''
    def __init__(self):
        weights = np.array([0, 1])
        bias = 0

        # Die Neuronen sind Objekte!
        self.h1 = Neuron(weights, bias)
        self.h2 = Neuron(weights, bias)
        self.o1 = Neuron(weights, bias)

    def feedforward(self, x):
        out_h1 = self.h1.feedforward(x)
        out_h2 = self.h2.feedforward(x)

        # Die Ausgabe eines Neurons ist die Eingabe für das nächste Neuron
        out_o1 = self.o1.feedforward(np.array([out_h1, out_h2]))

        return out_o1
    
network = OurNeuralNetwork()
x = np.array([2, 3])
print(network.feedforward(x)) # 0.7216325609518421

def mse_loss(y_true, y_pred):
    return ((y_true - y_pred) ** 2).mean()

y_true = np.array([1, 0, 0, 1])
y_pred = np.array([0, 0, 0, 0])
print(mse_loss(y_true, y_pred)) # 0.5