"""The module creates, trains and tests simple fully connected neural networks in a package."""

import numpy as np


class NeuralNetwork:
    """The class of neural network."""

    def __init__(self, input_size):
        self.weights = np.random.rand(input_size, 1)
        self.bias = np.random.rand(1)

    def feedforward(self, x):
        """The method is feedforward."""
        return np.dot(x, self.weights) + self.bias

    def train(self, x_train, y_train, learning_rate: float, epochs: int):
        """The method trains neural network."""
        for _ in range(epochs):
            output = self.feedforward(x_train)
            error = y_train - output
            self.weights += learning_rate * np.dot(x_train.T, error)
            self.bias += learning_rate * np.sum(error)

    def predict(self, x_test):
        """The method predicts values with trained neural network."""
        return self.feedforward(x_test)


def create_test_dataset(n: int):
    """The function creates train datasets for neural network."""
    x = []
    for _ in range(n):
        x1, x2 = np.random.randint(-10, 10), np.random.randint(-10, 10)
        x.append([x1, x2])
    return np.array(x)


def create_train_dataset(n: int):
    """The function creates train datasets for neural network."""
    x = create_test_dataset(n)
    y = []
    for s in x:
        y.append([s[0] / 2 - 3])
    return x, np.array(y)


INPUT_SIZE = 2
model = NeuralNetwork(INPUT_SIZE)

#X_train = np.array([[2, 0], [3, 1], [4, 2], [5, 3], [6, 4]])
#Y_train = np.array([[-2], [-1.5], [-1], [-0.5], [0]])
X_train, Y_train = create_train_dataset(900)

LEARNING_RATE = 0.00001
EPOCHS = 1000
model.train(X_train, Y_train, LEARNING_RATE, EPOCHS)

#X_test = np.array([[7, 5], [8, 6], [9, 7]])
X_test = create_test_dataset(10)

predictions = model.predict(X_test)
print("Предсказания модели:")
for i, value in enumerate(X_test):
    print(f"Для x = {value}, y_pred = {predictions[i]}")
