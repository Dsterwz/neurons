"""The module creates, trains and tests simple fully connected neural networks in a package."""

import numpy as np


class NeuralNetwork:
    """The class of neural network."""

    def __init__(self, input_size: int, output_size: int) -> None:
        self.weights = np.random.rand(output_size, input_size)

    def feedforward(self, x: list[int]) -> None:
        """The method is feedforward."""
        return np.where(np.dot(self.weights, x) > 0, 1, 0)

    def train(
        self, x_train: list[int], y_train: list[int], learning_rate: float, epochs: int
    ) -> None:
        """The method trains neural network."""
        for _ in range(epochs):
            for inputs, label in zip(x_train, y_train):
                output = self.feedforward(inputs)
                for i in range(len(self.weights)):
                    error = label[i] - output[i]
                    if error != 0:
                        self.weights += learning_rate * error * np.array(inputs)

    def predict(self, x_test: list[int]):
        """The method predicts values with trained neural network."""
        return self.feedforward(x_test)


X_train, Y_train = [], []
letters = {
    "A": [0, 0, 0],
    "B": [0, 0, 1],
    "C": [0, 1, 0],
    "D": [0, 1, 1],
    "E": [1, 0, 0],
    "F": [1, 0, 1],
}

X_train.append([0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1])  # A
X_train.append([1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0])  # B
X_train.append([0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0])  # C
X_train.append([1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0])  # D
X_train.append([1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1])  # E
X_train.append([1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0])  # F
Y_train = list(letters.values())


INPUT_SIZE = 15
OUTPUT_SIZE = 3
model = NeuralNetwork(INPUT_SIZE, OUTPUT_SIZE)

LEARNING_RATE = 0.01
EPOCHS = 100
model.train(X_train, Y_train, LEARNING_RATE, EPOCHS)

X_test = [0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1]

prediction = model.predict(X_test)

print("Ожидаемый результат:", "A", letters["A"])

for key, value in letters.items():
    c = 0
    for j, p in enumerate(prediction):
        if value[j] == p:
            c += 1
    if c == len(prediction):
        print("Предсказание:", key, prediction)
