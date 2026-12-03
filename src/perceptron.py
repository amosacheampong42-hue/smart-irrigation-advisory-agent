"""A NumPy perceptron for a linearly-separable irrigation decision."""
import numpy as np


class Perceptron:
    def __init__(self, learning_rate=0.1, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.where(np.asarray(y).reshape(-1) == 1, 1, -1)
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        self.scale_ = np.where(scale == 0, 1.0, scale)
        X = (X - self.mean_) / self.scale_
        self.weights_ = np.zeros(X.shape[1], dtype=float)
        self.bias_ = 0.0
        for _ in range(self.epochs):
            errors = 0
            for sample, label in zip(X, y):
                score = float(np.dot(sample, self.weights_) + self.bias_)
                if label * score <= 0:
                    self.weights_ += self.learning_rate * label * sample
                    self.bias_ += self.learning_rate * label
                    errors += 1
            if errors == 0:
                break
        return self

    def predict(self, X):
        X = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        scores = X @ self.weights_ + self.bias_
        return np.where(scores >= 0, 1, -1)