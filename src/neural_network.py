"""Small feed-forward neural network implemented with NumPy."""
import numpy as np


class NeuralNetwork:
    def __init__(self, input_size=None, hidden_size=8, output_size=1,
                 learning_rate=0.05, seed=42):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.rng = np.random.default_rng(seed)

    def _initialize(self, input_size):
        self.input_size = input_size
        self.W1 = self.rng.normal(0, np.sqrt(2.0 / input_size),
                                  (input_size, self.hidden_size))
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = self.rng.normal(0, np.sqrt(1.0 / self.hidden_size),
                                  (self.hidden_size, self.output_size))
        self.b2 = np.zeros((1, self.output_size))

    def fit(self, X, y, epochs=3000, verbose=False):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        self.scale_ = np.where(scale == 0, 1.0, scale)
        X = (X - self.mean_) / self.scale_
        if self.input_size is None:
            self._initialize(X.shape[1])
        elif self.input_size != X.shape[1]:
            raise ValueError("input_size does not match X")
        self.loss_history_ = []
        for epoch in range(epochs):
            z1 = X @ self.W1 + self.b1
            hidden = np.maximum(0.0, z1)
            output = 1.0 / (1.0 + np.exp(-np.clip(hidden @ self.W2 + self.b2, -500, 500)))
            loss = -np.mean(y * np.log(output + 1e-12) +
                            (1-y) * np.log(1-output + 1e-12))
            d_output = (output - y) / len(X)
            dW2 = hidden.T @ d_output
            db2 = d_output.sum(axis=0, keepdims=True)
            d_hidden = d_output @ self.W2.T
            d_hidden[z1 <= 0] = 0
            dW1 = X.T @ d_hidden
            db1 = d_hidden.sum(axis=0, keepdims=True)
            self.W1 -= self.learning_rate * dW1
            self.b1 -= self.learning_rate * db1
            self.W2 -= self.learning_rate * dW2
            self.b2 -= self.learning_rate * db2
            self.loss_history_.append(float(loss))
        return self

    def predict_proba(self, X):
        X = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        hidden = np.maximum(0.0, X @ self.W1 + self.b1)
        output = 1.0 / (1.0 + np.exp(-np.clip(hidden @ self.W2 + self.b2, -500, 500)))
        return output[:, 0]

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def gradient_check(self, X, y, epsilon=1e-5):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        X = (X - self.mean_) / self.scale_
        z1 = X @ self.W1 + self.b1
        hidden = np.maximum(0.0, z1)
        output = 1.0 / (1.0 + np.exp(-np.clip(hidden @ self.W2 + self.b2, -500, 500)))
        d_output = (output-y) / len(X)
        analytical = hidden.T @ d_output
        numerical = np.zeros_like(self.W2)
        for i in range(self.W2.shape[0]):
            for j in range(self.W2.shape[1]):
                original = self.W2[i, j]
                self.W2[i, j] = original + epsilon
                plus = 1.0 / (1.0 + np.exp(-np.clip(
                    np.maximum(0, X @ self.W1 + self.b1) @ self.W2 + self.b2, -500, 500)))
                plus_loss = -np.mean(y*np.log(plus+1e-12)+(1-y)*np.log(1-plus+1e-12))
                self.W2[i, j] = original - epsilon
                minus = 1.0 / (1.0 + np.exp(-np.clip(
                    np.maximum(0, X @ self.W1 + self.b1) @ self.W2 + self.b2, -500, 500)))
                minus_loss = -np.mean(y*np.log(minus+1e-12)+(1-y)*np.log(1-minus+1e-12))
                numerical[i, j] = (plus_loss-minus_loss)/(2*epsilon)
                self.W2[i, j] = original
        relative_error = np.linalg.norm(analytical-numerical)/(np.linalg.norm(analytical)+np.linalg.norm(numerical)+1e-12)
        return float(relative_error)