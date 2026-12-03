"""NumPy implementations of linear and logistic regression."""
import numpy as np


def standardize(X):
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    return (X - mean) / scale, mean, scale


class LinearRegression:
    def fit(self, X, y, learning_rate=0.05, epochs=2000):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        X, self.mean_, self.scale_ = standardize(X)
        X_aug = np.column_stack((np.ones(len(X)), X))
        self.weights_ = np.zeros(X_aug.shape[1], dtype=float)
        for _ in range(epochs):
            errors = X_aug @ self.weights_ - y
            gradient = (2.0 / len(X_aug)) * (X_aug.T @ errors)
            self.weights_ -= learning_rate * gradient
        return self

    def predict(self, X):
        X = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        X_aug = np.column_stack((np.ones(len(X)), X))
        return X_aug @ self.weights_


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


class LogisticRegression:
    def fit(self, X, y, learning_rate=0.1, epochs=3000):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        X, self.mean_, self.scale_ = standardize(X)
        X_aug = np.column_stack((np.ones(len(X)), X))
        self.weights_ = np.zeros(X_aug.shape[1], dtype=float)
        for _ in range(epochs):
            probabilities = sigmoid(X_aug @ self.weights_)
            gradient = X_aug.T @ (probabilities - y) / len(X_aug)
            self.weights_ -= learning_rate * gradient
        return self

    def predict_proba(self, X):
        X = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        X_aug = np.column_stack((np.ones(len(X)), X))
        return sigmoid(X_aug @ self.weights_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)