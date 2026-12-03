"""Metrics and fixed-seed synthetic evaluation helpers."""
import numpy as np


def confusion_matrix(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)
    matrix = np.zeros((2, 2), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        matrix[actual, predicted] += 1
    return matrix


def classification_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "specificity": specificity, "f1": f1}


def train_test_split(X, y, test_fraction=0.25, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    test_size = max(1, int(len(X) * test_fraction))
    test_indices = indices[:test_size]
    train_indices = indices[test_size:]
    X = np.asarray(X)
    y = np.asarray(y)
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def synthetic_irrigation_data(number=600, seed=42):
    rng = np.random.default_rng(seed)
    moisture = rng.uniform(10, 90, number)
    temperature = rng.uniform(18, 42, number)
    rainfall = rng.uniform(0, 12, number)
    labels = ((moisture < 38) & (rainfall < 5)).astype(int)
    X = np.column_stack((moisture, temperature, rainfall))
    return X, labels