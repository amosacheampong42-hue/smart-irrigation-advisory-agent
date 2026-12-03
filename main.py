"""End-to-end demonstration of the Smart Irrigation Advisory Agent."""
import numpy as np

from src.data_representation import FARM_DATA, FIELD_NAMES, display_farm_data
from src.agent import SmartIrrigationAgent
from src.intelligent_agent import SensorReading
from src.search import astar
from src.evaluation import synthetic_irrigation_data, train_test_split, classification_metrics
from src.regression import LogisticRegression
from src.perceptron import Perceptron
from src.neural_network import NeuralNetwork


def main():
    np.random.seed(42)
    display_farm_data()

    print("\nWEEK 2-4: AGENT LOOP, SEARCH AND FUZZY CONTROL")
    print("-" * 55)
    agent = SmartIrrigationAgent(daily_water_limit=20.0)
    for index, row in enumerate(FARM_DATA):
        reading = SensorReading(str(FIELD_NAMES[index]), row[0], row[1], row[2])
        decision = agent.decide(reading)
        print(f"{decision['field']}: {decision['water_mm']:.2f} mm "
              f"(remaining {decision['remaining_water']:.2f} mm)")

    farm_grid = [
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [1, 1, 0, 1, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0],
    ]
    route, expanded = astar(farm_grid, (0, 0), (4, 4))
    print(f"\nWEEK 3 ROUTE: {route}")
    print(f"A* nodes expanded: {expanded}")

    print("\nWEEK 5-7: FIXED-SEED LEARNING COMPARISON")
    print("-" * 55)
    X, y = synthetic_irrigation_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, seed=42)

    perceptron = Perceptron(learning_rate=0.1, epochs=100).fit(X_train, y_train)
    perceptron_predictions = np.where(perceptron.predict(X_test) >= 0, 1, 0)
    print("Perceptron:", classification_metrics(y_test, perceptron_predictions))

    logistic = LogisticRegression().fit(X_train, y_train)
    logistic_predictions = logistic.predict(X_test)
    print("Linear baseline (logistic):", classification_metrics(y_test, logistic_predictions))

    mlp = NeuralNetwork(hidden_size=8, learning_rate=0.1, seed=42).fit(
        X_train, y_train, epochs=3000)
    mlp_predictions = mlp.predict(X_test)
    print("Neural network:", classification_metrics(y_test, mlp_predictions))
    gradient_error = mlp.gradient_check(X_test[:20], y_test[:20])
    print(f"MLP relative gradient-check error: {gradient_error:.6e}")
    print("\nAll simulation assumptions are documented in README.md.")


if __name__ == "__main__":
    main()
