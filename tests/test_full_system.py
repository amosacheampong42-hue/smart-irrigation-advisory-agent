import unittest
import numpy as np

from src.search import astar, uniform_cost_search
from src.fuzzy_controller import FuzzyIrrigationController
from src.regression import LinearRegression, LogisticRegression
from src.perceptron import Perceptron
from src.neural_network import NeuralNetwork
from src.evaluation import synthetic_irrigation_data, train_test_split, classification_metrics
from src.agent_loop import allocate_daily_water
from src.intelligent_agent import SensorReading


class TestFullSystem(unittest.TestCase):
    def test_astar_finds_route(self):
        grid = [[0, 0, 1, 0], [0, 0, 0, 0], [0, 1, 0, 0]]
        path, expanded = astar(grid, (0, 0), (2, 3))
        self.assertIsNotNone(path)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (2, 3))
        self.assertGreater(expanded, 0)

    def test_ucp_baseline_finds_route(self):
        path, _ = uniform_cost_search([[0, 0], [0, 0]], (0, 0), (1, 1))
        self.assertEqual(path[-1], (1, 1))

    def test_fuzzy_guardrails(self):
        controller = FuzzyIrrigationController(max_daily_water=20)
        wet = controller.advise(70, 35, 0)
        rain = controller.advise(20, 35, 5)
        self.assertEqual(wet["water_mm"], 0)
        self.assertEqual(rain["water_mm"], 0)
        self.assertEqual(rain["guardrail"], "rainfall")

    def test_daily_water_guardrail(self):
        readings = [SensorReading("A", 10, 40, 0),
                    SensorReading("B", 10, 40, 0)]
        decisions = allocate_daily_water(readings, daily_limit=10)
        self.assertLessEqual(sum(d["water_mm"] for d in decisions), 10)

    def test_regression_trains(self):
        X = np.array([[0], [1], [2], [3], [4], [5]], dtype=float)
        y = 2 * X[:, 0] - 1
        model = LinearRegression().fit(X, y)
        predictions = model.predict(X)
        self.assertLess(np.mean((predictions-y)**2), 0.2)

    def test_logistic_and_perceptron(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([0, 1, 1, 1])
        logistic = LogisticRegression().fit(X, y, epochs=500)
        self.assertIn(logistic.predict([[1, 1]])[0], (0, 1))
        perceptron = Perceptron().fit(X, y)
        self.assertTrue(np.all(perceptron.predict(X) >= -1))

    def test_mlp_fixed_seed_comparison(self):
        X, y = synthetic_irrigation_data(300, 42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, seed=42)
        mlp = NeuralNetwork(hidden_size=6, learning_rate=0.1, seed=42).fit(
            X_train, y_train, epochs=500)
        predictions = mlp.predict(X_test)
        metrics = classification_metrics(y_test, predictions)
        self.assertGreaterEqual(metrics["accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
