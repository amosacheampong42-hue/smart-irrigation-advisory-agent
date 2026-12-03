
import unittest

from src.intelligent_agent import SensorReading, IrrigationAgent


class TestIrrigationAgent(unittest.TestCase):

    def setUp(self):
        self.agent = IrrigationAgent()

    def test_high_priority_irrigation(self):
        reading = SensorReading("Field A", 20, 34, 0)
        result = self.agent.run_once(reading, verbose=False)
        self.assertEqual(result, "IRRIGATE - HIGH PRIORITY")

    def test_no_irrigation_needed(self):
        reading = SensorReading("Field B", 65, 28, 0)
        result = self.agent.run_once(reading, verbose=False)
        self.assertEqual(result, "NO IRRIGATION NEEDED")

    def test_wait_and_monitor(self):
        reading = SensorReading("Field C", 25, 28, 5)
        result = self.agent.run_once(reading, verbose=False)
        self.assertEqual(result, "WAIT AND MONITOR")

    def test_normal_irrigation(self):
        reading = SensorReading("Field D", 20, 25, 0)
        result = self.agent.run_once(reading, verbose=False)
        self.assertEqual(result, "IRRIGATE")

    def test_invalid_moisture(self):
        reading = SensorReading("Field E", 120, 30, 0)
        with self.assertRaises(ValueError):
            self.agent.run_once(reading, verbose=False)

    def test_negative_rainfall(self):
        reading = SensorReading("Field F", 20, 30, -2)
        with self.assertRaises(ValueError):
            self.agent.run_once(reading, verbose=False)


if __name__ == "__main__":
    unittest.main()
