import unittest

from web_app import build_dashboard_data


class TestDashboardData(unittest.TestCase):
    def test_dashboard_contains_valid_sample_field_recommendations(self):
        dashboard = build_dashboard_data()

        self.assertEqual(len(dashboard["fields"]), 5)
        self.assertEqual(
            [field["name"] for field in dashboard["fields"]],
            ["Field A", "Field B", "Field C", "Field D", "Field E"],
        )
        self.assertLessEqual(
            dashboard["total_water_mm"], dashboard["daily_water_limit_mm"])
        self.assertGreaterEqual(dashboard["remaining_water_mm"], 0)
        self.assertEqual(dashboard["average_temperature_c"], 31.6)
        self.assertEqual(dashboard["total_rainfall_mm"], 14.0)
        self.assertEqual(dashboard["route"]["coordinates"][0], (0, 0))
        self.assertEqual(dashboard["route"]["coordinates"][-1], (4, 4))
        self.assertIn((0, 2), dashboard["route"]["blocked_cells"])
        self.assertEqual(dashboard["mode"], "sample_simulation")


if __name__ == "__main__":
    unittest.main()
