"""Mamdani fuzzy controller for irrigation water volume."""
import numpy as np


def triangular(x, left, centre, right):
    x = np.asarray(x, dtype=float)
    left_slope = np.divide(x - left, centre - left,
                           out=np.zeros_like(x), where=(centre != left))
    right_slope = np.divide(right - x, right - centre,
                            out=np.zeros_like(x), where=(right != centre))
    return np.maximum(0.0, np.minimum(left_slope, right_slope))


def soil_moisture_membership(moisture):
    moisture = float(moisture)
    dry = 1.0 - np.clip((moisture - 20.0) / 25.0, 0.0, 1.0)
    optimal = np.clip((moisture - 20.0) / 25.0, 0.0, 1.0) * (
        1.0 - np.clip((moisture - 65.0) / 20.0, 0.0, 1.0))
    wet = np.clip((moisture - 55.0) / 25.0, 0.0, 1.0)
    return {"dry": float(dry), "optimal": float(optimal), "wet": float(wet)}


def temperature_membership(temperature):
    temperature = float(temperature)
    cool = 1.0 - np.clip((temperature - 15.0) / 15.0, 0.0, 1.0)
    warm = np.clip((temperature - 15.0) / 15.0, 0.0, 1.0) * (
        1.0 - np.clip((temperature - 35.0) / 15.0, 0.0, 1.0))
    hot = np.clip((temperature - 30.0) / 15.0, 0.0, 1.0)
    return {"cool": float(cool), "warm": float(warm), "hot": float(hot)}


class FuzzyIrrigationController:
    def __init__(self, max_daily_water=20.0):
        self.max_daily_water = float(max_daily_water)
        self.output_points = np.linspace(0.0, self.max_daily_water, 401)

    def _output_membership(self, category):
        x = self.output_points
        if category == "none":
            return triangular(x, 0.0, 0.0, 4.0)
        if category == "low":
            return triangular(x, 0.0, 6.0, 12.0)
        if category == "medium":
            return triangular(x, 6.0, 12.0, 18.0)
        if category == "high":
            return triangular(x, 12.0, self.max_daily_water, self.max_daily_water)
        raise ValueError("unknown output category")

    def apply_rules(self, moisture, temperature):
        soil = soil_moisture_membership(moisture)
        temp = temperature_membership(temperature)
        rules = {
            "none": max(min(soil["wet"], temp["cool"]),
                        min(soil["wet"], temp["warm"]),
                        min(soil["wet"], temp["hot"]),
                        min(soil["optimal"], temp["cool"])),
            "low": max(min(soil["optimal"], temp["warm"]),
                       min(soil["optimal"], temp["hot"]),
                       min(soil["dry"], temp["cool"])),
            "medium": min(soil["dry"], temp["warm"]),
            "high": min(soil["dry"], temp["hot"]),
        }
        aggregated = np.zeros_like(self.output_points)
        for category, strength in rules.items():
            aggregated = np.maximum(
                aggregated, np.minimum(strength, self._output_membership(category)))
        denominator = aggregated.sum()
        if denominator == 0:
            return 0.0
        return float(np.clip(
            np.sum(aggregated * self.output_points) / denominator,
            0.0, self.max_daily_water))

    def advise(self, moisture, temperature, rainfall=0.0,
               field=None, available_water=None):
        if not 0 <= moisture <= 100:
            raise ValueError("moisture must be between 0 and 100")
        if not -50 <= temperature <= 70:
            raise ValueError("temperature is outside the supported range")
        if rainfall < 0:
            raise ValueError("rainfall cannot be negative")
        if rainfall >= 5.0:
            return {"water_mm": 0.0,
                    "reason": "Rainfall meets or exceeds 5 mm; irrigation is delayed.",
                    "guardrail": "rainfall"}
        if moisture >= 60.0:
            return {"water_mm": 0.0,
                    "reason": "Soil moisture is high enough; irrigation is unnecessary.",
                    "guardrail": "moisture"}
        recommendation = self.apply_rules(moisture, temperature)
        if available_water is not None:
            recommendation = min(recommendation, max(0.0, float(available_water)))
        recommendation = min(recommendation, self.max_daily_water)
        return {"water_mm": float(recommendation),
                "reason": "Mamdani fuzzy inference based on soil moisture and temperature.",
                "guardrail": None}

    def calculate(self, moisture, temperature, rainfall=0.0, **kwargs):
        return self.advise(moisture, temperature, rainfall, **kwargs)["water_mm"]

    def control(self, moisture, temperature, rainfall=0.0, **kwargs):
        return self.advise(moisture, temperature, rainfall, **kwargs)