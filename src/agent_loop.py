"""Agent loop with a daily water-allocation restriction guardrail."""
import numpy as np
from src.intelligent_agent import IrrigationAgent, SAMPLE_READINGS
from src.fuzzy_controller import FuzzyIrrigationController


def allocate_daily_water(readings, daily_limit=20.0):
    """Apply recommendations in percept-think-act cycles with a hard field limit."""
    if daily_limit < 0:
        raise ValueError("daily_limit cannot be negative")
    agent = IrrigationAgent()
    controller = FuzzyIrrigationController(max_daily_water=daily_limit)
    remaining = float(daily_limit)
    decisions = []
    for reading in readings:
        recommendation = controller.advise(
            reading.moisture, reading.temperature, reading.rainfall,
            available_water=remaining)
        recommended = recommendation["water_mm"]
        if recommendation["guardrail"] is not None:
            action = "DEFER"
        elif recommended > 0:
            action = "IRRIGATE"
        else:
            action = "NO IRRIGATION"
        remaining = max(0.0, remaining - recommended)
        decisions.append({
            "field": reading.field_name,
            "decision": action,
            "water_mm": float(recommended),
            "reason": recommendation["reason"],
        })
    return decisions


if __name__ == "__main__":
    IrrigationAgent().run(SAMPLE_READINGS)
