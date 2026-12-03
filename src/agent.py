"""Integrated Smart Irrigation Advisory Agent."""
from src.intelligent_agent import IrrigationAgent
from src.fuzzy_controller import FuzzyIrrigationController


class SmartIrrigationAgent:
    def __init__(self, daily_water_limit=20.0):
        self.rule_agent = IrrigationAgent()
        self.fuzzy_controller = FuzzyIrrigationController(daily_water_limit)
        self.remaining_water = float(daily_water_limit)

    def reset(self):
        self.remaining_water = float(self.fuzzy_controller.max_daily_water)

    def decide(self, reading):
        self.rule_agent.validate(reading)
        recommendation = self.fuzzy_controller.advise(
            reading.moisture,
            reading.temperature,
            reading.rainfall,
            available_water=self.remaining_water)
        water = recommendation["water_mm"]
        self.remaining_water = max(0.0, self.remaining_water - water)
        return {
            "field": reading.field_name,
            "rule_decision": self.rule_agent.decide(self.rule_agent.perceive(reading)),
            "water_mm": water,
            "guardrail": recommendation["guardrail"],
            "remaining_water": self.remaining_water,
        }