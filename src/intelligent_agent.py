"""Rule-based intelligent irrigation agent.

Thresholds are illustrative educational assumptions, not validated agronomic advice.
"""
from dataclasses import dataclass


@dataclass
class SensorReading:
    field_name: str
    moisture: float
    temperature: float
    rainfall: float


class IrrigationAgent:
    def __init__(self, moisture_threshold=30.0,
                 high_temperature_threshold=30.0,
                 rainfall_threshold=5.0):
        self.moisture_threshold = moisture_threshold
        self.high_temperature_threshold = high_temperature_threshold
        self.rainfall_threshold = rainfall_threshold

    def validate(self, reading):
        if not isinstance(reading, SensorReading):
            raise TypeError("reading must be a SensorReading object")
        if not 0 <= reading.moisture <= 100:
            raise ValueError("Soil moisture must be between 0 and 100%.")
        if not -50 <= reading.temperature <= 70:
            raise ValueError("Temperature is outside the supported simulation range.")
        if reading.rainfall < 0:
            raise ValueError("Rainfall cannot be negative.")

    def perceive(self, reading):
        self.validate(reading)
        return {
            "field_name": reading.field_name,
            "moisture": reading.moisture,
            "temperature": reading.temperature,
            "rainfall": reading.rainfall,
        }

    def decide(self, percept):
        moisture = percept["moisture"]
        temperature = percept["temperature"]
        rainfall = percept["rainfall"]

        if moisture >= self.moisture_threshold:
            return "NO IRRIGATION NEEDED"
        if rainfall >= self.rainfall_threshold:
            return "WAIT AND MONITOR"
        if temperature >= self.high_temperature_threshold:
            return "IRRIGATE - HIGH PRIORITY"
        return "IRRIGATE"

    def act(self, percept, decision):
        print(f'{percept["field_name"]}: {decision}')

    def run_once(self, reading, verbose=True):
        percept = self.perceive(reading)
        decision = self.decide(percept)
        if verbose:
            self.act(percept, decision)
        return decision

    def run(self, readings):
        print("\nSMART IRRIGATION AGENT LOOP")
        print("=" * 48)
        for number, reading in enumerate(readings, start=1):
            print(f"\nCYCLE {number}")
            print("-" * 30)
            percept = self.perceive(reading)
            print("OBSERVE:")
            print(f'  Field: {percept["field_name"]}')
            print(f'  Soil moisture: {percept["moisture"]}%')
            print(f'  Temperature: {percept["temperature"]} C')
            print(f'  Rainfall: {percept["rainfall"]} mm')
            decision = self.decide(percept)
            print("THINK:")
            print(f"  Decision: {decision}")
            print("ACT:")
            self.act(percept, decision)


SAMPLE_READINGS = [
    SensorReading("Field A", 20, 34, 0),
    SensorReading("Field B", 65, 29, 5),
    SensorReading("Field C", 25, 28, 0),
    SensorReading("Field D", 15, 36, 0),
    SensorReading("Field E", 75, 27, 8),
]


if __name__ == "__main__":
    IrrigationAgent().run(SAMPLE_READINGS)
