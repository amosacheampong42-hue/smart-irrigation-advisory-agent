"""
A simple, transparent soil-water balance simulator.
This is a teaching simulation, not a validated agronomic model.

Moisture is represented as a percentage from 0 to 100.
For this first version:
next moisture = current moisture + effective rainfall - water loss
"""
import numpy as np

def update_soil_moisture(moisture, rainfall, temperature, irrigation):
    """
    Update soil moisture for one day.

    Inputs may be NumPy arrays or numbers.
    Simplified assumptions:
      - 80% of rainfall contributes to soil moisture.
      - Daily water loss increases with temperature.
      - Irrigation is added directly to the moisture percentage.
    """
    moisture = np.asarray(moisture, dtype=float)
    rainfall = np.asarray(rainfall, dtype=float)
    temperature = np.asarray(temperature, dtype=float)
    irrigation = np.asarray(irrigation, dtype=float)
    if np.any((moisture < 0) | (moisture > 100)):
        raise ValueError("moisture must be between 0 and 100")
    if np.any(rainfall < 0):
        raise ValueError("rainfall cannot be negative")
    if np.any(irrigation < 0):
        raise ValueError("irrigation cannot be negative")

    effective_rainfall = 0.80 * rainfall
    water_loss = 0.20 + 0.03 * np.maximum(temperature - 20.0, 0.0)
    next_moisture = moisture + effective_rainfall + irrigation - water_loss

    return np.clip(next_moisture, 0.0, 100.0)

def simulate_one_day(farm_data, irrigation=None):
    """Run the one-day update for all fields using vectorised NumPy."""
    if irrigation is None:
        irrigation = np.zeros(len(farm_data), dtype=float)

    return update_soil_moisture(
        moisture=farm_data[:, 0],
        temperature=farm_data[:, 1],
        rainfall=farm_data[:, 2],
        irrigation=irrigation,
    )
