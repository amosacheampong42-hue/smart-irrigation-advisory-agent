"""
Week 1: Data representation for the Smart Irrigation Advisory Agent.
All numerical calculations use NumPy.
"""
import numpy as np

FIELD_NAMES = np.array(["Field A", "Field B", "Field C", "Field D", "Field E"])

# Columns: soil moisture (%), temperature (degrees C), rainfall (mm)
FARM_DATA = np.array([
    [20.0, 34.0, 0.0],
    [65.0, 29.0, 5.0],
    [35.0, 32.0, 1.0],
    [15.0, 36.0, 0.0],
    [75.0, 27.0, 8.0],
], dtype=float)

def display_farm_data():
    """Display the sample farm measurements."""
    print("\nSMART IRRIGATION ADVISORY AGENT")
    print("=" * 48)
    print(f"{'Field':<12}{'Moisture (%)':>15}{'Temp (C)':>12}{'Rain (mm)':>12}")
    for name, row in zip(FIELD_NAMES, FARM_DATA):
        print(f"{name:<12}{row[0]:>15.1f}{row[1]:>12.1f}{row[2]:>12.1f}")

def show_dikw_example():
    """Print a simple DIKW interpretation based on the sample data."""
    driest_index = int(np.argmin(FARM_DATA[:, 0]))
    driest_name = FIELD_NAMES[driest_index]
    moisture = FARM_DATA[driest_index, 0]
    temperature = FARM_DATA[driest_index, 1]

    print("\nDIKW EXAMPLE")
    print("-" * 48)
    print("DATA: Raw moisture, temperature and rainfall measurements.")
    print(
        f"INFORMATION: {driest_name} has {moisture:.1f}% soil moisture "
        f"and a temperature of {temperature:.1f} C."
    )
    print("KNOWLEDGE: Low soil moisture together with high temperature may indicate water stress.")
    print(f"WISDOM: Inspect {driest_name} first; confirm conditions before irrigating.")

if __name__ == "__main__":
    display_farm_data()
    show_dikw_example()
