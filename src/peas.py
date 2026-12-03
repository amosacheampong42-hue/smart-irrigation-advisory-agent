"""PEAS description for the Smart Irrigation Advisory Agent."""

PEAS = {
    "Performance Measure": [
        "Maintain suitable soil moisture for the crop",
        "Avoid unnecessary irrigation and water waste",
        "Provide timely and understandable recommendations",
        "Make decisions consistently from available sensor readings",
    ],
    "Environment": [
        "Farm fields",
        "Soil and crops",
        "Weather conditions",
        "Available water supply and irrigation equipment",
    ],
    "Actuators": [
        "Display an irrigation recommendation",
        "Send a command to a water pump or valve (future hardware integration)",
    ],
    "Sensors": [
        "Soil moisture sensor",
        "Temperature sensor",
        "Rainfall sensor",
    ],
}


def display_peas():
    print("\nSMART IRRIGATION AGENT: PEAS DESCRIPTION")
    print("=" * 48)
    for component, items in PEAS.items():
        print(f"\n{component.upper()}:")
        for item in items:
            print(f"  - {item}")


if __name__ == "__main__":
    display_peas()
