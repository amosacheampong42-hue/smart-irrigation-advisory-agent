"""Interactive command-line version of the irrigation agent."""
from src.intelligent_agent import IrrigationAgent, SensorReading


def read_number(prompt, minimum=None, maximum=None):
    while True:
        try:
            value = float(input(prompt).strip())
            if minimum is not None and value < minimum:
                print(f"Please enter a value of at least {minimum}.")
                continue
            if maximum is not None and value > maximum:
                print(f"Please enter a value no greater than {maximum}.")
                continue
            return value
        except ValueError:
            print("Please enter a valid number, for example 25 or 25.5.")


def main():
    agent = IrrigationAgent()
    print("\nINTERACTIVE SMART IRRIGATION ADVISORY AGENT")
    print("Enter sensor readings. Type Q as the field name to quit.")

    while True:
        field_name = input("\nField name: ").strip()
        if field_name.lower() == "q":
            print("Agent stopped. Thank you.")
            break
        if not field_name:
            print("Field name cannot be empty.")
            continue

        moisture = read_number("Soil moisture (0-100%): ", 0, 100)
        temperature = read_number("Temperature (C): ", -50, 70)
        rainfall = read_number("Rainfall (mm): ", 0)

        reading = SensorReading(field_name, moisture, temperature, rainfall)
        decision = agent.run_once(reading, verbose=False)
        print("\nAGENT RECOMMENDATION")
        print("--------------------")
        print(decision)


if __name__ == "__main__":
    main()
