"""Serve a browser dashboard for the sample irrigation simulation."""
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from src.agent import SmartIrrigationAgent
from src.data_representation import FARM_DATA, FIELD_NAMES
from src.intelligent_agent import SensorReading
from src.search import astar


HOST = "0.0.0.0"
PORT = 8000
DASHBOARD_PATH = Path(__file__).parent / "web" / "index.html"
FARM_GRID = [
    [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0],
]


def build_dashboard_data():
    """Return one complete dashboard snapshot from the sample farm readings."""
    agent = SmartIrrigationAgent(daily_water_limit=20.0)
    fields = []
    for name, row in zip(FIELD_NAMES, FARM_DATA):
        reading = SensorReading(str(name), float(row[0]), float(row[1]), float(row[2]))
        decision = agent.decide(reading)
        fields.append({
            "name": reading.field_name,
            "moisture_pct": reading.moisture,
            "temperature_c": reading.temperature,
            "rainfall_mm": reading.rainfall,
            "water_mm": decision["water_mm"],
            "remaining_water_mm": decision["remaining_water"],
            "rule_decision": decision["rule_decision"],
            "guardrail": decision["guardrail"],
        })

    route, expanded = astar(FARM_GRID, (0, 0), (4, 4))
    if route is None:
        raise RuntimeError("The configured farm inspection route is unreachable.")

    return {
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "sample_simulation",
        "daily_water_limit_mm": 20.0,
        "total_water_mm": sum(field["water_mm"] for field in fields),
        "remaining_water_mm": fields[-1]["remaining_water_mm"],
        "average_temperature_c": sum(
            field["temperature_c"] for field in fields) / len(fields),
        "total_rainfall_mm": sum(field["rainfall_mm"] for field in fields),
        "fields": fields,
        "route": {
            "coordinates": route,
            "nodes_expanded": expanded,
            "blocked_cells": [
                (row, column)
                for row, values in enumerate(FARM_GRID)
                for column, value in enumerate(values)
                if value
            ],
        },
    }


class DashboardRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/dashboard":
            payload = json.dumps(build_dashboard_data()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path in ("/", "/index.html"):
            payload = DASHBOARD_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_error(404, "Not found")


def main():
    server = ThreadingHTTPServer((HOST, PORT), DashboardRequestHandler)
    print("Smart Irrigation dashboard is running.")
    print("On this computer: http://localhost:8000")
    print("On your phone: use http://<computer-local-IP>:8000 on the same Wi-Fi.")
    print("Find the computer's local IP with 'ipconfig'. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
