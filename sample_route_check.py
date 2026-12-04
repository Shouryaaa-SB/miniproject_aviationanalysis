"""
Independent example route-validation utility for the FlightSense repository.

Note: This is a standalone contributor script using only Python's standard
library. It performs simple rule-based schedule checks for demonstration
purposes and is intentionally NOT imported by the FlightSense ML backend.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_SCENARIO: Dict[str, Any] = {
    "label": "Default Example",
    "airline": "AA",
    "origin": "ATL",
    "destination": "ORD",
    "departure_hour": 18,
    "day_of_week": 5,
    "month": 6,
}


def classify_departure_window(hour: int) -> str:
    """Categorize local departure hour into traffic intensity bands."""
    if 7 <= hour <= 9 or 16 <= hour <= 20:
        return "PEAK TRAFFIC WINDOW"
    if 10 <= hour <= 15:
        return "MIDDAY WINDOW"
    return "OFF-PEAK WINDOW"


def validate_route_payload(scenario: Dict[str, Any]) -> Dict[str, Any]:
    """Validate basic flight scenario inputs without invoking ML models."""
    origin = str(scenario.get("origin", "")).strip().upper()
    destination = str(scenario.get("destination", "")).strip().upper()
    airline = str(scenario.get("airline", "")).strip().upper()
    hour = int(scenario.get("departure_hour", -1))

    issues: List[str] = []
    if len(airline) < 2:
        issues.append("Airline code must be at least 2 characters.")
    if len(origin) != 3 or not origin.isalpha():
        issues.append("Origin must be a 3-letter IATA airport code.")
    if len(destination) != 3 or not destination.isalpha():
        issues.append("Destination must be a 3-letter IATA airport code.")
    if origin and destination and origin == destination:
        issues.append("Origin and destination cannot be identical.")
    if not (0 <= hour <= 23):
        issues.append("Departure hour must be between 0 and 23.")

    return {
        "valid": len(issues) == 0,
        "route": f"{airline or '??'} {origin or '???'} -> {destination or '???'}",
        "window": classify_departure_window(hour) if 0 <= hour <= 23 else "INVALID HOUR",
        "issues": issues,
    }


def load_sample_scenarios() -> List[Dict[str, Any]]:
    """Load companion sample_scenarios.json if present next to this script."""
    scenarios_path = Path(__file__).with_name("sample_scenarios.json")
    if scenarios_path.exists():
        data = json.loads(scenarios_path.read_text(encoding="utf-8"))
        scenarios = data.get("scenarios", [])
        if isinstance(scenarios, list) and scenarios:
            return scenarios
    return [DEFAULT_SCENARIO]


def main() -> None:
    """Validate sample flight scenarios and print a summary table."""
    parser = argparse.ArgumentParser(
        description="Run standalone pre-flight route sanity checks for FlightSense."
    )
    parser.add_argument(
        "--airline",
        help="Optional airline code override for single-route check.",
    )
    parser.add_argument(
        "--origin",
        help="Optional 3-letter origin IATA code override.",
    )
    parser.add_argument(
        "--destination",
        help="Optional 3-letter destination IATA code override.",
    )
    parser.add_argument(
        "--hour",
        type=int,
        help="Optional departure hour (0-23) override.",
    )
    args = parser.parse_args()

    if args.airline or args.origin or args.destination or args.hour is not None:
        scenarios = [{
            "label": "Custom CLI Input",
            "airline": args.airline or DEFAULT_SCENARIO["airline"],
            "origin": args.origin or DEFAULT_SCENARIO["origin"],
            "destination": args.destination or DEFAULT_SCENARIO["destination"],
            "departure_hour": args.hour if args.hour is not None else DEFAULT_SCENARIO["departure_hour"],
        }]
    else:
        scenarios = load_sample_scenarios()

    print("FlightSense - Standalone Route Sanity Check")
    print("=" * 60)
    for item in scenarios:
        res = validate_route_payload(item)
        status = "OK" if res["valid"] else f"INVALID ({'; '.join(res['issues'])})"
        print(f"- {item.get('label', 'Scenario')}: {res['route']} | {res['window']} | {status}")


if __name__ == "__main__":
    main()
