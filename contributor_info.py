"""
Independent example contributor script for the FlightSense repository.

Note: This file is a standalone example contributed for collaboration testing.
It uses only Python's standard library and is intentionally NOT imported or
executed by any part of the FlightSense backend or frontend runtime.
"""

import argparse
from datetime import date

PROJECT_NAME = "FlightSense"
PROJECT_TAGLINE = "Predict Smarter. Fly Better."
PROJECT_DESCRIPTION = (
    "AI-Powered Aviation Intelligence Platform that predicts flight delays, "
    "analyzes airport congestion, provides explainable AI insights, and supports "
    "aviation operational decisions."
)


def print_project_overview() -> None:
    """Display the FlightSense project name, tagline, and summary."""
    print(f"Project: {PROJECT_NAME} - {PROJECT_TAGLINE}")
    print(f"Summary: {PROJECT_DESCRIPTION}")


def display_contributor_welcome(
    contributor_name: str,
    role: str = "Team Contributor",
) -> str:
    """
    Build and display a formatted welcome message for a repository contributor.

    Parameters:
        contributor_name: Display name or GitHub handle of the contributor.
        role: Contribution focus area (defaults to 'Team Contributor').

    Returns:
        The formatted welcome message string.
    """
    cleaned_name = contributor_name.strip() or "Contributor"
    cleaned_role = role.strip() or "Team Contributor"
    today = date.today().isoformat()

    message = (
        f"Welcome to {PROJECT_NAME}, {cleaned_name} ({cleaned_role})! "
        f"Contribution check verified on {today}."
    )
    print(message)
    return message


def main() -> None:
    """Run the standalone contributor example from the command line."""
    # Parse optional CLI arguments while keeping zero-argument execution simple.
    parser = argparse.ArgumentParser(
        description="Display FlightSense info and a contributor welcome message."
    )
    parser.add_argument(
        "--name",
        default="Team Member",
        help="Contributor name to greet.",
    )
    parser.add_argument(
        "--role",
        default="Aviation Analytics Contributor",
        help="Contributor role description.",
    )
    args = parser.parse_args()

    print_project_overview()
    print("-" * 60)
    display_contributor_welcome(args.name, role=args.role)


if __name__ == "__main__":
    main()
