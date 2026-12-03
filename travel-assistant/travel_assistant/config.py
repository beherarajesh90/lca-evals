"""Settings for the travel assistant.

Everything here can be overridden with an environment variable so the same
code runs locally, in notebooks, and in containers.
"""

import os
from datetime import date
from pathlib import Path

# The travel-assistant folder. Notebooks change to it so relative paths work.
ROOT = Path(__file__).resolve().parent.parent

# "Today" is fixed so date checks give the same result no matter when you run them.
# 2027-01-19 is a Tuesday, so "this Friday" (Jan 22) and "next Friday" (Jan 29) are clearly different.
TODAY = date.fromisoformat(os.getenv("TRAVEL_TODAY", "2027-01-19"))

# Path to the SQLite file that holds flights, hotels, and reservations.
DB_PATH = os.getenv("TRAVEL_DB_PATH", "travel.db")

# The traveler the assistant is helping. Tools only read and write this user's bookings.
USER_ID = os.getenv("TRAVEL_USER_ID", "user_001")

MODEL = os.getenv("TRAVEL_MODEL", "openai:gpt-5.5")
