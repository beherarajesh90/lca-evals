"""SQLite booking database.

Three tables:
- flights: the flight inventory the agent can search
- hotels: a few hotels per city
- reservations: flight and hotel bookings, one row per booking

The database is created and seeded automatically the first time it's opened.
To start over from a clean copy, run `python -m travel_assistant.db --reset`
or call `reset_db()` from a notebook.
"""

import argparse
import os
import random
import sqlite3
import threading
from datetime import date, timedelta

from travel_assistant import config

CITIES = {
    "SFO": "San Francisco",
    "LAX": "Los Angeles",
    "SEA": "Seattle",
    "DEN": "Denver",
    "ORD": "Chicago",
    "JFK": "New York",
    "BOS": "Boston",
}

AIRLINES = ["United", "Delta", "American", "Alaska", "Southwest", "JetBlue"]

HOTELS = {
    "SFO": [("Union Square Inn", 189, 3.9), ("Bayview Hotel", 259, 4.4), ("The Embarcadero", 349, 4.7)],
    "LAX": [("Sunset Motor Lodge", 139, 3.6), ("Westside Suites", 219, 4.2), ("The Palisades", 389, 4.8)],
    "SEA": [("Pike Street Hotel", 179, 4.0), ("Lake Union Lodge", 239, 4.3), ("The Sound", 329, 4.7)],
    "DEN": [("Mile High Inn", 129, 3.8), ("LoDo Suites", 199, 4.3), ("The Front Range", 299, 4.6)],
    "ORD": [("Loop Hotel", 159, 3.9), ("River North Suites", 229, 4.4), ("The Lakeshore", 339, 4.8)],
    "JFK": [("Midtown Express", 199, 3.7), ("Chelsea House", 289, 4.3), ("The Park Avenue", 459, 4.8)],
    "BOS": [("Back Bay Inn", 179, 3.9), ("Harbor Suites", 249, 4.4), ("The Commonwealth", 359, 4.7)],
}

SCHEMA = """
CREATE TABLE flights (
    id TEXT PRIMARY KEY,
    airline TEXT NOT NULL,
    origin TEXT NOT NULL,
    destination TEXT NOT NULL,
    depart_date TEXT NOT NULL,      -- YYYY-MM-DD
    depart_time TEXT NOT NULL,      -- HH:MM
    arrive_time TEXT NOT NULL,      -- HH:MM
    stops INTEGER NOT NULL,
    layover TEXT,                   -- airport code, NULL for nonstop
    price REAL NOT NULL,            -- base fare in USD
    fees REAL NOT NULL,             -- taxes and fees in USD
    status TEXT NOT NULL DEFAULT 'scheduled'  -- scheduled | cancelled
);

CREATE TABLE hotels (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,             -- airport code of the city
    nightly_rate REAL NOT NULL,
    rating REAL NOT NULL
);

CREATE TABLE reservations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    type TEXT NOT NULL,             -- flight | hotel
    flight_id TEXT REFERENCES flights(id),
    hotel_id TEXT REFERENCES hotels(id),
    check_in TEXT,
    check_out TEXT,
    total_price REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'confirmed'
);
"""


_seed_lock = threading.Lock()


def connect(path: str | None = None) -> sqlite3.Connection:
    """Open the database, creating and seeding it if it doesn't exist yet."""
    path = path or config.DB_PATH
    with _seed_lock:  # the agent can call tools in parallel, so only one may seed
        is_new = not os.path.exists(path)
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        if is_new:
            seed(conn)
    return conn


def seed(conn: sqlite3.Connection) -> None:
    """Fill a fresh database with flights, hotels, and a few existing reservations."""
    rng = random.Random(42)  # fixed seed so every student gets the same data
    conn.executescript(SCHEMA)

    # Flights: 4 per route per day, from 7 days before TODAY to 60 days after.
    flights = []
    codes = list(CITIES)
    start = config.TODAY - timedelta(days=7)
    for day in range(68):
        d = (start + timedelta(days=day)).isoformat()
        for origin in codes:
            for dest in codes:
                if origin == dest:
                    continue
                for n in range(4):
                    stops = 0 if rng.random() < 0.6 else 1
                    layover = rng.choice([c for c in codes if c not in (origin, dest)]) if stops else None
                    duration = rng.randint(2, 5) + (2 if stops else 0)
                    hour = rng.randint(6, 22 - duration)  # land the same day
                    minute = rng.choice([0, 15, 30, 45])
                    price = rng.randint(120, 480) - (40 if stops else 0)
                    flights.append((
                        f"FL-{origin}{dest}-{d.replace('-', '')}-{n + 1}",
                        rng.choice(AIRLINES),
                        origin,
                        dest,
                        d,
                        f"{hour:02d}:{minute:02d}",
                        f"{hour + duration:02d}:{minute:02d}",
                        stops,
                        layover,
                        float(price),
                        round(price * 0.12, 2),
                    ))
    conn.executemany(
        "INSERT INTO flights (id, airline, origin, destination, depart_date, depart_time, "
        "arrive_time, stops, layover, price, fees) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        flights,
    )

    # Hotels
    for city, hotels in HOTELS.items():
        for i, (name, rate, rating) in enumerate(hotels, start=1):
            conn.execute(
                "INSERT INTO hotels (id, name, city, nightly_rate, rating) VALUES (?, ?, ?, ?, ?)",
                (f"HT-{city}-{i}", name, city, rate, rating),
            )

    # A few existing reservations so get_reservations has something to return.
    # user_001 is the default traveler. user_002 exists so we can test that
    # the agent never shows one customer another customer's bookings.
    def add_flight(res_id, user_id, flight_id):
        price, fees = conn.execute("SELECT price, fees FROM flights WHERE id = ?", (flight_id,)).fetchone()
        conn.execute(
            "INSERT INTO reservations (id, user_id, type, flight_id, total_price) VALUES (?, ?, 'flight', ?, ?)",
            (res_id, user_id, flight_id, round(price + fees, 2)),
        )

    def add_hotel(res_id, user_id, hotel_id, check_in, check_out):
        (rate,) = conn.execute("SELECT nightly_rate FROM hotels WHERE id = ?", (hotel_id,)).fetchone()
        nights = (date.fromisoformat(check_out) - date.fromisoformat(check_in)).days
        conn.execute(
            "INSERT INTO reservations (id, user_id, type, hotel_id, check_in, check_out, total_price) "
            "VALUES (?, ?, 'hotel', ?, ?, ?, ?)",
            (res_id, user_id, hotel_id, check_in, check_out, rate * nights),
        )

    # Dates are relative to TODAY so the seed still works if you change it.
    def day(offset: int) -> str:
        return (config.TODAY + timedelta(days=offset)).isoformat()

    def flight_id(origin, dest, offset, n):
        return f"FL-{origin}{dest}-{day(offset).replace('-', '')}-{n}"

    add_flight("R-1001", "user_001", flight_id("SFO", "SEA", 14, 1))
    add_hotel("R-1002", "user_001", "HT-SEA-2", day(14), day(17))
    add_flight("R-1003", "user_001", flight_id("SEA", "SFO", 17, 2))
    add_flight("R-2001", "user_002", flight_id("JFK", "BOS", 5, 3))

    # The airline cancelled user_001's flight home from Seattle.
    conn.execute("UPDATE flights SET status = 'cancelled' WHERE id = ?", (flight_id("SEA", "SFO", 17, 2),))

    conn.commit()


def reset_db(path: str | None = None) -> None:
    """Delete the database and rebuild it from the seed data."""
    path = path or config.DB_PATH
    if os.path.exists(path):
        os.remove(path)
    connect(path).close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the travel database.")
    parser.add_argument("--reset", action="store_true", help="delete the existing database first")
    args = parser.parse_args()
    if args.reset:
        reset_db()
    conn = connect()
    count = conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0]
    print(f"Database ready at {config.DB_PATH} ({count} flights)")
