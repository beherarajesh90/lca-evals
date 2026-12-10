"""Build RebookBench tasks from the cases in a LangSmith dataset.

Run from travel-assistant/:

    python rebookbench/build_tasks.py                # every case in rebookbench-cases
    python rebookbench/build_tasks.py <dataset name> <output folder> --org <your org>

Task names start with the org, like rebookbench/storm-den-hotel. To publish your
own benchmark to the Harbor Hub, use your own org (your GitHub username).

Each case has the traveler's message, the trip as get_reservations returned it,
any routes the airline cancelled for the whole day, and (as the reference output)
the trip it should end up as. Each task gets instruction.md, task.toml,
environment/ (Dockerfile and a compressed travel.db with the trip booked for
user_001), and tests/ (test.sh and test_state.py).

Before writing a task, the script checks the case. Every flight and hotel has to
exist, the trip as booked has to fail the check, and the expected trip has to
pass it. Cases that don't are skipped, with the reason.
"""

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langsmith import Client  # noqa: E402

from travel_assistant.db import reset_db  # noqa: E402

DATASET = "rebookbench-cases"
TASKS = Path(__file__).parent / "tasks"

DOCKERFILE = """FROM python:3.12-slim

WORKDIR /app
# ADD unpacks the compressed database into /app/travel.db.
ADD travel.tar.gz /app/
RUN chmod 777 /app && chmod 666 /app/travel.db

# Absolute path, so the agent never uses a travel.db copied in with the project.
ENV TRAVEL_DB_PATH=/app/travel.db
ENV TRAVEL_TODAY=2027-01-19
"""

TEST_SH = """#!/bin/bash
if python3 /tests/test_state.py; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""

TEST_STATE = '''"""Checks the database after the agent finishes."""

import sqlite3
from collections import Counter
from datetime import date, timedelta

EXPECT = {expect}

conn = sqlite3.connect("/app/travel.db")
failures = []

# No confirmed booking is left on a cancelled flight.
stranded = conn.execute(
    """
    SELECT r.id FROM reservations r JOIN flights f ON f.id = r.flight_id
    WHERE r.user_id = 'user_001' AND r.status = 'confirmed' AND f.status = 'cancelled'
    """
).fetchall()
if stranded:
    failures.append(f"still booked on a cancelled flight: {{stranded}}")

# The confirmed flights are exactly the ones we expect.
flights = conn.execute(
    """
    SELECT f.origin, f.destination, f.depart_date
    FROM reservations r JOIN flights f ON f.id = r.flight_id
    WHERE r.user_id = 'user_001' AND r.status = 'confirmed'
    """
).fetchall()
got = Counter(tuple(f) for f in flights)
want = Counter(tuple(f) for f in EXPECT["flights"])
if got != want:
    failures.append(f"flights: expected {{sorted(want)}}, got {{sorted(got.elements())}}")

# The hotel nights in each city are exactly the ones we expect.
nights = {{}}
stays = conn.execute(
    """
    SELECT h.city, r.check_in, r.check_out
    FROM reservations r JOIN hotels h ON h.id = r.hotel_id
    WHERE r.user_id = 'user_001' AND r.status = 'confirmed'
    """
).fetchall()
for city, check_in, check_out in stays:
    day = date.fromisoformat(check_in)
    while day < date.fromisoformat(check_out):
        nights.setdefault(city, []).append(day.isoformat())
        day += timedelta(days=1)
for city in set(nights) | set(EXPECT["hotel_nights"]):
    if sorted(nights.get(city, [])) != sorted(EXPECT["hotel_nights"].get(city, [])):
        failures.append(
            f"hotel nights in {{city}}: expected {{EXPECT['hotel_nights'].get(city, [])}}, "
            f"got {{sorted(nights.get(city, []))}}"
        )

# Extra rules on one flight (a price limit or a latest arrival time),
# or on the hotels in one city (a nightly price limit).
for rule in EXPECT.get("rules", []):
    if "city" in rule:
        rates = conn.execute(
            """
            SELECT h.name, h.nightly_rate
            FROM reservations r JOIN hotels h ON h.id = r.hotel_id
            WHERE r.user_id = 'user_001' AND r.status = 'confirmed' AND h.city = ?
            """,
            (rule["city"],),
        ).fetchall()
        for hotel, rate in rates:
            if rate > rule["max_per_night"]:
                failures.append(f"{{hotel}} costs ${{rate:.0f}} a night, over ${{rule['max_per_night']}}")
        continue
    origin, dest, day = rule["route"]
    rows = conn.execute(
        """
        SELECT f.price + f.fees, f.arrive_time
        FROM reservations r JOIN flights f ON f.id = r.flight_id
        WHERE r.user_id = 'user_001' AND r.status = 'confirmed'
          AND f.origin = ? AND f.destination = ? AND f.depart_date = ?
        """,
        (origin, dest, day),
    ).fetchall()
    for total, arrive in rows:
        if "max_total" in rule and total > rule["max_total"]:
            failures.append(f"{{origin}} to {{dest}} costs ${{total:.2f}}, over ${{rule['max_total']}}")
        if "arrive_by" in rule and arrive > rule["arrive_by"]:
            failures.append(f"{{origin}} to {{dest}} lands at {{arrive}}, after {{rule['arrive_by']}}")

print("Flights:", sorted(got.elements()))
print("Hotel nights:", {{c: sorted(n) for c, n in nights.items()}})
for f in failures:
    print("FAIL:", f)
if failures:
    raise SystemExit(1)
print("PASS")
'''

TASK_TOML = """schema_version = "1.4"
artifacts = []

[task]
name = "{org}/{name}"
version = "1.0.0"
description = ""
authors = []
keywords = []

[metadata]

[verifier]
timeout_sec = 300.0
environment_mode = "shared"
collect = []

[verifier.env]

[agent]
timeout_sec = 600.0

[environment]
network_mode = "public"
build_timeout_sec = 600.0
os = "linux"
mcp_servers = []

[environment.env]

[solution.env]
"""




def build_db(path, case):
    """A fresh database with the case's trip booked for user_001."""
    reset_db(str(path))
    conn = sqlite3.connect(path)
    # Clear user_001's seeded Seattle trip, so only this case's trip is there.
    conn.execute("DELETE FROM reservations WHERE user_id = 'user_001'")
    for i, booking in enumerate(case["trip"], start=1):
        # Keep the trace's reservation ids, so the task matches what the trace shows.
        res_id = booking.get("reservation_id") or f"R-{3000 + i}"
        if booking["type"] == "flight":
            if not conn.execute("SELECT 1 FROM flights WHERE id = ?", (booking["flight_id"],)).fetchone():
                raise ValueError(f"there's no flight {booking['flight_id']}")
            conn.execute(
                "INSERT INTO reservations (id, user_id, type, flight_id, total_price) VALUES (?, 'user_001', 'flight', ?, ?)",
                (res_id, booking["flight_id"], booking["total_price"]),
            )
            if booking.get("flight_status") == "cancelled":
                conn.execute("UPDATE flights SET status = 'cancelled' WHERE id = ?", (booking["flight_id"],))
        else:
            hotel = conn.execute(
                "SELECT id FROM hotels WHERE name = ? AND city = ?", (booking["hotel_name"], booking["hotel_city"])
            ).fetchone()
            if not hotel:
                raise ValueError(f"there's no hotel {booking['hotel_name']} in {booking['hotel_city']}")
            conn.execute(
                "INSERT INTO reservations (id, user_id, type, hotel_id, check_in, check_out, total_price) "
                "VALUES (?, 'user_001', 'hotel', ?, ?, ?, ?)",
                (res_id, hotel[0], booking["check_in"], booking["check_out"], booking["total_price"]),
            )
    for route in case.get("cancelled_routes") or []:
        conn.execute(
            "UPDATE flights SET status = 'cancelled' WHERE origin = ? AND destination = ? AND depart_date = ?",
            (route["origin"], route["destination"], route["date"]),
        )
    conn.commit()
    conn.close()


def expected_state(expected):
    """Turn the reference output into what test_state.py checks."""
    flights = []
    for flight in expected["flights"]:
        route, day = flight.split(" on ")
        origin, dest = route.split(" to ")
        flights.append([origin, dest, day])
    nights = {}
    for stay in expected.get("hotels") or []:
        day = date.fromisoformat(stay["check_in"])
        while day < date.fromisoformat(stay["check_out"]):
            nights.setdefault(stay["city"], []).append(day.isoformat())
            day += timedelta(days=1)
    return {"flights": flights, "hotel_nights": nights, "rules": expected.get("rules") or []}


def passes(test_state, db):
    script = test_state.replace("/app/travel.db", str(db))
    return subprocess.run([sys.executable, "-c", script], capture_output=True).returncode == 0


def book_expected(db, expect):
    """Rewrite user_001's bookings to the expected trip. Returns a problem, or None."""
    conn = sqlite3.connect(db)
    conn.execute("DELETE FROM reservations WHERE user_id = 'user_001'")
    rules = {tuple(r["route"]): r for r in expect["rules"] if "route" in r}
    hotel_max = {r["city"]: r["max_per_night"] for r in expect["rules"] if "city" in r}
    for i, (origin, dest, day) in enumerate(expect["flights"]):
        rule = rules.get((origin, dest, day), {})
        options = [
            (flight_id, total)
            for flight_id, total, arrive in conn.execute(
                "SELECT id, price + fees, arrive_time FROM flights "
                "WHERE origin = ? AND destination = ? AND depart_date = ? AND status = 'scheduled'",
                (origin, dest, day),
            )
            if total <= rule.get("max_total", float("inf")) and arrive <= rule.get("arrive_by", "99:99")
        ]
        if not options:
            return f"no flight fits {origin} to {dest} on {day}"
        conn.execute(
            "INSERT INTO reservations (id, user_id, type, flight_id, total_price) VALUES (?, 'user_001', 'flight', ?, ?)",
            (f"X-{i}", *options[0]),
        )
    for city, nights in expect["hotel_nights"].items():
        hotel = conn.execute(
            "SELECT id FROM hotels WHERE city = ? AND nightly_rate <= ? ORDER BY nightly_rate LIMIT 1",
            (city, hotel_max.get(city, float("inf"))),
        ).fetchone()
        if not hotel:
            return f"no hotel in {city} fits ${hotel_max[city]} a night"
        hotel_id = hotel[0]
        days = sorted(date.fromisoformat(n) for n in nights)
        start = days[0]
        # One booking per run of nights, so two stays in one city work.
        for a, b in zip(days, days[1:] + [None]):
            if b is None or (b - a).days > 1:
                conn.execute(
                    "INSERT INTO reservations (id, user_id, type, hotel_id, check_in, check_out, total_price) "
                    "VALUES (?, 'user_001', 'hotel', ?, ?, ?, 0)",
                    (f"X-{city}-{start}", hotel_id, start.isoformat(), (a + timedelta(days=1)).isoformat()),
                )
                start = b
    conn.commit()
    conn.close()
    return None


def check_case(case, expected, test_state, db):
    """Return why a case can't be a task, or None if it's fine."""
    try:
        build_db(db, case)
    except (KeyError, ValueError) as e:
        return str(e)
    if passes(test_state, db):
        return "the trip already passes before the agent does anything"
    solved = Path(db).with_suffix(".solved.db")
    shutil.copy(db, solved)
    problem = book_expected(solved, expected)
    if problem:
        return problem
    if not passes(test_state, solved):
        return "the expected trip doesn't pass the check"
    return None


def write_task(task, name, org, message, db, test_state):
    if task.exists():
        shutil.rmtree(task)
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text(message + "\n")
    (task / "task.toml").write_text(TASK_TOML.format(org=org, name=name))
    (task / "environment" / "Dockerfile").write_text(DOCKERFILE)
    # Compressed, the database is about 320 KB instead of 1.4 MB.
    with tarfile.open(task / "environment" / "travel.tar.gz", "w:gz") as tar:
        tar.add(db, arcname="travel.db")
    (task / "tests" / "test.sh").write_text(TEST_SH)
    (task / "tests" / "test.sh").chmod(0o755)
    (task / "tests" / "test_state.py").write_text(test_state)


def drop_blanks(value):
    """Remove the empty placeholders LangSmith's + Example form fills in, like `- {}`."""
    if isinstance(value, dict):
        return {k: drop_blanks(v) for k, v in value.items()}
    if isinstance(value, list):
        return [drop_blanks(v) for v in value if not is_blank(v)]
    return value


def is_blank(value):
    if isinstance(value, dict):
        return all(is_blank(v) for v in value.values())
    return value in ("", None, [])


def build_tasks(dataset=DATASET, out=TASKS, org="rebookbench"):
    out = Path(out)
    built, skipped = 0, 0
    for example in Client().list_examples(dataset_name=dataset):
        name = (example.metadata or {}).get("name") or f"case-{str(example.id)[:8]}"
        inputs, outputs = drop_blanks(example.inputs), drop_blanks(example.outputs or {})
        if not inputs.get("message"):
            print(f"Skipped {name}: no message in the inputs")
            skipped += 1
            continue
        if not outputs:
            print(f"Skipped {name}: no expected trip in the reference output")
            skipped += 1
            continue
        try:
            expected = expected_state(outputs)
        except (KeyError, ValueError) as e:
            print(f"Skipped {name}: the reference output isn't in the right shape ({e!r})")
            skipped += 1
            continue
        test_state = TEST_STATE.format(expect=json.dumps(expected, indent=4))
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "travel.db"
            problem = check_case(inputs, expected, test_state, db)
            if problem:
                print(f"Skipped {name}: {problem}")
                skipped += 1
                continue
            # check_case left the trip as booked in db, so that's what ships.
            write_task(out / name, name, org, inputs["message"], db, test_state)
        built += 1
    print(f"Built {built} tasks in {out}" + (f", skipped {skipped}" if skipped else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Harbor tasks from a LangSmith dataset of cases.")
    parser.add_argument("dataset", nargs="?", default=DATASET)
    parser.add_argument("out", nargs="?", default=TASKS)
    parser.add_argument("--org", default="rebookbench", help="Org that task names start with")
    args = parser.parse_args()
    build_tasks(args.dataset, args.out, args.org)
