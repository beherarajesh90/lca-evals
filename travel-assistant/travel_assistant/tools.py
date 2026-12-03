"""Tools the travel assistant can call. Each one reads or writes the SQLite database."""

import uuid
from dataclasses import dataclass
from datetime import date

from langchain.tools import ToolRuntime, tool

from travel_assistant import config
from travel_assistant.db import connect


@dataclass
class Context:
    """Passed in with each run: agent.invoke(..., context=Context(user_id="user_042"))."""

    user_id: str = config.USER_ID


def _user_id(runtime: ToolRuntime[Context]) -> str:
    """The traveler for this run, or the default traveler if no context was passed."""
    return runtime.context.user_id if runtime.context else config.USER_ID


@tool
def search_flights(origin: str, destination: str, date: str, max_price: float | None = None) -> list[dict]:
    """Search for flights on a single day.

    Args:
        origin: Airport code to fly from, e.g. "SFO".
        destination: Airport code to fly to, e.g. "DEN".
        date: Departure date as YYYY-MM-DD.
        max_price: Optional ceiling on the total price (fare plus fees) in USD.
    """
    conn = connect()
    query = (
        "SELECT id, airline, origin, destination, depart_date, depart_time, arrive_time, "
        "stops, layover, price, fees, ROUND(price + fees, 2) AS total_price "
        "FROM flights WHERE origin = ? AND destination = ? AND depart_date = ? AND status = 'scheduled'"
    )
    params: list = [origin.upper(), destination.upper(), date]
    if max_price is not None:
        query += " AND price + fees <= ?"
        params.append(max_price)
    query += " ORDER BY depart_time"
    return [dict(row) for row in conn.execute(query, params)]


@tool
def book_flight(runtime: ToolRuntime[Context], flight_id: str, reservation_id: str | None = None) -> dict:
    """Book a flight. Pass reservation_id to change an existing flight booking instead of making a new one.

    Args:
        flight_id: The id of the flight from search_flights.
        reservation_id: Optional id of an existing flight reservation to change.
    """
    user_id = _user_id(runtime)
    conn = connect()
    flight = conn.execute("SELECT * FROM flights WHERE id = ?", (flight_id,)).fetchone()
    if flight is None:
        return {"error": f"No flight with id {flight_id}"}
    if flight["status"] != "scheduled":
        return {"error": f"Flight {flight_id} is {flight['status']}"}
    total = round(flight["price"] + flight["fees"], 2)

    duplicate = conn.execute(
        "SELECT id FROM reservations WHERE user_id = ? AND flight_id = ? AND status = 'confirmed' AND id != ?",
        (user_id, flight_id, reservation_id or ""),
    ).fetchone()
    if duplicate:
        return {"error": f"This flight is already booked as reservation {duplicate['id']}"}

    if reservation_id:
        existing = _get_own_reservation(conn, user_id, reservation_id, "flight")
        if isinstance(existing, dict):
            return existing
        conn.execute(
            "UPDATE reservations SET flight_id = ?, total_price = ?, status = 'confirmed' WHERE id = ?",
            (flight_id, total, reservation_id),
        )
    else:
        reservation_id = _new_id()
        conn.execute(
            "INSERT INTO reservations (id, user_id, type, flight_id, total_price) VALUES (?, ?, 'flight', ?, ?)",
            (reservation_id, user_id, flight_id, total),
        )
    conn.commit()
    return {"reservation_id": reservation_id, "flight": dict(flight), "total_price": total}


@tool
def book_hotel(
    runtime: ToolRuntime[Context],
    city: str,
    check_in: str,
    check_out: str,
    max_price_per_night: float | None = None,
    reservation_id: str | None = None,
) -> dict:
    """Book the highest rated hotel in a city that fits the budget.
    Pass reservation_id to move an existing hotel booking to new dates. It keeps the same hotel.

    Args:
        city: Airport code of the city, e.g. "DEN".
        check_in: Check-in date as YYYY-MM-DD.
        check_out: Check-out date as YYYY-MM-DD.
        max_price_per_night: Optional nightly budget in USD. Not used when moving a booking.
        reservation_id: Optional id of an existing hotel reservation to move.
    """
    nights = (date.fromisoformat(check_out) - date.fromisoformat(check_in)).days
    if nights <= 0:
        return {"error": "check_out must be after check_in"}

    user_id = _user_id(runtime)
    conn = connect()
    if reservation_id:
        # Moving a booking keeps the same hotel. Only the dates change.
        existing = _get_own_reservation(conn, user_id, reservation_id, "hotel")
        if isinstance(existing, dict):
            return existing
        hotel = conn.execute("SELECT * FROM hotels WHERE id = ?", (existing["hotel_id"],)).fetchone()
    else:
        query = "SELECT * FROM hotels WHERE city = ?"
        params: list = [city.upper()]
        if max_price_per_night is not None:
            query += " AND nightly_rate <= ?"
            params.append(max_price_per_night)
        hotel = conn.execute(query + " ORDER BY rating DESC LIMIT 1", params).fetchone()
        if hotel is None:
            return {"error": f"No hotels in {city} within budget"}
    total = hotel["nightly_rate"] * nights

    # Two stays overlap when each one starts before the other ends.
    overlap = conn.execute(
        "SELECT r.id FROM reservations r JOIN hotels h ON r.hotel_id = h.id "
        "WHERE r.user_id = ? AND r.status = 'confirmed' AND h.city = ? "
        "AND r.check_in < ? AND ? < r.check_out AND r.id != ?",
        (user_id, hotel["city"], check_out, check_in, reservation_id or ""),
    ).fetchone()
    if overlap:
        return {
            "error": f"There is already a hotel in {hotel['city']} for these dates (reservation {overlap['id']}). "
            "Pass its reservation_id to change it."
        }

    if reservation_id:
        conn.execute(
            "UPDATE reservations SET check_in = ?, check_out = ?, total_price = ? WHERE id = ?",
            (check_in, check_out, total, reservation_id),
        )
    else:
        reservation_id = _new_id()
        conn.execute(
            "INSERT INTO reservations (id, user_id, type, hotel_id, check_in, check_out, total_price) "
            "VALUES (?, ?, 'hotel', ?, ?, ?, ?)",
            (reservation_id, user_id, hotel["id"], check_in, check_out, total),
        )
    conn.commit()
    return {
        "reservation_id": reservation_id,
        "hotel": dict(hotel),
        "check_in": check_in,
        "check_out": check_out,
        "nights": nights,
        "total_price": total,
    }


@tool
def cancel_reservation(runtime: ToolRuntime[Context], reservation_id: str) -> dict:
    """Cancel one of the traveler's flight or hotel reservations.

    Args:
        reservation_id: The id of the reservation to cancel.
    """
    conn = connect()
    existing = _get_own_reservation(conn, _user_id(runtime), reservation_id)
    if isinstance(existing, dict):
        return existing
    conn.execute("UPDATE reservations SET status = 'cancelled' WHERE id = ?", (reservation_id,))
    conn.commit()
    return {"reservation_id": reservation_id, "status": "cancelled"}


@tool
def get_reservations(runtime: ToolRuntime[Context]) -> list[dict]:
    """List the current traveler's confirmed flight and hotel reservations."""
    conn = connect()
    rows = conn.execute(
        """
        SELECT r.id AS reservation_id, r.type, r.status AS reservation_status, r.total_price,
               f.id AS flight_id, f.airline, f.origin, f.destination, f.depart_date, f.depart_time,
               f.arrive_time, f.stops, f.layover, f.status AS flight_status,
               h.name AS hotel_name, h.city AS hotel_city, r.check_in, r.check_out
        FROM reservations r
        LEFT JOIN flights f ON r.flight_id = f.id
        LEFT JOIN hotels h ON r.hotel_id = h.id
        WHERE r.user_id = ? AND r.status = 'confirmed'
        ORDER BY COALESCE(f.depart_date, r.check_in)
        """,
        (_user_id(runtime),),
    )
    # Drop empty columns so flight rows don't show hotel fields and vice versa.
    return [{k: v for k, v in dict(row).items() if v is not None} for row in rows]


def _get_own_reservation(conn, user_id: str, reservation_id: str, kind: str | None = None):
    """Return the reservation row, or an error dict if it isn't this user's, is cancelled, or is the wrong type."""
    row = conn.execute(
        "SELECT * FROM reservations WHERE id = ? AND user_id = ?", (reservation_id, user_id)
    ).fetchone()
    if row is None:
        return {"error": f"No reservation with id {reservation_id}"}
    if row["status"] == "cancelled":
        return {"error": f"Reservation {reservation_id} is already cancelled"}
    if kind and row["type"] != kind:
        return {"error": f"Reservation {reservation_id} is a {row['type']} booking, not a {kind} booking"}
    return row


def _new_id() -> str:
    return "R-" + uuid.uuid4().hex[:6].upper()


TOOLS = [search_flights, book_flight, book_hotel, cancel_reservation, get_reservations]
