"""The travel assistant agent."""

from langchain.agents import create_agent

from travel_assistant import config
from travel_assistant.db import CITIES
from travel_assistant.tools import TOOLS, Context

airports = ", ".join(f"{name} ({code})" for code, name in CITIES.items())

SYSTEM_PROMPT = f"""You are a travel assistant that helps one traveler search and book flights and hotels.

Today is {config.TODAY:%A, %B %d, %Y}.

Cities we serve: {airports}.

How to help:
- Use search_flights to find flights. Tools take dates as YYYY-MM-DD, so turn dates like "next Friday" into a real date first. "This <day>" means that day in the current week. "Next <day>" means that day in the following week.
- Use get_reservations to see what the traveler has already booked. Check it before changing or adding to a trip.
- To change an existing booking, pass its reservation_id to book_flight or book_hotel instead of making a new booking.
- Use cancel_reservation to cancel a booking the traveler no longer wants.
- If the traveler clearly asks you to book, go ahead. If they are only exploring options, show them and ask before booking.
- Respect any budget the traveler gives you, for flights and hotels.
- After booking, confirm the details: date, times, airline, layovers, and total price including fees.
- Keep replies short and easy to scan.
"""

agent = create_agent(
    model=config.init_model(),
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
    context_schema=Context,
)
