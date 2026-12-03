"""3.5 code check: did the agent book a hotel with no price limit?

book_hotel takes an optional max_price_per_night. Without one, it books the
highest rated hotel in the city, which is also the most expensive. That's what
happens when the agent drops the traveler's budget. Code can see this, so it
doesn't need a judge, and it costs nothing to run on every thread.

It doesn't catch everything the budget judge does. If the agent picks a limit
on its own for "keep it reasonable," the call has a max_price_per_night and
this check passes. Threads with no hotel booking pass.

Paste this into a code online evaluator with Threads as the source. LangSmith
calls evaluate(ctx), and ctx.all_messages is the whole thread as JSON
messages separated by blank lines.
"""

import json


def evaluate(ctx):
    for block in ctx.all_messages.split("\n\n"):
        message = json.loads(block)
        for call in message.get("tool_calls") or []:
            if call["function"]["name"] == "book_hotel":
                args = json.loads(call["function"]["arguments"])
                if args.get("max_price_per_night") is None:
                    return {"hotel_has_budget": False}
    return {"hotel_has_budget": True}
