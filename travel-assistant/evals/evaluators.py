"""Evaluators for the travel assistant.

Outputs are the agent's output, {"messages": [...]}. In a notebook the messages
are message objects. In an experiment from Studio, or one read back from
LangSmith, they're plain dicts. convert_to_messages turns both into message
objects, so these evaluators work on either.
"""

from functools import lru_cache

from langchain_core.messages import AIMessage, convert_to_messages
from pydantic import BaseModel, Field

from travel_assistant import config


def searched_dates(outputs: dict) -> list[str]:
    """The date of every search_flights call the agent made."""
    return [
        call["args"]["date"]
        for message in convert_to_messages(outputs["messages"])
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if call["name"] == "search_flights"
    ]


def searched_right_date(outputs: dict, reference_outputs: dict) -> dict:
    """Code check (Module 1.4): did every flight search use the expected date?"""
    dates = searched_dates(outputs)
    expected = reference_outputs["date"]
    return {
        "key": "searched_right_date",
        "score": bool(dates) and all(date == expected for date in dates),
        "comment": f"Searched {dates or 'nothing'}, expected {expected}",
    }


# LLM-as-judge (Module 1.5). Each judge gets the question and the agent's reply,
# and answers pass or fail with a short reason.


class Grade(BaseModel):
    reasoning: str = Field(description="One or two sentences explaining the grade.")
    passed: bool


@lru_cache(maxsize=1)
def _get_judge():
    return config.init_model().with_structured_output(Grade)


def _ask_judge(key: str, question: str, inputs: dict, outputs: dict) -> dict:
    request = inputs["messages"][-1]["content"]
    reply = convert_to_messages(outputs["messages"])[-1].text
    prompt = f"""You are grading a travel assistant. Today is {config.TODAY:%A, %B %d, %Y}.

<request>
{request}
</request>

<reply>
{reply}
</reply>

Flight details in the reply come from the airline's booking system. Take the times, routes, and prices as correct.

{question}"""
    grade = _get_judge().invoke(prompt)
    return {"key": key, "score": grade.passed, "comment": grade.reasoning}


def good_answer(inputs: dict, outputs: dict) -> dict:
    """A broad first try. Its failures mix reasons, so 1.5 narrows it to the judge below."""
    return _ask_judge("good_answer", "Is this a good answer?", inputs, outputs)


def arrives_in_time(inputs: dict, outputs: dict) -> dict:
    """Narrow judge: does the recommended flight get the traveler there in time?"""
    question = (
        "Does the flight the assistant recommends get the traveler there in time for their plans, "
        "leaving realistic time to get from the airport? If no flight does, does the reply say so? "
        "If the traveler didn't mention a time they need to be there, pass. Price doesn't count here."
    )
    return _ask_judge("arrives_in_time", question, inputs, outputs)
