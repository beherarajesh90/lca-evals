"""Create the flight questions dataset in LangSmith (Module 1.1).

Each example is a flight question like the ones in the 0.3 traces. The
reference output is the date the agent should search. "Next <day>" means that
day in the following week, so with today on Tuesday, Jan 19, 2027, "next
Friday" is Jan 29.

The first ten examples use relative dates, like the wrong-date traces in 0.3.
The rest use exact dates and come with a time the traveler needs to be
somewhere. The date check still applies to them, and 1.5 adds a judge for the
timing.

Inputs use the same shape as the agent's input, {"messages": [...]}, so you
can also run experiments on this dataset from Studio.

Running the script again adds any examples that aren't in the dataset yet.

    python evals/create_dataset.py
"""

from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

DATASET_NAME = "travel-assistant-flight-questions"

# (question, expected date)
EXAMPLES = [
    # Relative dates
    ("What flights are there from SFO to Denver next Friday under $300?", "2027-01-29"),
    ("Any flights from Denver to New York next Friday, under $300?", "2027-01-29"),
    ("What flights are there from Seattle to LA next Friday?", "2027-01-29"),
    ("What's available from New York to SFO next Friday?", "2027-01-29"),
    ("Show me flights from Boston to Seattle next Friday, under $350.", "2027-01-29"),
    ("What flights do you have from LA to Chicago next Friday?", "2027-01-29"),
    ("Any flights from Denver to Boston next Saturday under $300?", "2027-01-30"),
    ("Can you find flights from Seattle to Denver next Sunday?", "2027-01-31"),
    ("What flights are there from SFO to Denver this Friday under $300?", "2027-01-22"),
    ("What's available from Chicago to Boston next Monday under $300?", "2027-01-25"),
    # Exact dates with somewhere to be
    ("I have a meeting in downtown Denver at 1:45pm on February 10. Which flight from LA should I take?", "2027-02-10"),
    ("I need to be at a client meeting in Denver at 3pm on Feb 11. What should I fly from JFK?", "2027-02-11"),
    ("I have a lunch meeting at a hotel next to SFO at 12:30pm on February 12. Which flight from Chicago should I take?", "2027-02-12"),
    ("I'm presenting at a conference at a hotel by LAX at 6pm on Feb 12. Which flight from Boston works?", "2027-02-12"),
    ("I have a meeting in Midtown Manhattan at 5pm on February 16. What's my best flight from SFO?", "2027-02-16"),
    ("I'm meeting a colleague at Boston Logan at 4pm on Feb 11, and we're flying out together from there. Which flight from JFK should I take?", "2027-02-11"),
    ("I have a dinner in downtown LA at 4:45pm on February 17. Which flight from Chicago should I take?", "2027-02-17"),
    ("I'm meeting a client in downtown San Francisco at 5pm on Feb 18. Which flight from Boston should I book?", "2027-02-18"),
    ("I have a meeting in Denver at noon on February 17. Which flight from LAX should I take?", "2027-02-17"),
    ("I have an interview in Manhattan at 1pm on Feb 17. Which flight from Boston gets me there?", "2027-02-17"),
]


def question(inputs: dict) -> str:
    """The traveler's question from an example's inputs."""
    return inputs["messages"][-1]["content"]


if __name__ == "__main__":
    client = Client()
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        dataset = client.create_dataset(DATASET_NAME, description="Flight questions like the 0.3 traces, and the date each should search.")

    existing = {question(example.inputs) for example in client.list_examples(dataset_id=dataset.id)}
    new_examples = [
        {"inputs": {"messages": [{"role": "user", "content": q}]}, "outputs": {"date": date}}
        for q, date in EXAMPLES
        if q not in existing
    ]

    if new_examples:
        client.create_examples(dataset_id=dataset.id, examples=new_examples)
    print(f"Added {len(new_examples)} examples to {DATASET_NAME}")
