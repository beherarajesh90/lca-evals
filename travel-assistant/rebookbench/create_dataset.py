"""Create the rebookbench-cases dataset from cases.json.

Run from travel-assistant/:

    python rebookbench/create_dataset.py
    python rebookbench/create_dataset.py <dataset name> <cases file>

For the capstone, start from the starter cases:

    python rebookbench/create_dataset.py budget-cases rebookbench/budget_starter_cases.json

Each case becomes one example. Inputs are the traveler's message, the trip as
get_reservations returned it, and any routes the airline cancelled for the whole
day. The reference output is the trip it should end up as. Running it again adds
only the cases that are missing (by name). It doesn't change or remove examples.
"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langsmith import Client  # noqa: E402

DATASET = "rebookbench-cases"
CASES = Path(__file__).parent / "cases.json"

TEXT = {"type": "string"}
INPUTS_SCHEMA = {
    "type": "object",
    "required": ["message", "trip"],
    "properties": {
        "message": {**TEXT, "description": "What the traveler asked for"},
        "trip": {
            "type": "array",
            "description": "The trip as get_reservations returned it",
            "items": {"type": "object"},
        },
        "cancelled_routes": {
            "type": "array",
            "description": "Routes the airline cancelled for the whole day",
            "items": {
                "type": "object",
                "properties": {"origin": TEXT, "destination": TEXT, "date": TEXT},
            },
        },
    },
}
OUTPUTS_SCHEMA = {
    "type": "object",
    "required": ["flights", "hotels"],
    "properties": {
        "flights": {"type": "array", "items": {**TEXT, "description": "Like 'SFO to DEN on 2027-02-13'"}},
        "hotels": {
            "type": "array",
            "items": {"type": "object", "properties": {"city": TEXT, "check_in": TEXT, "check_out": TEXT}},
        },
        "rules": {"type": "array", "items": {"type": "object"}},
    },
}


def create_dataset(name=DATASET, cases=CASES):
    client = Client()
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
    else:
        dataset = client.create_dataset(
            name,
            description="Benchmark cases: a traveler's request, the trip, and the trip it should end up as",
            inputs_schema=INPUTS_SCHEMA,
            outputs_schema=OUTPUTS_SCHEMA,
        )
    have = {(e.metadata or {}).get("name") for e in client.list_examples(dataset_id=dataset.id)}
    new = [c for c in json.loads(Path(cases).read_text()) if c["name"] not in have]
    if new:
        client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {
                    "inputs": {"message": c["message"], "trip": c["trip"], "cancelled_routes": c.get("cancelled_routes", [])},
                    "outputs": c["expected"],
                    "metadata": {"name": c["name"]},
                }
                for c in new
            ],
        )
    print(f"Added {len(new)} cases to {name}")
    return dataset


if __name__ == "__main__":
    create_dataset(*sys.argv[1:])
