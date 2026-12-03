"""Run the agent on the flight questions dataset and score it (Modules 1.3 and 1.4).

The dataset's inputs are already in the agent's input shape, so the target
passes them straight to the agent. That's what Studio's Run experiment does
too.

    python evals/run_experiment.py
"""

from dotenv import load_dotenv
from langsmith import evaluate

load_dotenv()

from create_dataset import DATASET_NAME  # noqa: E402
from evaluators import searched_right_date  # noqa: E402

from travel_assistant.agent import agent  # noqa: E402


def run_agent(inputs: dict) -> dict:
    return agent.invoke(inputs)


if __name__ == "__main__":
    evaluate(
        run_agent,
        data=DATASET_NAME,
        evaluators=[searched_right_date],
        experiment_prefix="baseline",
        max_concurrency=6,
    )
