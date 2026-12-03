"""Run the 1.5 judges on recorded outputs (Module 1.5).

1.5_recorded_outputs.json holds what an earlier version of the agent did for
each question in the dataset, before and after the date fix, in the agent's
output shape ({"messages": [...]}). The target looks up the recorded output
instead of running the agent, so everyone grades the same answers as the video.

    python evals/run_judges.py
"""

import json
from pathlib import Path

from dotenv import load_dotenv
from langsmith import evaluate

load_dotenv()

from create_dataset import DATASET_NAME, question  # noqa: E402
from evaluators import arrives_in_time, good_answer, searched_right_date  # noqa: E402

RECORDED = json.loads((Path(__file__).parent / "1.5_recorded_outputs.json").read_text())

if __name__ == "__main__":
    for version, outputs in RECORDED.items():
        evaluate(
            lambda inputs: outputs[question(inputs)],
            data=DATASET_NAME,
            evaluators=[searched_right_date, good_answer, arrives_in_time],
            experiment_prefix=f"recorded-{version}",
            max_concurrency=8,
        )
