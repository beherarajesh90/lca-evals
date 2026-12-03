"""Run the evals in CI and fail if a score drops too low (Module 1.7).

Runs the agent on the 1.1 dataset with the date check from 1.4 and the timing
judge from 1.5. Then it averages each evaluator's scores and exits with an
error if any average is below its minimum in MIN_SCORES. A GitHub Action runs
this on every pull request (see .github/workflows/eval.yml), so a failing score
blocks the merge.

Each evaluator gets its own minimum. The date check has an exact answer, so the
agent should pass it every time. The timing judge grades a fuzzier question,
and the agent doesn't pass it every time even when nothing is wrong, so its
minimum sits below the agent's usual score.

It also saves the scores and every example's result to ci_results.json (or the
path in RESULTS_PATH). The workflow passes that file to evals/ci_comment.py,
which writes the pull request comment.

    python evals/ci.py
"""

import json
import os
import sys

from dotenv import load_dotenv
from langsmith import evaluate

load_dotenv()

from create_dataset import DATASET_NAME  # noqa: E402
from evaluators import arrives_in_time, searched_right_date  # noqa: E402
from run_experiment import run_agent  # noqa: E402

MIN_SCORES = {
    "searched_right_date": 0.95,
    "arrives_in_time": 0.90,
}

results = evaluate(
    run_agent,
    data=DATASET_NAME,
    evaluators=[searched_right_date, arrives_in_time],
    experiment_prefix=os.getenv("EXPERIMENT_PREFIX", "ci"),
    max_concurrency=6,
)

# One entry per example and evaluator, with the evaluator's comment.
examples = []
for row in results:
    question = row["example"].inputs["messages"][-1]["content"]
    for result in row["evaluation_results"]["results"]:
        examples.append({
            "example_id": str(row["example"].id),
            "question": question,
            "evaluator": result.key,
            "passed": bool(result.score),
            "comment": result.comment,
        })

failed = False
scores = {}
for key, minimum in MIN_SCORES.items():
    passed = [e["passed"] for e in examples if e["evaluator"] == key]
    average = sum(passed) / len(passed)
    scores[key] = {"average": average, "passed": sum(passed), "total": len(passed), "minimum": minimum}
    print(f"{key}: {average:.0%} ({sum(passed)} of {len(passed)})")
    if average < minimum:
        print(f"  Below {minimum:.0%}")
        failed = True

with open(os.getenv("RESULTS_PATH", "ci_results.json"), "w") as f:
    json.dump({
        "experiment_name": results.experiment_name,
        "experiment_id": str(results.experiment_id),
        "url": results.url,
        "scores": scores,
        "examples": examples,
    }, f, indent=2)

print(f"experiment_name={results.experiment_name}")
sys.exit(1 if failed else 0)
