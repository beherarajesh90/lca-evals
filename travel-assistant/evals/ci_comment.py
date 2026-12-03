"""Write the pull request comment for the evals in CI (Module 1.7).

Reads the results that evals/ci.py saved for main and for the pull request,
and prints a markdown comment: whether the check passed, each evaluator's
score against its minimum, a link that opens both experiments side by side in
LangSmith, and the examples that pass on main but fail on the pull request.

    python evals/ci_comment.py main.json pr.json
"""

import json
import sys
from pathlib import Path

# The workflow looks for this line to update its own comment.
MARKER = "<!-- evals-ci -->"


def load(path: str) -> dict | None:
    """A side's results, or None if ci.py didn't get far enough to save them."""
    file = Path(path)
    return json.loads(file.read_text()) if file.exists() else None


def score(side: dict | None, key: str) -> str:
    if side is None:
        return "no results"
    s = side["scores"][key]
    return f"{s['average']:.0%} ({s['passed']}/{s['total']})"


def compare_url(main: dict | None, pr: dict) -> str | None:
    """LangSmith's comparison view with both experiments selected."""
    if not pr["url"]:
        return None
    if main is None:
        return pr["url"]
    return f"{pr['url']},{main['experiment_id']}"


def comment(main: dict | None, pr: dict | None) -> str:
    if pr is None:
        return "\n".join([
            MARKER,
            "### Evals: error ⚠️",
            "",
            "The evals didn't finish on this pull request, so there are no scores. Open the `eval (pr)` check's log to see why.",
        ])

    below = [key for key, s in pr["scores"].items() if s["average"] < s["minimum"]]
    lines = [MARKER]
    if below:
        names = " and ".join(f"`{key}`" for key in below)
        lines += ["### Evals: failed ❌", "", f"{names} {'is' if len(below) == 1 else 'are'} below the minimum on this pull request."]
    else:
        lines += ["### Evals: passed ✅", "", "Every evaluator is at or above its minimum on this pull request."]

    lines += ["", "| Evaluator | Minimum | main | This PR | |", "| --- | --- | --- | --- | --- |"]
    for key, s in pr["scores"].items():
        mark = "❌" if key in below else "✅"
        lines.append(f"| `{key}` | {s['minimum']:.0%} | {score(main, key)} | {score(pr, key)} | {mark} |")

    url = compare_url(main, pr)
    if url:
        label = "Compare main and this PR in LangSmith" if main else "Open this PR's experiment in LangSmith"
        lines += ["", f"**[{label} →]({url})**"]

    # Examples that fail on the PR but pass on main. Without main's results, all PR failures.
    passed_on_main = set()
    if main is not None:
        passed_on_main = {(e["example_id"], e["evaluator"]) for e in main["examples"] if e["passed"]}
    worse = [
        e for e in pr["examples"]
        if not e["passed"] and (main is None or (e["example_id"], e["evaluator"]) in passed_on_main)
    ]
    if worse:
        title = "fail on this PR but pass on main" if main is not None else "fail on this PR"
        lines += ["", f"**{len(worse)} {'example' if len(worse) == 1 else 'examples'} {title}**", "",
                  "| Question | Evaluator | Why |", "| --- | --- | --- |"]
        for e in sorted(worse, key=lambda e: (e["evaluator"], e["question"])):
            why = (e["comment"] or "").replace("|", "\\|").replace("\n", " ")
            question = e["question"].replace("|", "\\|")
            lines.append(f"| {question} | `{e['evaluator']}` | {why} |")
    elif main is not None:
        lines += ["", "No example that passes on main fails on this PR."]

    lines += ["", f"<sub>Experiments: `{main['experiment_name'] if main else 'none'}` (main), `{pr['experiment_name']}` (this PR)</sub>"]
    return "\n".join(lines)


if __name__ == "__main__":
    print(comment(load(sys.argv[1]), load(sys.argv[2])))
