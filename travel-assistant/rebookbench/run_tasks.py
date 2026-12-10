"""Run a folder of Harbor tasks against the travel assistant.

Run from travel-assistant/:

    python rebookbench/run_tasks.py <tasks folder> <results dataset>

For the capstone:

    python rebookbench/run_tasks.py rebookbench/budget/tasks budget-results

Harbor uploads the agent's folder into every sandbox. The travel-assistant folder
also holds the traces and notebooks (about 36 MB), and big uploads fail or slow
the run down. So this script first copies only the agent's files into a temp
folder and points Harbor at that. It copies them fresh every time, so a change
to agent.py shows up in the next run.

Harbor's results go to the LangSmith dataset you name. Harbor creates it, so
pick a new name, not your cases dataset. The script prints the full harbor
command before it runs it.
"""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT_FILES = ["langgraph.json", "pyproject.toml", "uv.lock"]


def copy_agent():
    agent = Path(tempfile.gettempdir()) / "rebookbench-agent"
    shutil.rmtree(agent, ignore_errors=True)
    agent.mkdir()
    for name in AGENT_FILES:
        shutil.copy(ROOT / name, agent)
    shutil.copytree(ROOT / "travel_assistant", agent / "travel_assistant", ignore=shutil.ignore_patterns("__pycache__"))
    return agent


def find_harbor():
    harbor = Path(sys.executable).parent / "harbor"
    if harbor.exists():
        return str(harbor)
    harbor = shutil.which("harbor")
    if harbor:
        return harbor
    sys.exit("Harbor isn't installed. From the travel-assistant folder, run: uv pip install -e .")


def main():
    parser = argparse.ArgumentParser(description="Run a folder of Harbor tasks against the travel assistant.")
    parser.add_argument("tasks", type=Path, help="The folder build_tasks.py wrote, like rebookbench/budget/tasks")
    parser.add_argument("dataset", help="The LangSmith dataset for Harbor's results, like budget-results")
    args = parser.parse_args()

    tasks = args.tasks.resolve()
    if not tasks.is_dir():
        sys.exit(f"No tasks folder at {tasks}. Build the tasks first with build_tasks.py.")

    agent = copy_agent()
    jobs = Path(tempfile.gettempdir()) / "rebookbench-jobs"
    command = [
        find_harbor(), "run",
        "-p", str(tasks),
        "--agent", "langgraph",
        "--ak", f"project_path={agent}",
        "--ak", "graph=travel_assistant",
        "--env", "langsmith",
        "--plugin", "langsmith",
        "--env-file", str(ROOT / ".env"),
        "--n-concurrent", "10",
        "--max-retries", "2",
        "--jobs-dir", str(jobs),
        "--yes",
    ]
    print(f"Copied the agent to {agent}")
    print(f"Running: HARBOR_LANGSMITH_DATASET={args.dataset} {shlex.join(command)}\n", flush=True)
    result = subprocess.run(command, env={**os.environ, "HARBOR_LANGSMITH_DATASET": args.dataset})
    print(f"\nJob logs are in {jobs}. Results are in the LangSmith dataset {args.dataset}.")
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
