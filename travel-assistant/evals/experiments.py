"""Plumbing for notebooks that read an experiment right after running it.

Right after evaluate() returns, LangSmith may not have saved every run yet.
Code that reads the experiment back (like a pairwise comparison) would then see
fewer runs than it should. wait_for_runs waits until they're all there.
"""

import time

from langsmith import Client


def wait_for_runs(experiment_name: str, count: int, timeout: float = 120) -> None:
    client = Client()
    deadline = time.time() + timeout
    while True:
        project = client.read_project(project_name=experiment_name, include_stats=True)
        if (project.run_count or 0) >= count:
            return
        if time.time() > deadline:
            raise TimeoutError(f"{experiment_name} has {project.run_count} of {count} runs after {timeout} seconds")
        time.sleep(3)
