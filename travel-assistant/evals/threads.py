"""Thread helpers for the Module 3 notebooks.

load_threads (3.3, 3.5) reads threads from a saved traffic file, in the same shape
LangSmith gives a code thread evaluator. as_all_messages (3.3) turns a list of
messages into the all_messages text an online judge gets. find_threads and add_to_queue (3.3)
find uploaded threads in a project and add them to an annotation queue.
your_labels (3.3) reads back the labels you gave those threads in the queue.
"""

import asyncio
import json
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from langsmith import Client


def _openai_message(message):
    """One message in OpenAI chat format, the way LangSmith shows it in all_messages."""
    role = {"human": "user", "ai": "assistant", "tool": "tool"}[message["type"]]
    out = {"role": role, "content": message.get("content")}
    if message.get("tool_calls"):
        out["tool_calls"] = [
            {"type": "function", "function": {"name": call["name"], "arguments": json.dumps(call["args"])}}
            for call in message["tool_calls"]
        ]
    if role == "tool":
        out["tool_call_id"] = message["tool_call_id"]
    return out


def as_all_messages(messages):
    """Turn a list of messages into the all_messages text LangSmith gives a thread evaluator.

    Each message is indented JSON, with a blank line between messages. That's what
    an online judge's {{all_messages}} is filled with, and what a code thread
    evaluator gets as ctx.all_messages.
    """
    return "\n\n".join(json.dumps(message, indent=2) for message in messages)


def load_threads(path):
    """Read every thread in a saved traffic file.

    Each thread has traveler, turns, request (the first message), booked_hotel,
    messages, and all_messages. messages is the conversation as a list of chat
    messages. all_messages is the same conversation as the text LangSmith passes a
    code thread evaluator as ctx.all_messages, so you can pass a thread straight to one.
    """
    turns = defaultdict(list)
    for run in json.loads(Path(path).read_text()):
        if run["parent_run_id"] is None:
            turns[run["extra"]["metadata"]["thread_id"]].append(run)

    threads = []
    for runs in turns.values():
        runs.sort(key=lambda run: run["start_time"])
        # The last turn's output holds the whole conversation.
        messages = [_openai_message(m) for m in runs[-1]["outputs"]["messages"]]
        threads.append(SimpleNamespace(
            traveler=runs[0]["extra"]["metadata"].get("user_id"),
            turns=len(runs),
            request=messages[0]["content"],
            booked_hotel=any(call["function"]["name"] == "book_hotel" for m in messages for call in m.get("tool_calls") or []),
            messages=messages,
            all_messages=as_all_messages(messages),
        ))
    return threads


def _run(coroutine):
    # The LangSmith calls below are async. asyncio.run can't start a loop inside
    # a notebook, which already runs one, so run it on its own thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()


def find_threads(project_name, travelers):
    """Return {traveler: thread_id} for each traveler's thread in the project.

    Uploads give threads new ids but keep the user_id metadata, so this finds
    them by traveler.
    """
    client = Client()
    project = client.read_project(project_name=project_name)

    async def query():
        threads = {}
        async for run in client.runs.query(
            project_ids=[str(project.id)],
            is_root=True,
            min_start_time=datetime.now(timezone.utc) - timedelta(days=30),
            selects=["ID", "EXTRA", "THREAD_ID"],
        ):
            traveler = (run.extra or {}).get("metadata", {}).get("user_id")
            if traveler in travelers and run.thread_id:
                threads.setdefault(traveler, run.thread_id)
        return threads

    threads = _run(query())
    missing = [t for t in travelers if t not in threads]
    if missing:
        raise RuntimeError(f"Couldn't find {len(missing)} of the threads in {project_name}. Did you upload the 3.2 traffic?")
    return threads


def add_to_queue(queue_id, project_name, ids, item_type="THREAD"):
    """Add threads (or runs, with item_type="RUN") to an annotation queue.

    Items already in the queue are skipped.
    """
    client = Client()
    project = client.read_project(project_name=project_name)
    key = "thread_id" if item_type == "THREAD" else "run_id"
    items = [{"item_type": item_type, key: str(i), "project_id": str(project.id)} for i in ids]

    for attempt in range(10):
        try:
            _run(client.annotation_queues.items.create(str(queue_id), items=items))
            return
        except Exception as error:
            # Right after an upload, LangSmith can take a few minutes to find new items.
            if getattr(error, "status_code", None) != 404:
                raise
            print("The items aren't ready yet. Trying again in 30 seconds.")
            time.sleep(30)
    raise RuntimeError("LangSmith still can't find the items. Wait a few minutes and run this cell again.")


def _last_turns(client, project_name, travelers, selects):
    """Return {traveler: the top-level run of their thread's last turn}."""
    project = client.read_project(project_name=project_name)

    async def query():
        last = {}
        async for run in client.runs.query(
            project_ids=[str(project.id)],
            is_root=True,
            min_start_time=datetime.now(timezone.utc) - timedelta(days=30),
            selects=["ID", "EXTRA", "START_TIME", *selects],
        ):
            traveler = (run.extra or {}).get("metadata", {}).get("user_id")
            if traveler in travelers and (traveler not in last or run.start_time > last[traveler].start_time):
                last[traveler] = run
        return last

    return _run(query())


def copy_for_labeling(project_name, labeling_project, travelers):
    """Copy each traveler's conversation into labeling_project as one run, and return their ids.

    The last turn's run holds the whole conversation, tool calls included. The copy
    has no thread id, so the annotation queue shows it as one conversation. Its
    metadata keeps the original thread and run, so copy_labels_back can put your
    labels on the original thread. Copies already in labeling_project are reused.
    """
    client = Client()
    if not client.has_project(labeling_project):
        client.create_project(labeling_project, description="Copies of production conversations, for labeling in 3.3.")
    copies = {t: run.id for t, run in _last_turns(client, labeling_project, travelers, []).items()}

    originals = _last_turns(client, project_name, travelers, ["THREAD_ID", "OUTPUTS"])
    missing = [t for t in travelers if t not in originals]
    if missing:
        raise RuntimeError(f"Couldn't find {len(missing)} of the threads in {project_name}. Did you upload the 3.2 traffic?")

    now = datetime.now(timezone.utc)
    for traveler in travelers:
        if traveler in copies:
            continue
        original = originals[traveler]
        # The same id every time, so running this again doesn't make a second copy.
        copies[traveler] = uuid.uuid5(uuid.NAMESPACE_URL, f"label-copy/{original.id}")
        client.create_run(
            id=copies[traveler],
            name="conversation",
            run_type="chain",
            inputs={"messages": original.outputs["messages"]},
            outputs={},
            project_name=labeling_project,
            start_time=now,
            end_time=now,
            extra={"metadata": {
                "user_id": traveler,
                "original_thread_id": str(original.thread_id),
                "original_run_id": str(original.id),
            }},
        )
    client.flush()
    return [copies[t] for t in travelers]


def copy_labels_back(project_name, labeling_project, travelers):
    """Put your queue labels on the original threads, and return how many were copied.

    A thread's grades live on its last turn's top-level run, the same place the
    online judge puts its thread grades. Safe to run again: labels already copied
    are skipped.
    """
    client = Client()
    project = client.read_project(project_name=project_name)
    copies = _last_turns(client, labeling_project, travelers, [])
    originals = {str(run.id): run.extra["metadata"]["original_run_id"] for run in copies.values()}
    copied = 0
    for feedback in client.list_feedback(run_ids=list(originals), feedback_key=["within_budget"]):
        if not (feedback.feedback_source and feedback.feedback_source.type == "app"):
            continue
        try:
            client.create_feedback(
                run_id=originals[str(feedback.run_id)],
                session_id=project.id,
                key="within_budget",
                score=feedback.score,
                comment=feedback.comment,
                # The same id every time, so copying twice doesn't add a second label.
                feedback_id=uuid.uuid5(uuid.NAMESPACE_URL, f"label-copy/{feedback.id}"),
                source_info={"label_from": str(feedback.run_id)},
                stop_after_attempt=1,
            )
            copied += 1
        except Exception as error:
            if getattr(error, "status_code", None) != 409 and "409" not in str(error):
                raise
    return copied


def your_labels(project_name, travelers):
    """Return {traveler: True or False} for the within_budget labels you gave in the queue.

    Labels from the queue are feedback with source "app". The judge's grades use
    the same key, so this skips them.
    """
    client = Client()
    project = client.read_project(project_name=project_name)

    async def query():
        runs = {}
        async for run in client.runs.query(
            project_ids=[str(project.id)],
            is_root=True,
            min_start_time=datetime.now(timezone.utc) - timedelta(days=30),
            selects=["ID", "EXTRA"],
        ):
            traveler = (run.extra or {}).get("metadata", {}).get("user_id")
            if traveler in travelers:
                runs[str(run.id)] = traveler
        return runs

    runs = _run(query())
    labels = {}
    for feedback in client.list_feedback(run_ids=list(runs), feedback_key=["within_budget"]):
        if feedback.feedback_source and feedback.feedback_source.type == "app":
            labels[runs[str(feedback.run_id)]] = feedback.score == 1
    missing = [t for t in travelers if t not in labels]
    if missing:
        raise RuntimeError(f"{len(missing)} of the threads have no label yet. Finish labeling the queue first.")
    return labels
