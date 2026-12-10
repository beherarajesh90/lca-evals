"""Load downloaded traces, spread timestamps over a recent window, regenerate IDs, and upload.

Thread ids are regenerated too, so uploading twice never merges two conversations.

Run from the travel-assistant folder with:

    python traces/upload_traces.py --input traces/0.3_flight_questions.json
    python traces/upload_traces.py --project my-project --input traces/0.3_flight_questions.json
    python traces/upload_traces.py --input traces/0.3_flight_questions.json --from-hours 12 --seed 42

From a notebook, call upload() instead:

    from traces.upload_traces import upload
    upload("traces/0.3_flight_questions.json")

--from-hours and --to-hours set the window, in hours before now. In 3.4, the clean
traffic goes in the older half and the 3.2 traffic in the newer half, so the
budget judge's failure rate jumps at a "deploy":

    python traces/upload_traces.py --input traces/3.4_traffic_before_deploy.json --from-hours 22 --to-hours 12
    python traces/upload_traces.py --input traces/3.2_production_traffic.json --from-hours 12
"""

import argparse
import asyncio
import json
import os
import random
import sys
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

load_dotenv()

from langsmith import Client, uuid7
from langsmith.utils import LangSmithNotFoundError

# Project name comes from .env (LANGSMITH_PROJECT); override with --project.
DEFAULT_PROJECT = os.getenv("LANGSMITH_PROJECT")

# Ingest rejects any run whose start_time is more than 24 hours from now, on both
# the multipart and batch endpoints, with a 422. That caps how far back traces can
# be dated: ask for more and the runs are silently dropped. Stay under the limit
# so the last trace in the spread still clears it once the upload has run a while.
MAX_BACKDATE_HOURS = 22.8

# Ingested runs take a moment to become queryable, so the landing check retries
# rather than failing on the first empty read.
WAIT_ATTEMPTS = 10
WAIT_SECONDS = 3

# LangSmith groups runs into threads by these metadata keys. Their values aren't
# run ids, so they'd survive the id remap and two uploads into one project would
# merge into the same threads. Give each thread a new id instead.
THREAD_KEYS = ("thread_id", "session_id", "conversation_id")


def parse_dt(s):
    """Parse an ISO timestamp string into a naive (tz-stripped) datetime."""
    if s is None:
        return None
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None)
    return dt


def uuid7_at(when):
    """A uuid7 whose timestamp is `when` (a naive UTC datetime), so ids sort by time."""
    ms = int(when.replace(tzinfo=timezone.utc).timestamp() * 1000)
    rand = int.from_bytes(os.urandom(10), "big")  # 80 random bits; 74 are used
    value = (
        (ms << 80)
        | (0x7 << 76)  # version 7
        | ((rand >> 62) & 0xFFF) << 64
        | (0b10 << 62)  # RFC 9562 variant
        | (rand & ((1 << 62) - 1))
    )
    return str(uuid.UUID(int=value))


def bootstrap_project(client, name):
    """Materialize the project up front so downstream reads don't race propagation.

    On a fresh project, read_project 404s until the first run has landed and been
    indexed -- so the verification step at the end of the upload would crash even
    though the ingest itself succeeded. Creating (or confirming) the project here
    means everything that follows can trust that read_project resolves, and a real
    auth/tenant problem surfaces before we upload hundreds of runs.
    """
    try:
        return client.read_project(project_name=name).id
    except LangSmithNotFoundError:
        return client.create_project(project_name=name).id


def wait_for_runs(client, project_id, run_ids, oldest):
    """Return the ids of run_ids that have landed, retrying until all have or we give up."""

    async def check():
        landed = set()
        for attempt in range(WAIT_ATTEMPTS):
            landed = {
                str(run.id)
                async for run in client.runs.query(
                    # Filter by project id, not name: the name -> id index lags
                    # create_project by several seconds.
                    project_ids=[str(project_id)],
                    ids=list(run_ids),
                    # The query only looks back 24 hours unless told otherwise.
                    min_start_time=(oldest - timedelta(hours=1)).replace(tzinfo=timezone.utc),
                    selects=["ID"],
                )
            }
            if len(landed) == len(run_ids):
                break
            await asyncio.sleep(WAIT_SECONDS)
        return landed

    # runs.query is async. asyncio.run can't start a loop inside a notebook, which
    # already runs one, so run the check on its own thread with its own loop.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, check()).result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="Target project name")
    parser.add_argument("--input", default="traces.json", help="Input file path")
    parser.add_argument(
        "--from-hours",
        type=float,
        default=MAX_BACKDATE_HOURS,
        help=f"Start of the window, in hours before now (default: {MAX_BACKDATE_HOURS}; "
        f"the ingest API rejects anything older than 24h)",
    )
    parser.add_argument(
        "--to-hours",
        type=float,
        default=0,
        help="End of the window, in hours before now (default: 0, which is now)",
    )
    parser.add_argument("--seed", type=int, help="Seed for a reproducible upload")
    args = parser.parse_args()
    try:
        upload(args.input, args.project, args.from_hours, args.to_hours, args.seed)
    except ValueError as e:
        parser.error(str(e))


def upload(input, project=None, from_hours=MAX_BACKDATE_HOURS, to_hours=0, seed=None):
    """Upload a saved traces file. Notebooks call this; the command line goes through main()."""
    project = project or os.getenv("LANGSMITH_PROJECT")
    if from_hours > MAX_BACKDATE_HOURS:
        raise ValueError(
            f"from_hours {from_hours} exceeds the ingest API's 24-hour backdating limit; "
            f"runs older than that are rejected with a 422 and never land. "
            f"Use {MAX_BACKDATE_HOURS} or less."
        )
    if not 0 <= to_hours < from_hours:
        raise ValueError("to_hours must be at least 0 and less than from_hours.")
    if not project:
        raise ValueError("No project name found. Set LANGSMITH_PROJECT in .env or pass a project.")

    if seed is not None:
        random.seed(seed)

    with open(input) as f:
        runs = json.load(f)

    print(f"Loaded {len(runs)} runs from {input}")
    if not runs:
        print("Nothing to upload.")
        return

    start_times = [parse_dt(r["start_time"]) for r in runs if r.get("start_time")]
    if not start_times:
        raise ValueError("No runs have a start_time; cannot compute time shift.")

    # Build a map from old IDs to fresh uuid7s (uuid7 is time-ordered).
    # For root runs, trace_id must equal id, so map both to the same new uuid7.
    id_map = {}
    for run in runs:
        if run.get("parent_run_id") is None:
            root_new_id = str(uuid7())
            id_map[run["id"]] = root_new_id
            id_map[run["trace_id"]] = root_new_id
    for run in runs:
        for field in ("id", "parent_run_id"):
            old_id = run.get(field)
            if old_id and old_id not in id_map:
                id_map[old_id] = str(uuid7())

    thread_map = defaultdict(lambda: str(uuid7()))

    def remap_threads(extra):
        metadata = (extra or {}).get("metadata")
        if not metadata:
            return extra or {}
        metadata = {
            k: thread_map[v] if k in THREAD_KEYS and v else v for k, v in metadata.items()
        }
        return {**extra, "metadata": metadata}

    # Group runs by (new) trace id, keeping original times for now.
    traces = defaultdict(list)
    for run in runs:
        trace_id = id_map[run["trace_id"]]
        traces[trace_id].append(
            {
                "id": id_map[run["id"]],
                "trace_id": trace_id,
                "dotted_order": None,  # populated below
                "parent_run_id": id_map.get(run.get("parent_run_id")),
                "name": run["name"],
                "run_type": run["run_type"],
                "inputs": run.get("inputs") or {},
                "outputs": run.get("outputs"),
                "error": run.get("error"),
                "extra": remap_threads(run.get("extra")),
                "tags": run.get("tags"),
                "start_time": parse_dt(run["start_time"]),
                "end_time": parse_dt(run["end_time"]) if run.get("end_time") else None,
                # Carried through the id remap and replayed once the runs exist.
                # Absent from traces captured before feedback was collected.
                "feedback": run.get("feedback") or [],
            }
        )

    # Scatter each conversation to a random point in the window, shifting
    # all of its runs by the same delta so spacing and nesting stay intact. The turns
    # of one thread move together, so they stay in order. Conversations land
    # independently of one another, so the batch looks like organic day-to-day usage
    # rather than one replayed burst.
    def thread_of(trace_runs):
        root = next(r for r in trace_runs if r["parent_run_id"] is None)
        metadata = root["extra"].get("metadata") or {}
        return next((metadata[k] for k in THREAD_KEYS if metadata.get(k)), root["trace_id"])

    conversations = defaultdict(list)
    for trace_runs in traces.values():
        conversations[thread_of(trace_runs)].extend(trace_runs)

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    window_start = now - timedelta(hours=from_hours)
    window = timedelta(hours=from_hours - to_hours)
    for convo_runs in conversations.values():
        convo_start = min(r["start_time"] for r in convo_runs)
        convo_end = max(
            [r["end_time"] for r in convo_runs if r["end_time"]] or [convo_start]
        )
        duration = convo_end - convo_start
        # Keep the whole conversation inside the window (nothing ends in the future).
        latest_start = max(window - duration, timedelta(0))
        offset = timedelta(seconds=random.uniform(0, latest_start.total_seconds()))
        delta = (window_start + offset) - convo_start
        for run in convo_runs:
            run["start_time"] += delta
            if run["end_time"]:
                run["end_time"] += delta

    # Now that the times are final, give every run a uuid7 built from its own start
    # time. LangSmith orders a thread's turns by run id, and ids made all at once share
    # one timestamp, so they would sort at random and show turns out of order.
    final_ids = {
        run["id"]: uuid7_at(run["start_time"])
        for trace_runs in traces.values()
        for run in trace_runs
    }
    for trace_runs in traces.values():
        for run in trace_runs:
            run["id"] = final_ids[run["id"]]
            run["trace_id"] = final_ids[run["trace_id"]]
            if run["parent_run_id"]:
                run["parent_run_id"] = final_ids[run["parent_run_id"]]
    traces = {final_ids[trace_id]: trace_runs for trace_id, trace_runs in traces.items()}

    all_starts = [r["start_time"] for trace_runs in traces.values() for r in trace_runs]
    print(
        f"Spread {len(traces)} traces ({len(conversations)} conversations) over "
        f"{from_hours:g} to {to_hours:g} hours ago: "
        f"{min(all_starts):%Y-%m-%d %H:%M} to {max(all_starts):%Y-%m-%d %H:%M}"
    )

    client = Client()
    project_id = bootstrap_project(client, project)
    print(f"Uploading {len(traces)} traces to project '{project}'...")

    for i, (trace_id, trace_runs) in enumerate(traces.items()):
        # Sort: root first, then children by start_time.
        trace_runs.sort(key=lambda r: (r["parent_run_id"] is not None, r["start_time"]))

        # Build dotted_order by walking the parent chain, so nesting is correct
        # regardless of run order or start_time skew.
        runs_by_id = {run["id"]: run for run in trace_runs}
        dotted_orders = {}

        def build_dotted_order(run):
            rid = run["id"]
            if rid in dotted_orders:
                return dotted_orders[rid]
            ts = run["start_time"].strftime("%Y%m%dT%H%M%S%f") + "Z"
            segment = f"{ts}{rid}"
            parent = runs_by_id.get(run["parent_run_id"])
            order = segment if parent is None else f"{build_dotted_order(parent)}.{segment}"
            dotted_orders[rid] = order
            run["dotted_order"] = order
            return order

        for run in trace_runs:
            build_dotted_order(run)

        for run in trace_runs:
            client.create_run(
                id=run["id"],
                trace_id=run["trace_id"],
                dotted_order=run["dotted_order"],
                parent_run_id=run["parent_run_id"],
                name=run["name"],
                run_type=run["run_type"],
                inputs=run["inputs"],
                outputs=run.get("outputs"),
                error=run.get("error"),
                extra=run.get("extra"),
                tags=run.get("tags"),
                start_time=run["start_time"],
                end_time=run["end_time"],
                project_name=project,
            )

        if (i + 1) % 10 == 0:
            print(f"  Uploaded {i + 1}/{len(traces)} traces")

    # Wait for all background operations to complete.
    print("Flushing...")
    client.flush()

    # create_run() only enqueues; the HTTP POST happens on a background thread and
    # a rejected batch is logged there, not raised here. Count what actually landed
    # before claiming success, so a server-side rejection cannot pass for an upload.
    # Filter by the ids just uploaded instead of listing the project and intersecting
    # locally: the project holds every previous upload too.
    expected_ids = {run["id"] for trace_runs in traces.values() for run in trace_runs}
    landed_ids = wait_for_runs(client, project_id, expected_ids, oldest=window_start)

    missing = len(expected_ids) - len(landed_ids)
    if missing:
        print(
            f"ERROR: only {len(landed_ids)}/{len(expected_ids)} runs landed in "
            f"'{project}' ({missing} missing). Check the ingest warnings above.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f"Verified {len(landed_ids)}/{len(expected_ids)} runs landed.")

    # Feedback is keyed by run id, so it can only be attached once the runs it
    # points at have been created -- hence after the verification above, and against
    # the regenerated ids rather than the ones in the input file.
    #
    # Passing trace_id puts each record on the batched tracing queue instead of a
    # blocking POST per record; the flush below waits for them.
    n_feedback = 0
    for trace_runs in traces.values():
        for run in trace_runs:
            for feedback in run["feedback"]:
                client.create_feedback(
                    run_id=run["id"],
                    trace_id=run["trace_id"],
                    session_id=project_id,
                    start_time=run["start_time"].replace(tzinfo=timezone.utc),
                    key=feedback["key"],
                    score=feedback.get("score"),
                    value=feedback.get("value"),
                    comment=feedback.get("comment"),
                )
                n_feedback += 1
    if n_feedback:
        client.flush()

    print(f"Done! Uploaded {len(traces)} traces to '{project}'.")


if __name__ == "__main__":
    main()
